//! Imperative + SIMD128 WebAssembly Compiler (`wrelac/src/imp.rs`)
//!
//! Compiles stateful `.Wrela` programs (linear memory, `i32`/`i64`/`v128`, `while`, `if/else`,
//! `select`, `clz`, `ctz`, `popcnt`, function calls, and inline `egg` e-graph optimization on
//! pure `i32` expression subtrees) directly into freestanding, zero-import, zero-FP, zero-DIV `.wasm`.

use std::collections::{HashMap, HashSet};
use wasm_encoder::{
    BlockType, CodeSection, ExportKind, ExportSection, Function, FunctionSection, Instruction,
    MemArg, MemorySection, MemoryType, Module, TypeSection, ValType,
};

use crate::ast::*;
use crate::egraph::{
    expr_dag_profile_cost, expr_dag_stats, optimize_kernel_bounded, optimize_v128, v128_dag_stats,
    Profile, V128Expr,
};
use crate::lower::IrExpr;

fn mem_off(align: u32, offset: u64) -> MemArg {
    let eff_align = if offset == 0 {
        align
    } else {
        align.min(offset.trailing_zeros())
    };
    MemArg {
        offset,
        align: eff_align,
        memory_index: 0,
    }
}

/// Returns true ONLY when `e` is mathematically proven to evaluate to an `i32` in `[0, max_u32]`,
/// guaranteeing `(e as u32 as u64) + offset == ((e.wrapping_add(offset)) as u32 as u64)` without wrap.
fn expr_provably_nonneg_bounded(e: &Expr, max_u32: u64) -> bool {
    match e {
        Expr::Int(v) => *v >= 0 && (*v as u64) <= max_u32,
        Expr::Bin(BinOp::And, a, b) => {
            if let Expr::Int(m) = b.as_ref() {
                *m >= 0 && (*m as u64) <= max_u32
            } else if let Expr::Int(m) = a.as_ref() {
                *m >= 0 && (*m as u64) <= max_u32
            } else {
                false
            }
        }
        Expr::Bin(BinOp::ShrU, _, b) => {
            if let Expr::Int(sh) = b.as_ref() {
                if *sh >= 1 && *sh < 32 {
                    let hi = u32::MAX >> (*sh as u32);
                    (hi as u64) <= max_u32
                } else {
                    false
                }
            } else {
                false
            }
        }
        Expr::Bin(BinOp::Shl, a, b) => {
            if let Expr::Int(sh) = b.as_ref() {
                if *sh >= 0 && *sh <= 16 {
                    expr_provably_nonneg_bounded(a, max_u32 >> (*sh as u32))
                } else {
                    false
                }
            } else {
                false
            }
        }
        Expr::Bin(BinOp::Add, a, b) => {
            let half = max_u32 / 2;
            expr_provably_nonneg_bounded(a, half) && expr_provably_nonneg_bounded(b, half)
        }
        _ => false,
    }
}

fn split_mem_addr<'a>(e: &'a Expr) -> (&'a Expr, u64) {
    if let Expr::Bin(BinOp::Add, a, b) = e {
        if let Expr::Int(k) = b.as_ref() {
            if *k > 0
                && *k <= 0x0FFF_FFFF
                && !matches!(a.as_ref(), Expr::Int(_))
                && expr_provably_nonneg_bounded(a, 0x3FFF_FFFF)
            {
                let (base, inner_off) = split_mem_addr(a);
                return (base, inner_off + (*k as u64));
            }
        }
    }
    (e, 0)
}

fn peephole_wasm_insns(insns: Vec<Instruction<'static>>) -> Vec<Instruction<'static>> {
    let mut out = Vec::with_capacity(insns.len());
    let mut i = 0;
    while i < insns.len() {
        if i + 1 < insns.len() {
            if let (Instruction::LocalSet(a), Instruction::LocalGet(b)) = (&insns[i], &insns[i + 1]) {
                if a == b {
                    out.push(Instruction::LocalTee(*a));
                    i += 2;
                    continue;
                }
            }
            if matches!(insns[i], Instruction::I32Const(0))
                && matches!(
                    insns[i + 1],
                    Instruction::I32Add
                        | Instruction::I32Or
                        | Instruction::I32Xor
                        | Instruction::I32Shl
                        | Instruction::I32ShrS
                        | Instruction::I32ShrU
                )
            {
                i += 2;
                continue;
            }
        }
        out.push(insns[i].clone());
        i += 1;
    }
    out
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum WTy {
    I32,
    I64,
    V128,
    Void,
}

impl WTy {
    fn from_ast(t: &Type) -> Result<WTy, String> {
        match t {
            Type::I32 | Type::U8 | Type::U16 | Type::Fix16 | Type::Slice(_) | Type::SliceMut(_) => Ok(WTy::I32),
            Type::I64 => Ok(WTy::I64),
            Type::V128 => Ok(WTy::V128),
            Type::Void => Ok(WTy::Void),
            Type::Struct(s) => Err(format!(
                "struct '{s}' was not scalarized before core IR lowering"
            )),
            Type::Ref(_) | Type::RefMut(_) => {
                Err("reference type '&T'/'&mut T' was not lowered before core IR".into())
            }
        }
    }
    fn to_valtype(self) -> Option<ValType> {
        match self {
            WTy::I32 => Some(ValType::I32),
            WTy::I64 => Some(ValType::I64),
            WTy::V128 => Some(ValType::V128),
            WTy::Void => None,
        }
    }
    fn to_blocktype(self) -> BlockType {
        match self {
            WTy::I32 => BlockType::Result(ValType::I32),
            WTy::I64 => BlockType::Result(ValType::I64),
            WTy::V128 => BlockType::Result(ValType::V128),
            WTy::Void => BlockType::Empty,
        }
    }
}

struct FnSig {
    idx: u32,
    params: Vec<WTy>,
    ret: WTy,
}

struct FnCompiler<'a> {
    sigs: &'a HashMap<String, FnSig>,
    inline_fns: &'a HashMap<String, &'a FnDef>,
    profile: Profile,
    ret_ty: WTy,
    locals: Vec<ValType>,                 // locals after params (index = n_params + offset)
    n_params: u32,
    scopes: Vec<HashMap<String, (u32, WTy)>>,
    loop_break_depths: Vec<u32>,          // control-flow nesting depth at each enclosing while's outer block
    inline_ret_depths: Vec<(u32, WTy)>,   // (exit_block_depth, ret_ty) for active inline fn expansions
    depth: u32,                           // current WASM structured block nesting depth
    insns: Vec<Instruction<'static>>,
    egraph_hits: usize,
    egraph_muls_saved: usize,
    enable_egraph: bool,
    mutated_vars: HashSet<String>,
    const_i32_slots: HashMap<u32, i32>,
    const_v128_splats: HashMap<u32, (bool, i32)>,
}

fn collect_mutated_vars(blk: &Block, out: &mut HashSet<String>) {
    for st in &blk.stmts {
        match st {
            Stmt::Assign { name, .. } => {
                out.insert(name.clone());
            }
            Stmt::If { then_blk, else_blk, .. } => {
                collect_mutated_vars(then_blk, out);
                if let Some(eb) = else_blk {
                    collect_mutated_vars(eb, out);
                }
            }
            Stmt::While { body, .. } => collect_mutated_vars(body, out),
            _ => {}
        }
    }
}

impl<'a> FnCompiler<'a> {
    fn new(
        sigs: &'a HashMap<String, FnSig>,
        inline_fns: &'a HashMap<String, &'a FnDef>,
        profile: Profile,
        enable_egraph: bool,
        ret_ty: WTy,
        params: &[(String, WTy)],
        mutated_vars: HashSet<String>,
    ) -> Self {
        let mut root_scope = HashMap::new();
        for (i, (nm, ty)) in params.iter().enumerate() {
            root_scope.insert(nm.clone(), (i as u32, *ty));
        }
        Self {
            sigs,
            inline_fns,
            profile,
            ret_ty,
            locals: Vec::new(),
            n_params: params.len() as u32,
            scopes: vec![root_scope],
            loop_break_depths: Vec::new(),
            inline_ret_depths: Vec::new(),
            depth: 0,
            insns: Vec::new(),
            egraph_hits: 0,
            egraph_muls_saved: 0,
            enable_egraph,
            mutated_vars,
            const_i32_slots: HashMap::new(),
            const_v128_splats: HashMap::new(),
        }
    }

    fn alloc_local(&mut self, ty: WTy) -> u32 {
        let idx = self.n_params + self.locals.len() as u32;
        self.locals.push(ty.to_valtype().expect("cannot allocate void local"));
        idx
    }

    fn lookup(&self, name: &str) -> Option<(u32, WTy)> {
        for sc in self.scopes.iter().rev() {
            if let Some(&v) = sc.get(name) {
                return Some(v);
            }
        }
        None
    }

    fn infer_expr_ty(&self, e: &Expr, hint: Option<WTy>) -> Result<WTy, String> {
        let empty = HashMap::new();
        self.infer_expr_ty_overlay(e, hint, &empty)
    }

    fn infer_expr_ty_overlay(
        &self,
        e: &Expr,
        hint: Option<WTy>,
        overlay: &HashMap<String, WTy>,
    ) -> Result<WTy, String> {
        match e {
            Expr::Int(v) => {
                if hint == Some(WTy::I64) || *v > i32::MAX as i64 || *v < i32::MIN as i64 {
                    Ok(WTy::I64)
                } else {
                    Ok(WTy::I32)
                }
            }
            Expr::Var(nm) => {
                if let Some(&t) = overlay.get(nm) {
                    return Ok(t);
                }
                self.lookup(nm)
                    .map(|(_, t)| t)
                    .ok_or_else(|| format!("unbound variable '{nm}'"))
            }
            Expr::Neg(x) => self.infer_expr_ty_overlay(x, hint, overlay),
            Expr::Bin(op, a, b) => match op {
                BinOp::Eq | BinOp::Ne | BinOp::LtS | BinOp::LeS | BinOp::GtS | BinOp::GeS
                | BinOp::LogAnd | BinOp::LogOr => Ok(WTy::I32),
                BinOp::Shl | BinOp::ShrS | BinOp::ShrU => self.infer_expr_ty_overlay(a, hint, overlay),
                _ => {
                    let ta = self.infer_expr_ty_overlay(a, hint, overlay)?;
                    let tb = self.infer_expr_ty_overlay(b, Some(ta), overlay)?;
                    if ta == WTy::I64 || tb == WTy::I64 {
                        Ok(WTy::I64)
                    } else {
                        Ok(WTy::I32)
                    }
                }
            },
            Expr::IfExpr { then_blk, .. } => {
                if let Some(t) = &then_blk.tail {
                    let mut inner = overlay.clone();
                    for st in &then_blk.stmts {
                        if let Stmt::Let { name, ty, expr } = st {
                            let lt = match ty {
                                Some(t_ast) => WTy::from_ast(t_ast)?,
                                None => self.infer_expr_ty_overlay(expr, None, &inner)?,
                            };
                            inner.insert(name.clone(), lt);
                        }
                    }
                    self.infer_expr_ty_overlay(t, hint, &inner)
                } else {
                    Ok(WTy::Void)
                }
            }
            Expr::Call(nm, args) => {
                crate::builtins::validate_builtin_call(nm, args)?;
                match nm.as_str() {
                "i64" | "u64" | "load64" | "i64x2_extract" => Ok(WTy::I64),
                "i32" | "load32" | "load16u" | "load8u"
                | "lt_u" | "le_u" | "gt_u" | "ge_u"
                | "i32x4_extract" | "i32x4_bitmask" | "i8x16_bitmask" | "v128_any_true"
                | "i8x16_extract_s" | "i8x16_extract_u" | "i16x8_extract_s" | "i16x8_extract_u" => Ok(WTy::I32),
                "v128_load" | "v128_load32_splat" | "v128_load64_splat" | "v128_const" | "lut16"
                | "i8x16_splat" | "i8x16_swizzle" | "i8x16_add" | "i8x16_sub" | "i8x16_avgr_u" | "i8x16_shr_u"
                | "i8x16_min_s" | "i8x16_max_s" | "i8x16_replace" | "i8x16_narrow_i16x8_u"
                | "i16x8_splat" | "i16x8_add" | "i16x8_sub" | "i16x8_add_sat_s" | "i16x8_sub_sat_s"
                | "i16x8_min_s" | "i16x8_max_s" | "i16x8_shl" | "i16x8_shr_s" | "i16x8_shr_u"
                | "i16x8_replace" | "i16x8_narrow_i32x4_s"
                | "i16x8_extend_lo_i8x16_s" | "i16x8_extend_hi_i8x16_s"
                | "i16x8_extend_lo_i8x16_u" | "i16x8_extend_hi_i8x16_u" | "i16x8_q15mulr_sat_s"
                | "i32x4_splat" | "i32x4_make" | "i32x4_replace"
                | "i32x4_add" | "i32x4_sub" | "i32x4_mul"
                | "i32x4_shl" | "i32x4_shr_s" | "i32x4_shr_u"
                | "i32x4_min" | "i32x4_max" | "u32x4_max" | "i32x4_abs" | "i32x4_neg"
                | "i32x4_lt" | "i32x4_le" | "i32x4_gt"
                | "v128_select" | "v128_and" | "v128_andnot" | "v128_or" | "v128_xor" | "v128_not"
                | "u32x4_ext_lo_u16" | "u32x4_ext_hi_u16"
                | "i64x2_splat" | "i64x2_make" | "i64x2_extmul_lo" | "i64x2_extmul_hi"
                | "i64x2_add" | "i64x2_shr_s" | "i64x2_ge" | "i32x4_pack64" => Ok(WTy::V128),
                "store32" | "store16" | "store8" | "store64" | "v128_store" | "trap" => Ok(WTy::Void),
                "clz" | "ctz" | "popcnt" | "abs" => self.infer_expr_ty_overlay(&args[0], hint, overlay),
                "min" | "max" => {
                    let ta = self.infer_expr_ty_overlay(&args[0], hint, overlay)?;
                    let tb = self.infer_expr_ty_overlay(&args[1], Some(ta), overlay)?;
                    Ok(if ta == WTy::I64 || tb == WTy::I64 { WTy::I64 } else { WTy::I32 })
                }
                "select" => {
                    let ta = self.infer_expr_ty_overlay(&args[1], hint, overlay)?;
                    let tb = self.infer_expr_ty_overlay(&args[2], Some(ta), overlay)?;
                    Ok(if ta == WTy::I64 || tb == WTy::I64 { WTy::I64 } else { WTy::I32 })
                }
                _ => self
                    .sigs
                    .get(nm)
                    .map(|s| s.ret)
                    .ok_or_else(|| format!("unknown function '{nm}'")),
                }
            }
            Expr::StructLit(s, _) => Err(format!("struct literal '{s}' not lowered before core IR")),
            Expr::Field(_, f) => Err(format!("field access '.{f}' not lowered before core IR")),
            Expr::Index(_, _) => Err("buffer index '[...]' not lowered before core IR".into()),
            Expr::Ref(_) | Expr::RefMut(_) | Expr::EnumLit(_, _, _) | Expr::Match { .. } => {
                Err("reference/enum/match not lowered before core IR".into())
            }
        }
    }

    fn is_pure_opaque_expr(&self, e: &Expr) -> bool {
        match e {
            Expr::Int(_) | Expr::Var(_) => true,
            Expr::Neg(x) => self.is_pure_opaque_expr(x),
            Expr::Bin(op, a, b) => {
                !matches!(op, BinOp::LogAnd | BinOp::LogOr)
                    && self.is_pure_opaque_expr(a)
                    && self.is_pure_opaque_expr(b)
            }
            Expr::Call(nm, args) => {
                crate::builtins::is_pure_builtin(nm)
                    && args.iter().all(|a| self.is_pure_opaque_expr(a))
            }
            _ => false,
        }
    }

    /// Try lifting a pure `i32` expression subtree into `IrExpr` (with pure opaque leaves)
    /// so we can optimize it with `egg`.
    fn try_lift_pure_i32<'b>(
        &self,
        e: &'b Expr,
        leaves: &mut Vec<Result<u32, &'b Expr>>,
        slot_rev: &mut HashMap<u32, usize>,
    ) -> Option<IrExpr> {
        match e {
            Expr::Int(v) if *v >= i32::MIN as i64 && *v <= i32::MAX as i64 => {
                Some(IrExpr::Const(*v as i32))
            }
            Expr::Var(nm) => {
                let (slot, ty) = self.lookup(nm)?;
                if ty != WTy::I32 {
                    return None;
                }
                if let Some(&c) = self.const_i32_slots.get(&slot) {
                    return Some(IrExpr::Const(c));
                }
                let vid = *slot_rev.entry(slot).or_insert_with(|| {
                    let id = leaves.len();
                    leaves.push(Ok(slot));
                    id
                });
                Some(IrExpr::Var(vid))
            }
            Expr::Neg(x) => Some(IrExpr::Sub(
                Box::new(IrExpr::Const(0)),
                Box::new(self.try_lift_pure_i32(x, leaves, slot_rev)?),
            )),
            Expr::Bin(op, a, b)
                if matches!(
                    op,
                    BinOp::Add
                        | BinOp::Sub
                        | BinOp::Mul
                        | BinOp::And
                        | BinOp::Or
                        | BinOp::Xor
                        | BinOp::Shl
                        | BinOp::ShrS
                        | BinOp::ShrU
                ) =>
            {
                let la = self.try_lift_pure_i32(a, leaves, slot_rev)?;
                let lb = self.try_lift_pure_i32(b, leaves, slot_rev)?;
                match op {
                    BinOp::Add => Some(IrExpr::Add(Box::new(la), Box::new(lb))),
                    BinOp::Sub => Some(IrExpr::Sub(Box::new(la), Box::new(lb))),
                    BinOp::Mul => Some(IrExpr::Mul(Box::new(la), Box::new(lb))),
                    BinOp::And => Some(IrExpr::BitAnd(Box::new(la), Box::new(lb))),
                    BinOp::Or => Some(IrExpr::BitOr(Box::new(la), Box::new(lb))),
                    BinOp::Xor => Some(IrExpr::BitXor(Box::new(la), Box::new(lb))),
                    BinOp::Shl => match lb {
                        IrExpr::Const(k) => Some(IrExpr::Shl(Box::new(la), (k as u32) & 31)),
                        _ => None,
                    },
                    BinOp::ShrS => match lb {
                        IrExpr::Const(k) => Some(IrExpr::ShrS(Box::new(la), (k as u32) & 31)),
                        _ => None,
                    },
                    BinOp::ShrU => match lb {
                        IrExpr::Const(k) => Some(IrExpr::ShrU(Box::new(la), (k as u32) & 31)),
                        _ => None,
                    },
                    _ => unreachable!(),
                }
            }
            other => {
                if self.is_pure_opaque_expr(other)
                    && self.infer_expr_ty(other, Some(WTy::I32)).ok() == Some(WTy::I32)
                {
                    let id = leaves.len();
                    leaves.push(Err(other));
                    Some(IrExpr::Var(id))
                } else {
                    None
                }
            }
        }
    }

    fn collect_i32_vars(e: &IrExpr, used: &mut Vec<bool>) {
        match e {
            IrExpr::Var(i) => {
                if *i < used.len() {
                    used[*i] = true;
                }
            }
            IrExpr::Const(_) => {}
            IrExpr::Add(a, b)
            | IrExpr::Sub(a, b)
            | IrExpr::Mul(a, b)
            | IrExpr::BitAnd(a, b)
            | IrExpr::BitOr(a, b)
            | IrExpr::BitXor(a, b) => {
                Self::collect_i32_vars(a, used);
                Self::collect_i32_vars(b, used);
            }
            IrExpr::Shl(a, _) | IrExpr::ShrS(a, _) | IrExpr::ShrU(a, _) => {
                Self::collect_i32_vars(a, used);
            }
        }
    }

    fn emit_ir_i32_dag(&mut self, root: &IrExpr, var_slots: &[u32]) {
        let mut counts: HashMap<IrExpr, usize> = HashMap::new();
        fn count_nodes(e: &IrExpr, counts: &mut HashMap<IrExpr, usize>) {
            if matches!(e, IrExpr::Var(_) | IrExpr::Const(_)) {
                return;
            }
            let c = counts.entry(e.clone()).or_insert(0);
            *c += 1;
            if *c > 1 {
                return;
            }
            match e {
                IrExpr::Add(a, b)
                | IrExpr::Sub(a, b)
                | IrExpr::Mul(a, b)
                | IrExpr::BitAnd(a, b)
                | IrExpr::BitOr(a, b)
                | IrExpr::BitXor(a, b) => {
                    count_nodes(a, counts);
                    count_nodes(b, counts);
                }
                IrExpr::Shl(a, _) | IrExpr::ShrS(a, _) | IrExpr::ShrU(a, _) => {
                    count_nodes(a, counts);
                }
                IrExpr::Var(_) | IrExpr::Const(_) => {}
            }
        }
        count_nodes(root, &mut counts);

        let mut cached: HashMap<IrExpr, u32> = HashMap::new();
        fn emit(
            this: &mut FnCompiler,
            e: &IrExpr,
            var_slots: &[u32],
            counts: &HashMap<IrExpr, usize>,
            cached: &mut HashMap<IrExpr, u32>,
        ) {
            if let Some(&slot) = cached.get(e) {
                this.insns.push(Instruction::LocalGet(slot));
                return;
            }
            match e {
                IrExpr::Var(i) => {
                    this.insns.push(Instruction::LocalGet(var_slots[*i]));
                    return;
                }
                IrExpr::Const(c) => {
                    this.insns.push(Instruction::I32Const(*c));
                    return;
                }
                IrExpr::Add(a, b) => {
                    emit(this, a, var_slots, counts, cached);
                    emit(this, b, var_slots, counts, cached);
                    this.insns.push(Instruction::I32Add);
                }
                IrExpr::Sub(a, b) => {
                    emit(this, a, var_slots, counts, cached);
                    emit(this, b, var_slots, counts, cached);
                    this.insns.push(Instruction::I32Sub);
                }
                IrExpr::Mul(a, b) => {
                    emit(this, a, var_slots, counts, cached);
                    emit(this, b, var_slots, counts, cached);
                    this.insns.push(Instruction::I32Mul);
                }
                IrExpr::BitAnd(a, b) => {
                    emit(this, a, var_slots, counts, cached);
                    emit(this, b, var_slots, counts, cached);
                    this.insns.push(Instruction::I32And);
                }
                IrExpr::BitOr(a, b) => {
                    emit(this, a, var_slots, counts, cached);
                    emit(this, b, var_slots, counts, cached);
                    this.insns.push(Instruction::I32Or);
                }
                IrExpr::BitXor(a, b) => {
                    emit(this, a, var_slots, counts, cached);
                    emit(this, b, var_slots, counts, cached);
                    this.insns.push(Instruction::I32Xor);
                }
                IrExpr::Shl(a, k) => {
                    emit(this, a, var_slots, counts, cached);
                    this.insns.push(Instruction::I32Const((*k & 31) as i32));
                    this.insns.push(Instruction::I32Shl);
                }
                IrExpr::ShrS(a, k) => {
                    emit(this, a, var_slots, counts, cached);
                    this.insns.push(Instruction::I32Const((*k & 31) as i32));
                    this.insns.push(Instruction::I32ShrS);
                }
                IrExpr::ShrU(a, k) => {
                    emit(this, a, var_slots, counts, cached);
                    this.insns.push(Instruction::I32Const((*k & 31) as i32));
                    this.insns.push(Instruction::I32ShrU);
                }
            }
            if counts.get(e).copied().unwrap_or(0) > 1 {
                let slot = this.alloc_local(WTy::I32);
                this.insns.push(Instruction::LocalTee(slot));
                cached.insert(e.clone(), slot);
            }
        }
        emit(self, root, var_slots, &counts, &mut cached);
    }

    /// Try lifting a pure `v128` SIMD128 expression subtree into `V128Expr` for `egg`.
    fn try_lift_pure_v128<'b>(
        &self,
        e: &'b Expr,
        leaves: &mut Vec<Result<u32, &'b Expr>>,
        slot_rev: &mut HashMap<u32, usize>,
    ) -> Option<V128Expr> {
        match e {
            Expr::Int(v) if *v >= i32::MIN as i64 && *v <= i32::MAX as i64 => {
                Some(V128Expr::Splat32(*v as i32))
            }
            Expr::Var(nm) => {
                let (slot, ty) = self.lookup(nm)?;
                if ty != WTy::V128 {
                    return None;
                }
                if let Some(&(is32, c)) = self.const_v128_splats.get(&slot) {
                    return Some(if is32 {
                        V128Expr::Splat32(c)
                    } else {
                        V128Expr::Splat16(c)
                    });
                }
                let vid = *slot_rev.entry(slot).or_insert_with(|| {
                    let id = leaves.len();
                    leaves.push(Ok(slot));
                    id
                });
                Some(V128Expr::Var(vid))
            }
            Expr::Call(nm, args) => match (nm.as_str(), args.as_slice()) {
                ("i32x4_splat", [Expr::Int(v)]) if *v >= i32::MIN as i64 && *v <= i32::MAX as i64 => {
                    Some(V128Expr::Splat32(*v as i32))
                }
                ("i16x8_splat", [Expr::Int(v)]) if *v >= i32::MIN as i64 && *v <= i32::MAX as i64 => {
                    Some(V128Expr::Splat16(*v as i32))
                }
                ("v128_not", [a]) => Some(V128Expr::Not(Box::new(self.try_lift_pure_v128(a, leaves, slot_rev)?))),
                ("v128_and", [a, b]) => Some(V128Expr::And(
                    Box::new(self.try_lift_pure_v128(a, leaves, slot_rev)?),
                    Box::new(self.try_lift_pure_v128(b, leaves, slot_rev)?),
                )),
                ("v128_andnot", [a, b]) => Some(V128Expr::AndNot(
                    Box::new(self.try_lift_pure_v128(a, leaves, slot_rev)?),
                    Box::new(self.try_lift_pure_v128(b, leaves, slot_rev)?),
                )),
                ("v128_or", [a, b]) => Some(V128Expr::Or(
                    Box::new(self.try_lift_pure_v128(a, leaves, slot_rev)?),
                    Box::new(self.try_lift_pure_v128(b, leaves, slot_rev)?),
                )),
                ("v128_xor", [a, b]) => Some(V128Expr::Xor(
                    Box::new(self.try_lift_pure_v128(a, leaves, slot_rev)?),
                    Box::new(self.try_lift_pure_v128(b, leaves, slot_rev)?),
                )),
                ("i32x4_add", [a, b]) => Some(V128Expr::Add32(
                    Box::new(self.try_lift_pure_v128(a, leaves, slot_rev)?),
                    Box::new(self.try_lift_pure_v128(b, leaves, slot_rev)?),
                )),
                ("i32x4_sub", [a, b]) => Some(V128Expr::Sub32(
                    Box::new(self.try_lift_pure_v128(a, leaves, slot_rev)?),
                    Box::new(self.try_lift_pure_v128(b, leaves, slot_rev)?),
                )),
                ("i32x4_mul", [a, b]) => Some(V128Expr::Mul32(
                    Box::new(self.try_lift_pure_v128(a, leaves, slot_rev)?),
                    Box::new(self.try_lift_pure_v128(b, leaves, slot_rev)?),
                )),
                ("i32x4_shl", [a, Expr::Int(k)]) => Some(V128Expr::Shl32(
                    Box::new(self.try_lift_pure_v128(a, leaves, slot_rev)?),
                    (*k as u32) & 31,
                )),
                ("i32x4_shr_s", [a, Expr::Int(k)]) => Some(V128Expr::ShrS32(
                    Box::new(self.try_lift_pure_v128(a, leaves, slot_rev)?),
                    (*k as u32) & 31,
                )),
                ("i32x4_shr_u", [a, Expr::Int(k)]) => Some(V128Expr::ShrU32(
                    Box::new(self.try_lift_pure_v128(a, leaves, slot_rev)?),
                    (*k as u32) & 31,
                )),
                ("i16x8_add", [a, b]) => Some(V128Expr::Add16(
                    Box::new(self.try_lift_pure_v128(a, leaves, slot_rev)?),
                    Box::new(self.try_lift_pure_v128(b, leaves, slot_rev)?),
                )),
                ("i16x8_sub", [a, b]) => Some(V128Expr::Sub16(
                    Box::new(self.try_lift_pure_v128(a, leaves, slot_rev)?),
                    Box::new(self.try_lift_pure_v128(b, leaves, slot_rev)?),
                )),
                _ => {
                    if self.is_pure_opaque_expr(e)
                        && self.infer_expr_ty(e, Some(WTy::V128)).ok() == Some(WTy::V128)
                    {
                        let id = leaves.len();
                        leaves.push(Err(e));
                        Some(V128Expr::Var(id))
                    } else {
                        None
                    }
                }
            },
            _ => None,
        }
    }

    fn collect_v128_vars(e: &V128Expr, used: &mut Vec<bool>) {
        match e {
            V128Expr::Var(i) => {
                if *i < used.len() {
                    used[*i] = true;
                }
            }
            V128Expr::Splat32(_) | V128Expr::Splat16(_) => {}
            V128Expr::Not(a)
            | V128Expr::Shl32(a, _)
            | V128Expr::ShrS32(a, _)
            | V128Expr::ShrU32(a, _) => Self::collect_v128_vars(a, used),
            V128Expr::And(a, b)
            | V128Expr::AndNot(a, b)
            | V128Expr::Or(a, b)
            | V128Expr::Xor(a, b)
            | V128Expr::Add32(a, b)
            | V128Expr::Sub32(a, b)
            | V128Expr::Mul32(a, b)
            | V128Expr::Add16(a, b)
            | V128Expr::Sub16(a, b) => {
                Self::collect_v128_vars(a, used);
                Self::collect_v128_vars(b, used);
            }
        }
    }

    fn emit_ir_v128_dag(&mut self, root: &V128Expr, var_slots: &[u32]) {
        let mut counts: HashMap<V128Expr, usize> = HashMap::new();
        fn count_nodes(e: &V128Expr, counts: &mut HashMap<V128Expr, usize>) {
            if matches!(e, V128Expr::Var(_)) {
                return;
            }
            let c = counts.entry(e.clone()).or_insert(0);
            *c += 1;
            if *c > 1 {
                return;
            }
            match e {
                V128Expr::Var(_) | V128Expr::Splat32(_) | V128Expr::Splat16(_) => {}
                V128Expr::Not(a)
                | V128Expr::Shl32(a, _)
                | V128Expr::ShrS32(a, _)
                | V128Expr::ShrU32(a, _) => count_nodes(a, counts),
                V128Expr::And(a, b)
                | V128Expr::AndNot(a, b)
                | V128Expr::Or(a, b)
                | V128Expr::Xor(a, b)
                | V128Expr::Add32(a, b)
                | V128Expr::Sub32(a, b)
                | V128Expr::Mul32(a, b)
                | V128Expr::Add16(a, b)
                | V128Expr::Sub16(a, b) => {
                    count_nodes(a, counts);
                    count_nodes(b, counts);
                }
            }
        }
        count_nodes(root, &mut counts);

        let mut cached: HashMap<V128Expr, u32> = HashMap::new();
        fn emit(
            this: &mut FnCompiler,
            e: &V128Expr,
            var_slots: &[u32],
            counts: &HashMap<V128Expr, usize>,
            cached: &mut HashMap<V128Expr, u32>,
        ) {
            if let Some(&slot) = cached.get(e) {
                this.insns.push(Instruction::LocalGet(slot));
                return;
            }
            match e {
                V128Expr::Var(i) => {
                    this.insns.push(Instruction::LocalGet(var_slots[*i]));
                    return;
                }
                V128Expr::Splat32(c) => {
                    this.insns.push(Instruction::I32Const(*c));
                    this.insns.push(Instruction::I32x4Splat);
                }
                V128Expr::Splat16(c) => {
                    this.insns.push(Instruction::I32Const(*c));
                    this.insns.push(Instruction::I16x8Splat);
                }
                V128Expr::Not(a) => {
                    emit(this, a, var_slots, counts, cached);
                    this.insns.push(Instruction::V128Not);
                }
                V128Expr::And(a, b) => {
                    emit(this, a, var_slots, counts, cached);
                    emit(this, b, var_slots, counts, cached);
                    this.insns.push(Instruction::V128And);
                }
                V128Expr::AndNot(a, b) => {
                    emit(this, a, var_slots, counts, cached);
                    emit(this, b, var_slots, counts, cached);
                    this.insns.push(Instruction::V128AndNot);
                }
                V128Expr::Or(a, b) => {
                    emit(this, a, var_slots, counts, cached);
                    emit(this, b, var_slots, counts, cached);
                    this.insns.push(Instruction::V128Or);
                }
                V128Expr::Xor(a, b) => {
                    emit(this, a, var_slots, counts, cached);
                    emit(this, b, var_slots, counts, cached);
                    this.insns.push(Instruction::V128Xor);
                }
                V128Expr::Add32(a, b) => {
                    emit(this, a, var_slots, counts, cached);
                    emit(this, b, var_slots, counts, cached);
                    this.insns.push(Instruction::I32x4Add);
                }
                V128Expr::Sub32(a, b) => {
                    emit(this, a, var_slots, counts, cached);
                    emit(this, b, var_slots, counts, cached);
                    this.insns.push(Instruction::I32x4Sub);
                }
                V128Expr::Mul32(a, b) => {
                    emit(this, a, var_slots, counts, cached);
                    emit(this, b, var_slots, counts, cached);
                    this.insns.push(Instruction::I32x4Mul);
                }
                V128Expr::Shl32(a, k) => {
                    emit(this, a, var_slots, counts, cached);
                    this.insns.push(Instruction::I32Const((*k & 31) as i32));
                    this.insns.push(Instruction::I32x4Shl);
                }
                V128Expr::ShrS32(a, k) => {
                    emit(this, a, var_slots, counts, cached);
                    this.insns.push(Instruction::I32Const((*k & 31) as i32));
                    this.insns.push(Instruction::I32x4ShrS);
                }
                V128Expr::ShrU32(a, k) => {
                    emit(this, a, var_slots, counts, cached);
                    this.insns.push(Instruction::I32Const((*k & 31) as i32));
                    this.insns.push(Instruction::I32x4ShrU);
                }
                V128Expr::Add16(a, b) => {
                    emit(this, a, var_slots, counts, cached);
                    emit(this, b, var_slots, counts, cached);
                    this.insns.push(Instruction::I16x8Add);
                }
                V128Expr::Sub16(a, b) => {
                    emit(this, a, var_slots, counts, cached);
                    emit(this, b, var_slots, counts, cached);
                    this.insns.push(Instruction::I16x8Sub);
                }
            }
            if counts.get(e).copied().unwrap_or(0) > 1 {
                let slot = this.alloc_local(WTy::V128);
                this.insns.push(Instruction::LocalTee(slot));
                cached.insert(e.clone(), slot);
            }
        }
        emit(self, root, var_slots, &counts, &mut cached);
    }

    fn emit_expr(&mut self, e: &Expr, want: WTy) -> Result<(), String> {
        // Automatic `egg` equality saturation on non-trivial pure `i32` subtrees (including opaque pure leaves).
        if self.enable_egraph && want == WTy::I32 {
            let mut leaves: Vec<Result<u32, &Expr>> = Vec::new();
            let mut slot_rev = HashMap::new();
            if let Some(ir) = self.try_lift_pure_i32(e, &mut leaves, &mut slot_rev) {
                let (b_ops, b_mul, _) = expr_dag_stats(&ir);
                if b_ops >= 2 || b_mul >= 1 {
                    let b_cost = expr_dag_profile_cost(&ir, self.profile);
                    if let Ok(res) = optimize_kernel_bounded(&ir, self.profile, 6, 4_000) {
                        let (_, o_mul, _) = expr_dag_stats(&res.opt_expr);
                        let o_cost = expr_dag_profile_cost(&res.opt_expr, self.profile);
                        if o_cost < b_cost || (self.profile == Profile::NoMul && o_mul < b_mul) {
                            let mut used = vec![false; leaves.len()];
                            Self::collect_i32_vars(&res.opt_expr, &mut used);
                            let mut var_slots = vec![0u32; leaves.len()];
                            for (i, leaf) in leaves.iter().enumerate() {
                                match leaf {
                                    Ok(slot) => var_slots[i] = *slot,
                                    Err(sub_e) => {
                                        if used[i] {
                                            self.emit_expr(sub_e, WTy::I32)?;
                                            let tmp = self.alloc_local(WTy::I32);
                                            self.insns.push(Instruction::LocalSet(tmp));
                                            var_slots[i] = tmp;
                                        }
                                    }
                                }
                            }
                            self.egraph_hits += 1;
                            self.egraph_muls_saved += b_mul.saturating_sub(o_mul);
                            self.emit_ir_i32_dag(&res.opt_expr, &var_slots);
                            return Ok(());
                        }
                    }
                }
            }
        }

        // Automatic `egg` equality saturation on non-trivial `v128` SIMD128 subtrees.
        if self.enable_egraph && want == WTy::V128 {
            let mut leaves: Vec<Result<u32, &Expr>> = Vec::new();
            let mut slot_rev = HashMap::new();
            if let Some(vir) = self.try_lift_pure_v128(e, &mut leaves, &mut slot_rev) {
                let (b_ops, b_mul, b_cost) = v128_dag_stats(&vir, self.profile);
                if b_ops >= 2 || b_mul >= 1 {
                    if let Ok(opt_v) = optimize_v128(&vir, self.profile) {
                        let (_, o_mul, o_cost) = v128_dag_stats(&opt_v, self.profile);
                        if o_cost < b_cost || (self.profile == Profile::NoMul && o_mul < b_mul) {
                            let mut used = vec![false; leaves.len()];
                            Self::collect_v128_vars(&opt_v, &mut used);
                            let mut var_slots = vec![0u32; leaves.len()];
                            for (i, leaf) in leaves.iter().enumerate() {
                                match leaf {
                                    Ok(slot) => var_slots[i] = *slot,
                                    Err(sub_e) => {
                                        if used[i] {
                                            self.emit_expr(sub_e, WTy::V128)?;
                                            let tmp = self.alloc_local(WTy::V128);
                                            self.insns.push(Instruction::LocalSet(tmp));
                                            var_slots[i] = tmp;
                                        }
                                    }
                                }
                            }
                            self.egraph_hits += 1;
                            self.egraph_muls_saved += b_mul.saturating_sub(o_mul);
                            self.emit_ir_v128_dag(&opt_v, &var_slots);
                            return Ok(());
                        }
                    }
                }
            }
        }

        match e {
            Expr::Int(v) => {
                match want {
                    WTy::I32 => self.insns.push(Instruction::I32Const(*v as i32)),
                    WTy::I64 => self.insns.push(Instruction::I64Const(*v)),
                    WTy::V128 => {
                        self.insns.push(Instruction::I32Const(*v as i32));
                        self.insns.push(Instruction::I32x4Splat);
                    }
                    WTy::Void => {}
                }
                Ok(())
            }
            Expr::Var(nm) => {
                let (slot, vty) = self
                    .lookup(nm)
                    .ok_or_else(|| format!("unbound variable '{nm}'"))?;
                if vty != want {
                    return Err(format!("type mismatch on '{nm}': has {:?}, expected {:?}", vty, want));
                }
                self.insns.push(Instruction::LocalGet(slot));
                Ok(())
            }
            Expr::Neg(inner) => {
                match want {
                    WTy::I32 => {
                        self.insns.push(Instruction::I32Const(0));
                        self.emit_expr(inner, WTy::I32)?;
                        self.insns.push(Instruction::I32Sub);
                    }
                    WTy::I64 => {
                        self.insns.push(Instruction::I64Const(0));
                        self.emit_expr(inner, WTy::I64)?;
                        self.insns.push(Instruction::I64Sub);
                    }
                    WTy::V128 => {
                        self.emit_expr(inner, WTy::V128)?;
                        self.insns.push(Instruction::I32x4Neg);
                    }
                    WTy::Void => {}
                }
                Ok(())
            }
            Expr::Bin(op, a, b) => match op {
                BinOp::LogAnd => {
                    self.emit_expr(a, WTy::I32)?;
                    self.insns.push(Instruction::If(BlockType::Result(ValType::I32)));
                    self.depth += 1;
                    self.emit_expr(b, WTy::I32)?;
                    self.insns.push(Instruction::I32Const(0));
                    self.insns.push(Instruction::I32Ne);
                    self.insns.push(Instruction::Else);
                    self.insns.push(Instruction::I32Const(0));
                    self.insns.push(Instruction::End);
                    self.depth -= 1;
                    Ok(())
                }
                BinOp::LogOr => {
                    self.emit_expr(a, WTy::I32)?;
                    self.insns.push(Instruction::If(BlockType::Result(ValType::I32)));
                    self.depth += 1;
                    self.insns.push(Instruction::I32Const(1));
                    self.insns.push(Instruction::Else);
                    self.emit_expr(b, WTy::I32)?;
                    self.insns.push(Instruction::I32Const(0));
                    self.insns.push(Instruction::I32Ne);
                    self.insns.push(Instruction::End);
                    self.depth -= 1;
                    Ok(())
                }
                BinOp::Eq | BinOp::Ne | BinOp::LtS | BinOp::LeS | BinOp::GtS | BinOp::GeS => {
                    let ta = self.infer_expr_ty(a, None)?;
                    let tb = self.infer_expr_ty(b, Some(ta))?;
                    let op_ty = if ta == WTy::I64 || tb == WTy::I64 { WTy::I64 } else { WTy::I32 };
                    self.emit_expr(a, op_ty)?;
                    self.emit_expr(b, op_ty)?;
                    self.insns.push(match (op_ty, op) {
                        (WTy::I32, BinOp::Eq) => Instruction::I32Eq,
                        (WTy::I32, BinOp::Ne) => Instruction::I32Ne,
                        (WTy::I32, BinOp::LtS) => Instruction::I32LtS,
                        (WTy::I32, BinOp::LeS) => Instruction::I32LeS,
                        (WTy::I32, BinOp::GtS) => Instruction::I32GtS,
                        (WTy::I32, BinOp::GeS) => Instruction::I32GeS,
                        (WTy::I64, BinOp::Eq) => Instruction::I64Eq,
                        (WTy::I64, BinOp::Ne) => Instruction::I64Ne,
                        (WTy::I64, BinOp::LtS) => Instruction::I64LtS,
                        (WTy::I64, BinOp::LeS) => Instruction::I64LeS,
                        (WTy::I64, BinOp::GtS) => Instruction::I64GtS,
                        (WTy::I64, BinOp::GeS) => Instruction::I64GeS,
                        _ => unreachable!(),
                    });
                    Ok(())
                }
                _ => {
                    self.emit_expr(a, want)?;
                    self.emit_expr(b, want)?;
                    self.insns.push(match (want, op) {
                        (WTy::I32, BinOp::Add) => Instruction::I32Add,
                        (WTy::I32, BinOp::Sub) => Instruction::I32Sub,
                        (WTy::I32, BinOp::Mul) => Instruction::I32Mul,
                        (WTy::I32, BinOp::And) => Instruction::I32And,
                        (WTy::I32, BinOp::Or) => Instruction::I32Or,
                        (WTy::I32, BinOp::Xor) => Instruction::I32Xor,
                        (WTy::I32, BinOp::Shl) => Instruction::I32Shl,
                        (WTy::I32, BinOp::ShrS) => Instruction::I32ShrS,
                        (WTy::I32, BinOp::ShrU) => Instruction::I32ShrU,
                        (WTy::I64, BinOp::Add) => Instruction::I64Add,
                        (WTy::I64, BinOp::Sub) => Instruction::I64Sub,
                        (WTy::I64, BinOp::Mul) => Instruction::I64Mul,
                        (WTy::I64, BinOp::And) => Instruction::I64And,
                        (WTy::I64, BinOp::Or) => Instruction::I64Or,
                        (WTy::I64, BinOp::Xor) => Instruction::I64Xor,
                        (WTy::I64, BinOp::Shl) => Instruction::I64Shl,
                        (WTy::I64, BinOp::ShrS) => Instruction::I64ShrS,
                        (WTy::I64, BinOp::ShrU) => Instruction::I64ShrU,
                        _ => return Err(format!("unsupported binop {:?} on {:?}", op, want)),
                    });
                    Ok(())
                }
            },
            Expr::IfExpr { cond, then_blk, else_blk } => {
                self.emit_expr(cond, WTy::I32)?;
                self.insns.push(Instruction::If(want.to_blocktype()));
                self.depth += 1;
                self.emit_block(then_blk, want)?;
                self.insns.push(Instruction::Else);
                self.emit_block(else_blk, want)?;
                self.insns.push(Instruction::End);
                self.depth -= 1;
                Ok(())
            }
            Expr::Call(nm, args) => self.emit_call(nm, args, want),
            Expr::StructLit(s, _) => Err(format!("struct '{s}' not lowered before core IR")),
            Expr::Field(_, f) => Err(format!("field '.{f}' not lowered before core IR")),
            Expr::Index(_, _) => Err("buffer index '[...]' not lowered before core IR".into()),
            Expr::Ref(_) | Expr::RefMut(_) | Expr::EnumLit(_, _, _) | Expr::Match { .. } => {
                Err("reference/enum/match not lowered before core IR".into())
            }
        }
    }

    fn emit_call(&mut self, nm: &str, args: &[Expr], want: WTy) -> Result<(), String> {
        crate::builtins::validate_builtin_call(nm, args)?;
        match nm {
            "trap" => {
                self.insns.push(Instruction::Unreachable);
                Ok(())
            }
            "i64" => {
                self.emit_expr(&args[0], WTy::I32)?;
                self.insns.push(Instruction::I64ExtendI32S);
                Ok(())
            }
            "u64" => {
                self.emit_expr(&args[0], WTy::I32)?;
                self.insns.push(Instruction::I64ExtendI32U);
                Ok(())
            }
            "i32" => {
                self.emit_expr(&args[0], WTy::I64)?;
                self.insns.push(Instruction::I32WrapI64);
                Ok(())
            }
            "clz" => {
                self.emit_expr(&args[0], want)?;
                self.insns.push(if want == WTy::I64 { Instruction::I64Clz } else { Instruction::I32Clz });
                Ok(())
            }
            "ctz" => {
                self.emit_expr(&args[0], want)?;
                self.insns.push(if want == WTy::I64 { Instruction::I64Ctz } else { Instruction::I32Ctz });
                Ok(())
            }
            "popcnt" => {
                self.emit_expr(&args[0], want)?;
                self.insns.push(if want == WTy::I64 { Instruction::I64Popcnt } else { Instruction::I32Popcnt });
                Ok(())
            }
            "select" => {
                // select(cond, t_val, f_val) -> WASM stack order: t_val, f_val, cond, select
                self.emit_expr(&args[1], want)?;
                self.emit_expr(&args[2], want)?;
                self.emit_expr(&args[0], WTy::I32)?;
                self.insns.push(Instruction::Select);
                Ok(())
            }
            "min" | "max" => {
                let la = self.alloc_local(want);
                let lb = self.alloc_local(want);
                self.emit_expr(&args[0], want)?;
                self.insns.push(Instruction::LocalTee(la));
                self.emit_expr(&args[1], want)?;
                self.insns.push(Instruction::LocalTee(lb));
                self.insns.push(Instruction::LocalGet(la));
                self.insns.push(Instruction::LocalGet(lb));
                self.insns.push(match (want, nm) {
                    (WTy::I32, "min") => Instruction::I32LtS,
                    (WTy::I32, "max") => Instruction::I32GtS,
                    (WTy::I64, "min") => Instruction::I64LtS,
                    (WTy::I64, "max") => Instruction::I64GtS,
                    _ => unreachable!(),
                });
                self.insns.push(Instruction::Select);
                Ok(())
            }
            "abs" => {
                let lx = self.alloc_local(want);
                self.emit_expr(&args[0], want)?;
                self.insns.push(Instruction::LocalTee(lx));
                if want == WTy::I64 {
                    self.insns.push(Instruction::I64Const(0));
                    self.insns.push(Instruction::LocalGet(lx));
                    self.insns.push(Instruction::I64Sub);
                    self.insns.push(Instruction::LocalGet(lx));
                    self.insns.push(Instruction::I64Const(0));
                    self.insns.push(Instruction::I64GeS);
                } else {
                    self.insns.push(Instruction::I32Const(0));
                    self.insns.push(Instruction::LocalGet(lx));
                    self.insns.push(Instruction::I32Sub);
                    self.insns.push(Instruction::LocalGet(lx));
                    self.insns.push(Instruction::I32Const(0));
                    self.insns.push(Instruction::I32GeS);
                }
                self.insns.push(Instruction::Select);
                Ok(())
            }
            "lt_u" | "le_u" | "gt_u" | "ge_u" => {
                let ta = self.infer_expr_ty(&args[0], None)?;
                let tb = self.infer_expr_ty(&args[1], Some(ta))?;
                let op_ty = if ta == WTy::I64 || tb == WTy::I64 { WTy::I64 } else { WTy::I32 };
                self.emit_expr(&args[0], op_ty)?;
                self.emit_expr(&args[1], op_ty)?;
                self.insns.push(match (op_ty, nm) {
                    (WTy::I32, "lt_u") => Instruction::I32LtU,
                    (WTy::I32, "le_u") => Instruction::I32LeU,
                    (WTy::I32, "gt_u") => Instruction::I32GtU,
                    (WTy::I32, "ge_u") => Instruction::I32GeU,
                    (WTy::I64, "lt_u") => Instruction::I64LtU,
                    (WTy::I64, "le_u") => Instruction::I64LeU,
                    (WTy::I64, "gt_u") => Instruction::I64GtU,
                    (WTy::I64, "ge_u") => Instruction::I64GeU,
                    _ => unreachable!(),
                });
                Ok(())
            }
            "load32" => {
                let (base, off) = split_mem_addr(&args[0]);
                self.emit_expr(base, WTy::I32)?;
                self.insns.push(Instruction::I32Load(mem_off(2, off)));
                Ok(())
            }
            "load16u" => {
                let (base, off) = split_mem_addr(&args[0]);
                self.emit_expr(base, WTy::I32)?;
                self.insns.push(Instruction::I32Load16U(mem_off(1, off)));
                Ok(())
            }
            "load8u" => {
                let (base, off) = split_mem_addr(&args[0]);
                self.emit_expr(base, WTy::I32)?;
                self.insns.push(Instruction::I32Load8U(mem_off(0, off)));
                Ok(())
            }
            "load64" => {
                let (base, off) = split_mem_addr(&args[0]);
                self.emit_expr(base, WTy::I32)?;
                self.insns.push(Instruction::I64Load(mem_off(3, off)));
                Ok(())
            }
            "store32" => {
                let (base, off) = split_mem_addr(&args[0]);
                self.emit_expr(base, WTy::I32)?;
                self.emit_expr(&args[1], WTy::I32)?;
                self.insns.push(Instruction::I32Store(mem_off(2, off)));
                Ok(())
            }
            "store16" => {
                let (base, off) = split_mem_addr(&args[0]);
                self.emit_expr(base, WTy::I32)?;
                self.emit_expr(&args[1], WTy::I32)?;
                self.insns.push(Instruction::I32Store16(mem_off(1, off)));
                Ok(())
            }
            "store8" => {
                let (base, off) = split_mem_addr(&args[0]);
                self.emit_expr(base, WTy::I32)?;
                self.emit_expr(&args[1], WTy::I32)?;
                self.insns.push(Instruction::I32Store8(mem_off(0, off)));
                Ok(())
            }
            "store64" => {
                let (base, off) = split_mem_addr(&args[0]);
                self.emit_expr(base, WTy::I32)?;
                self.emit_expr(&args[1], WTy::I64)?;
                self.insns.push(Instruction::I64Store(mem_off(3, off)));
                Ok(())
            }
            // ================================================================
            // Native WASM SIMD128 integer intrinsics (0 FP, 0 DIV)
            // ================================================================
            "v128_load" => {
                let (base, off) = split_mem_addr(&args[0]);
                self.emit_expr(base, WTy::I32)?;
                self.insns.push(Instruction::V128Load(mem_off(2, off))); // align 4 safe for u16[4] & i32[4]
                Ok(())
            }
            "v128_store" => {
                let (base, off) = split_mem_addr(&args[0]);
                self.emit_expr(base, WTy::I32)?;
                self.emit_expr(&args[1], WTy::V128)?;
                self.insns.push(Instruction::V128Store(mem_off(2, off)));
                Ok(())
            }
            "i32x4_splat" => {
                self.emit_expr(&args[0], WTy::I32)?;
                self.insns.push(Instruction::I32x4Splat);
                Ok(())
            }
            "i32x4_make" => {
                self.emit_expr(&args[0], WTy::I32)?;
                self.insns.push(Instruction::I32x4Splat);
                self.emit_expr(&args[1], WTy::I32)?;
                self.insns.push(Instruction::I32x4ReplaceLane(1));
                self.emit_expr(&args[2], WTy::I32)?;
                self.insns.push(Instruction::I32x4ReplaceLane(2));
                self.emit_expr(&args[3], WTy::I32)?;
                self.insns.push(Instruction::I32x4ReplaceLane(3));
                Ok(())
            }
            "i32x4_extract" => {
                let Expr::Int(lane) = args[1] else {
                    return Err("i32x4_extract lane must be a constant 0..3".into());
                };
                self.emit_expr(&args[0], WTy::V128)?;
                self.insns.push(Instruction::I32x4ExtractLane(lane as u8));
                Ok(())
            }
            "i32x4_replace" => {
                let Expr::Int(lane) = args[1] else {
                    return Err("i32x4_replace lane must be a constant 0..3".into());
                };
                self.emit_expr(&args[0], WTy::V128)?;
                self.emit_expr(&args[2], WTy::I32)?;
                self.insns.push(Instruction::I32x4ReplaceLane(lane as u8));
                Ok(())
            }
            "i32x4_add" => { self.emit_expr(&args[0], WTy::V128)?; self.emit_expr(&args[1], WTy::V128)?; self.insns.push(Instruction::I32x4Add); Ok(()) }
            "i32x4_sub" => { self.emit_expr(&args[0], WTy::V128)?; self.emit_expr(&args[1], WTy::V128)?; self.insns.push(Instruction::I32x4Sub); Ok(()) }
            "i32x4_mul" => { self.emit_expr(&args[0], WTy::V128)?; self.emit_expr(&args[1], WTy::V128)?; self.insns.push(Instruction::I32x4Mul); Ok(()) }
            "i32x4_shl" => { self.emit_expr(&args[0], WTy::V128)?; self.emit_expr(&args[1], WTy::I32)?; self.insns.push(Instruction::I32x4Shl); Ok(()) }
            "i32x4_shr_s" => { self.emit_expr(&args[0], WTy::V128)?; self.emit_expr(&args[1], WTy::I32)?; self.insns.push(Instruction::I32x4ShrS); Ok(()) }
            "i32x4_shr_u" => { self.emit_expr(&args[0], WTy::V128)?; self.emit_expr(&args[1], WTy::I32)?; self.insns.push(Instruction::I32x4ShrU); Ok(()) }
            "i32x4_min" => { self.emit_expr(&args[0], WTy::V128)?; self.emit_expr(&args[1], WTy::V128)?; self.insns.push(Instruction::I32x4MinS); Ok(()) }
            "i32x4_max" => { self.emit_expr(&args[0], WTy::V128)?; self.emit_expr(&args[1], WTy::V128)?; self.insns.push(Instruction::I32x4MaxS); Ok(()) }
            "u32x4_max" => { self.emit_expr(&args[0], WTy::V128)?; self.emit_expr(&args[1], WTy::V128)?; self.insns.push(Instruction::I32x4MaxU); Ok(()) }
            "i32x4_abs" => { self.emit_expr(&args[0], WTy::V128)?; self.insns.push(Instruction::I32x4Abs); Ok(()) }
            "i32x4_neg" => { self.emit_expr(&args[0], WTy::V128)?; self.insns.push(Instruction::I32x4Neg); Ok(()) }
            "i32x4_lt" => { self.emit_expr(&args[0], WTy::V128)?; self.emit_expr(&args[1], WTy::V128)?; self.insns.push(Instruction::I32x4LtS); Ok(()) }
            "i32x4_le" => { self.emit_expr(&args[0], WTy::V128)?; self.emit_expr(&args[1], WTy::V128)?; self.insns.push(Instruction::I32x4LeS); Ok(()) }
            "i32x4_gt" => { self.emit_expr(&args[0], WTy::V128)?; self.emit_expr(&args[1], WTy::V128)?; self.insns.push(Instruction::I32x4GtS); Ok(()) }
            "i32x4_bitmask" => { self.emit_expr(&args[0], WTy::V128)?; self.insns.push(Instruction::I32x4Bitmask); Ok(()) }
            "v128_select" => {
                // v128_select(mask, t_val, f_val) -> WASM stack: t_val, f_val, mask, v128.bitselect
                self.emit_expr(&args[1], WTy::V128)?;
                self.emit_expr(&args[2], WTy::V128)?;
                self.emit_expr(&args[0], WTy::V128)?;
                self.insns.push(Instruction::V128Bitselect);
                Ok(())
            }
            "v128_and" => { self.emit_expr(&args[0], WTy::V128)?; self.emit_expr(&args[1], WTy::V128)?; self.insns.push(Instruction::V128And); Ok(()) }
            "v128_andnot" => { self.emit_expr(&args[0], WTy::V128)?; self.emit_expr(&args[1], WTy::V128)?; self.insns.push(Instruction::V128AndNot); Ok(()) }
            "v128_or" => { self.emit_expr(&args[0], WTy::V128)?; self.emit_expr(&args[1], WTy::V128)?; self.insns.push(Instruction::V128Or); Ok(()) }
            "v128_xor" => { self.emit_expr(&args[0], WTy::V128)?; self.emit_expr(&args[1], WTy::V128)?; self.insns.push(Instruction::V128Xor); Ok(()) }
            "v128_not" => { self.emit_expr(&args[0], WTy::V128)?; self.insns.push(Instruction::V128Not); Ok(()) }
            "v128_any_true" => { self.emit_expr(&args[0], WTy::V128)?; self.insns.push(Instruction::V128AnyTrue); Ok(()) }
            "v128_load32_splat" => {
                let (base, off) = split_mem_addr(&args[0]);
                self.emit_expr(base, WTy::I32)?;
                self.insns.push(Instruction::V128Load32Splat(mem_off(2, off)));
                Ok(())
            }
            "v128_load64_splat" => {
                let (base, off) = split_mem_addr(&args[0]);
                self.emit_expr(base, WTy::I32)?;
                self.insns.push(Instruction::V128Load64Splat(mem_off(3, off)));
                Ok(())
            }
            "v128_const" | "lut16" => {
                if args.len() != 16 {
                    return Err(format!("{nm} expects 16 constant byte arguments, got {}", args.len()));
                }
                let mut bytes = [0u8; 16];
                for (i, a) in args.iter().enumerate() {
                    match a {
                        Expr::Int(v) => bytes[i] = (*v as i8) as u8,
                        Expr::Neg(inner) => match inner.as_ref() {
                            Expr::Int(v) => bytes[i] = ((-*v) as i8) as u8,
                            _ => return Err(format!("{nm} lane {i} must be a compile-time integer constant")),
                        },
                        _ => return Err(format!("{nm} lane {i} must be a compile-time integer constant")),
                    }
                }
                self.insns.push(Instruction::V128Const(i128::from_le_bytes(bytes)));
                Ok(())
            }
            "i8x16_splat" => { self.emit_expr(&args[0], WTy::I32)?; self.insns.push(Instruction::I8x16Splat); Ok(()) }
            "i8x16_swizzle" => { self.emit_expr(&args[0], WTy::V128)?; self.emit_expr(&args[1], WTy::V128)?; self.insns.push(Instruction::I8x16Swizzle); Ok(()) }
            "i8x16_add" => { self.emit_expr(&args[0], WTy::V128)?; self.emit_expr(&args[1], WTy::V128)?; self.insns.push(Instruction::I8x16Add); Ok(()) }
            "i8x16_sub" => { self.emit_expr(&args[0], WTy::V128)?; self.emit_expr(&args[1], WTy::V128)?; self.insns.push(Instruction::I8x16Sub); Ok(()) }
            "i8x16_avgr_u" => { self.emit_expr(&args[0], WTy::V128)?; self.emit_expr(&args[1], WTy::V128)?; self.insns.push(Instruction::I8x16AvgrU); Ok(()) }
            "i8x16_min_s" => { self.emit_expr(&args[0], WTy::V128)?; self.emit_expr(&args[1], WTy::V128)?; self.insns.push(Instruction::I8x16MinS); Ok(()) }
            "i8x16_max_s" => { self.emit_expr(&args[0], WTy::V128)?; self.emit_expr(&args[1], WTy::V128)?; self.insns.push(Instruction::I8x16MaxS); Ok(()) }
            "i8x16_shr_u" => { self.emit_expr(&args[0], WTy::V128)?; self.emit_expr(&args[1], WTy::I32)?; self.insns.push(Instruction::I8x16ShrU); Ok(()) }
            "i8x16_bitmask" => { self.emit_expr(&args[0], WTy::V128)?; self.insns.push(Instruction::I8x16Bitmask); Ok(()) }
            "i8x16_extract_s" => {
                let Expr::Int(lane) = args[1] else { return Err("i8x16_extract_s lane must be constant 0..15".into()); };
                self.emit_expr(&args[0], WTy::V128)?;
                self.insns.push(Instruction::I8x16ExtractLaneS(lane as u8));
                Ok(())
            }
            "i8x16_extract_u" => {
                let Expr::Int(lane) = args[1] else { return Err("i8x16_extract_u lane must be constant 0..15".into()); };
                self.emit_expr(&args[0], WTy::V128)?;
                self.insns.push(Instruction::I8x16ExtractLaneU(lane as u8));
                Ok(())
            }
            "i8x16_replace" => {
                let Expr::Int(lane) = args[1] else { return Err("i8x16_replace lane must be constant 0..15".into()); };
                self.emit_expr(&args[0], WTy::V128)?;
                self.emit_expr(&args[2], WTy::I32)?;
                self.insns.push(Instruction::I8x16ReplaceLane(lane as u8));
                Ok(())
            }
            "i8x16_narrow_i16x8_u" => { self.emit_expr(&args[0], WTy::V128)?; self.emit_expr(&args[1], WTy::V128)?; self.insns.push(Instruction::I8x16NarrowI16x8U); Ok(()) }
            "i16x8_splat" => { self.emit_expr(&args[0], WTy::I32)?; self.insns.push(Instruction::I16x8Splat); Ok(()) }
            "i16x8_add" => { self.emit_expr(&args[0], WTy::V128)?; self.emit_expr(&args[1], WTy::V128)?; self.insns.push(Instruction::I16x8Add); Ok(()) }
            "i16x8_sub" => { self.emit_expr(&args[0], WTy::V128)?; self.emit_expr(&args[1], WTy::V128)?; self.insns.push(Instruction::I16x8Sub); Ok(()) }
            "i16x8_add_sat_s" => { self.emit_expr(&args[0], WTy::V128)?; self.emit_expr(&args[1], WTy::V128)?; self.insns.push(Instruction::I16x8AddSatS); Ok(()) }
            "i16x8_sub_sat_s" => { self.emit_expr(&args[0], WTy::V128)?; self.emit_expr(&args[1], WTy::V128)?; self.insns.push(Instruction::I16x8SubSatS); Ok(()) }
            "i16x8_min_s" => { self.emit_expr(&args[0], WTy::V128)?; self.emit_expr(&args[1], WTy::V128)?; self.insns.push(Instruction::I16x8MinS); Ok(()) }
            "i16x8_max_s" => { self.emit_expr(&args[0], WTy::V128)?; self.emit_expr(&args[1], WTy::V128)?; self.insns.push(Instruction::I16x8MaxS); Ok(()) }
            "i16x8_shl" => { self.emit_expr(&args[0], WTy::V128)?; self.emit_expr(&args[1], WTy::I32)?; self.insns.push(Instruction::I16x8Shl); Ok(()) }
            "i16x8_shr_s" => { self.emit_expr(&args[0], WTy::V128)?; self.emit_expr(&args[1], WTy::I32)?; self.insns.push(Instruction::I16x8ShrS); Ok(()) }
            "i16x8_shr_u" => { self.emit_expr(&args[0], WTy::V128)?; self.emit_expr(&args[1], WTy::I32)?; self.insns.push(Instruction::I16x8ShrU); Ok(()) }
            "i16x8_extract_s" => {
                let Expr::Int(lane) = args[1] else { return Err("i16x8_extract_s lane must be constant 0..7".into()); };
                self.emit_expr(&args[0], WTy::V128)?;
                self.insns.push(Instruction::I16x8ExtractLaneS(lane as u8));
                Ok(())
            }
            "i16x8_extract_u" => {
                let Expr::Int(lane) = args[1] else { return Err("i16x8_extract_u lane must be constant 0..7".into()); };
                self.emit_expr(&args[0], WTy::V128)?;
                self.insns.push(Instruction::I16x8ExtractLaneU(lane as u8));
                Ok(())
            }
            "i16x8_replace" => {
                let Expr::Int(lane) = args[1] else { return Err("i16x8_replace lane must be constant 0..7".into()); };
                self.emit_expr(&args[0], WTy::V128)?;
                self.emit_expr(&args[2], WTy::I32)?;
                self.insns.push(Instruction::I16x8ReplaceLane(lane as u8));
                Ok(())
            }
            "i16x8_narrow_i32x4_s" => { self.emit_expr(&args[0], WTy::V128)?; self.emit_expr(&args[1], WTy::V128)?; self.insns.push(Instruction::I16x8NarrowI32x4S); Ok(()) }
            "i16x8_extend_lo_i8x16_s" => { self.emit_expr(&args[0], WTy::V128)?; self.insns.push(Instruction::I16x8ExtendLowI8x16S); Ok(()) }
            "i16x8_extend_hi_i8x16_s" => { self.emit_expr(&args[0], WTy::V128)?; self.insns.push(Instruction::I16x8ExtendHighI8x16S); Ok(()) }
            "i16x8_extend_lo_i8x16_u" => { self.emit_expr(&args[0], WTy::V128)?; self.insns.push(Instruction::I16x8ExtendLowI8x16U); Ok(()) }
            "i16x8_extend_hi_i8x16_u" => { self.emit_expr(&args[0], WTy::V128)?; self.insns.push(Instruction::I16x8ExtendHighI8x16U); Ok(()) }
            "i16x8_q15mulr_sat_s" => { self.emit_expr(&args[0], WTy::V128)?; self.emit_expr(&args[1], WTy::V128)?; self.insns.push(Instruction::I16x8Q15MulrSatS); Ok(()) }
            "i64x2_splat" => { self.emit_expr(&args[0], WTy::I64)?; self.insns.push(Instruction::I64x2Splat); Ok(()) }
            "i64x2_make" => {
                self.emit_expr(&args[0], WTy::I64)?;
                self.insns.push(Instruction::I64x2Splat);
                self.emit_expr(&args[1], WTy::I64)?;
                self.insns.push(Instruction::I64x2ReplaceLane(1));
                Ok(())
            }
            "i64x2_extract" => {
                let Expr::Int(lane) = args[1] else {
                    return Err("i64x2_extract lane must be 0 or 1".into());
                };
                self.emit_expr(&args[0], WTy::V128)?;
                self.insns.push(Instruction::I64x2ExtractLane(lane as u8));
                Ok(())
            }
            "u32x4_ext_lo_u16" => { self.emit_expr(&args[0], WTy::V128)?; self.insns.push(Instruction::I32x4ExtendLowI16x8U); Ok(()) }
            "u32x4_ext_hi_u16" => { self.emit_expr(&args[0], WTy::V128)?; self.insns.push(Instruction::I32x4ExtendHighI16x8U); Ok(()) }
            "i64x2_extmul_lo" => { self.emit_expr(&args[0], WTy::V128)?; self.emit_expr(&args[1], WTy::V128)?; self.insns.push(Instruction::I64x2ExtMulLowI32x4S); Ok(()) }
            "i64x2_extmul_hi" => { self.emit_expr(&args[0], WTy::V128)?; self.emit_expr(&args[1], WTy::V128)?; self.insns.push(Instruction::I64x2ExtMulHighI32x4S); Ok(()) }
            "i64x2_add" => { self.emit_expr(&args[0], WTy::V128)?; self.emit_expr(&args[1], WTy::V128)?; self.insns.push(Instruction::I64x2Add); Ok(()) }
            "i64x2_shr_s" => { self.emit_expr(&args[0], WTy::V128)?; self.emit_expr(&args[1], WTy::I32)?; self.insns.push(Instruction::I64x2ShrS); Ok(()) }
            "i64x2_ge" => { self.emit_expr(&args[0], WTy::V128)?; self.emit_expr(&args[1], WTy::V128)?; self.insns.push(Instruction::I64x2GeS); Ok(()) }
            "i32x4_pack64" => {
                // Pack lower 32 bits of each i64 lane from (lo, hi) -> i32x4 [lo.0, lo.1, hi.0, hi.1]!
                self.emit_expr(&args[0], WTy::V128)?;
                self.emit_expr(&args[1], WTy::V128)?;
                self.insns.push(Instruction::I8x16Shuffle([
                    0, 1, 2, 3, 8, 9, 10, 11, 16, 17, 18, 19, 24, 25, 26, 27,
                ]));
                Ok(())
            }
            _ => {
                if let Some(&fdef) = self.inline_fns.get(nm) {
                    if self.inline_ret_depths.len() < 8 {
                        let sig = &self.sigs[nm];
                        if args.len() != sig.params.len() {
                            return Err(format!("call '{nm}' expects {} args, got {}", sig.params.len(), args.len()));
                        }
                        let mut arg_scope = HashMap::new();
                        for ((pname, _), (a, &pty)) in fdef.params.iter().zip(args.iter().zip(sig.params.iter())) {
                            let slot = self.alloc_local(pty);
                            self.emit_expr(a, pty)?;
                            self.insns.push(Instruction::LocalSet(slot));
                            arg_scope.insert(pname.clone(), (slot, pty));
                        }
                        // Isolate scopes while inside inline expansion!
                        let saved_scopes = std::mem::replace(&mut self.scopes, vec![arg_scope]);
                        self.insns.push(Instruction::Block(sig.ret.to_blocktype()));
                        self.depth += 1;
                        self.inline_ret_depths.push((self.depth, sig.ret));
                        self.emit_block(&fdef.body, sig.ret)?;
                        self.inline_ret_depths.pop();
                        self.insns.push(Instruction::End);
                        self.depth -= 1;
                        self.scopes = saved_scopes;
                        if want == WTy::Void && sig.ret != WTy::Void {
                            self.insns.push(Instruction::Drop);
                        }
                        return Ok(());
                    }
                }
                let sig = self
                    .sigs
                    .get(nm)
                    .ok_or_else(|| format!("unknown function '{nm}'"))?;
                if args.len() != sig.params.len() {
                    return Err(format!("call '{nm}' expects {} args, got {}", sig.params.len(), args.len()));
                }
                for (a, &pty) in args.iter().zip(sig.params.iter()) {
                    self.emit_expr(a, pty)?;
                }
                self.insns.push(Instruction::Call(sig.idx));
                if want == WTy::Void && sig.ret != WTy::Void {
                    self.insns.push(Instruction::Drop);
                }
                Ok(())
            }
        }
    }

    fn emit_block(&mut self, blk: &Block, want: WTy) -> Result<(), String> {
        self.scopes.push(HashMap::new());
        for st in &blk.stmts {
            self.emit_stmt(st)?;
        }
        if let Some(t) = &blk.tail {
            self.emit_expr(t, want)?;
        }
        self.scopes.pop();
        Ok(())
    }

    fn emit_stmt(&mut self, st: &Stmt) -> Result<(), String> {
        match st {
            Stmt::Let { name, ty, expr } => {
                let hint = match ty {
                    Some(t) => Some(WTy::from_ast(t)?),
                    None => None,
                };
                let vty = match hint {
                    Some(t) => t,
                    None => self.infer_expr_ty(expr, None)?,
                };
                let slot = self.alloc_local(vty);
                self.emit_expr(expr, vty)?;
                self.insns.push(Instruction::LocalSet(slot));
                if !self.mutated_vars.contains(name) {
                    if vty == WTy::I32 {
                        if let Expr::Int(v) = expr {
                            if *v >= i32::MIN as i64 && *v <= i32::MAX as i64 {
                                self.const_i32_slots.insert(slot, *v as i32);
                            }
                        }
                    } else if vty == WTy::V128 {
                        if let Expr::Call(nm, args) = expr {
                            if let [Expr::Int(v)] = args.as_slice() {
                                if *v >= i32::MIN as i64 && *v <= i32::MAX as i64 {
                                    if nm == "i32x4_splat" {
                                        self.const_v128_splats.insert(slot, (true, *v as i32));
                                    } else if nm == "i16x8_splat" {
                                        self.const_v128_splats.insert(slot, (false, *v as i32));
                                    }
                                }
                            }
                        }
                    }
                }
                self.scopes.last_mut().unwrap().insert(name.clone(), (slot, vty));
                Ok(())
            }
            Stmt::Assign { name, expr } => {
                let (slot, vty) = self
                    .lookup(name)
                    .ok_or_else(|| format!("assign to unbound variable '{name}'"))?;
                self.emit_expr(expr, vty)?;
                self.insns.push(Instruction::LocalSet(slot));
                Ok(())
            }
            Stmt::AssignPlace { .. } | Stmt::RevOp { .. } | Stmt::Swap { .. } => {
                Err("AssignPlace/RevOp/Swap not lowered before core IR".into())
            }
            Stmt::If { cond, then_blk, else_blk } => {
                self.emit_expr(cond, WTy::I32)?;
                self.insns.push(Instruction::If(BlockType::Empty));
                self.depth += 1;
                self.emit_block(then_blk, WTy::Void)?;
                if let Some(eb) = else_blk {
                    self.insns.push(Instruction::Else);
                    self.emit_block(eb, WTy::Void)?;
                }
                self.insns.push(Instruction::End);
                self.depth -= 1;
                Ok(())
            }
            Stmt::While { cond, body, .. } => {
                // block $exit { loop $top { if !cond br $exit; body; br $top } }
                self.insns.push(Instruction::Block(BlockType::Empty));
                self.depth += 1;
                let break_target_depth = self.depth;
                self.loop_break_depths.push(break_target_depth);
                self.insns.push(Instruction::Loop(BlockType::Empty));
                self.depth += 1;

                self.emit_expr(cond, WTy::I32)?;
                self.insns.push(Instruction::I32Eqz);
                self.insns.push(Instruction::BrIf(1)); // jump out to $exit!

                self.emit_block(body, WTy::Void)?;
                self.insns.push(Instruction::Br(0));   // repeat $top!

                self.insns.push(Instruction::End);
                self.depth -= 1;
                self.loop_break_depths.pop();
                self.insns.push(Instruction::End);
                self.depth -= 1;
                Ok(())
            }
            Stmt::Break => {
                let target = *self
                    .loop_break_depths
                    .last()
                    .ok_or("break outside while loop")?;
                let rel = self.depth - target;
                self.insns.push(Instruction::Br(rel));
                Ok(())
            }
            Stmt::Return(opt) => {
                if let Some(&(exit_depth, iret)) = self.inline_ret_depths.last() {
                    if let Some(e) = opt {
                        self.emit_expr(e, iret)?;
                    }
                    let rel = self.depth - exit_depth;
                    self.insns.push(Instruction::Br(rel));
                } else {
                    if let Some(e) = opt {
                        self.emit_expr(e, self.ret_ty)?;
                    }
                    self.insns.push(Instruction::Return);
                }
                Ok(())
            }
            Stmt::ExprStmt(e) => {
                let ty = self.infer_expr_ty(e, None)?;
                self.emit_expr(e, ty)?;
                if ty != WTy::Void {
                    self.insns.push(Instruction::Drop);
                }
                Ok(())
            }
        }
    }
}

pub struct ImpBuildStats {
    pub wasm_bytes: Vec<u8>,
    pub n_funcs: usize,
    pub total_insns: usize,
    pub egraph_hits: usize,
    pub egraph_muls_saved: usize,
}

pub fn compile_imperative_program(
    prog: &Program,
    profile: Profile,
    enable_egraph: bool,
    enable_peephole: bool,
) -> Result<ImpBuildStats, String> {
    let mut sigs = HashMap::new();
    let mut inline_fns: HashMap<String, &FnDef> = HashMap::new();
    let mut ordered_fns: Vec<&FnDef> = Vec::new();
    for f in &prog.fns {
        if f.params.iter().any(|(_, t)| matches!(t, Type::Struct(_))) || matches!(f.ret, Type::Struct(_)) {
            continue;
        }
        let params: Result<Vec<WTy>, _> = f.params.iter().map(|(_, t)| WTy::from_ast(t)).collect();
        let ret = WTy::from_ast(&f.ret)?;
        if f.inline_hint && !f.exported {
            sigs.insert(f.name.clone(), FnSig { idx: u32::MAX, params: params?, ret });
            inline_fns.insert(f.name.clone(), f);
            continue;
        }
        let idx = ordered_fns.len() as u32;
        sigs.insert(f.name.clone(), FnSig { idx, params: params?, ret });
        if f.inline_hint {
            inline_fns.insert(f.name.clone(), f);
        }
        ordered_fns.push(f);
    }

    let mut module = Module::new();
    let mut types = TypeSection::new();
    let mut fn_sec = FunctionSection::new();
    let mut mem_sec = MemorySection::new();
    let mut exp_sec = ExportSection::new();
    let mut code_sec = CodeSection::new();

    if let Some(pages) = prog.memory_pages {
        mem_sec.memory(MemoryType {
            minimum: pages as u64,
            maximum: None,
            memory64: false,
            shared: false,
            page_size_log2: None,
        });
        exp_sec.export("memory", ExportKind::Memory, 0);
    }

    let mut total_insns = 0usize;
    let mut egraph_hits = 0usize;
    let mut egraph_muls_saved = 0usize;

    for (idx, f) in ordered_fns.iter().enumerate() {
        let sig = &sigs[&f.name];
        let p_vt: Vec<ValType> = sig.params.iter().filter_map(|t| t.to_valtype()).collect();
        let r_vt: Vec<ValType> = sig.ret.to_valtype().into_iter().collect();
        types.ty().function(p_vt, r_vt);
        fn_sec.function(idx as u32);
        if f.exported {
            exp_sec.export(&f.name, ExportKind::Func, idx as u32);
        }

        let named_params: Vec<(String, WTy)> = f
            .params
            .iter()
            .zip(sig.params.iter())
            .map(|((nm, _), &t)| (nm.clone(), t))
            .collect();
        let mut mutated = HashSet::new();
        collect_mutated_vars(&f.body, &mut mutated);
        let mut fc = FnCompiler::new(&sigs, &inline_fns, profile, enable_egraph, sig.ret, &named_params, mutated);
        fc.emit_block(&f.body, sig.ret)?;
        fc.insns.push(Instruction::End);
        if enable_peephole {
            fc.insns = peephole_wasm_insns(fc.insns);
        }

        total_insns += fc.insns.len();
        egraph_hits += fc.egraph_hits;
        egraph_muls_saved += fc.egraph_muls_saved;

        // Run-length encode local declarations compactly!
        let mut loc_groups: Vec<(u32, ValType)> = Vec::new();
        for &vt in &fc.locals {
            if let Some(last) = loc_groups.last_mut() {
                if last.1 == vt {
                    last.0 += 1;
                    continue;
                }
            }
            loc_groups.push((1, vt));
        }
        let mut wf = Function::new(loc_groups);
        for insn in &fc.insns {
            wf.instruction(insn);
        }
        code_sec.function(&wf);
    }

    module.section(&types);
    module.section(&fn_sec);
    if prog.memory_pages.is_some() {
        module.section(&mem_sec);
    }
    module.section(&exp_sec);
    module.section(&code_sec);

    Ok(ImpBuildStats {
        wasm_bytes: module.finish(),
        n_funcs: ordered_fns.len(),
        total_insns,
        egraph_hits,
        egraph_muls_saved,
    })
}
