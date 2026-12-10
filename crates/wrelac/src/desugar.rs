//! Surface `.Wrela` -> Core IR Desugarer (`wrelac/src/desugar.rs`)
//!
//! Compile-time lowering from surface `.Wrela` into scalar core IR:
//!   1. Compile-time `const` evaluation
//!   2. Static linear-memory `buffer` arena auto-layout (power-of-2 stride -> shifts)
//!   3. Zero-cost `struct` and tagged-union `enum`/`match` scalarization (with exhaustiveness checks)
//!   4. Linear / affine ownership checking (`linear struct`, `affine struct`) + `&T` / `&mut T` non-aliasing
//!   5. Janus-style `@reversible` validation & `inv_<name>` inverse synthesis
//!   6. `fix16` auto-widening fixed-point multiplication & compile-time shift-width safety checking

use std::collections::{HashMap, HashSet};

use serde::{Deserialize, Serialize};

use crate::ast::*;

#[derive(Debug, Clone)]
pub struct StructLayout {
    pub ownership: Ownership,
    pub size: u32,
    pub align: u32,
    pub fields: Vec<(String, Type, u32)>, // (name, ty, byte_offset)
}

#[allow(dead_code)]
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BufferLayout {
    pub segment: BufferSegment,
    pub name: String,
    pub base: u32,
    pub dims: Vec<u32>,
    pub strides: Vec<u32>,
    pub elem_ty: Type,
    pub elem_size: u32,
    pub total_bytes: u32,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct SegmentRange {
    pub base: u32,
    pub len: u32,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct MemoryLayout {
    pub total_mem_bytes: u32,
    pub memory_pages: u32,
    pub state: SegmentRange,
    pub input: SegmentRange,
    pub table: SegmentRange,
    pub output: SegmentRange,
    pub scratch: SegmentRange,
    pub buffers: Vec<BufferLayout>,
}

impl MemoryLayout {
    pub fn to_json(&self) -> String {
        serde_json::to_string_pretty(self).expect("MemoryLayout serialization cannot fail")
    }

    pub fn buffer(&self, name: &str) -> Option<&BufferLayout> {
        self.buffers.iter().find(|b| b.name == name)
    }
}

#[derive(Debug, Clone)]
pub struct DesugarResult {
    pub core: Program,
    pub layout: MemoryLayout,
}

/// Exact 2-adic modular inverse modulo 2^32 for any odd `c`.
pub fn mod_inv_u32(c: u32) -> u32 {
    debug_assert!(c & 1 == 1);
    let mut x = c;
    for _ in 0..5 {
        x = x.wrapping_mul(2u32.wrapping_sub(c.wrapping_mul(x)));
    }
    x
}

/// Exact 2-adic modular inverse modulo 2^64 for any odd `c`.
pub fn mod_inv_u64(c: u64) -> u64 {
    debug_assert!(c & 1 == 1);
    let mut x = c;
    for _ in 0..6 {
        x = x.wrapping_mul(2u64.wrapping_sub(c.wrapping_mul(x)));
    }
    x
}

/// Granlund & Montgomery (1994) / Warren (*Hacker's Delight* Fig. 10-1) magic multiplier
/// and post-shift for signed 32-bit division by `d` (`|d| >= 3`, not a power of 2).
pub fn magic_signed_i32(d: i32) -> (i32, u32) {
    let ad = (d as i64).unsigned_abs() as u128;
    let t: u128 = (1u128 << 31) + if d < 0 { 1 } else { 0 };
    let anc: u128 = t - 1 - (t % ad);
    for p in 32u32..=64u32 {
        let two_p = 1u128 << p;
        let m = (two_p + ad - 1) / ad;
        let e = m * ad - two_p;
        if e * anc < two_p {
            let s = p - 32;
            let mag = if d > 0 {
                m as u32 as i32
            } else {
                (m as u32 as i32).wrapping_neg()
            };
            return (mag, s);
        }
    }
    unreachable!("signed magic multiplier always exists for 32-bit divisor {d}")
}

/// Granlund & Montgomery (1994) / Warren (*Hacker's Delight* Fig. 10-2) magic multiplier,
/// add-indicator flag, and shift for unsigned 32-bit division by `d >= 2`.
pub fn magic_unsigned_u32(d: u32) -> (u32, bool, u32) {
    let d128 = d as u128;
    let two32 = 1u128 << 32;
    let nc = (two32 - 1) - (two32 % d128);
    for p in 32u32..=64u32 {
        let two_p = 1u128 << p;
        let m = (two_p + d128 - 1) / d128;
        let e = m * d128 - two_p;
        if e * nc < two_p {
            let s = p - 32;
            if m < two32 {
                return (m as u32, false, s);
            } else {
                return ((m - two32) as u32, true, s);
            }
        }
    }
    unreachable!("unsigned magic multiplier always exists for 32-bit divisor {d}")
}

fn align_up(v: u32, align: u32) -> u32 {
    let a = align.max(1);
    (v + a - 1) & !(a - 1)
}

fn scalar_size_align(ty: &Type) -> Option<(u32, u32)> {
    match ty {
        Type::U8 => Some((1, 1)),
        Type::U16 => Some((2, 2)),
        Type::I32 | Type::Fix16 => Some((4, 4)),
        Type::I64 => Some((8, 8)),
        Type::V128 => Some((16, 16)),
        Type::Void
        | Type::Struct(_)
        | Type::Ref(_)
        | Type::RefMut(_)
        | Type::Slice(_)
        | Type::SliceMut(_) => None,
    }
}

fn eval_const(e: &Expr, consts: &HashMap<String, (Type, i64)>) -> Result<i64, String> {
    match e {
        Expr::Int(v) => Ok(*v),
        Expr::Var(nm) => consts
            .get(nm)
            .map(|(_, v)| *v)
            .ok_or_else(|| format!("non-constant identifier '{nm}' in constant expression")),
        Expr::Neg(x) => Ok(eval_const(x, consts)?.wrapping_neg()),
        Expr::Bin(op, a, b) => {
            let va = eval_const(a, consts)?;
            let vb = eval_const(b, consts)?;
            Ok(match op {
                BinOp::Add => va.wrapping_add(vb),
                BinOp::Sub => va.wrapping_sub(vb),
                BinOp::Mul => va.wrapping_mul(vb),
                BinOp::And => va & vb,
                BinOp::Or => va | vb,
                BinOp::Xor => va ^ vb,
                BinOp::Shl => {
                    if !(0..64).contains(&vb) {
                        return Err(format!("const shift left amount {vb} out of range 0..63"));
                    }
                    va.wrapping_shl(vb as u32)
                }
                BinOp::ShrS => {
                    if !(0..64).contains(&vb) {
                        return Err(format!("const shift right amount {vb} out of range 0..63"));
                    }
                    va.wrapping_shr(vb as u32)
                }
                BinOp::ShrU => {
                    if !(0..64).contains(&vb) {
                        return Err(format!("const unsigned shift right amount {vb} out of range 0..63"));
                    }
                    ((va as u64).wrapping_shr(vb as u32)) as i64
                }
                _ => return Err(format!("unsupported op {:?} in const expression", op)),
            })
        }
        _ => Err("unsupported expression in const context".into()),
    }
}

fn core_ty(t: &Type) -> Type {
    match t {
        Type::U8 | Type::U16 | Type::Fix16 | Type::Slice(_) | Type::SliceMut(_) => Type::I32,
        other => other.clone(),
    }
}

fn scale_by_stride(idx: Expr, stride: u32) -> Expr {
    if stride == 1 {
        idx
    } else if stride.is_power_of_two() {
        let sh = stride.trailing_zeros() as i64;
        Expr::Bin(BinOp::Shl, Box::new(idx), Box::new(Expr::Int(sh)))
    } else {
        Expr::Bin(BinOp::Mul, Box::new(idx), Box::new(Expr::Int(stride as i64)))
    }
}

fn load_call_for(ty: &Type, addr: Expr) -> Result<Expr, String> {
    let fname = match ty {
        Type::U8 => "load8u",
        Type::U16 => "load16u",
        Type::I32 | Type::Fix16 => "load32",
        Type::I64 => "load64",
        Type::V128 => "v128_load",
        Type::Void
        | Type::Struct(_)
        | Type::Ref(_)
        | Type::RefMut(_)
        | Type::Slice(_)
        | Type::SliceMut(_) => {
            return Err(format!("cannot load non-scalar type {:?} directly", ty));
        }
    };
    Ok(Expr::Call(fname.into(), vec![addr]))
}

fn store_stmt_for(ty: &Type, addr: Expr, val: Expr) -> Result<Stmt, String> {
    let fname = match ty {
        Type::U8 => "store8",
        Type::U16 => "store16",
        Type::I32 | Type::Fix16 => "store32",
        Type::I64 => "store64",
        Type::V128 => "v128_store",
        Type::Void
        | Type::Struct(_)
        | Type::Ref(_)
        | Type::RefMut(_)
        | Type::Slice(_)
        | Type::SliceMut(_) => {
            return Err(format!("cannot store non-scalar type {:?} directly", ty));
        }
    };
    Ok(Stmt::ExprStmt(Expr::Call(fname.into(), vec![addr, val])))
}

/// Tracks live linear/affine values and read-only borrows inside a lexical scope.
#[derive(Debug, Clone, Default)]
struct LinState {
    /// var_name -> (struct_name, ownership, is_alive)
    resources: HashMap<String, (String, Ownership, bool)>,
    /// Variables currently bound via read-only `&T` borrows (mutation forbidden)
    readonly_vars: HashSet<String>,
}

impl LinState {
    fn register(&mut self, var: &str, sn: &str, ownership: Ownership) {
        if ownership != Ownership::Copy {
            self.resources
                .insert(var.to_string(), (sn.to_string(), ownership, true));
        }
    }

    fn consume(&mut self, var: &str) -> Result<(), String> {
        if let Some((sn, ownership, alive)) = self.resources.get_mut(var) {
            if !*alive {
                return Err(format!(
                    "USE-AFTER-MOVE VIOLATION: {:?} value '{var}' ({sn}) was already moved or consumed",
                    ownership
                ));
            }
            *alive = false;
        }
        Ok(())
    }

    fn check_alive(&self, var: &str) -> Result<(), String> {
        if let Some((sn, ownership, alive)) = self.resources.get(var) {
            if !*alive {
                return Err(format!(
                    "USE-AFTER-MOVE VIOLATION: {:?} value '{var}' ({sn}) was already consumed",
                    ownership
                ));
            }
        }
        Ok(())
    }

    fn check_no_leaked_linear(&self, owned_vars: &[String], ctx: &str) -> Result<(), String> {
        for v in owned_vars {
            if let Some((sn, Ownership::Linear, true)) = self.resources.get(v) {
                return Err(format!(
                    "LINEAR DROP VIOLATION in '{ctx}': linear value '{v}' ({sn}) dropped without @consume or move"
                ));
            }
        }
        Ok(())
    }
}

struct DesugarCtx {
    consts: HashMap<String, (Type, i64)>,
    structs: HashMap<String, StructLayout>,
    buffers: HashMap<String, BufferLayout>,
    orig_fns: HashMap<String, FnDef>,
    fn_param_shapes: HashMap<String, Vec<(String, Type)>>,
    fn_ret_tys: HashMap<String, Type>,
    cur_fn_name: String,
    cur_fn_kind: FnKind,
    bounds_checked: bool,
    tmp_id: usize,
}

#[derive(Debug, Clone)]
struct SliceAliasKey {
    root: String,
    /// Exact byte half-open interval `[start, end)` within `root`, or `None` if dynamic/unknown.
    range: Option<(u64, u64)>,
    label: String,
}

impl SliceAliasKey {
    fn may_alias(&self, other: &Self) -> bool {
        if self.root != other.root {
            return false;
        }
        match (self.range, other.range) {
            (Some((a0, a1)), Some((b0, b1))) => a0 < b1 && b0 < a1,
            _ => true,
        }
    }
}

fn check_slice_aliasing(
    callee_name: &str,
    mut_keys: &[SliceAliasKey],
    imm_keys: &[SliceAliasKey],
) -> Result<(), String> {
    for i in 0..mut_keys.len() {
        for j in (i + 1)..mut_keys.len() {
            if mut_keys[i].may_alias(&mut_keys[j]) {
                return Err(format!(
                    "SLICE ALIASING VIOLATION in '{callee_name}': '{}' and '{}' may overlap as '&mut [...]'",
                    mut_keys[i].label, mut_keys[j].label
                ));
            }
        }
        for ik in imm_keys {
            if mut_keys[i].may_alias(ik) {
                return Err(format!(
                    "SLICE ALIASING VIOLATION in '{callee_name}': '{}' and '{}' may overlap as '&[...]' and '&mut [...]'",
                    ik.label, mut_keys[i].label
                ));
            }
        }
    }
    Ok(())
}

impl DesugarCtx {
    fn fresh(&mut self, prefix: &str) -> String {
        self.tmp_id += 1;
        format!("__wrela_{prefix}_{}", self.tmp_id)
    }

    fn check_buffer_writable(&self, bl: &BufferLayout) -> Result<(), String> {
        match bl.segment {
            BufferSegment::Input => Err(format!(
                "SEGMENT WRITE VIOLATION: cannot write to read-only 'input buffer {}' inside .Wrela",
                bl.name
            )),
            BufferSegment::Table if self.cur_fn_kind != FnKind::Init => Err(format!(
                "SEGMENT WRITE VIOLATION: cannot write to read-only 'table buffer {}' outside an '@init' function",
                bl.name
            )),
            _ => Ok(()),
        }
    }

    fn struct_ownership(&self, sn: &str) -> Ownership {
        self.structs
            .get(sn)
            .map(|s| s.ownership)
            .unwrap_or(Ownership::Copy)
    }

    fn is_buffer_root<'a>(&'a self, e: &'a Expr) -> Option<(&'a BufferLayout, Vec<&'a Expr>, Option<&'a str>)> {
        let mut field: Option<&str> = None;
        let mut cur = e;
        if let Expr::Field(base, f) = cur {
            field = Some(f.as_str());
            cur = base;
        }
        let mut rev_indices = Vec::new();
        while let Expr::Index(base, idx) = cur {
            rev_indices.push(idx.as_ref());
            cur = base;
        }
        if let Expr::Var(nm) = cur {
            if let Some(bl) = self.buffers.get(nm) {
                rev_indices.reverse();
                return Some((bl, rev_indices, field));
            }
        }
        None
    }

    fn elem_size_of(&self, ty: &Type) -> Result<u32, String> {
        match ty {
            Type::Struct(sn) => self
                .structs
                .get(sn)
                .map(|sl| sl.size)
                .ok_or_else(|| format!("unknown struct '{sn}'")),
            other => scalar_size_align(other)
                .map(|(sz, _)| sz)
                .ok_or_else(|| format!("invalid slice element type {:?}", other)),
        }
    }

    /// Recognize a typed slice access `s[i]` or `s[i].field` (or bare `s` when `allow_bare`).
    /// Returns `(slice_var, elem_ty, is_mut, opt_index, opt_field)`.
    fn match_slice_root<'a>(
        &self,
        e: &'a Expr,
        env: &HashMap<String, Type>,
        allow_bare: bool,
    ) -> Option<(String, Type, bool, Option<&'a Expr>, Option<&'a str>)> {
        let mut cur = e;
        let mut field: Option<&'a str> = None;
        if let Expr::Field(base, f) = cur {
            field = Some(f.as_str());
            cur = base;
        }
        let mut idx: Option<&'a Expr> = None;
        if let Expr::Index(base, iexpr) = cur {
            idx = Some(iexpr.as_ref());
            cur = base;
        }
        if idx.is_none() && (!allow_bare || field.is_some()) {
            return None;
        }
        if let Expr::Var(nm) = cur {
            match env.get(nm) {
                Some(Type::Slice(et)) => {
                    return Some((nm.clone(), (**et).clone(), false, idx, field));
                }
                Some(Type::SliceMut(et)) => {
                    return Some((nm.clone(), (**et).clone(), true, idx, field));
                }
                _ => {}
            }
        }
        None
    }

    fn build_slice_addr(
        &mut self,
        slice_var: &str,
        elem_ty: &Type,
        idx: Option<&Expr>,
        field: Option<&str>,
        env: &mut HashMap<String, Type>,
        lin: &mut LinState,
        out_stmts: &mut Vec<Stmt>,
    ) -> Result<(Expr, Type), String> {
        let elem_size = self.elem_size_of(elem_ty)?;
        let mut addr = Expr::Var(slice_var.to_string());
        if let Some(ie) = idx {
            let di = self.desugar_expr(ie, env, lin, out_stmts)?;
            let checked_idx = if self.bounds_checked {
                let len_var = format!("{slice_var}__len");
                if env.contains_key(&len_var) {
                    let iv = self.bind_i32_tmp(di, "sbidx", env, out_stmts);
                    out_stmts.push(Stmt::If {
                        cond: Expr::Call("ge_u".into(), vec![iv.clone(), Expr::Var(len_var)]),
                        then_blk: Block {
                            stmts: vec![Stmt::ExprStmt(Expr::Call("trap".into(), vec![]))],
                            tail: None,
                        },
                        else_blk: None,
                    });
                    iv
                } else {
                    di
                }
            } else {
                di
            };
            if let Expr::Int(c) = checked_idx {
                if c != 0 {
                    let off = (c as i64).wrapping_mul(elem_size as i64);
                    addr = Expr::Bin(BinOp::Add, Box::new(addr), Box::new(Expr::Int(off)));
                }
            } else {
                let scaled = scale_by_stride(checked_idx, elem_size);
                addr = Expr::Bin(BinOp::Add, Box::new(addr), Box::new(scaled));
            }
        }
        let mut final_ty = elem_ty.clone();
        if let Some(fname) = field {
            match elem_ty {
                Type::Struct(sn) => {
                    let sl = self
                        .structs
                        .get(sn)
                        .ok_or_else(|| format!("unknown struct '{sn}'"))?
                        .clone();
                    let (_, fty, foff) = sl
                        .fields
                        .iter()
                        .find(|(n, _, _)| n == fname)
                        .ok_or_else(|| format!("struct '{sn}' has no field '{fname}'"))?;
                    if *foff != 0 {
                        addr = Expr::Bin(BinOp::Add, Box::new(addr), Box::new(Expr::Int(*foff as i64)));
                    }
                    final_ty = fty.clone();
                }
                _ => {
                    return Err(format!(
                        "slice '{slice_var}' elements are {:?}, not a struct (cannot access '.{fname}')",
                        elem_ty
                    ));
                }
            }
        }
        Ok((addr, final_ty))
    }

    /// Lower a slice argument (`&BUF`, `&mut BUF`, `&BUF[r]`, `&s[off]`, or slice var `s`)
    /// to `(byte_addr, elem_len, alias_key)`.
    fn desugar_slice_arg(
        &mut self,
        aexpr: &Expr,
        want_elem: &Type,
        want_mut: bool,
        callee_name: &str,
        env: &mut HashMap<String, Type>,
        lin: &mut LinState,
        out_stmts: &mut Vec<Stmt>,
    ) -> Result<(Expr, Expr, Option<SliceAliasKey>), String> {
        // Direct slice variable forwarding: `foo(s)`
        if let Expr::Var(nm) = aexpr {
            if let Some(ty) = env.get(nm).cloned() {
                match ty {
                    Type::Slice(et) => {
                        if want_mut {
                            return Err(format!(
                                "IMMUTABLE BORROW VIOLATION in '{callee_name}': cannot pass read-only slice '&[{nm}]' as '&mut [...]'"
                            ));
                        }
                        if *et != *want_elem {
                            return Err(format!(
                                "slice type mismatch in '{callee_name}': expected '&[{:?}]', got '&[{:?}]'",
                                want_elem, et
                            ));
                        }
                        let len_e = Expr::Var(format!("{nm}__len"));
                        let key = SliceAliasKey {
                            root: format!("slice:{nm}"),
                            range: None,
                            label: nm.clone(),
                        };
                        return Ok((Expr::Var(nm.clone()), len_e, Some(key)));
                    }
                    Type::SliceMut(et) => {
                        if *et != *want_elem {
                            return Err(format!(
                                "slice type mismatch in '{callee_name}': expected element {:?}, got {:?}",
                                want_elem, et
                            ));
                        }
                        let len_e = Expr::Var(format!("{nm}__len"));
                        let key = SliceAliasKey {
                            root: format!("slice:{nm}"),
                            range: None,
                            label: nm.clone(),
                        };
                        return Ok((Expr::Var(nm.clone()), len_e, Some(key)));
                    }
                    _ => {}
                }
            }
        }

        let inner = if want_mut {
            match aexpr {
                Expr::RefMut(x) => x.as_ref(),
                _ => {
                    return Err(format!(
                        "function '{callee_name}' expects '&mut [...]' slice argument"
                    ));
                }
            }
        } else {
            match aexpr {
                Expr::Ref(x) | Expr::RefMut(x) => x.as_ref(),
                _ => {
                    return Err(format!(
                        "function '{callee_name}' expects '&[...]' slice argument"
                    ));
                }
            }
        };

        // Case 1: Global buffer or sub-slice `&BUF`, `&BUF[row]`, `&mut BUF[r]`
        if let Some((bl, indices, field)) = self.is_buffer_root(inner) {
            if field.is_some() {
                return Err(format!(
                    "cannot take slice of struct field in call to '{callee_name}'"
                ));
            }
            if want_mut {
                self.check_buffer_writable(bl)?;
            }
            if bl.elem_ty != *want_elem {
                return Err(format!(
                    "slice type mismatch in '{callee_name}': buffer '{}' has elements {:?}, expected {:?}",
                    bl.name, bl.elem_ty, want_elem
                ));
            }
            let bl_c = bl.clone();
            let mut idx_owned: Vec<Expr> = indices.into_iter().cloned().collect();
            if idx_owned.len() > bl_c.dims.len() {
                return Err(format!(
                    "buffer '{}' has {} dimensions, indexed with {}",
                    bl_c.name,
                    bl_c.dims.len(),
                    idx_owned.len()
                ));
            }
            // Compute exact byte range for sound non-aliasing analysis
            let mut all_const = true;
            let mut const_vals = Vec::with_capacity(idx_owned.len());
            for (di, ie) in idx_owned.iter().enumerate() {
                if let Ok(cv) = eval_const(ie, &self.consts) {
                    if cv >= 0 && (cv as u64) < (bl_c.dims[di] as u64) {
                        const_vals.push(cv as u64);
                    } else {
                        all_const = false;
                        break;
                    }
                } else {
                    all_const = false;
                    break;
                }
            }
            let (range, label) = if idx_owned.is_empty() {
                (Some((0u64, bl_c.total_bytes as u64)), format!("buf:{}", bl_c.name))
            } else if all_const {
                let mut start = 0u64;
                let mut lbl = format!("buf:{}", bl_c.name);
                for (di, &cv) in const_vals.iter().enumerate() {
                    start += cv * (bl_c.strides[di] as u64);
                    lbl.push_str(&format!("[{cv}]"));
                }
                let byte_len = if const_vals.len() < bl_c.dims.len() {
                    bl_c.strides[const_vals.len() - 1] as u64
                } else {
                    let last_dim = bl_c.dims[bl_c.dims.len() - 1] as u64;
                    let last_c = *const_vals.last().unwrap();
                    (last_dim - last_c) * (bl_c.elem_size as u64)
                };
                (Some((start, start + byte_len)), lbl)
            } else {
                (None, format!("buf:{}[...]", bl_c.name))
            };
            let alias_key = SliceAliasKey {
                root: format!("buf:{}", bl_c.name),
                range,
                label,
            };

            // Compute slice element length for `--checked` mode without duplicating index side effects
            let len_expr = if idx_owned.is_empty() {
                Expr::Int((bl_c.total_bytes / bl_c.elem_size) as i64)
            } else if idx_owned.len() < bl_c.dims.len() {
                let sub_elems: u64 = bl_c.dims[idx_owned.len()..]
                    .iter()
                    .fold(1u64, |acc, &d| acc * (d as u64));
                Expr::Int(sub_elems as i64)
            } else {
                let last_dim = bl_c.dims[bl_c.dims.len() - 1] as i64;
                if let Some(&c_last) = const_vals.last().filter(|_| all_const) {
                    Expr::Int(last_dim - (c_last as i64))
                } else if self.bounds_checked {
                    let last_e = idx_owned.pop().unwrap();
                    let d_last = self.desugar_expr(&last_e, env, lin, out_stmts)?;
                    let lv = self.bind_i32_tmp(d_last, "slen_i", env, out_stmts);
                    idx_owned.push(lv.clone());
                    Expr::Bin(BinOp::Sub, Box::new(Expr::Int(last_dim)), Box::new(lv))
                } else {
                    Expr::Int(last_dim)
                }
            };
            let idx_refs: Vec<&Expr> = idx_owned.iter().collect();
            let (addr, _) = self.build_buffer_addr(&bl_c, &idx_refs, None, env, lin, out_stmts)?;
            return Ok((addr, len_expr, Some(alias_key)));
        }

        // Case 2: Existing slice or sub-slice `&s`, `&s[off]`, `&mut s[off]`
        if let Some((sv, et, is_mut, idx_opt, field)) = self.match_slice_root(inner, env, true) {
            if field.is_some() {
                return Err(format!(
                    "cannot take slice of struct field in call to '{callee_name}'"
                ));
            }
            if want_mut && !is_mut {
                return Err(format!(
                    "IMMUTABLE BORROW VIOLATION in '{callee_name}': cannot mutably reborrow read-only slice '{sv}'"
                ));
            }
            if et != *want_elem {
                return Err(format!(
                    "slice type mismatch in '{callee_name}': slice '{sv}' has elements {:?}, expected {:?}",
                    et, want_elem
                ));
            }
            let len_var = format!("{sv}__len");
            let (addr, len_expr) = if let Some(off_e) = idx_opt {
                let d_off = self.desugar_expr(off_e, env, lin, out_stmts)?;
                let ov = if self.bounds_checked {
                    self.bind_i32_tmp(d_off, "soff", env, out_stmts)
                } else {
                    d_off
                };
                let (addr, _) =
                    self.build_slice_addr(&sv, &et, Some(&ov), None, env, lin, out_stmts)?;
                let len_e = if self.bounds_checked && env.contains_key(&len_var) {
                    Expr::Bin(BinOp::Sub, Box::new(Expr::Var(len_var)), Box::new(ov))
                } else {
                    Expr::Int(0)
                };
                (addr, len_e)
            } else {
                let (addr, _) = self.build_slice_addr(&sv, &et, None, None, env, lin, out_stmts)?;
                let len_e = if self.bounds_checked && env.contains_key(&len_var) {
                    Expr::Var(len_var)
                } else {
                    Expr::Int(0)
                };
                (addr, len_e)
            };
            let key = SliceAliasKey {
                root: format!("slice:{sv}"),
                range: None,
                label: sv,
            };
            return Ok((addr, len_expr, Some(key)));
        }

        Err(format!(
            "slice argument to '{callee_name}' must reference a declared buffer or slice"
        ))
    }

    fn bind_i32_tmp(
        &mut self,
        e: Expr,
        prefix: &str,
        env: &mut HashMap<String, Type>,
        out_stmts: &mut Vec<Stmt>,
    ) -> Expr {
        if matches!(e, Expr::Var(_) | Expr::Int(_)) {
            return e;
        }
        let nm = self.fresh(prefix);
        out_stmts.push(Stmt::Let {
            name: nm.clone(),
            ty: Some(Type::I32),
            expr: e,
        });
        env.insert(nm.clone(), Type::I32);
        Expr::Var(nm)
    }

    fn emit_signed_div_const(
        &mut self,
        xv: Expr,
        d: i32,
        env: &mut HashMap<String, Type>,
        out_stmts: &mut Vec<Stmt>,
    ) -> Result<Expr, String> {
        if d == 0 {
            return Err("div_const/mod_const: division by zero constant is forbidden".into());
        }
        if d == 1 {
            return Ok(xv);
        }
        if d == -1 {
            return Ok(Expr::Bin(BinOp::Sub, Box::new(Expr::Int(0)), Box::new(xv)));
        }
        if d == i32::MIN {
            return Ok(Expr::Call(
                "select".into(),
                vec![
                    Expr::Bin(BinOp::Eq, Box::new(xv), Box::new(Expr::Int(i32::MIN as i64))),
                    Expr::Int(1),
                    Expr::Int(0),
                ],
            ));
        }
        let ad = d.unsigned_abs();
        if ad.is_power_of_two() {
            let k = ad.trailing_zeros() as i64;
            let bias = if k == 1 {
                Expr::Bin(BinOp::ShrU, Box::new(xv.clone()), Box::new(Expr::Int(31)))
            } else {
                Expr::Bin(
                    BinOp::ShrU,
                    Box::new(Expr::Bin(BinOp::ShrS, Box::new(xv.clone()), Box::new(Expr::Int(k - 1)))),
                    Box::new(Expr::Int(32 - k)),
                )
            };
            let q = Expr::Bin(
                BinOp::ShrS,
                Box::new(Expr::Bin(BinOp::Add, Box::new(xv), Box::new(bias))),
                Box::new(Expr::Int(k)),
            );
            return Ok(if d > 0 {
                q
            } else {
                Expr::Bin(BinOp::Sub, Box::new(Expr::Int(0)), Box::new(q))
            });
        }

        let (m, s) = magic_signed_i32(d);
        let mul_hi = Expr::Call(
            "i32".into(),
            vec![Expr::Bin(
                BinOp::ShrS,
                Box::new(Expr::Bin(
                    BinOp::Mul,
                    Box::new(Expr::Call("i64".into(), vec![xv.clone()])),
                    Box::new(Expr::Int(m as i64)),
                )),
                Box::new(Expr::Int(32)),
            )],
        );
        let mut q = if d > 0 && m < 0 {
            Expr::Bin(BinOp::Add, Box::new(mul_hi), Box::new(xv))
        } else if d < 0 && m > 0 {
            Expr::Bin(BinOp::Sub, Box::new(mul_hi), Box::new(xv))
        } else {
            mul_hi
        };
        if s > 0 {
            q = Expr::Bin(BinOp::ShrS, Box::new(q), Box::new(Expr::Int(s as i64)));
        }
        let qv = self.bind_i32_tmp(q, "divq", env, out_stmts);
        Ok(Expr::Bin(
            BinOp::Add,
            Box::new(qv.clone()),
            Box::new(Expr::Bin(BinOp::ShrU, Box::new(qv), Box::new(Expr::Int(31)))),
        ))
    }

    fn emit_unsigned_div_const(
        &mut self,
        xv: Expr,
        d: u32,
        env: &mut HashMap<String, Type>,
        out_stmts: &mut Vec<Stmt>,
    ) -> Result<Expr, String> {
        if d == 0 {
            return Err("div_u_const/mod_u_const: division by zero constant is forbidden".into());
        }
        if d == 1 {
            return Ok(xv);
        }
        if d.is_power_of_two() {
            let k = d.trailing_zeros() as i64;
            return Ok(Expr::Bin(BinOp::ShrU, Box::new(xv), Box::new(Expr::Int(k))));
        }
        let (m, add_ind, s) = magic_unsigned_u32(d);
        let prod = Expr::Bin(
            BinOp::Mul,
            Box::new(Expr::Call("u64".into(), vec![xv.clone()])),
            Box::new(Expr::Int(m as i64)),
        );
        if !add_ind {
            Ok(Expr::Call(
                "i32".into(),
                vec![Expr::Bin(
                    BinOp::ShrU,
                    Box::new(prod),
                    Box::new(Expr::Int((32 + s) as i64)),
                )],
            ))
        } else {
            let q = Expr::Call(
                "i32".into(),
                vec![Expr::Bin(BinOp::ShrU, Box::new(prod), Box::new(Expr::Int(32)))],
            );
            let qv = self.bind_i32_tmp(q, "udivq", env, out_stmts);
            let t = Expr::Bin(
                BinOp::Add,
                Box::new(Expr::Bin(
                    BinOp::ShrU,
                    Box::new(Expr::Bin(BinOp::Sub, Box::new(xv), Box::new(qv.clone()))),
                    Box::new(Expr::Int(1)),
                )),
                Box::new(qv),
            );
            if s > 1 {
                Ok(Expr::Bin(BinOp::ShrU, Box::new(t), Box::new(Expr::Int((s - 1) as i64))))
            } else {
                Ok(t)
            }
        }
    }

    fn desugar_const_div_intrinsic(
        &mut self,
        nm: &str,
        args: &[Expr],
        env: &mut HashMap<String, Type>,
        lin: &mut LinState,
        out_stmts: &mut Vec<Stmt>,
    ) -> Result<Expr, String> {
        if args.len() != 2 {
            return Err(format!("{nm} expects 2 arguments (value, compile-time constant divisor)"));
        }
        let d_i64 = eval_const(&args[1], &self.consts)
            .map_err(|e| format!("{nm}: second argument must be a compile-time constant ({e})"))?;
        let dx = self.desugar_expr(&args[0], env, lin, out_stmts)?;
        let xv = self.bind_i32_tmp(dx, "divx", env, out_stmts);

        match nm {
            "div_const" => {
                if d_i64 < i32::MIN as i64 || d_i64 > i32::MAX as i64 {
                    return Err(format!("div_const: divisor {d_i64} out of i32 range"));
                }
                self.emit_signed_div_const(xv, d_i64 as i32, env, out_stmts)
            }
            "mod_const" => {
                if d_i64 < i32::MIN as i64 || d_i64 > i32::MAX as i64 {
                    return Err(format!("mod_const: divisor {d_i64} out of i32 range"));
                }
                let d = d_i64 as i32;
                if d == 0 {
                    return Err("mod_const: division by zero constant is forbidden".into());
                }
                if d == 1 || d == -1 {
                    return Ok(Expr::Int(0));
                }
                let q = self.emit_signed_div_const(xv.clone(), d, env, out_stmts)?;
                let prod = if d > 0 && (d as u32).is_power_of_two() {
                    Expr::Bin(
                        BinOp::Shl,
                        Box::new(q),
                        Box::new(Expr::Int((d as u32).trailing_zeros() as i64)),
                    )
                } else {
                    Expr::Bin(BinOp::Mul, Box::new(q), Box::new(Expr::Int(d as i64)))
                };
                Ok(Expr::Bin(BinOp::Sub, Box::new(xv), Box::new(prod)))
            }
            "div_u_const" => {
                if d_i64 <= 0 || d_i64 > u32::MAX as i64 {
                    return Err(format!("div_u_const: divisor {d_i64} must be in 1..=4294967295"));
                }
                self.emit_unsigned_div_const(xv, d_i64 as u32, env, out_stmts)
            }
            "mod_u_const" => {
                if d_i64 <= 0 || d_i64 > u32::MAX as i64 {
                    return Err(format!("mod_u_const: divisor {d_i64} must be in 1..=4294967295"));
                }
                let d = d_i64 as u32;
                if d == 1 {
                    return Ok(Expr::Int(0));
                }
                if d.is_power_of_two() {
                    return Ok(Expr::Bin(
                        BinOp::And,
                        Box::new(xv),
                        Box::new(Expr::Int((d - 1) as i64)),
                    ));
                }
                let q = self.emit_unsigned_div_const(xv.clone(), d, env, out_stmts)?;
                let prod = Expr::Bin(BinOp::Mul, Box::new(q), Box::new(Expr::Int(d as i32 as i64)));
                Ok(Expr::Bin(BinOp::Sub, Box::new(xv), Box::new(prod)))
            }
            "div_exact_const" => {
                if d_i64 <= 0 || d_i64 > u32::MAX as i64 {
                    return Err(format!("div_exact_const: divisor {d_i64} must be in 1..=4294967295"));
                }
                let d = d_i64 as u32;
                let k = d.trailing_zeros();
                let d_odd = d >> k;
                let shifted = if k == 0 {
                    xv
                } else {
                    Expr::Bin(BinOp::ShrS, Box::new(xv), Box::new(Expr::Int(k as i64)))
                };
                if d_odd == 1 {
                    Ok(shifted)
                } else {
                    let inv = mod_inv_u32(d_odd) as i32 as i64;
                    Ok(Expr::Bin(BinOp::Mul, Box::new(shifted), Box::new(Expr::Int(inv))))
                }
            }
            "is_div_const" => {
                if d_i64 <= 0 || d_i64 > u32::MAX as i64 {
                    return Err(format!("is_div_const: divisor {d_i64} must be in 1..=4294967295"));
                }
                let d = d_i64 as u32;
                if d == 1 {
                    return Ok(Expr::Int(1));
                }
                if d.is_power_of_two() {
                    return Ok(Expr::Bin(
                        BinOp::Eq,
                        Box::new(Expr::Bin(
                            BinOp::And,
                            Box::new(xv),
                            Box::new(Expr::Int((d - 1) as i64)),
                        )),
                        Box::new(Expr::Int(0)),
                    ));
                }
                let k = d.trailing_zeros();
                let d_odd = d >> k;
                let inv = mod_inv_u32(d_odd) as i32 as i64;
                let max_q = (u32::MAX / d) as i32 as i64;
                let prod = Expr::Bin(BinOp::Mul, Box::new(xv), Box::new(Expr::Int(inv)));
                let rotated = if k == 0 {
                    prod
                } else {
                    let pv = self.bind_i32_tmp(prod, "divp", env, out_stmts);
                    Expr::Bin(
                        BinOp::Or,
                        Box::new(Expr::Bin(BinOp::ShrU, Box::new(pv.clone()), Box::new(Expr::Int(k as i64)))),
                        Box::new(Expr::Bin(BinOp::Shl, Box::new(pv), Box::new(Expr::Int((32 - k) as i64)))),
                    )
                };
                Ok(Expr::Call("le_u".into(), vec![rotated, Expr::Int(max_q)]))
            }
            _ => unreachable!(),
        }
    }

    fn build_buffer_addr(
        &mut self,
        bl: &BufferLayout,
        indices: &[&Expr],
        field: Option<&str>,
        env: &mut HashMap<String, Type>,
        lin: &mut LinState,
        out_stmts: &mut Vec<Stmt>,
    ) -> Result<(Expr, Type), String> {
        if indices.len() > bl.dims.len() {
            return Err(format!(
                "buffer '{}' has {} dimensions, indexed with {}",
                bl.name,
                bl.dims.len(),
                indices.len()
            ));
        }
        let mut const_off: u32 = bl.base;
        let mut dyn_terms: Vec<Expr> = Vec::new();
        for (i, idx_e) in indices.iter().enumerate() {
            let d_idx = self.desugar_expr(idx_e, env, lin, out_stmts)?;
            if let Expr::Int(c) = d_idx {
                if self.bounds_checked && (c < 0 || (c as u64) >= (bl.dims[i] as u64)) {
                    return Err(format!(
                        "BOUNDS ERROR: constant index {c} out of bounds for buffer '{}' dim {i} (len {})",
                        bl.name, bl.dims[i]
                    ));
                }
                if c >= 0 {
                    const_off = const_off.wrapping_add((c as u32).wrapping_mul(bl.strides[i]));
                    continue;
                }
            }
            let checked_idx = if self.bounds_checked {
                let iv = self.bind_i32_tmp(d_idx, "bidx", env, out_stmts);
                out_stmts.push(Stmt::If {
                    cond: Expr::Call("ge_u".into(), vec![iv.clone(), Expr::Int(bl.dims[i] as i64)]),
                    then_blk: Block {
                        stmts: vec![Stmt::ExprStmt(Expr::Call("trap".into(), vec![]))],
                        tail: None,
                    },
                    else_blk: None,
                });
                iv
            } else {
                d_idx
            };
            dyn_terms.push(scale_by_stride(checked_idx, bl.strides[i]));
        }
        let mut final_ty = bl.elem_ty.clone();
        if let Some(fname) = field {
            if indices.len() != bl.dims.len() {
                return Err(format!(
                    "cannot access field '.{fname}' on partially indexed buffer '{}'",
                    bl.name
                ));
            }
            match &bl.elem_ty {
                Type::Struct(sn) => {
                    let sl = self
                        .structs
                        .get(sn)
                        .ok_or_else(|| format!("unknown struct '{sn}'"))?
                        .clone();
                    let (_, fty, foff) = sl
                        .fields
                        .iter()
                        .find(|(n, _, _)| n == fname)
                        .ok_or_else(|| format!("struct '{sn}' has no field '{fname}'"))?;
                    const_off = const_off.wrapping_add(*foff);
                    final_ty = fty.clone();
                }
                _ => {
                    return Err(format!(
                        "buffer '{}' elements are {:?}, not a struct (cannot access '.{fname}')",
                        bl.name, bl.elem_ty
                    ));
                }
            }
        }
        let mut addr = Expr::Int(const_off as i64);
        for t in dyn_terms {
            addr = Expr::Bin(BinOp::Add, Box::new(addr), Box::new(t));
        }
        Ok((addr, final_ty))
    }

    fn expr_surface_ty(&self, e: &Expr, env: &HashMap<String, Type>) -> Option<Type> {
        match e {
            Expr::Int(v) => {
                if *v > i32::MAX as i64 || *v < i32::MIN as i64 {
                    Some(Type::I64)
                } else {
                    Some(Type::I32)
                }
            }
            Expr::Var(nm) => {
                if let Some(t) = env.get(nm) {
                    return Some(t.clone());
                }
                if let Some((t, _)) = self.consts.get(nm) {
                    return Some(t.clone());
                }
                None
            }
            Expr::Neg(x) => self.expr_surface_ty(x, env),
            Expr::Ref(x) => self.expr_surface_ty(x, env).map(|t| Type::Ref(Box::new(t))),
            Expr::RefMut(x) => self.expr_surface_ty(x, env).map(|t| Type::RefMut(Box::new(t))),
            Expr::StructLit(sn, _) => Some(Type::Struct(sn.clone())),
            Expr::Field(base, fname) => {
                if let Some((bl, _, Some(f))) = self.is_buffer_root(e) {
                    if let Type::Struct(sn) = &bl.elem_ty {
                        return self
                            .structs
                            .get(sn)
                            .and_then(|sl| sl.fields.iter().find(|(n, _, _)| n == f).map(|(_, t, _)| t.clone()));
                    }
                }
                if let Some((_, et, _, Some(_), Some(f))) = self.match_slice_root(e, env, false) {
                    if let Type::Struct(sn) = &et {
                        return self
                            .structs
                            .get(sn)
                            .and_then(|sl| sl.fields.iter().find(|(n, _, _)| n == f).map(|(_, t, _)| t.clone()));
                    }
                }
                let base_sn = match self.expr_surface_ty(base, env) {
                    Some(Type::Struct(sn)) => Some(sn),
                    Some(Type::Ref(inner)) | Some(Type::RefMut(inner)) => match *inner {
                        Type::Struct(sn) => Some(sn),
                        _ => None,
                    },
                    _ => None,
                };
                if let Some(sn) = base_sn {
                    return self
                        .structs
                        .get(&sn)
                        .and_then(|sl| sl.fields.iter().find(|(n, _, _)| n == fname).map(|(_, t, _)| t.clone()));
                }
                None
            }
            Expr::Index(_, _) => {
                if let Some((bl, _, None)) = self.is_buffer_root(e) {
                    return Some(bl.elem_ty.clone());
                }
                if let Some((_, et, _, Some(_), None)) = self.match_slice_root(e, env, false) {
                    return Some(et);
                }
                None
            }
            Expr::Call(nm, _) => match nm.as_str() {
                "i64" | "u64" | "load64" | "i64x2_extract" => Some(Type::I64),
                "i32" | "load32" | "load16u" | "load8u" | "addr_of" | "lt_u" | "le_u" | "gt_u" | "ge_u"
                | "div_const" | "mod_const" | "div_u_const" | "mod_u_const"
                | "div_exact_const" | "is_div_const"
                | "i32x4_extract" | "i32x4_bitmask" | "i8x16_bitmask" | "v128_any_true"
                | "i8x16_extract_s" | "i8x16_extract_u" | "i16x8_extract_s" | "i16x8_extract_u" => Some(Type::I32),
                "fix16" => Some(Type::Fix16),
                "lut16" => Some(Type::V128),
                n if n.starts_with("i8x16_")
                    || n.starts_with("i16x8_")
                    || n.starts_with("i32x4_")
                    || n.starts_with("u32x4_")
                    || n.starts_with("i64x2_")
                    || n.starts_with("v128_") =>
                {
                    Some(Type::V128)
                }
                _ => self.fn_ret_tys.get(nm).cloned(),
            },
            Expr::Bin(op, a, b) => match op {
                BinOp::Eq | BinOp::Ne | BinOp::LtS | BinOp::LeS | BinOp::GtS | BinOp::GeS
                | BinOp::LogAnd | BinOp::LogOr => Some(Type::I32),
                BinOp::Shl | BinOp::ShrS | BinOp::ShrU => self.expr_surface_ty(a, env),
                _ => {
                    let ta = self.expr_surface_ty(a, env);
                    let tb = self.expr_surface_ty(b, env);
                    if ta == Some(Type::I64) || tb == Some(Type::I64) {
                        Some(Type::I64)
                    } else if ta == Some(Type::Fix16) && tb == Some(Type::Fix16) {
                        Some(Type::Fix16)
                    } else {
                        ta.or(tb)
                    }
                }
            },
            Expr::IfExpr { then_blk, else_blk, .. } => then_blk
                .tail
                .as_ref()
                .and_then(|t| self.expr_surface_ty(t, env))
                .or_else(|| {
                    else_blk
                        .tail
                        .as_ref()
                        .and_then(|t| self.expr_surface_ty(t, env))
                }),
            Expr::EnumLit(_, _, _) | Expr::Match { .. } => None,
        }
    }

    /// Evaluates a struct-typed expression into field_name -> scalar core Expr (moving linear vars!)
    fn desugar_struct_expr(
        &mut self,
        e: &Expr,
        struct_name: &str,
        env: &mut HashMap<String, Type>,
        lin: &mut LinState,
        out_stmts: &mut Vec<Stmt>,
    ) -> Result<Vec<(String, Type, Expr)>, String> {
        let sl = self
            .structs
            .get(struct_name)
            .ok_or_else(|| format!("unknown struct '{struct_name}'"))?
            .clone();
        match e {
            Expr::StructLit(sn, field_inits) => {
                if sn != struct_name {
                    return Err(format!("expected struct '{struct_name}', got '{sn}'"));
                }
                let mut map: HashMap<&str, &Expr> = HashMap::new();
                for (k, v) in field_inits {
                    map.insert(k.as_str(), v);
                }
                let mut res = Vec::new();
                for (fname, fty, _) in &sl.fields {
                    let fe = map
                        .get(fname.as_str())
                        .ok_or_else(|| format!("missing field '{fname}' in struct '{sn}'"))?;
                    let de = self.desugar_expr(fe, env, lin, out_stmts)?;
                    res.push((fname.clone(), fty.clone(), de));
                }
                Ok(res)
            }
            Expr::Var(vname) => {
                // Moving a linear/affine variable by value consumes it.
                lin.consume(vname)?;
                let mut res = Vec::new();
                for (fname, fty, _) in &sl.fields {
                    res.push((fname.clone(), fty.clone(), Expr::Var(format!("{vname}__{fname}"))));
                }
                Ok(res)
            }
            Expr::Index(_, _) => {
                let base_addr = if let Some((bl, indices, field)) = self.is_buffer_root(e) {
                    if field.is_some() {
                        return Err("nested struct-in-struct buffer field not supported yet".into());
                    }
                    let bl_clone = bl.clone();
                    let idx_owned: Vec<Expr> = indices.into_iter().cloned().collect();
                    let idx_refs: Vec<&Expr> = idx_owned.iter().collect();
                    let (addr, _) =
                        self.build_buffer_addr(&bl_clone, &idx_refs, None, env, lin, out_stmts)?;
                    addr
                } else if let Some((sv, et, _, Some(idx_e), field)) =
                    self.match_slice_root(e, env, false)
                {
                    if field.is_some() {
                        return Err("nested struct-in-struct slice field not supported yet".into());
                    }
                    let idx_owned = idx_e.clone();
                    let (addr, _) = self.build_slice_addr(
                        &sv,
                        &et,
                        Some(&idx_owned),
                        None,
                        env,
                        lin,
                        out_stmts,
                    )?;
                    addr
                } else {
                    return Err("struct index expression must refer to a buffer or slice".into());
                };
                let base_tmp = self.fresh("baddr");
                out_stmts.push(Stmt::Let {
                    name: base_tmp.clone(),
                    ty: Some(Type::I32),
                    expr: base_addr,
                });
                env.insert(base_tmp.clone(), Type::I32);
                let mut res = Vec::new();
                for (fname, fty, foff) in &sl.fields {
                    let faddr = if *foff == 0 {
                        Expr::Var(base_tmp.clone())
                    } else {
                        Expr::Bin(
                            BinOp::Add,
                            Box::new(Expr::Var(base_tmp.clone())),
                            Box::new(Expr::Int(*foff as i64)),
                        )
                    };
                    res.push((fname.clone(), fty.clone(), load_call_for(fty, faddr)?));
                }
                Ok(res)
            }
            Expr::IfExpr { cond, then_blk, else_blk } => {
                let dc = self.desugar_expr(cond, env, lin, out_stmts)?;
                let tmp_prefix = self.fresh("ifres");
                let mut res = Vec::with_capacity(sl.fields.len());
                for (fname, fty, _) in &sl.fields {
                    let tname = format!("{tmp_prefix}__{fname}");
                    out_stmts.push(Stmt::Let {
                        name: tname.clone(),
                        ty: Some(core_ty(fty)),
                        expr: zero_expr_for_ty(fty),
                    });
                    env.insert(tname.clone(), fty.clone());
                    res.push((fname.clone(), fty.clone(), Expr::Var(tname)));
                }

                // Desugar `then` branch
                let mut env_t = env.clone();
                let mut lin_t = lin.clone();
                let mut owned_t = Vec::new();
                let mut stmts_t = Vec::new();
                for st in &then_blk.stmts {
                    self.desugar_stmt(st, &mut env_t, &mut lin_t, &mut owned_t, &mut stmts_t)?;
                }
                let then_tail = then_blk.tail.as_ref().ok_or_else(|| {
                    format!("if-expression returning '{struct_name}' requires a tail expression in then branch")
                })?;
                let then_fields =
                    self.desugar_struct_expr(then_tail, struct_name, &mut env_t, &mut lin_t, &mut stmts_t)?;
                for (fnm, _, fexpr) in then_fields {
                    stmts_t.push(Stmt::Assign {
                        name: format!("{tmp_prefix}__{fnm}"),
                        expr: fexpr,
                    });
                }
                lin_t.check_no_leaked_linear(&owned_t, &self.cur_fn_name)?;

                // Desugar `else` branch
                let mut env_e = env.clone();
                let mut lin_e = lin.clone();
                let mut owned_e = Vec::new();
                let mut stmts_e = Vec::new();
                for st in &else_blk.stmts {
                    self.desugar_stmt(st, &mut env_e, &mut lin_e, &mut owned_e, &mut stmts_e)?;
                }
                let else_tail = else_blk.tail.as_ref().ok_or_else(|| {
                    format!("if-expression returning '{struct_name}' requires a tail expression in else branch")
                })?;
                let else_fields =
                    self.desugar_struct_expr(else_tail, struct_name, &mut env_e, &mut lin_e, &mut stmts_e)?;
                for (fnm, _, fexpr) in else_fields {
                    stmts_e.push(Stmt::Assign {
                        name: format!("{tmp_prefix}__{fnm}"),
                        expr: fexpr,
                    });
                }
                lin_e.check_no_leaked_linear(&owned_e, &self.cur_fn_name)?;

                // Branches must agree on consumption of outer linear values
                for (v, (sn, own, at)) in &lin_t.resources {
                    if *own == Ownership::Linear {
                        if let Some((_, _, ae)) = lin_e.resources.get(v) {
                            if at != ae {
                                return Err(format!(
                                    "LINEAR BRANCH MISMATCH: linear value '{v}' ({sn}) consumed in only one branch of `if`"
                                ));
                            }
                        }
                    }
                }
                *lin = lin_t;

                out_stmts.push(Stmt::If {
                    cond: dc,
                    then_blk: Block { stmts: stmts_t, tail: None },
                    else_blk: Some(Block { stmts: stmts_e, tail: None }),
                });
                Ok(res)
            }
            Expr::Call(fname, args) => {
                let fdef = self
                    .orig_fns
                    .get(fname)
                    .ok_or_else(|| format!("unknown struct-returning function '{fname}'"))?
                    .clone();
                if !fdef.inline_hint {
                    return Err(format!(
                        "struct-returning function '{fname}' must be marked `inline fn` in imperative mode"
                    ));
                }
                self.expand_inline_call_struct(&fdef, args, struct_name, env, lin, out_stmts)
            }
            _ => Err(format!("unsupported struct expression for '{struct_name}'")),
        }
    }

    fn bind_inline_params(
        &mut self,
        fdef: &FnDef,
        args: &[Expr],
        caller_env: &mut HashMap<String, Type>,
        caller_lin: &mut LinState,
        out_stmts: &mut Vec<Stmt>,
    ) -> Result<(String, HashMap<String, Type>, LinState, HashMap<String, String>, Vec<String>), String> {
        if args.len() != fdef.params.len() {
            return Err(format!(
                "function '{}' expects {} args, got {}",
                fdef.name,
                fdef.params.len(),
                args.len()
            ));
        }

        // Non-aliasing check across all `&mut` and `&` arguments in this call.
        let mut mut_borrows: HashSet<String> = HashSet::new();
        let mut imm_borrows: HashSet<String> = HashSet::new();
        for ((_, pty), aexpr) in fdef.params.iter().zip(args.iter()) {
            match pty {
                Type::RefMut(_) => {
                    if let Expr::RefMut(inner) = aexpr {
                        if let Expr::Var(v) = inner.as_ref() {
                            caller_lin.check_alive(v)?;
                            if caller_lin.readonly_vars.contains(v) {
                                return Err(format!(
                                    "IMMUTABLE BORROW VIOLATION: cannot pass read-only '&{v}' as '&mut' to '{}'",
                                    fdef.name
                                ));
                            }
                            if !mut_borrows.insert(v.clone()) {
                                return Err(format!(
                                    "BORROW ALIASING VIOLATION in '{}': '&mut {v}' borrowed mutably more than once",
                                    fdef.name
                                ));
                            }
                        } else {
                            return Err(format!("'&mut' argument to '{}' must be a variable", fdef.name));
                        }
                    } else {
                        return Err(format!("function '{}' expects '&mut' mutable borrow argument", fdef.name));
                    }
                }
                Type::Ref(_) => {
                    if let Expr::Ref(inner) = aexpr {
                        if let Expr::Var(v) = inner.as_ref() {
                            caller_lin.check_alive(v)?;
                            imm_borrows.insert(v.clone());
                        } else {
                            return Err(format!("'&' borrow argument to '{}' must be a variable", fdef.name));
                        }
                    } else {
                        return Err(format!("function '{}' expects '&' shared borrow argument", fdef.name));
                    }
                }
                _ => {}
            }
        }
        for v in &mut_borrows {
            if imm_borrows.contains(v) {
                return Err(format!(
                    "BORROW ALIASING VIOLATION in '{}': '{v}' borrowed simultaneously as '&{v}' and '&mut {v}'",
                    fdef.name
                ));
            }
        }

        let tag = self.fresh(&fdef.name);
        let mut sub_env = HashMap::new();
        let mut sub_lin = LinState::default();
        let mut rename: HashMap<String, String> = HashMap::new();
        let mut owned_param_vars: Vec<String> = Vec::new();
        let mut slice_mut_keys: Vec<SliceAliasKey> = Vec::new();
        let mut slice_imm_keys: Vec<SliceAliasKey> = Vec::new();

        for ((pname, pty), aexpr) in fdef.params.iter().zip(args.iter()) {
            match pty {
                Type::RefMut(inner) => {
                    let target_var = match aexpr {
                        Expr::RefMut(v) => match v.as_ref() {
                            Expr::Var(nm) => nm.clone(),
                            _ => unreachable!(),
                        },
                        _ => unreachable!(),
                    };
                    // Direct in-place alias to caller's scalarized registers (zero copies).
                    rename.insert(pname.clone(), target_var.clone());
                    sub_env.insert(target_var.clone(), (**inner).clone());
                    if let Type::Struct(sn) = inner.as_ref() {
                        let sl = self
                            .structs
                            .get(sn)
                            .ok_or_else(|| format!("unknown struct '{sn}'"))?
                            .clone();
                        for (fnm, fty, _) in &sl.fields {
                            sub_env.insert(format!("{target_var}__{fnm}"), fty.clone());
                        }
                    }
                }
                Type::Ref(inner) => {
                    let target_var = match aexpr {
                        Expr::Ref(v) => match v.as_ref() {
                            Expr::Var(nm) => nm.clone(),
                            _ => unreachable!(),
                        },
                        _ => unreachable!(),
                    };
                    rename.insert(pname.clone(), target_var.clone());
                    sub_env.insert(target_var.clone(), (**inner).clone());
                    sub_lin.readonly_vars.insert(target_var.clone());
                    if let Type::Struct(sn) = inner.as_ref() {
                        let sl = self
                            .structs
                            .get(sn)
                            .ok_or_else(|| format!("unknown struct '{sn}'"))?
                            .clone();
                        for (fnm, fty, _) in &sl.fields {
                            sub_env.insert(format!("{target_var}__{fnm}"), fty.clone());
                        }
                    }
                }
                Type::Slice(et) | Type::SliceMut(et) => {
                    let want_mut = matches!(pty, Type::SliceMut(_));
                    let (addr, len_expr, alias_key) = self.desugar_slice_arg(
                        aexpr,
                        et,
                        want_mut,
                        &fdef.name,
                        caller_env,
                        caller_lin,
                        out_stmts,
                    )?;
                    if let Some(k) = alias_key {
                        if want_mut {
                            slice_mut_keys.push(k);
                        } else {
                            slice_imm_keys.push(k);
                        }
                    }
                    let mapped = format!("{tag}__{pname}");
                    rename.insert(pname.clone(), mapped.clone());
                    out_stmts.push(Stmt::Let {
                        name: mapped.clone(),
                        ty: Some(Type::I32),
                        expr: addr,
                    });
                    sub_env.insert(mapped.clone(), pty.clone());
                    if self.bounds_checked {
                        let mapped_len = format!("{mapped}__len");
                        out_stmts.push(Stmt::Let {
                            name: mapped_len.clone(),
                            ty: Some(Type::I32),
                            expr: len_expr,
                        });
                        sub_env.insert(mapped_len, Type::I32);
                    }
                }
                Type::Struct(sn) => {
                    let mapped = format!("{tag}__{pname}");
                    rename.insert(pname.clone(), mapped.clone());
                    let fields = self.desugar_struct_expr(aexpr, sn, caller_env, caller_lin, out_stmts)?;
                    sub_env.insert(mapped.clone(), pty.clone());
                    // Unless this is a `@consume` fn (which destructures linear params), track linearity.
                    if fdef.kind != FnKind::Consume {
                        let own = self.struct_ownership(sn);
                        sub_lin.register(&mapped, sn, own);
                        if own == Ownership::Linear {
                            owned_param_vars.push(mapped.clone());
                        }
                    }
                    for (fnm, fty, fexpr) in fields {
                        let sname = format!("{mapped}__{fnm}");
                        out_stmts.push(Stmt::Let {
                            name: sname.clone(),
                            ty: Some(core_ty(&fty)),
                            expr: fexpr,
                        });
                        sub_env.insert(sname, fty);
                    }
                }
                _ => {
                    let mapped = format!("{tag}__{pname}");
                    rename.insert(pname.clone(), mapped.clone());
                    let de = self.desugar_expr(aexpr, caller_env, caller_lin, out_stmts)?;
                    out_stmts.push(Stmt::Let {
                        name: mapped.clone(),
                        ty: Some(core_ty(pty)),
                        expr: de,
                    });
                    sub_env.insert(mapped, pty.clone());
                }
            }
        }

        check_slice_aliasing(&fdef.name, &slice_mut_keys, &slice_imm_keys)?;

        Ok((tag, sub_env, sub_lin, rename, owned_param_vars))
    }

    fn expand_inline_call_struct(
        &mut self,
        fdef: &FnDef,
        args: &[Expr],
        ret_struct: &str,
        caller_env: &mut HashMap<String, Type>,
        caller_lin: &mut LinState,
        out_stmts: &mut Vec<Stmt>,
    ) -> Result<Vec<(String, Type, Expr)>, String> {
        let (tag, mut sub_env, mut sub_lin, rename, owned_params) =
            self.bind_inline_params(fdef, args, caller_env, caller_lin, out_stmts)?;
        let saved_name = std::mem::replace(&mut self.cur_fn_name, fdef.name.clone());
        let saved_kind = std::mem::replace(&mut self.cur_fn_kind, fdef.kind);

        let renamed_body = rename_block(&fdef.body, &rename, &tag);
        let mut owned_locals = owned_params;
        for st in &renamed_body.stmts {
            self.desugar_stmt(st, &mut sub_env, &mut sub_lin, &mut owned_locals, out_stmts)?;
        }
        let tail = renamed_body
            .tail
            .as_ref()
            .ok_or_else(|| format!("inline struct fn '{}' must end with a tail expression", fdef.name))?;
        let res = self.desugar_struct_expr(tail, ret_struct, &mut sub_env, &mut sub_lin, out_stmts)?;
        sub_lin.check_no_leaked_linear(&owned_locals, &fdef.name)?;

        self.cur_fn_name = saved_name;
        self.cur_fn_kind = saved_kind;
        Ok(res)
    }

    fn expand_inline_call_scalar_or_void(
        &mut self,
        fdef: &FnDef,
        args: &[Expr],
        caller_env: &mut HashMap<String, Type>,
        caller_lin: &mut LinState,
        out_stmts: &mut Vec<Stmt>,
    ) -> Result<Option<Expr>, String> {
        let (tag, mut sub_env, mut sub_lin, rename, owned_params) =
            self.bind_inline_params(fdef, args, caller_env, caller_lin, out_stmts)?;
        let saved_name = std::mem::replace(&mut self.cur_fn_name, fdef.name.clone());
        let saved_kind = std::mem::replace(&mut self.cur_fn_kind, fdef.kind);

        let renamed_body = rename_block(&fdef.body, &rename, &tag);
        let mut owned_locals = owned_params;
        for st in &renamed_body.stmts {
            self.desugar_stmt(st, &mut sub_env, &mut sub_lin, &mut owned_locals, out_stmts)?;
        }
        let res = match &renamed_body.tail {
            Some(tail) => Some(self.desugar_expr(tail, &mut sub_env, &mut sub_lin, out_stmts)?),
            None => None,
        };
        sub_lin.check_no_leaked_linear(&owned_locals, &fdef.name)?;

        self.cur_fn_name = saved_name;
        self.cur_fn_kind = saved_kind;
        Ok(res)
    }

    fn desugar_expr(
        &mut self,
        e: &Expr,
        env: &mut HashMap<String, Type>,
        lin: &mut LinState,
        out_stmts: &mut Vec<Stmt>,
    ) -> Result<Expr, String> {
        match e {
            Expr::Int(v) => Ok(Expr::Int(*v)),
            Expr::Var(nm) => {
                if let Some((_, val)) = self.consts.get(nm) {
                    return Ok(Expr::Int(*val));
                }
                lin.check_alive(nm)?;
                Ok(Expr::Var(nm.clone()))
            }
            Expr::Neg(x) => Ok(Expr::Neg(Box::new(self.desugar_expr(x, env, lin, out_stmts)?))),
            Expr::Ref(_) | Expr::RefMut(_) => {
                Err("reference '&'/'&mut' is only valid as a direct borrow function argument".into())
            }
            Expr::Bin(op, a, b) => {
                if matches!(op, BinOp::LogAnd | BinOp::LogOr) {
                    let da = self.desugar_expr(a, env, lin, out_stmts)?;
                    let mut lin_b = lin.clone();
                    let mut b_stmts = Vec::new();
                    let db = self.desugar_expr(b, env, &mut lin_b, &mut b_stmts)?;
                    for (v, (sn, own, a0)) in &lin.resources {
                        if *own == Ownership::Linear && *a0 {
                            if let Some((_, _, a1)) = lin_b.resources.get(v) {
                                if !*a1 {
                                    return Err(format!(
                                        "LINEAR BRANCH MISMATCH: linear value '{v}' ({sn}) consumed on RHS of short-circuit `{:?}`",
                                        op
                                    ));
                                }
                            }
                        }
                    }
                    for (v, (_, own, a0)) in lin.resources.iter_mut() {
                        if *own == Ownership::Affine && *a0 {
                            if let Some((_, _, a1)) = lin_b.resources.get(v) {
                                if !*a1 {
                                    *a0 = false;
                                }
                            }
                        }
                    }
                    if b_stmts.is_empty() {
                        return Ok(Expr::Bin(*op, Box::new(da), Box::new(db)));
                    }
                    let db_bool = Expr::Bin(BinOp::Ne, Box::new(db), Box::new(Expr::Int(0)));
                    return Ok(match op {
                        BinOp::LogAnd => Expr::IfExpr {
                            cond: Box::new(da),
                            then_blk: Block {
                                stmts: b_stmts,
                                tail: Some(Box::new(db_bool)),
                            },
                            else_blk: Block {
                                stmts: vec![],
                                tail: Some(Box::new(Expr::Int(0))),
                            },
                        },
                        BinOp::LogOr => Expr::IfExpr {
                            cond: Box::new(da),
                            then_blk: Block {
                                stmts: vec![],
                                tail: Some(Box::new(Expr::Int(1))),
                            },
                            else_blk: Block {
                                stmts: b_stmts,
                                tail: Some(Box::new(db_bool)),
                            },
                        },
                        _ => unreachable!(),
                    });
                }
                let ta = self.expr_surface_ty(a, env);
                let tb = self.expr_surface_ty(b, env);
                let da = self.desugar_expr(a, env, lin, out_stmts)?;
                let db = self.desugar_expr(b, env, lin, out_stmts)?;

                // Compile-time shift-width safety check!
                if matches!(op, BinOp::Shl | BinOp::ShrS | BinOp::ShrU) {
                    if let Expr::Int(k) = db {
                        let is64 = ta == Some(Type::I64);
                        let limit = if is64 { 64 } else { 32 };
                        if k < 0 || k >= limit {
                            return Err(format!(
                                "WIDTH SAFETY ERROR: shift amount {k} is out of range 0..{} for {} (use i64(...) or a 64-bit literal!)",
                                limit - 1,
                                if is64 { "i64" } else { "i32" }
                            ));
                        }
                    }
                }

                // Auto-widening `fix16` multiplication: `a * b` -> `i32((i64(a) * i64(b)) >> 16)`
                if *op == BinOp::Mul && ta == Some(Type::Fix16) && tb == Some(Type::Fix16) {
                    let prod = Expr::Bin(
                        BinOp::Mul,
                        Box::new(Expr::Call("i64".into(), vec![da])),
                        Box::new(Expr::Call("i64".into(), vec![db])),
                    );
                    let shifted = Expr::Bin(BinOp::ShrS, Box::new(prod), Box::new(Expr::Int(16)));
                    return Ok(Expr::Call("i32".into(), vec![shifted]));
                }

                Ok(Expr::Bin(*op, Box::new(da), Box::new(db)))
            }
            Expr::Field(base, fname) => {
                if let Some((bl, indices, Some(f))) = self.is_buffer_root(e) {
                    let bl_c = bl.clone();
                    let idx_owned: Vec<Expr> = indices.into_iter().cloned().collect();
                    let idx_refs: Vec<&Expr> = idx_owned.iter().collect();
                    let fname_s = f.to_string();
                    let (addr, fty) = self.build_buffer_addr(&bl_c, &idx_refs, Some(&fname_s), env, lin, out_stmts)?;
                    return load_call_for(&fty, addr);
                }
                if let Some((sv, et, _, Some(idx_e), Some(f))) = self.match_slice_root(e, env, false) {
                    let idx_owned = idx_e.clone();
                    let fname_s = f.to_string();
                    let (addr, fty) = self.build_slice_addr(
                        &sv,
                        &et,
                        Some(&idx_owned),
                        Some(&fname_s),
                        env,
                        lin,
                        out_stmts,
                    )?;
                    return load_call_for(&fty, addr);
                }
                if let Expr::Var(vname) = base.as_ref() {
                    if matches!(env.get(vname), Some(Type::Struct(_))) {
                        lin.check_alive(vname)?;
                        return Ok(Expr::Var(format!("{vname}__{fname}")));
                    }
                }
                if let Some(Type::Struct(sn)) = self.expr_surface_ty(base, env) {
                    let fields = self.desugar_struct_expr(base, &sn, env, lin, out_stmts)?;
                    for (fnm, _, fexpr) in fields {
                        if fnm == *fname {
                            return Ok(fexpr);
                        }
                    }
                    return Err(format!("struct '{sn}' has no field '{fname}'"));
                }
                Err(format!("cannot access field '.{fname}' on non-struct expression"))
            }
            Expr::Index(_, _) => {
                if let Some((bl, indices, field)) = self.is_buffer_root(e) {
                    let bl_c = bl.clone();
                    let idx_owned: Vec<Expr> = indices.into_iter().cloned().collect();
                    let idx_refs: Vec<&Expr> = idx_owned.iter().collect();
                    let field_s = field.map(str::to_string);
                    let (addr, ety) = self.build_buffer_addr(&bl_c, &idx_refs, field_s.as_deref(), env, lin, out_stmts)?;
                    return load_call_for(&ety, addr);
                }
                if let Some((sv, et, _, Some(idx_e), field)) = self.match_slice_root(e, env, false) {
                    let idx_owned = idx_e.clone();
                    let field_s = field.map(str::to_string);
                    let (addr, ety) = self.build_slice_addr(
                        &sv,
                        &et,
                        Some(&idx_owned),
                        field_s.as_deref(),
                        env,
                        lin,
                        out_stmts,
                    )?;
                    return load_call_for(&ety, addr);
                }
                Err("index expression '[...]' must refer to a declared buffer or slice".into())
            }
            Expr::Call(nm, args) => {
                if nm == "addr_of" {
                    if args.len() != 1 {
                        return Err("addr_of expects 1 argument (buffer, slice, or element)".into());
                    }
                    if let Some((bl, indices, field)) = self.is_buffer_root(&args[0]) {
                        let bl_c = bl.clone();
                        let idx_owned: Vec<Expr> = indices.into_iter().cloned().collect();
                        let idx_refs: Vec<&Expr> = idx_owned.iter().collect();
                        let field_s = field.map(str::to_string);
                        let (addr, _) = self.build_buffer_addr(&bl_c, &idx_refs, field_s.as_deref(), env, lin, out_stmts)?;
                        return Ok(addr);
                    }
                    if let Some((sv, et, _, idx_opt, field)) = self.match_slice_root(&args[0], env, true) {
                        let idx_owned = idx_opt.cloned();
                        let field_s = field.map(str::to_string);
                        let (addr, _) = self.build_slice_addr(
                            &sv,
                            &et,
                            idx_owned.as_ref(),
                            field_s.as_deref(),
                            env,
                            lin,
                            out_stmts,
                        )?;
                        return Ok(addr);
                    }
                    return Err("addr_of argument must be a declared buffer, slice, or element".into());
                }
                if nm == "fix16" || nm == "as_i32" {
                    if args.len() != 1 {
                        return Err(format!("{nm} expects 1 argument"));
                    }
                    return self.desugar_expr(&args[0], env, lin, out_stmts);
                }
                if matches!(
                    nm.as_str(),
                    "div_const"
                        | "mod_const"
                        | "div_u_const"
                        | "mod_u_const"
                        | "div_exact_const"
                        | "is_div_const"
                ) {
                    return self.desugar_const_div_intrinsic(nm, args, env, lin, out_stmts);
                }
                // Check inline fn with struct, &/&mut, or slice params
                if let Some(fdef) = self.orig_fns.get(nm).cloned() {
                    let needs_inline_expand = fdef.params.iter().any(|(_, t)| {
                        matches!(
                            t,
                            Type::Struct(_) | Type::Ref(_) | Type::RefMut(_) | Type::Slice(_) | Type::SliceMut(_)
                        )
                    });
                    if fdef.inline_hint && needs_inline_expand {
                        if let Some(res) = self.expand_inline_call_scalar_or_void(&fdef, args, env, lin, out_stmts)? {
                            return Ok(res);
                        }
                        return Err(format!("void inline fn '{nm}' used in value expression"));
                    }
                }
                // Check non-inline fn with flattened struct or slice params
                if let Some(pshape) = self.fn_param_shapes.get(nm).cloned() {
                    if pshape
                        .iter()
                        .any(|(_, t)| matches!(t, Type::Struct(_) | Type::Slice(_) | Type::SliceMut(_)))
                    {
                        if args.len() != pshape.len() {
                            return Err(format!("function '{nm}' expects {} args, got {}", pshape.len(), args.len()));
                        }
                        let mut flat_args = Vec::new();
                        let mut slice_mut_keys: Vec<SliceAliasKey> = Vec::new();
                        let mut slice_imm_keys: Vec<SliceAliasKey> = Vec::new();
                        for ((_, pty), aexpr) in pshape.iter().zip(args.iter()) {
                            match pty {
                                Type::Struct(sn) => {
                                    let fields = self.desugar_struct_expr(aexpr, sn, env, lin, out_stmts)?;
                                    for (_, _, fexpr) in fields {
                                        flat_args.push(fexpr);
                                    }
                                }
                                Type::Slice(et) | Type::SliceMut(et) => {
                                    let want_mut = matches!(pty, Type::SliceMut(_));
                                    let (addr, len_expr, alias_key) = self.desugar_slice_arg(
                                        aexpr,
                                        et,
                                        want_mut,
                                        nm,
                                        env,
                                        lin,
                                        out_stmts,
                                    )?;
                                    if let Some(k) = alias_key {
                                        if want_mut {
                                            slice_mut_keys.push(k);
                                        } else {
                                            slice_imm_keys.push(k);
                                        }
                                    }
                                    flat_args.push(addr);
                                    if self.bounds_checked {
                                        flat_args.push(len_expr);
                                    }
                                }
                                _ => {
                                    flat_args.push(self.desugar_expr(aexpr, env, lin, out_stmts)?);
                                }
                            }
                        }
                        check_slice_aliasing(nm, &slice_mut_keys, &slice_imm_keys)?;
                        return Ok(Expr::Call(nm.clone(), flat_args));
                    }
                }
                let mut dargs = Vec::with_capacity(args.len());
                for a in args {
                    dargs.push(self.desugar_expr(a, env, lin, out_stmts)?);
                }
                Ok(Expr::Call(nm.clone(), dargs))
            }
            Expr::IfExpr { cond, then_blk, else_blk } => {
                let dc = self.desugar_expr(cond, env, lin, out_stmts)?;
                let mut lin_t = lin.clone();
                let mut lin_e = lin.clone();
                let dt = self.desugar_block(then_blk, env, &mut lin_t)?;
                let de = self.desugar_block(else_blk, env, &mut lin_e)?;
                // Merge branches: linear values must agree; affine values consumed in either branch become consumed.
                for (v, (sn, own, at)) in lin_t.resources.iter_mut() {
                    if let Some((_, _, ae)) = lin_e.resources.get(v) {
                        if *own == Ownership::Linear && *at != *ae {
                            return Err(format!(
                                "LINEAR BRANCH MISMATCH: linear value '{v}' ({sn}) consumed in only one branch of `if` expression"
                            ));
                        }
                        if *own == Ownership::Affine && !*ae {
                            *at = false;
                        }
                    }
                }
                *lin = lin_t;
                Ok(Expr::IfExpr {
                    cond: Box::new(dc),
                    then_blk: dt,
                    else_blk: de,
                })
            }
            Expr::StructLit(sn, _) => {
                Err(format!("struct literal '{sn}' cannot be used in scalar expression context"))
            }
            Expr::EnumLit(_, _, _) | Expr::Match { .. } => {
                Err("enum/match not lowered before desugar".into())
            }
        }
    }

    fn desugar_stmt(
        &mut self,
        st: &Stmt,
        env: &mut HashMap<String, Type>,
        lin: &mut LinState,
        owned_locals: &mut Vec<String>,
        out: &mut Vec<Stmt>,
    ) -> Result<(), String> {
        match st {
            Stmt::Let { name, ty, expr } => {
                let eff_ty = ty.clone().or_else(|| self.expr_surface_ty(expr, env));
                if let Some(Type::Struct(sn)) = eff_ty {
                    let fields = self.desugar_struct_expr(expr, &sn, env, lin, out)?;
                    env.insert(name.clone(), Type::Struct(sn.clone()));
                    let own = self.struct_ownership(&sn);
                    lin.register(name, &sn, own);
                    if own == Ownership::Linear {
                        owned_locals.push(name.clone());
                    }
                    for (fnm, fty, fexpr) in fields {
                        let sname = format!("{name}__{fnm}");
                        out.push(Stmt::Let {
                            name: sname.clone(),
                            ty: Some(core_ty(&fty)),
                            expr: fexpr,
                        });
                        env.insert(sname, fty);
                    }
                    return Ok(());
                }
                let de = self.desugar_expr(expr, env, lin, out)?;
                let core_t = ty.as_ref().map(core_ty);
                if let Some(t) = eff_ty {
                    env.insert(name.clone(), t);
                }
                out.push(Stmt::Let {
                    name: name.clone(),
                    ty: core_t,
                    expr: de,
                });
                Ok(())
            }
            Stmt::Assign { name, expr } => {
                if lin.readonly_vars.contains(name) {
                    return Err(format!("IMMUTABLE BORROW VIOLATION: cannot mutate read-only '&{name}'"));
                }
                if let Some(Type::Struct(sn)) = env.get(name).cloned() {
                    if let Some((_, Ownership::Linear, true)) = lin.resources.get(name) {
                        return Err(format!(
                            "LINEAR OVERWRITE VIOLATION: cannot overwrite live linear value '{name}' ({sn}) without @consume"
                        ));
                    }
                    let fields = self.desugar_struct_expr(expr, &sn, env, lin, out)?;
                    lin.register(name, &sn, self.struct_ownership(&sn));
                    for (fnm, _, fexpr) in fields {
                        out.push(Stmt::Assign {
                            name: format!("{name}__{fnm}"),
                            expr: fexpr,
                        });
                    }
                    return Ok(());
                }
                let de = self.desugar_expr(expr, env, lin, out)?;
                out.push(Stmt::Assign {
                    name: name.clone(),
                    expr: de,
                });
                Ok(())
            }
            Stmt::AssignPlace { target, expr } => {
                if let Expr::Field(base, fname) = target {
                    if let Expr::Var(vname) = base.as_ref() {
                        if matches!(env.get(vname), Some(Type::Struct(_))) {
                            lin.check_alive(vname)?;
                            if lin.readonly_vars.contains(vname) {
                                return Err(format!(
                                    "IMMUTABLE BORROW VIOLATION: cannot mutate field '{vname}.{fname}' through read-only '&{vname}'"
                                ));
                            }
                            let de = self.desugar_expr(expr, env, lin, out)?;
                            out.push(Stmt::Assign {
                                name: format!("{vname}__{fname}"),
                                expr: de,
                            });
                            return Ok(());
                        }
                    }
                }
                if let Some((bl, indices, field)) = self.is_buffer_root(target) {
                    let bl_c = bl.clone();
                    self.check_buffer_writable(&bl_c)?;
                    let idx_owned: Vec<Expr> = indices.into_iter().cloned().collect();
                    let idx_refs: Vec<&Expr> = idx_owned.iter().collect();
                    let field_s = field.map(str::to_string);
                    let (addr, ety) = self.build_buffer_addr(&bl_c, &idx_refs, field_s.as_deref(), env, lin, out)?;
                    if let Type::Struct(sn) = ety {
                        let fields = self.desugar_struct_expr(expr, &sn, env, lin, out)?;
                        let sl = self.structs.get(&sn).unwrap().clone();
                        let btmp = self.fresh("saddr");
                        out.push(Stmt::Let {
                            name: btmp.clone(),
                            ty: Some(Type::I32),
                            expr: addr,
                        });
                        env.insert(btmp.clone(), Type::I32);
                        for ((_, fty, fval), (_, _, foff)) in fields.into_iter().zip(sl.fields.iter()) {
                            let faddr = if *foff == 0 {
                                Expr::Var(btmp.clone())
                            } else {
                                Expr::Bin(
                                    BinOp::Add,
                                    Box::new(Expr::Var(btmp.clone())),
                                    Box::new(Expr::Int(*foff as i64)),
                                )
                            };
                            out.push(store_stmt_for(&fty, faddr, fval)?);
                        }
                        return Ok(());
                    } else {
                        let val = self.desugar_expr(expr, env, lin, out)?;
                        out.push(store_stmt_for(&ety, addr, val)?);
                        return Ok(());
                    }
                }
                if let Some((sv, et, is_mut, Some(idx_e), field)) =
                    self.match_slice_root(target, env, false)
                {
                    if !is_mut {
                        return Err(format!(
                            "IMMUTABLE BORROW VIOLATION: cannot write through read-only slice '&[{sv}]'"
                        ));
                    }
                    let idx_owned = idx_e.clone();
                    let field_s = field.map(str::to_string);
                    let (addr, ety) = self.build_slice_addr(
                        &sv,
                        &et,
                        Some(&idx_owned),
                        field_s.as_deref(),
                        env,
                        lin,
                        out,
                    )?;
                    if let Type::Struct(sn) = ety {
                        let fields = self.desugar_struct_expr(expr, &sn, env, lin, out)?;
                        let sl = self.structs.get(&sn).unwrap().clone();
                        let btmp = self.fresh("saddr");
                        out.push(Stmt::Let {
                            name: btmp.clone(),
                            ty: Some(Type::I32),
                            expr: addr,
                        });
                        env.insert(btmp.clone(), Type::I32);
                        for ((_, fty, fval), (_, _, foff)) in fields.into_iter().zip(sl.fields.iter()) {
                            let faddr = if *foff == 0 {
                                Expr::Var(btmp.clone())
                            } else {
                                Expr::Bin(
                                    BinOp::Add,
                                    Box::new(Expr::Var(btmp.clone())),
                                    Box::new(Expr::Int(*foff as i64)),
                                )
                            };
                            out.push(store_stmt_for(&fty, faddr, fval)?);
                        }
                        return Ok(());
                    } else {
                        let val = self.desugar_expr(expr, env, lin, out)?;
                        out.push(store_stmt_for(&ety, addr, val)?);
                        return Ok(());
                    }
                }
                Err("unsupported assignment target".into())
            }
            Stmt::RevOp { op, target, rhs } => {
                let t_ty = self.expr_surface_ty(target, env).unwrap_or(Type::I32);
                let combine = |cur: Expr, r: Expr| -> Expr {
                    if t_ty == Type::V128 {
                        let fnm = match op {
                            RevOpKind::XorEq => "v128_xor",
                            RevOpKind::AddEq => "i32x4_add",
                            RevOpKind::SubEq => "i32x4_sub",
                            RevOpKind::MulEq => "i32x4_mul",
                        };
                        Expr::Call(fnm.into(), vec![cur, r])
                    } else {
                        let bop = match op {
                            RevOpKind::XorEq => BinOp::Xor,
                            RevOpKind::AddEq => BinOp::Add,
                            RevOpKind::SubEq => BinOp::Sub,
                            RevOpKind::MulEq => BinOp::Mul,
                        };
                        Expr::Bin(bop, Box::new(cur), Box::new(r))
                    }
                };
                if let Expr::Var(vname) = target {
                    if lin.readonly_vars.contains(vname) {
                        return Err(format!("IMMUTABLE BORROW VIOLATION: cannot mutate read-only '&{vname}'"));
                    }
                    let dr = self.desugar_expr(rhs, env, lin, out)?;
                    out.push(Stmt::Assign {
                        name: vname.clone(),
                        expr: combine(Expr::Var(vname.clone()), dr),
                    });
                    return Ok(());
                }
                if let Expr::Field(base, fname) = target {
                    if let Expr::Var(vname) = base.as_ref() {
                        if matches!(env.get(vname), Some(Type::Struct(_))) {
                            lin.check_alive(vname)?;
                            if lin.readonly_vars.contains(vname) {
                                return Err(format!("IMMUTABLE BORROW VIOLATION: cannot mutate '&{vname}.{fname}'"));
                            }
                            let flat = format!("{vname}__{fname}");
                            let dr = self.desugar_expr(rhs, env, lin, out)?;
                            out.push(Stmt::Assign {
                                name: flat.clone(),
                                expr: combine(Expr::Var(flat), dr),
                            });
                            return Ok(());
                        }
                    }
                }
                if let Some((bl, indices, field)) = self.is_buffer_root(target) {
                    let bl_c = bl.clone();
                    self.check_buffer_writable(&bl_c)?;
                    let idx_owned: Vec<Expr> = indices.into_iter().cloned().collect();
                    let idx_refs: Vec<&Expr> = idx_owned.iter().collect();
                    let field_s = field.map(str::to_string);
                    let (addr, ety) = self.build_buffer_addr(&bl_c, &idx_refs, field_s.as_deref(), env, lin, out)?;
                    let atmp = self.fresh("raddr");
                    out.push(Stmt::Let {
                        name: atmp.clone(),
                        ty: Some(Type::I32),
                        expr: addr,
                    });
                    env.insert(atmp.clone(), Type::I32);
                    let cur_val = load_call_for(&ety, Expr::Var(atmp.clone()))?;
                    let dr = self.desugar_expr(rhs, env, lin, out)?;
                    let new_val = combine(cur_val, dr);
                    out.push(store_stmt_for(&ety, Expr::Var(atmp), new_val)?);
                    return Ok(());
                }
                if let Some((sv, et, is_mut, Some(idx_e), field)) =
                    self.match_slice_root(target, env, false)
                {
                    if !is_mut {
                        return Err(format!(
                            "IMMUTABLE BORROW VIOLATION: cannot mutate read-only slice '&[{sv}]'"
                        ));
                    }
                    let idx_owned = idx_e.clone();
                    let field_s = field.map(str::to_string);
                    let (addr, ety) = self.build_slice_addr(
                        &sv,
                        &et,
                        Some(&idx_owned),
                        field_s.as_deref(),
                        env,
                        lin,
                        out,
                    )?;
                    let atmp = self.fresh("raddr");
                    out.push(Stmt::Let {
                        name: atmp.clone(),
                        ty: Some(Type::I32),
                        expr: addr,
                    });
                    env.insert(atmp.clone(), Type::I32);
                    let cur_val = load_call_for(&ety, Expr::Var(atmp.clone()))?;
                    let dr = self.desugar_expr(rhs, env, lin, out)?;
                    let new_val = combine(cur_val, dr);
                    out.push(store_stmt_for(&ety, Expr::Var(atmp), new_val)?);
                    return Ok(());
                }
                Err("unsupported RevOp target".into())
            }
            Stmt::Swap { a, b } => {
                // Swap two scalar/v128 variables, buffer elements, or mutable slice elements.
                let resolve_mem_place = |ctx: &mut DesugarCtx,
                                         p: &Expr,
                                         env: &mut HashMap<String, Type>,
                                         lin: &mut LinState,
                                         out: &mut Vec<Stmt>|
                 -> Result<Option<(Expr, Type)>, String> {
                    if let Some((bl, idx, f)) = ctx.is_buffer_root(p) {
                        let bl_c = bl.clone();
                        ctx.check_buffer_writable(&bl_c)?;
                        let idx_own: Vec<Expr> = idx.into_iter().cloned().collect();
                        let idx_ref: Vec<&Expr> = idx_own.iter().collect();
                        let f_s = f.map(str::to_string);
                        return Ok(Some(ctx.build_buffer_addr(
                            &bl_c,
                            &idx_ref,
                            f_s.as_deref(),
                            env,
                            lin,
                            out,
                        )?));
                    }
                    if let Some((sv, et, is_mut, Some(idx_e), f)) = ctx.match_slice_root(p, env, false) {
                        if !is_mut {
                            return Err(format!(
                                "IMMUTABLE BORROW VIOLATION: cannot swap elements of read-only slice '&[{sv}]'"
                            ));
                        }
                        let idx_own = idx_e.clone();
                        let f_s = f.map(str::to_string);
                        return Ok(Some(ctx.build_slice_addr(
                            &sv,
                            &et,
                            Some(&idx_own),
                            f_s.as_deref(),
                            env,
                            lin,
                            out,
                        )?));
                    }
                    Ok(None)
                };
                if let (Some((addr_a, ty_a)), Some((addr_b, ty_b))) = (
                    resolve_mem_place(self, a, env, lin, out)?,
                    resolve_mem_place(self, b, env, lin, out)?,
                ) {
                    let pa = self.fresh("swa");
                    let pb = self.fresh("swb");
                    let va = self.fresh("swv");
                    out.push(Stmt::Let { name: pa.clone(), ty: Some(Type::I32), expr: addr_a });
                    out.push(Stmt::Let { name: pb.clone(), ty: Some(Type::I32), expr: addr_b });
                    out.push(Stmt::Let { name: va.clone(), ty: Some(core_ty(&ty_a)), expr: load_call_for(&ty_a, Expr::Var(pa.clone()))? });
                    out.push(store_stmt_for(&ty_a, Expr::Var(pa), load_call_for(&ty_b, Expr::Var(pb.clone()))?)?);
                    out.push(store_stmt_for(&ty_b, Expr::Var(pb), Expr::Var(va))?);
                    return Ok(());
                }
                if let (Expr::Var(va), Expr::Var(vb)) = (a, b) {
                    if lin.readonly_vars.contains(va) || lin.readonly_vars.contains(vb) {
                        return Err("IMMUTABLE BORROW VIOLATION: cannot swap read-only '&' borrow".into());
                    }
                    let t = env.get(va).cloned().unwrap_or(Type::I32);
                    let tmp = self.fresh("sw");
                    out.push(Stmt::Let { name: tmp.clone(), ty: Some(core_ty(&t)), expr: Expr::Var(va.clone()) });
                    out.push(Stmt::Assign { name: va.clone(), expr: Expr::Var(vb.clone()) });
                    out.push(Stmt::Assign { name: vb.clone(), expr: Expr::Var(tmp) });
                    return Ok(());
                }
                Err("swap(a, b) requires two variables, buffer elements, or mutable slice elements".into())
            }
            Stmt::If { cond, then_blk, else_blk } => {
                let dc = self.desugar_expr(cond, env, lin, out)?;
                let mut lin_t = lin.clone();
                let dt = self.desugar_block(then_blk, env, &mut lin_t)?;
                let de = match else_blk {
                    Some(eb) => {
                        let mut lin_e = lin.clone();
                        let b = self.desugar_block(eb, env, &mut lin_e)?;
                        // Merge: branches must agree on whether each linear value was consumed
                        for (v, (sn, own, at)) in &lin_t.resources {
                            if *own == Ownership::Linear {
                                if let Some((_, _, ae)) = lin_e.resources.get(v) {
                                    if at != ae {
                                        return Err(format!(
                                            "LINEAR BRANCH MISMATCH: linear value '{v}' ({sn}) consumed in only one branch of `if`"
                                        ));
                                    }
                                }
                            }
                        }
                        *lin = lin_t;
                        Some(b)
                    }
                    None => {
                        for (v, (sn, own, a0)) in &lin.resources {
                            if *own == Ownership::Linear && *a0 {
                                if let Some((_, _, a1)) = lin_t.resources.get(v) {
                                    if !*a1 {
                                        return Err(format!(
                                            "LINEAR BRANCH MISMATCH: linear value '{v}' ({sn}) consumed inside `if` without `else`"
                                        ));
                                    }
                                }
                            }
                        }
                        None
                    }
                };
                out.push(Stmt::If {
                    cond: dc,
                    then_blk: dt,
                    else_blk: de,
                });
                Ok(())
            }
            Stmt::While { cond, body, unroll } => {
                let mut cond_pre = Vec::new();
                let dc = self.desugar_expr(cond, env, lin, &mut cond_pre)?;
                let mut lin_loop = lin.clone();
                let mut db = self.desugar_block(body, env, &mut lin_loop)?;
                for (v, (sn, own, a0)) in &lin.resources {
                    if *own == Ownership::Linear && *a0 {
                        if let Some((_, _, a1)) = lin_loop.resources.get(v) {
                            if !*a1 {
                                return Err(format!(
                                    "LINEAR LOOP VIOLATION: outer linear value '{v}' ({sn}) cannot be consumed inside `while` loop"
                                ));
                            }
                        }
                    }
                }
                if cond_pre.is_empty() {
                    out.push(Stmt::While { cond: dc, body: db, unroll: *unroll });
                } else {
                    let mut loop_stmts = cond_pre;
                    loop_stmts.push(Stmt::If {
                        cond: Expr::Bin(BinOp::Eq, Box::new(dc), Box::new(Expr::Int(0))),
                        then_blk: Block {
                            stmts: vec![Stmt::Break],
                            tail: None,
                        },
                        else_blk: None,
                    });
                    loop_stmts.append(&mut db.stmts);
                    out.push(Stmt::While {
                        cond: Expr::Int(1),
                        body: Block {
                            stmts: loop_stmts,
                            tail: db.tail,
                        },
                        unroll: None,
                    });
                }
                Ok(())
            }
            Stmt::Break => {
                out.push(Stmt::Break);
                Ok(())
            }
            Stmt::Return(opt) => {
                let dr = match opt {
                    Some(e) => Some(self.desugar_expr(e, env, lin, out)?),
                    None => None,
                };
                lin.check_no_leaked_linear(owned_locals, &self.cur_fn_name)?;
                out.push(Stmt::Return(dr));
                Ok(())
            }
            Stmt::ExprStmt(e) => {
                // Allow void inline calls taking structs, borrows, or slices directly.
                if let Expr::Call(nm, args) = e {
                    if let Some(fdef) = self.orig_fns.get(nm).cloned() {
                        let needs_inline_expand = fdef.params.iter().any(|(_, t)| {
                            matches!(
                                t,
                                Type::Struct(_) | Type::Ref(_) | Type::RefMut(_) | Type::Slice(_) | Type::SliceMut(_)
                            )
                        });
                        if fdef.inline_hint && needs_inline_expand {
                            if let Some(val_e) = self.expand_inline_call_scalar_or_void(&fdef, args, env, lin, out)? {
                                out.push(Stmt::ExprStmt(val_e));
                            }
                            return Ok(());
                        }
                    }
                }
                let de = self.desugar_expr(e, env, lin, out)?;
                out.push(Stmt::ExprStmt(de));
                Ok(())
            }
        }
    }

    fn desugar_block(
        &mut self,
        blk: &Block,
        outer_env: &HashMap<String, Type>,
        lin: &mut LinState,
    ) -> Result<Block, String> {
        let mut env = outer_env.clone();
        let mut owned_locals: Vec<String> = Vec::new();
        let mut stmts = Vec::new();
        for st in &blk.stmts {
            self.desugar_stmt(st, &mut env, lin, &mut owned_locals, &mut stmts)?;
        }
        let tail = match &blk.tail {
            Some(t) => Some(Box::new(self.desugar_expr(t, &mut env, lin, &mut stmts)?)),
            None => None,
        };
        lin.check_no_leaked_linear(&owned_locals, &self.cur_fn_name)?;
        Ok(Block { stmts, tail })
    }
}

fn rename_block(blk: &Block, rename: &HashMap<String, String>, tag: &str) -> Block {
    let mut r = rename.clone();
    let mut stmts = Vec::new();
    for st in &blk.stmts {
        stmts.push(rename_stmt(st, &mut r, tag));
    }
    let tail = blk.tail.as_ref().map(|e| Box::new(rename_expr(e, &r, tag)));
    Block { stmts, tail }
}

fn rename_stmt(st: &Stmt, r: &mut HashMap<String, String>, tag: &str) -> Stmt {
    match st {
        Stmt::Let { name, ty, expr } => {
            let ne = rename_expr(expr, r, tag);
            let mapped = format!("{tag}__{name}");
            r.insert(name.clone(), mapped.clone());
            Stmt::Let {
                name: mapped,
                ty: ty.clone(),
                expr: ne,
            }
        }
        Stmt::Assign { name, expr } => Stmt::Assign {
            name: r.get(name).cloned().unwrap_or_else(|| name.clone()),
            expr: rename_expr(expr, r, tag),
        },
        Stmt::AssignPlace { target, expr } => Stmt::AssignPlace {
            target: rename_expr(target, r, tag),
            expr: rename_expr(expr, r, tag),
        },
        Stmt::RevOp { op, target, rhs } => Stmt::RevOp {
            op: *op,
            target: rename_expr(target, r, tag),
            rhs: rename_expr(rhs, r, tag),
        },
        Stmt::Swap { a, b } => Stmt::Swap {
            a: rename_expr(a, r, tag),
            b: rename_expr(b, r, tag),
        },
        Stmt::If { cond, then_blk, else_blk } => Stmt::If {
            cond: rename_expr(cond, r, tag),
            then_blk: rename_block(then_blk, r, tag),
            else_blk: else_blk.as_ref().map(|b| rename_block(b, r, tag)),
        },
        Stmt::While { cond, body, unroll } => Stmt::While {
            cond: rename_expr(cond, r, tag),
            body: rename_block(body, r, tag),
            unroll: *unroll,
        },
        Stmt::Break => Stmt::Break,
        Stmt::Return(opt) => Stmt::Return(opt.as_ref().map(|e| rename_expr(e, r, tag))),
        Stmt::ExprStmt(e) => Stmt::ExprStmt(rename_expr(e, r, tag)),
    }
}

fn rename_expr(e: &Expr, r: &HashMap<String, String>, tag: &str) -> Expr {
    match e {
        Expr::Int(v) => Expr::Int(*v),
        Expr::Var(nm) => Expr::Var(r.get(nm).cloned().unwrap_or_else(|| nm.clone())),
        Expr::Neg(x) => Expr::Neg(Box::new(rename_expr(x, r, tag))),
        Expr::Ref(x) => Expr::Ref(Box::new(rename_expr(x, r, tag))),
        Expr::RefMut(x) => Expr::RefMut(Box::new(rename_expr(x, r, tag))),
        Expr::Bin(op, a, b) => Expr::Bin(
            *op,
            Box::new(rename_expr(a, r, tag)),
            Box::new(rename_expr(b, r, tag)),
        ),
        Expr::Call(nm, args) => Expr::Call(
            nm.clone(),
            args.iter().map(|a| rename_expr(a, r, tag)).collect(),
        ),
        Expr::StructLit(sn, fs) => Expr::StructLit(
            sn.clone(),
            fs.iter()
                .map(|(k, v)| (k.clone(), rename_expr(v, r, tag)))
                .collect(),
        ),
        Expr::Field(b, f) => Expr::Field(Box::new(rename_expr(b, r, tag)), f.clone()),
        Expr::Index(b, i) => Expr::Index(
            Box::new(rename_expr(b, r, tag)),
            Box::new(rename_expr(i, r, tag)),
        ),
        Expr::IfExpr { cond, then_blk, else_blk } => Expr::IfExpr {
            cond: Box::new(rename_expr(cond, r, tag)),
            then_blk: rename_block(then_blk, r, tag),
            else_blk: rename_block(else_blk, r, tag),
        },
        Expr::EnumLit(_, _, _) | Expr::Match { .. } => e.clone(),
    }
}

fn zero_expr_for_ty(ty: &Type) -> Expr {
    match ty {
        Type::V128 => Expr::Call("i32x4_splat".into(), vec![Expr::Int(0)]),
        Type::I64 => Expr::Call("i64".into(), vec![Expr::Int(0)]),
        _ => Expr::Int(0),
    }
}

fn expand_enums(prog: &Program) -> Result<Program, String> {
    if prog.enums.is_empty() {
        return Ok(prog.clone());
    }
    let mut out = prog.clone();
    let mut enum_map: HashMap<String, EnumDef> = HashMap::new();
    for ed in &prog.enums {
        if ed.variants.is_empty() {
            return Err(format!("enum '{}' must declare at least one variant", ed.name));
        }
        enum_map.insert(ed.name.clone(), ed.clone());
        let mut fields = vec![("__tag".to_string(), Type::I32)];
        for (vi, var) in ed.variants.iter().enumerate() {
            for (fi, fty) in var.fields.iter().enumerate() {
                fields.push((format!("__v{vi}_{fi}"), fty.clone()));
            }
        }
        out.structs.push(StructDef {
            ownership: ed.ownership,
            name: ed.name.clone(),
            fields,
            span: ed.span.clone(),
        });
    }
    let mut counter = 0usize;
    for f in &mut out.fns {
        f.body = expand_enums_block(&f.body, &enum_map, &mut counter)
            .map_err(|e| format!("{} (in fn '{}'): {e}", f.span.format_prefix(), f.name))?;
    }
    Ok(out)
}

fn expand_enums_block(
    blk: &Block,
    enums: &HashMap<String, EnumDef>,
    counter: &mut usize,
) -> Result<Block, String> {
    let mut stmts = Vec::new();
    for st in &blk.stmts {
        expand_enums_stmt(st, enums, counter, &mut stmts)?;
    }
    let tail = if let Some(t) = &blk.tail {
        Some(Box::new(expand_enums_expr(t, enums, counter, &mut stmts)?))
    } else {
        None
    };
    Ok(Block { stmts, tail })
}

fn expand_enums_stmt(
    st: &Stmt,
    enums: &HashMap<String, EnumDef>,
    counter: &mut usize,
    out: &mut Vec<Stmt>,
) -> Result<(), String> {
    match st {
        Stmt::Let { name, ty, expr } => {
            let e = expand_enums_expr(expr, enums, counter, out)?;
            out.push(Stmt::Let { name: name.clone(), ty: ty.clone(), expr: e });
        }
        Stmt::Assign { name, expr } => {
            let e = expand_enums_expr(expr, enums, counter, out)?;
            out.push(Stmt::Assign { name: name.clone(), expr: e });
        }
        Stmt::AssignPlace { target, expr } => {
            let t = expand_enums_expr(target, enums, counter, out)?;
            let e = expand_enums_expr(expr, enums, counter, out)?;
            out.push(Stmt::AssignPlace { target: t, expr: e });
        }
        Stmt::RevOp { op, target, rhs } => {
            let t = expand_enums_expr(target, enums, counter, out)?;
            let r = expand_enums_expr(rhs, enums, counter, out)?;
            out.push(Stmt::RevOp { op: *op, target: t, rhs: r });
        }
        Stmt::Swap { a, b } => {
            let ea = expand_enums_expr(a, enums, counter, out)?;
            let eb = expand_enums_expr(b, enums, counter, out)?;
            out.push(Stmt::Swap { a: ea, b: eb });
        }
        Stmt::If { cond, then_blk, else_blk } => {
            let c = expand_enums_expr(cond, enums, counter, out)?;
            let tb = expand_enums_block(then_blk, enums, counter)?;
            let eb = match else_blk {
                Some(b) => Some(expand_enums_block(b, enums, counter)?),
                None => None,
            };
            out.push(Stmt::If { cond: c, then_blk: tb, else_blk: eb });
        }
        Stmt::While { cond, body, unroll } => {
            let mut cond_hoist = Vec::new();
            let c = expand_enums_expr(cond, enums, counter, &mut cond_hoist)?;
            if !cond_hoist.is_empty() {
                return Err("match expression cannot appear directly in while condition".into());
            }
            let b = expand_enums_block(body, enums, counter)?;
            out.push(Stmt::While { cond: c, body: b, unroll: *unroll });
        }
        Stmt::Break => out.push(Stmt::Break),
        Stmt::Return(opt) => {
            let r = match opt {
                Some(e) => Some(expand_enums_expr(e, enums, counter, out)?),
                None => None,
            };
            out.push(Stmt::Return(r));
        }
        Stmt::ExprStmt(Expr::Match { scrutinee, arms }) => {
            let stmt_if = lower_match_stmt(scrutinee, arms, enums, counter, out)?;
            out.push(stmt_if);
        }
        Stmt::ExprStmt(e) => {
            let ee = expand_enums_expr(e, enums, counter, out)?;
            out.push(Stmt::ExprStmt(ee));
        }
    }
    Ok(())
}

fn validate_match_arms<'a>(
    arms: &'a [MatchArm],
    enums: &'a HashMap<String, EnumDef>,
) -> Result<(&'a EnumDef, Vec<(usize, &'a MatchArm)>), String> {
    if arms.is_empty() {
        return Err("EXHAUSTIVENESS VIOLATION: empty match expression".into());
    }
    let ename = &arms[0].enum_name;
    let ed = enums
        .get(ename)
        .ok_or_else(|| format!("match references unknown enum '{ename}'"))?;
    let mut seen: HashSet<usize> = HashSet::new();
    let mut ordered: Vec<(usize, &'a MatchArm)> = Vec::new();
    for arm in arms {
        if arm.enum_name != *ename {
            return Err(format!("match arm mixes enum '{}' with '{}'", arm.enum_name, ename));
        }
        let vi = ed
            .variants
            .iter()
            .position(|v| v.name == arm.variant)
            .ok_or_else(|| format!("unknown variant '{}::{}'", ename, arm.variant))?;
        if !seen.insert(vi) {
            return Err(format!("duplicate match arm for '{}::{}'", ename, arm.variant));
        }
        let expected_arity = ed.variants[vi].fields.len();
        if arm.bindings.len() != expected_arity {
            return Err(format!(
                "variant '{}::{}' has {} fields, but match arm binds {}",
                ename, arm.variant, expected_arity, arm.bindings.len()
            ));
        }
        ordered.push((vi, arm));
    }
    for (vi, var) in ed.variants.iter().enumerate() {
        if !seen.contains(&vi) {
            return Err(format!(
                "EXHAUSTIVENESS VIOLATION in match on enum '{}': missing variant '{}::{}'",
                ename, ename, var.name
            ));
        }
    }
    Ok((ed, ordered))
}

fn bind_arm_block(
    scrut_var: &str,
    ed: &EnumDef,
    vi: usize,
    arm: &MatchArm,
    enums: &HashMap<String, EnumDef>,
    counter: &mut usize,
) -> Result<Block, String> {
    let mut blk = expand_enums_block(&arm.body, enums, counter)?;
    let mut prefix = Vec::new();
    for (fi, (bname, fty)) in arm.bindings.iter().zip(ed.variants[vi].fields.iter()).enumerate() {
        if bname != "_" {
            prefix.push(Stmt::Let {
                name: bname.clone(),
                ty: Some(fty.clone()),
                expr: Expr::Field(Box::new(Expr::Var(scrut_var.to_string())), format!("__v{vi}_{fi}")),
            });
        }
    }
    prefix.extend(blk.stmts);
    blk.stmts = prefix;
    Ok(blk)
}

fn lower_match_stmt(
    scrutinee: &Expr,
    arms: &[MatchArm],
    enums: &HashMap<String, EnumDef>,
    counter: &mut usize,
    hoist: &mut Vec<Stmt>,
) -> Result<Stmt, String> {
    let (ed, ordered) = validate_match_arms(arms, enums)?;
    let scrut_var = match expand_enums_expr(scrutinee, enums, counter, hoist)? {
        Expr::Var(v) => v,
        other => {
            *counter += 1;
            let tmp = format!("__match_{}", *counter);
            hoist.push(Stmt::Let {
                name: tmp.clone(),
                ty: Some(Type::Struct(ed.name.clone())),
                expr: other,
            });
            tmp
        }
    };
    let mut cur: Option<Block> = None;
    for (pos, &(vi, arm)) in ordered.iter().enumerate().rev() {
        let arm_blk = bind_arm_block(&scrut_var, ed, vi, arm, enums, counter)?;
        if pos == ordered.len() - 1 {
            cur = Some(arm_blk);
        } else {
            let cond = Expr::Bin(
                BinOp::Eq,
                Box::new(Expr::Field(Box::new(Expr::Var(scrut_var.clone())), "__tag".into())),
                Box::new(Expr::Int(vi as i64)),
            );
            cur = Some(Block {
                stmts: vec![Stmt::If { cond, then_blk: arm_blk, else_blk: cur }],
                tail: None,
            });
        }
    }
    let top = cur.unwrap();
    if top.stmts.len() == 1 {
        Ok(top.stmts.into_iter().next().unwrap())
    } else {
        Ok(Stmt::If { cond: Expr::Int(1), then_blk: top, else_blk: None })
    }
}

fn expand_enums_expr(
    e: &Expr,
    enums: &HashMap<String, EnumDef>,
    counter: &mut usize,
    hoist: &mut Vec<Stmt>,
) -> Result<Expr, String> {
    match e {
        Expr::Int(_) | Expr::Var(_) => Ok(e.clone()),
        Expr::Neg(x) => Ok(Expr::Neg(Box::new(expand_enums_expr(x, enums, counter, hoist)?))),
        Expr::Ref(x) => Ok(Expr::Ref(Box::new(expand_enums_expr(x, enums, counter, hoist)?))),
        Expr::RefMut(x) => Ok(Expr::RefMut(Box::new(expand_enums_expr(x, enums, counter, hoist)?))),
        Expr::Bin(op, a, b) => Ok(Expr::Bin(
            *op,
            Box::new(expand_enums_expr(a, enums, counter, hoist)?),
            Box::new(expand_enums_expr(b, enums, counter, hoist)?),
        )),
        Expr::Call(nm, args) => {
            let mut nargs = Vec::with_capacity(args.len());
            for a in args {
                nargs.push(expand_enums_expr(a, enums, counter, hoist)?);
            }
            Ok(Expr::Call(nm.clone(), nargs))
        }
        Expr::StructLit(sn, fields) => {
            let mut nfields = Vec::with_capacity(fields.len());
            for (fnm, fe) in fields {
                nfields.push((fnm.clone(), expand_enums_expr(fe, enums, counter, hoist)?));
            }
            Ok(Expr::StructLit(sn.clone(), nfields))
        }
        Expr::EnumLit(ename, vname, args) => {
            let ed = enums
                .get(ename)
                .ok_or_else(|| format!("unknown enum '{ename}' in '{ename}::{vname}'"))?;
            let vi = ed
                .variants
                .iter()
                .position(|v| v.name == *vname)
                .ok_or_else(|| format!("unknown variant '{ename}::{vname}'"))?;
            if args.len() != ed.variants[vi].fields.len() {
                return Err(format!(
                    "variant '{ename}::{vname}' expects {} args, got {}",
                    ed.variants[vi].fields.len(),
                    args.len()
                ));
            }
            let mut eargs = Vec::with_capacity(args.len());
            for a in args {
                eargs.push(expand_enums_expr(a, enums, counter, hoist)?);
            }
            let mut sfields = vec![("__tag".to_string(), Expr::Int(vi as i64))];
            for (j, var) in ed.variants.iter().enumerate() {
                for (fi, fty) in var.fields.iter().enumerate() {
                    let val = if j == vi {
                        eargs[fi].clone()
                    } else {
                        zero_expr_for_ty(fty)
                    };
                    sfields.push((format!("__v{j}_{fi}"), val));
                }
            }
            Ok(Expr::StructLit(ename.clone(), sfields))
        }
        Expr::Field(base, f) => Ok(Expr::Field(
            Box::new(expand_enums_expr(base, enums, counter, hoist)?),
            f.clone(),
        )),
        Expr::Index(base, idx) => Ok(Expr::Index(
            Box::new(expand_enums_expr(base, enums, counter, hoist)?),
            Box::new(expand_enums_expr(idx, enums, counter, hoist)?),
        )),
        Expr::IfExpr { cond, then_blk, else_blk } => Ok(Expr::IfExpr {
            cond: Box::new(expand_enums_expr(cond, enums, counter, hoist)?),
            then_blk: expand_enums_block(then_blk, enums, counter)?,
            else_blk: expand_enums_block(else_blk, enums, counter)?,
        }),
        Expr::Match { scrutinee, arms } => {
            let (ed, ordered) = validate_match_arms(arms, enums)?;
            let scrut_var = match expand_enums_expr(scrutinee, enums, counter, hoist)? {
                Expr::Var(v) => v,
                other => {
                    *counter += 1;
                    let tmp = format!("__match_{}", *counter);
                    hoist.push(Stmt::Let {
                        name: tmp.clone(),
                        ty: Some(Type::Struct(ed.name.clone())),
                        expr: other,
                    });
                    tmp
                }
            };
            let mut else_blk = {
                let &(last_vi, last_arm) = ordered.last().unwrap();
                bind_arm_block(&scrut_var, ed, last_vi, last_arm, enums, counter)?
            };
            if ordered.len() == 1 {
                return else_blk
                    .tail
                    .map(|t| *t)
                    .ok_or_else(|| "single-arm match expression must produce a value".into());
            }
            for &(vi, arm) in ordered[..ordered.len() - 1].iter().rev() {
                let then_blk = bind_arm_block(&scrut_var, ed, vi, arm, enums, counter)?;
                let cond = Expr::Bin(
                    BinOp::Eq,
                    Box::new(Expr::Field(Box::new(Expr::Var(scrut_var.clone())), "__tag".into())),
                    Box::new(Expr::Int(vi as i64)),
                );
                let ife = Expr::IfExpr {
                    cond: Box::new(cond),
                    then_blk,
                    else_blk,
                };
                else_blk = Block { stmts: vec![], tail: Some(Box::new(ife)) };
            }
            Ok(*else_blk.tail.unwrap())
        }
    }
}

/// Desugars a surface `.Wrela` Program into scalar core IR.
pub fn desugar_to_core(prog: &Program, bounds_checked: bool) -> Result<DesugarResult, String> {
    let expanded = expand_enums(prog)?;
    let prog = &expanded;
    let mut consts: HashMap<String, (Type, i64)> = HashMap::new();
    for c in &prog.consts {
        let v = eval_const(&c.expr, &consts)
            .map_err(|e| format!("{} (const '{}'): {e}", c.span.format_prefix(), c.name))?;
        consts.insert(c.name.clone(), (c.ty.clone(), v));
    }

    let mut structs: HashMap<String, StructLayout> = HashMap::new();
    for sd in &prog.structs {
        let mut offset = 0u32;
        let mut max_align = 1u32;
        let mut fields = Vec::new();
        for (fname, fty) in &sd.fields {
            let (sz, al) = scalar_size_align(fty).ok_or_else(|| {
                format!(
                    "{}: struct '{}' field '{fname}' must be scalar type",
                    sd.span.format_prefix(),
                    sd.name
                )
            })?;
            offset = align_up(offset, al);
            fields.push((fname.clone(), fty.clone(), offset));
            offset += sz;
            max_align = max_align.max(al);
        }
        let size = align_up(offset, max_align);
        structs.insert(
            sd.name.clone(),
            StructLayout {
                ownership: sd.ownership,
                size,
                align: max_align,
                fields,
            },
        );
    }

    // Pack linear memory contiguously by lifecycle segment:
    //   State -> Input -> Table -> Output -> Scratch
    let mut cursor = 4096u32;
    let mut buf_map: HashMap<String, BufferLayout> = HashMap::new();
    let mut buf_list: Vec<BufferLayout> = Vec::new();
    let mut seg_ranges = [SegmentRange::default(); 5];
    let seg_order = [
        BufferSegment::State,
        BufferSegment::Input,
        BufferSegment::Table,
        BufferSegment::Output,
        BufferSegment::Scratch,
    ];

    for (seg_idx, &seg) in seg_order.iter().enumerate() {
        let mut seg_start: Option<u32> = None;
        for bd in prog.buffers.iter().filter(|b| b.segment == seg) {
            let (elem_size, elem_align) = match &bd.elem_ty {
                Type::Struct(sn) => {
                    let sl = structs.get(sn).ok_or_else(|| {
                        format!(
                            "{}: buffer '{}' uses unknown struct '{sn}'",
                            bd.span.format_prefix(),
                            bd.name
                        )
                    })?;
                    (sl.size, sl.align)
                }
                other => scalar_size_align(other).ok_or_else(|| {
                    format!(
                        "{}: buffer '{}' has invalid element type {:?}",
                        bd.span.format_prefix(),
                        bd.name,
                        other
                    )
                })?,
            };
            let mut dims = Vec::new();
            for de in &bd.dims {
                let dv = eval_const(de, &consts)
                    .map_err(|e| format!("{} (buffer '{}'): {e}", bd.span.format_prefix(), bd.name))?;
                if dv <= 0 {
                    return Err(format!(
                        "{}: buffer '{}' dimension must be positive, got {dv}",
                        bd.span.format_prefix(),
                        bd.name
                    ));
                }
                dims.push(dv as u32);
            }
            let mut strides = vec![0u32; dims.len()];
            let mut s = elem_size;
            for i in (0..dims.len()).rev() {
                strides[i] = s;
                s = s
                    .checked_mul(dims[i])
                    .ok_or_else(|| format!("buffer '{}' size overflow", bd.name))?;
            }
            let total_bytes = s;
            let align = bd.align.unwrap_or(elem_align.max(16));
            cursor = align_up(cursor, align);
            if seg_start.is_none() {
                seg_start = Some(cursor);
            }
            let bl = BufferLayout {
                segment: bd.segment,
                name: bd.name.clone(),
                base: cursor,
                dims,
                strides,
                elem_ty: bd.elem_ty.clone(),
                elem_size,
                total_bytes,
            };
            cursor = cursor
                .checked_add(total_bytes)
                .ok_or_else(|| format!("linear memory overflow after buffer '{}'", bd.name))?;
            buf_map.insert(bd.name.clone(), bl.clone());
            buf_list.push(bl);
        }
        if let Some(base) = seg_start {
            seg_ranges[seg_idx] = SegmentRange {
                base,
                len: cursor - base,
            };
            cursor = align_up(cursor, 64);
        }
    }

    let auto_pages = if buf_list.is_empty() {
        prog.memory_pages
    } else {
        let needed = (cursor + 65535) / 65536;
        Some(prog.memory_pages.unwrap_or(0).max(needed))
    };

    let layout = MemoryLayout {
        total_mem_bytes: cursor,
        memory_pages: auto_pages.unwrap_or(0),
        state: seg_ranges[0],
        input: seg_ranges[1],
        table: seg_ranges[2],
        output: seg_ranges[3],
        scratch: seg_ranges[4],
        buffers: buf_list,
    };

    // Validate all `@reversible` functions and synthesize their exact syntactic inverses `inv_<name>`.
    let rev_fn_names: HashSet<String> = prog
        .fns
        .iter()
        .filter(|f| f.kind == FnKind::Reversible)
        .map(|f| f.name.clone())
        .collect();
    let mut all_fns: Vec<FnDef> = prog.fns.clone();
    for f in &prog.fns {
        if f.kind == FnKind::Reversible {
            validate_reversible_fn(f, &rev_fn_names, &consts, &buf_map, &structs)
                .map_err(|e| format!("{} (in fn '{}'): {e}", f.span.format_prefix(), f.name))?;
            all_fns.push(synthesize_inverse_fn(f, &rev_fn_names, &consts, &buf_map, &structs));
        }
    }

    let mut orig_fns = HashMap::new();
    let mut fn_param_shapes = HashMap::new();
    let mut fn_ret_tys = HashMap::new();
    for f in &all_fns {
        orig_fns.insert(f.name.clone(), f.clone());
        fn_param_shapes.insert(f.name.clone(), f.params.clone());
        fn_ret_tys.insert(f.name.clone(), f.ret.clone());
    }

    let mut ctx = DesugarCtx {
        consts,
        structs: structs.clone(),
        buffers: buf_map,
        orig_fns,
        fn_param_shapes,
        fn_ret_tys,
        cur_fn_name: String::new(),
        cur_fn_kind: FnKind::Normal,
        bounds_checked,
        tmp_id: 0,
    };

    let mut core_fns = Vec::new();
    for f in &all_fns {
        let has_struct_ret = matches!(f.ret, Type::Struct(_));
        let has_struct_or_ref_param = f.params.iter().any(|(_, t)| {
            matches!(
                t,
                Type::Struct(_) | Type::Ref(_) | Type::RefMut(_) | Type::Slice(_) | Type::SliceMut(_)
            )
        });
        if f.inline_hint && (has_struct_ret || has_struct_or_ref_param) {
            continue;
        }
        if has_struct_ret {
            return Err(format!(
                "{}: function '{}' returning struct must be `inline fn`",
                f.span.format_prefix(),
                f.name
            ));
        }
        if f.params.iter().any(|(_, t)| matches!(t, Type::Ref(_) | Type::RefMut(_))) {
            return Err(format!(
                "{}: function '{}' taking '&'/'&mut' borrows must be `inline fn`",
                f.span.format_prefix(),
                f.name
            ));
        }

        ctx.cur_fn_name = f.name.clone();
        ctx.cur_fn_kind = f.kind;
        let mut env = HashMap::new();
        let mut lin = LinState::default();
        let mut owned_params = Vec::new();
        let mut flat_params = Vec::new();
        for (pname, pty) in &f.params {
            match pty {
                Type::Struct(sn) => {
                    let sl = structs.get(sn).ok_or_else(|| {
                        format!(
                            "{}: unknown struct '{sn}' in fn '{}'",
                            f.span.format_prefix(),
                            f.name
                        )
                    })?;
                    env.insert(pname.clone(), pty.clone());
                    if f.kind != FnKind::Consume {
                        lin.register(pname, sn, sl.ownership);
                        if sl.ownership == Ownership::Linear {
                            owned_params.push(pname.clone());
                        }
                    }
                    for (fnm, fty, _) in &sl.fields {
                        let flat_nm = format!("{pname}__{fnm}");
                        flat_params.push((flat_nm.clone(), core_ty(fty)));
                        env.insert(flat_nm, fty.clone());
                    }
                }
                Type::Slice(_) | Type::SliceMut(_) => {
                    flat_params.push((pname.clone(), Type::I32));
                    env.insert(pname.clone(), pty.clone());
                    if bounds_checked {
                        let len_nm = format!("{pname}__len");
                        flat_params.push((len_nm.clone(), Type::I32));
                        env.insert(len_nm, Type::I32);
                    }
                }
                _ => {
                    flat_params.push((pname.clone(), core_ty(pty)));
                    env.insert(pname.clone(), pty.clone());
                }
            }
        }
        let dbody = ctx
            .desugar_block(&f.body, &env, &mut lin)
            .map_err(|e| format!("{} (in fn '{}'): {e}", f.span.format_prefix(), f.name))?;
        lin.check_no_leaked_linear(&owned_params, &f.name)
            .map_err(|e| format!("{} (in fn '{}'): {e}", f.span.format_prefix(), f.name))?;
        core_fns.push(FnDef {
            exported: f.exported,
            inline_hint: f.inline_hint,
            kind: f.kind,
            name: f.name.clone(),
            params: flat_params,
            ret: core_ty(&f.ret),
            body: dbody,
            span: f.span.clone(),
        });
    }

    // Auto-export cartridge state-segment introspection functions when any `state buffer` exists.
    if layout.state.len > 0 {
        let existing: HashSet<String> = core_fns.iter().map(|f| f.name.clone()).collect();
        if !existing.contains("state_ptr") {
            core_fns.push(FnDef {
                exported: true,
                inline_hint: false,
                kind: FnKind::Normal,
                name: "state_ptr".into(),
                params: vec![],
                ret: Type::I32,
                body: Block {
                    stmts: vec![],
                    tail: Some(Box::new(Expr::Int(layout.state.base as i64))),
                },
                span: Span::default(),
            });
        }
        if !existing.contains("state_len") {
            core_fns.push(FnDef {
                exported: true,
                inline_hint: false,
                kind: FnKind::Normal,
                name: "state_len".into(),
                params: vec![],
                ret: Type::I32,
                body: Block {
                    stmts: vec![],
                    tail: Some(Box::new(Expr::Int(layout.state.len as i64))),
                },
                span: Span::default(),
            });
        }
        if !existing.contains("state_hash") {
            core_fns.push(synthesize_state_hash_fn(layout.state.base, layout.state.len));
        }
    }

    Ok(DesugarResult {
        core: Program {
            imports: Vec::new(),
            memory_pages: auto_pages,
            consts: Vec::new(),
            buffers: Vec::new(),
            structs: prog.structs.clone(),
            enums: Vec::new(),
            fns: core_fns,
        },
        layout,
    })
}

/// Synthesizes `export fn state_hash() -> i32`: deterministic FNV-1a + Murmur3 finalizer
/// over `[state_base .. state_base + state_len)` in pure integer WASM (0 FP, 0 DIV, 0 imports).
fn synthesize_state_hash_fn(base: u32, len: u32) -> FnDef {
    let end4 = base + (len & !3);
    let end_all = base + len;
    let mut stmts = vec![
        Stmt::Let {
            name: "h".into(),
            ty: Some(Type::I32),
            expr: Expr::Int(0x811c_9dc5u32 as i32 as i64),
        },
        Stmt::Let {
            name: "p".into(),
            ty: Some(Type::I32),
            expr: Expr::Int(base as i64),
        },
    ];
    if end4 > base {
        stmts.push(Stmt::While {
            cond: Expr::Bin(BinOp::LtS, Box::new(Expr::Var("p".into())), Box::new(Expr::Int(end4 as i64))),
            body: Block {
                stmts: vec![
                    Stmt::Assign {
                        name: "h".into(),
                        expr: Expr::Bin(
                            BinOp::Mul,
                            Box::new(Expr::Bin(
                                BinOp::Xor,
                                Box::new(Expr::Var("h".into())),
                                Box::new(Expr::Call("load32".into(), vec![Expr::Var("p".into())])),
                            )),
                            Box::new(Expr::Int(16777619)),
                        ),
                    },
                    Stmt::Assign {
                        name: "p".into(),
                        expr: Expr::Bin(BinOp::Add, Box::new(Expr::Var("p".into())), Box::new(Expr::Int(4))),
                    },
                ],
                tail: None,
            },
            unroll: None,
        });
    }
    if end_all > end4 {
        stmts.push(Stmt::While {
            cond: Expr::Bin(BinOp::LtS, Box::new(Expr::Var("p".into())), Box::new(Expr::Int(end_all as i64))),
            body: Block {
                stmts: vec![
                    Stmt::Assign {
                        name: "h".into(),
                        expr: Expr::Bin(
                            BinOp::Mul,
                            Box::new(Expr::Bin(
                                BinOp::Xor,
                                Box::new(Expr::Var("h".into())),
                                Box::new(Expr::Call("load8u".into(), vec![Expr::Var("p".into())])),
                            )),
                            Box::new(Expr::Int(16777619)),
                        ),
                    },
                    Stmt::Assign {
                        name: "p".into(),
                        expr: Expr::Bin(BinOp::Add, Box::new(Expr::Var("p".into())), Box::new(Expr::Int(1))),
                    },
                ],
                tail: None,
            },
            unroll: None,
        });
    }
    stmts.push(Stmt::Assign {
        name: "h".into(),
        expr: Expr::Bin(
            BinOp::Xor,
            Box::new(Expr::Var("h".into())),
            Box::new(Expr::Bin(BinOp::ShrU, Box::new(Expr::Var("h".into())), Box::new(Expr::Int(16)))),
        ),
    });
    stmts.push(Stmt::Assign {
        name: "h".into(),
        expr: Expr::Bin(
            BinOp::Mul,
            Box::new(Expr::Var("h".into())),
            Box::new(Expr::Int(0x85eb_ca6bu32 as i32 as i64)),
        ),
    });
    stmts.push(Stmt::Assign {
        name: "h".into(),
        expr: Expr::Bin(
            BinOp::Xor,
            Box::new(Expr::Var("h".into())),
            Box::new(Expr::Bin(BinOp::ShrU, Box::new(Expr::Var("h".into())), Box::new(Expr::Int(13)))),
        ),
    });
    FnDef {
        exported: true,
        inline_hint: false,
        kind: FnKind::Normal,
        name: "state_hash".into(),
        params: vec![],
        ret: Type::I32,
        body: Block {
            stmts,
            tail: Some(Box::new(Expr::Var("h".into()))),
        },
        span: Span::default(),
    }
}

fn expr_eq_syntactic(a: &Expr, b: &Expr) -> bool {
    match (a, b) {
        (Expr::Int(x), Expr::Int(y)) => x == y,
        (Expr::Var(x), Expr::Var(y)) => x == y,
        (Expr::Index(b1, i1), Expr::Index(b2, i2)) => expr_eq_syntactic(b1, b2) && expr_eq_syntactic(i1, i2),
        (Expr::Field(b1, f1), Expr::Field(b2, f2)) => f1 == f2 && expr_eq_syntactic(b1, b2),
        _ => false,
    }
}

fn extract_place_info<'a>(e: &'a Expr) -> Option<(String, Vec<&'a Expr>, Option<&'a str>)> {
    match e {
        Expr::Var(nm) => Some((nm.clone(), vec![], None)),
        Expr::Field(base, fname) => {
            let (root, indices, _) = extract_place_info(base)?;
            Some((root, indices, Some(fname.as_str())))
        }
        Expr::Index(base, idx) => {
            let (root, mut indices, field) = extract_place_info(base)?;
            indices.push(idx.as_ref());
            Some((root, indices, field))
        }
        _ => None,
    }
}

/// Conservative sound aliasing test between two memory/scalar places in `@reversible` functions.
/// Returns `true` if `p1` and `p2` could refer to overlapping storage at runtime.
fn places_may_alias(p1: &Expr, p2: &Expr, consts: &HashMap<String, (Type, i64)>) -> bool {
    if expr_eq_syntactic(p1, p2) {
        return true;
    }
    let (Some((r1, idx1, f1)), Some((r2, idx2, f2))) =
        (extract_place_info(p1), extract_place_info(p2))
    else {
        return false;
    };
    if r1 != r2 {
        return false;
    }
    // Distinct fields of the same struct element cannot alias even at equal indices.
    if let (Some(fa), Some(fb)) = (f1, f2) {
        if fa != fb {
            return false;
        }
    }
    // Distinct compile-time constant index in any shared dimension proves disjointness.
    for (i1, i2) in idx1.iter().zip(idx2.iter()) {
        if let (Ok(c1), Ok(c2)) = (eval_const(i1, consts), eval_const(i2, consts)) {
            if c1 != c2 {
                return false;
            }
        }
    }
    true
}

fn expr_may_alias_place(
    haystack: &Expr,
    target: &Expr,
    consts: &HashMap<String, (Type, i64)>,
) -> bool {
    if let Some((_, indices, _)) = extract_place_info(haystack) {
        if places_may_alias(haystack, target, consts) {
            return true;
        }
        // Only recurse into index sub-expressions (e.g. `s[s[0]]`), NOT the bare root buffer name.
        return indices
            .iter()
            .any(|idx| expr_may_alias_place(idx, target, consts));
    }
    match haystack {
        Expr::Neg(x) | Expr::Ref(x) | Expr::RefMut(x) | Expr::Field(x, _) => {
            expr_may_alias_place(x, target, consts)
        }
        Expr::Bin(_, a, b) | Expr::Index(a, b) => {
            expr_may_alias_place(a, target, consts) || expr_may_alias_place(b, target, consts)
        }
        Expr::Call(_, args) => args.iter().any(|a| expr_may_alias_place(a, target, consts)),
        Expr::StructLit(_, fs) => fs.iter().any(|(_, v)| expr_may_alias_place(v, target, consts)),
        Expr::IfExpr { cond, then_blk, else_blk } => {
            expr_may_alias_place(cond, target, consts)
                || then_blk
                    .tail
                    .as_ref()
                    .map_or(false, |t| expr_may_alias_place(t, target, consts))
                || else_blk
                    .tail
                    .as_ref()
                    .map_or(false, |t| expr_may_alias_place(t, target, consts))
        }
        Expr::Int(_) | Expr::Var(_) | Expr::EnumLit(_, _, _) | Expr::Match { .. } => false,
    }
}

fn target_indices_may_alias_target(
    target: &Expr,
    consts: &HashMap<String, (Type, i64)>,
) -> bool {
    if let Some((_, indices, _)) = extract_place_info(target) {
        for idx in indices {
            if expr_may_alias_place(idx, target, consts) {
                return true;
            }
        }
    }
    false
}

fn infer_rev_place_ty(
    target: &Expr,
    f: &FnDef,
    buffers: &HashMap<String, BufferLayout>,
    structs: &HashMap<String, StructLayout>,
) -> Type {
    match target {
        Expr::Var(nm) => {
            for (pn, pt) in &f.params {
                if pn == nm {
                    return match pt {
                        Type::Ref(inner) | Type::RefMut(inner) => (**inner).clone(),
                        other => other.clone(),
                    };
                }
            }
            Type::I32
        }
        Expr::Field(base, fname) => {
            let bt = infer_rev_place_ty(base, f, buffers, structs);
            if let Type::Struct(sn) = bt {
                if let Some(sl) = structs.get(&sn) {
                    if let Some((_, ft, _)) = sl.fields.iter().find(|(n, _, _)| n == fname) {
                        return ft.clone();
                    }
                }
            }
            Type::I32
        }
        Expr::Index(base, _) => {
            let mut cur = base.as_ref();
            while let Expr::Index(b, _) = cur {
                cur = b.as_ref();
            }
            if let Expr::Var(nm) = cur {
                if let Some(bl) = buffers.get(nm) {
                    return bl.elem_ty.clone();
                }
                for (pn, pt) in &f.params {
                    if pn == nm {
                        if let Type::Slice(et) | Type::SliceMut(et) = pt {
                            return (**et).clone();
                        }
                    }
                }
            }
            Type::I32
        }
        _ => Type::I32,
    }
}

/// Detect a bijective self-xorshift `target ^= (target >>> k)` or `target ^= (target << k)`.
fn match_self_xorshift(
    target: &Expr,
    rhs: &Expr,
    consts: &HashMap<String, (Type, i64)>,
) -> Option<(BinOp, i64)> {
    if let Expr::Bin(op @ (BinOp::ShrU | BinOp::Shl), lhs, shift_e) = rhs {
        if expr_eq_syntactic(lhs, target) {
            if let Ok(k) = eval_const(shift_e, consts) {
                return Some((*op, k));
            }
        }
    }
    None
}

fn validate_reversible_fn(
    f: &FnDef,
    rev_fns: &HashSet<String>,
    consts: &HashMap<String, (Type, i64)>,
    buffers: &HashMap<String, BufferLayout>,
    structs: &HashMap<String, StructLayout>,
) -> Result<(), String> {
    if f.body.tail.is_some() {
        return Err(format!(
            "REVERSIBILITY VIOLATION in @reversible fn '{}': must be void (no tail return expression)",
            f.name
        ));
    }
    for st in &f.body.stmts {
        match st {
            Stmt::RevOp { op: RevOpKind::MulEq, target, rhs } => {
                let ty = infer_rev_place_ty(target, f, buffers, structs);
                if !matches!(ty, Type::I32 | Type::I64 | Type::V128) {
                    return Err(format!(
                        "REVERSIBILITY VIOLATION in @reversible fn '{}': '*=' is only supported on i32, i64, or v128 places (got {:?})",
                        f.name, ty
                    ));
                }
                let c = eval_const(rhs, consts).map_err(|_| {
                    format!(
                        "REVERSIBILITY VIOLATION in @reversible fn '{}': '*=' requires an odd compile-time constant",
                        f.name
                    )
                })?;
                if (c & 1) == 0 {
                    return Err(format!(
                        "REVERSIBILITY VIOLATION in @reversible fn '{}': '*=' multiplier {c} is even (only odd constants are bijective mod 2^w)",
                        f.name
                    ));
                }
            }
            Stmt::RevOp { op: RevOpKind::XorEq, target, rhs } => {
                if target_indices_may_alias_target(target, consts) {
                    return Err(format!(
                        "REVERSIBILITY VIOLATION in @reversible fn '{}': target index expression may alias target place (not bijective!)",
                        f.name
                    ));
                }
                if let Some((_, k)) = match_self_xorshift(target, rhs, consts) {
                    let ty = infer_rev_place_ty(target, f, buffers, structs);
                    let width = match ty {
                        Type::I32 => 32,
                        Type::I64 => 64,
                        _ => {
                            return Err(format!(
                                "REVERSIBILITY VIOLATION in @reversible fn '{}': self-xorshift requires i32 or i64 target (got {:?})",
                                f.name, ty
                            ));
                        }
                    };
                    if k <= 0 || k >= width {
                        return Err(format!(
                            "REVERSIBILITY VIOLATION in @reversible fn '{}': self-xorshift amount {k} must be in 1..{}",
                            f.name,
                            width - 1
                        ));
                    }
                } else if expr_may_alias_place(rhs, target, consts) {
                    return Err(format!(
                        "REVERSIBILITY VIOLATION in @reversible fn '{}': RHS of '^=' may alias target place (only bijective self-xorshift `x ^= x >>> k` or `x ^= x << k`, or provably disjoint indices, are allowed!)",
                        f.name
                    ));
                }
            }
            Stmt::RevOp { target, rhs, .. } => {
                if target_indices_may_alias_target(target, consts)
                    || expr_may_alias_place(rhs, target, consts)
                {
                    return Err(format!(
                        "REVERSIBILITY VIOLATION in @reversible fn '{}': RHS or index expression may alias target place of reversible update (not bijective!)",
                        f.name
                    ));
                }
            }
            Stmt::Swap { .. } => {}
            Stmt::ExprStmt(Expr::Call(nm, _)) if rev_fns.contains(nm) => {}
            _ => {
                return Err(format!(
                    "REVERSIBILITY VIOLATION in @reversible fn '{}': only `^=`, `+=`, `-=`, `*=` (odd const), `swap(...)`, and `@reversible` calls are allowed!",
                    f.name
                ));
            }
        }
    }
    Ok(())
}

fn synthesize_inverse_fn(
    f: &FnDef,
    rev_fns: &HashSet<String>,
    consts: &HashMap<String, (Type, i64)>,
    buffers: &HashMap<String, BufferLayout>,
    structs: &HashMap<String, StructLayout>,
) -> FnDef {
    let mut rev_stmts = Vec::with_capacity(f.body.stmts.len());
    for st in f.body.stmts.iter().rev() {
        match st {
            Stmt::RevOp { op: RevOpKind::MulEq, target, rhs } => {
                let c = eval_const(rhs, consts).expect("validated odd const");
                let ty = infer_rev_place_ty(target, f, buffers, structs);
                let inv_val: i64 = match ty {
                    Type::I64 => mod_inv_u64(c as u64) as i64,
                    _ => mod_inv_u32(c as u32) as i32 as i64,
                };
                rev_stmts.push(Stmt::RevOp {
                    op: RevOpKind::MulEq,
                    target: target.clone(),
                    rhs: Expr::Int(inv_val),
                });
            }
            Stmt::RevOp { op: RevOpKind::XorEq, target, rhs }
                if match_self_xorshift(target, rhs, consts).is_some() =>
            {
                // Invert `x ^= x >>> k` or `x ^= x << k` via doubling chain: k, 2k, 4k, ... < width
                let (shift_op, k) = match_self_xorshift(target, rhs, consts).expect("validated xorshift");
                let ty = infer_rev_place_ty(target, f, buffers, structs);
                let width = if ty == Type::I64 { 64 } else { 32 };
                let mut step = k;
                while step < width {
                    rev_stmts.push(Stmt::RevOp {
                        op: RevOpKind::XorEq,
                        target: target.clone(),
                        rhs: Expr::Bin(shift_op, Box::new(target.clone()), Box::new(Expr::Int(step))),
                    });
                    step *= 2;
                }
            }
            Stmt::RevOp { op, target, rhs } => {
                let inv_op = match op {
                    RevOpKind::XorEq => RevOpKind::XorEq,
                    RevOpKind::AddEq => RevOpKind::SubEq,
                    RevOpKind::SubEq => RevOpKind::AddEq,
                    RevOpKind::MulEq => unreachable!(),
                };
                rev_stmts.push(Stmt::RevOp {
                    op: inv_op,
                    target: target.clone(),
                    rhs: rhs.clone(),
                });
            }
            Stmt::Swap { a, b } => rev_stmts.push(Stmt::Swap { a: a.clone(), b: b.clone() }),
            Stmt::ExprStmt(Expr::Call(nm, args)) if rev_fns.contains(nm) => {
                rev_stmts.push(Stmt::ExprStmt(Expr::Call(format!("inv_{nm}"), args.clone())));
            }
            other => rev_stmts.push(other.clone()),
        }
    }
    FnDef {
        exported: f.exported,
        inline_hint: f.inline_hint,
        kind: FnKind::Reversible,
        name: format!("inv_{}", f.name),
        params: f.params.clone(),
        ret: f.ret.clone(),
        body: Block { stmts: rev_stmts, tail: None },
        span: f.span.clone(),
    }
}
