//! Pure `i32` expression DAG lowering for combinational kernels.

use std::collections::HashMap;

use crate::ast::*;

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum IrExpr {
    Var(usize),
    Const(i32),
    Add(Box<IrExpr>, Box<IrExpr>),
    Sub(Box<IrExpr>, Box<IrExpr>),
    Mul(Box<IrExpr>, Box<IrExpr>),
    BitAnd(Box<IrExpr>, Box<IrExpr>),
    BitOr(Box<IrExpr>, Box<IrExpr>),
    BitXor(Box<IrExpr>, Box<IrExpr>),
    Shl(Box<IrExpr>, u32),
    ShrS(Box<IrExpr>, u32),
    ShrU(Box<IrExpr>, u32),
}

#[derive(Debug, Clone)]
pub enum Val {
    Scalar(IrExpr),
    Struct(String, HashMap<String, Val>),
}

#[derive(Debug, Clone)]
pub struct LoweredKernel {
    pub name: String,
    pub params: Vec<String>,
    pub expr: IrExpr,
}

#[allow(dead_code)]
impl IrExpr {
    pub fn eval(&self, env: &[i32]) -> i32 {
        match self {
            IrExpr::Var(i) => env[*i],
            IrExpr::Const(c) => *c,
            IrExpr::Add(a, b) => a.eval(env).wrapping_add(b.eval(env)),
            IrExpr::Sub(a, b) => a.eval(env).wrapping_sub(b.eval(env)),
            IrExpr::Mul(a, b) => a.eval(env).wrapping_mul(b.eval(env)),
            IrExpr::BitAnd(a, b) => a.eval(env) & b.eval(env),
            IrExpr::BitOr(a, b) => a.eval(env) | b.eval(env),
            IrExpr::BitXor(a, b) => a.eval(env) ^ b.eval(env),
            IrExpr::Shl(a, k) => a.eval(env).wrapping_shl(*k & 31),
            IrExpr::ShrS(a, k) => a.eval(env).wrapping_shr(*k & 31),
            IrExpr::ShrU(a, k) => ((a.eval(env) as u32).wrapping_shr(*k & 31)) as i32,
        }
    }
}

/// Returns true iff the entire program consists solely of pure combinational `i32` kernels.
pub fn is_pure_kernel_program(prog: &Program) -> bool {
    if prog.memory_pages.is_some() || !prog.buffers.is_empty() || !prog.enums.is_empty() {
        return false;
    }
    if prog.structs.iter().any(|s| s.ownership != Ownership::Copy) {
        return false;
    }
    for f in &prog.fns {
        if f.kind != FnKind::Normal {
            return false;
        }
        if matches!(
            f.ret,
            Type::I64
                | Type::V128
                | Type::Void
                | Type::U8
                | Type::U16
                | Type::Fix16
                | Type::Ref(_)
                | Type::RefMut(_)
                | Type::Slice(_)
                | Type::SliceMut(_)
        ) {
            return false;
        }
        if f.params.iter().any(|(_, t)| {
            matches!(
                t,
                Type::I64
                    | Type::V128
                    | Type::Void
                    | Type::U8
                    | Type::U16
                    | Type::Fix16
                    | Type::Ref(_)
                    | Type::RefMut(_)
                    | Type::Slice(_)
                    | Type::SliceMut(_)
            )
        }) {
            return false;
        }
        if !block_is_pure(&f.body) {
            return false;
        }
    }
    true
}

fn block_is_pure(b: &Block) -> bool {
    for st in &b.stmts {
        match st {
            Stmt::Let { ty, expr, .. } => {
                if matches!(ty, Some(Type::I64) | Some(Type::Void)) || !expr_is_pure(expr) {
                    return false;
                }
            }
            _ => return false,
        }
    }
    match &b.tail {
        Some(e) => expr_is_pure(e),
        None => false,
    }
}

fn expr_is_pure(e: &Expr) -> bool {
    match e {
        Expr::Int(_) | Expr::Var(_) => true,
        Expr::Neg(x) => expr_is_pure(x),
        Expr::Bin(op, a, b) => {
            matches!(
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
            ) && expr_is_pure(a)
                && expr_is_pure(b)
        }
        Expr::Call(name, args) => {
            !matches!(
                name.as_str(),
                "load32"
                    | "load16u"
                    | "load8u"
                    | "load64"
                    | "store32"
                    | "store16"
                    | "store8"
                    | "store64"
                    | "i64"
                    | "u64"
                    | "i32"
                    | "clz"
                    | "ctz"
                    | "popcnt"
                    | "select"
                    | "min"
                    | "max"
                    | "abs"
                    | "lt_u"
                    | "le_u"
                    | "gt_u"
                    | "ge_u"
                    | "div_const"
                    | "mod_const"
                    | "div_u_const"
                    | "mod_u_const"
                    | "div_exact_const"
                    | "is_div_const"
                    | "trap"
            ) && args.iter().all(expr_is_pure)
        }
        Expr::StructLit(_, fs) => fs.iter().all(|(_, x)| expr_is_pure(x)),
        Expr::Field(base, _) => expr_is_pure(base),
        Expr::Index(_, _)
        | Expr::Ref(_)
        | Expr::RefMut(_)
        | Expr::IfExpr { .. }
        | Expr::EnumLit(_, _, _)
        | Expr::Match { .. } => false,
    }
}

pub fn lower_program(prog: &Program) -> Result<Vec<LoweredKernel>, String> {
    let fn_map: HashMap<String, &FnDef> = prog.fns.iter().map(|f| (f.name.clone(), f)).collect();
    let mut kernels = Vec::new();
    for f in &prog.fns {
        if !f.exported {
            continue;
        }
        let mut env = HashMap::new();
        let mut params = Vec::new();
        for (idx, (pname, pty)) in f.params.iter().enumerate() {
            if *pty != Type::I32 {
                return Err(format!(
                    "exported pure kernel '{}' param '{}' must be scalar i32",
                    f.name, pname
                ));
            }
            params.push(pname.clone());
            env.insert(pname.clone(), Val::Scalar(IrExpr::Var(idx)));
        }
        let val = lower_block(&f.body, &env, &fn_map, 0)?;
        match val {
            Val::Scalar(expr) => kernels.push(LoweredKernel {
                name: f.name.clone(),
                params,
                expr,
            }),
            Val::Struct(sn, _) => {
                return Err(format!(
                    "exported pure kernel '{}' cannot return struct '{sn}'",
                    f.name
                ));
            }
        }
    }
    Ok(kernels)
}

fn lower_block(
    blk: &Block,
    env: &HashMap<String, Val>,
    fns: &HashMap<String, &FnDef>,
    depth: usize,
) -> Result<Val, String> {
    if depth > 64 {
        return Err("max inline call depth exceeded (recursion not allowed in pure kernels)".into());
    }
    let mut local = env.clone();
    for st in &blk.stmts {
        match st {
            Stmt::Let { name, expr, .. } => {
                let v = lower_expr(expr, &local, fns, depth)?;
                local.insert(name.clone(), v);
            }
            _ => return Err("imperative statement inside pure kernel".into()),
        }
    }
    let tail = blk
        .tail
        .as_ref()
        .ok_or_else(|| "pure kernel block must end with an expression".to_string())?;
    lower_expr(tail, &local, fns, depth)
}

fn expect_scalar(v: Val, ctx: &str) -> Result<IrExpr, String> {
    match v {
        Val::Scalar(e) => Ok(e),
        Val::Struct(s, _) => Err(format!("expected scalar i32 in {ctx}, got struct '{s}'")),
    }
}

fn eval_const_shift(e: &IrExpr) -> Result<u32, String> {
    match e {
        IrExpr::Const(c) if (0..32).contains(c) => Ok(*c as u32),
        IrExpr::Const(c) => Err(format!("shift amount {c} out of range 0..31")),
        _ => Err("shift amount in pure kernel must be a compile-time constant".into()),
    }
}

fn lower_expr(
    e: &Expr,
    env: &HashMap<String, Val>,
    fns: &HashMap<String, &FnDef>,
    depth: usize,
) -> Result<Val, String> {
    match e {
        Expr::Int(v) => Ok(Val::Scalar(IrExpr::Const(*v as i32))),
        Expr::Var(name) => env
            .get(name)
            .cloned()
            .ok_or_else(|| format!("unknown variable '{name}'")),
        Expr::Neg(x) => {
            let xv = expect_scalar(lower_expr(x, env, fns, depth)?, "negation")?;
            Ok(Val::Scalar(IrExpr::Sub(
                Box::new(IrExpr::Const(0)),
                Box::new(xv),
            )))
        }
        Expr::Bin(op, a, b) => {
            let av = expect_scalar(lower_expr(a, env, fns, depth)?, "binary lhs")?;
            let bv = expect_scalar(lower_expr(b, env, fns, depth)?, "binary rhs")?;
            let expr = match op {
                BinOp::Add => IrExpr::Add(Box::new(av), Box::new(bv)),
                BinOp::Sub => IrExpr::Sub(Box::new(av), Box::new(bv)),
                BinOp::Mul => IrExpr::Mul(Box::new(av), Box::new(bv)),
                BinOp::And => IrExpr::BitAnd(Box::new(av), Box::new(bv)),
                BinOp::Or => IrExpr::BitOr(Box::new(av), Box::new(bv)),
                BinOp::Xor => IrExpr::BitXor(Box::new(av), Box::new(bv)),
                BinOp::Shl => IrExpr::Shl(Box::new(av), eval_const_shift(&bv)?),
                BinOp::ShrS => IrExpr::ShrS(Box::new(av), eval_const_shift(&bv)?),
                BinOp::ShrU => IrExpr::ShrU(Box::new(av), eval_const_shift(&bv)?),
                _ => return Err(format!("unsupported op {:?} in pure kernel", op)),
            };
            Ok(Val::Scalar(expr))
        }
        Expr::StructLit(sname, fields) => {
            let mut map = HashMap::new();
            for (fname, fexpr) in fields {
                map.insert(fname.clone(), lower_expr(fexpr, env, fns, depth)?);
            }
            Ok(Val::Struct(sname.clone(), map))
        }
        Expr::Field(base, fname) => match lower_expr(base, env, fns, depth)? {
            Val::Struct(sn, mut map) => map
                .remove(fname)
                .ok_or_else(|| format!("struct '{sn}' has no field '{fname}'")),
            Val::Scalar(_) => Err(format!("cannot access field '.{fname}' on scalar i32")),
        },
        Expr::Call(fname, args) => {
            let fdef = fns
                .get(fname)
                .ok_or_else(|| format!("unknown function '{fname}'"))?;
            if fdef.params.len() != args.len() {
                return Err(format!(
                    "function '{fname}' expects {} args, got {}",
                    fdef.params.len(),
                    args.len()
                ));
            }
            let mut call_env = HashMap::new();
            for ((pname, _), arg_expr) in fdef.params.iter().zip(args.iter()) {
                let v = lower_expr(arg_expr, env, fns, depth)?;
                call_env.insert(pname.clone(), v);
            }
            lower_block(&fdef.body, &call_env, fns, depth + 1)
        }
        Expr::Index(_, _)
        | Expr::Ref(_)
        | Expr::RefMut(_)
        | Expr::IfExpr { .. }
        | Expr::EnumLit(_, _, _)
        | Expr::Match { .. } => Err("unsupported expression in pure kernel".into()),
    }
}
