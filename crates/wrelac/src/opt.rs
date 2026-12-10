//! Core IR Optimizer Pipeline (`wrelac/src/opt.rs`)
//!
//! Semantics-preserving compile-time optimizations between `desugar.rs` and `imp.rs`:
//!   1. `inline_before_opt`  : Inlines side-effect-safe & void `inline fn`s (without early `return`) into callers.
//!   2. `fold_and_peephole`  : Constant folding, `+ const` reassociation (feeding `MemArg.offset`),
//!                             algebraic identities, and SIMD128/bitwise fusion (`and+not -> andnot`, `xor(x,x)->0`).
//!   3. `const_prop_and_dce` : Immutable constant/copy propagation, dead constant-branch pruning (collapsing
//!                             constant-tag `enum`/`match`), and dead pure-`let` elimination.
//!   4. `licm`               : Hoists loop-invariant pure `let`s, `lut16`/`v128_const`, and `*_splat` out of loops.
//!   5. `buffer_mem2reg`     : Disjoint-buffer loop-carried constant-address register promotion
//!                             + intra-block load/store forwarding & dead-store elimination.

use std::collections::{HashMap, HashSet};

use crate::ast::*;
use crate::builtins::{is_load_builtin, is_pure_builtin, is_store_builtin};
use crate::desugar::BufferLayout;

#[derive(Debug, Default, Clone)]
pub struct OptStats {
    pub inlined_calls: usize,
    pub const_folds: usize,
    pub simd_peepholes: usize,
    pub dead_branches: usize,
    pub dead_lets: usize,
    pub licm_hoists: usize,
    pub mem2reg_loops: usize,
    pub load_forwards: usize,
    pub dead_stores: usize,
}

pub fn optimize_core(prog: &Program, buffers: &[BufferLayout]) -> (Program, OptStats) {
    let mut out = prog.clone();
    let mut stats = OptStats::default();

    // Build table of inlineable functions (marked `inline fn`, no early `return`)
    let inline_map: HashMap<String, FnDef> = out
        .fns
        .iter()
        .filter(|f| f.inline_hint && !block_has_return(&f.body))
        .map(|f| (f.name.clone(), f.clone()))
        .collect();

    let mut fresh = 0usize;
    for f in &mut out.fns {
        // Pass 0: Uniquely alpha-rename every local `let` binding so lexical shadowing
        // can NEVER alias outer bindings across constant-if folding, DSE, LICM, or mem2reg!
        f.body = uniquify_block(&f.body, &HashMap::new(), &mut fresh);

        // Pass 1: Inline-before-opt (up to 4 rounds for nested @reversible like st_cz -> st_h/st_cnot)
        for _ in 0..4 {
            let before = stats.inlined_calls;
            f.body = inline_block(&f.body, &inline_map, &f.name, &mut fresh, &mut stats);
            if stats.inlined_calls == before {
                break;
            }
        }

        // Pass 1b: Explicit `@unroll(N)` loop unrolling (before fold + mem2reg + MemArg.offset!)
        f.body = unroll_block(&f.body, &mut fresh, &mut stats);

        // Re-uniquify after inlining/unrolling so every downstream pass sees globally unique locals!
        f.body = uniquify_block(&f.body, &HashMap::new(), &mut fresh);

        // Pass 2+3: Fold, SIMD peepholes, const/copy prop, dead branches, DCE (2 rounds)
        for _ in 0..2 {
            fold_block(&mut f.body, &mut stats);
            const_prop_and_dce_fn(f, &mut stats);
        }

        // Pass 4: Loop-Invariant Code Motion (hoist pure lets, lut16, splats out of while loops)
        f.body = licm_block(&f.body, &mut fresh, &mut stats);

        // Pass 5a: Loop-carried constant-address register promotion (`st_r[0]` -> CPU register!)
        let mut fn_mutated = HashSet::new();
        let mut fn_defs = HashSet::new();
        collect_mutated_and_defined(&f.body, &mut fn_mutated, &mut fn_defs);
        let mut addr_defs = HashMap::new();
        collect_imm_addr_defs(&f.body, &fn_mutated, &mut addr_defs);
        f.body = loop_mem2reg_block(&f.body, buffers, &addr_defs, &mut fresh, &mut stats);

        // Pass 5b: Intra-block load/store forwarding + dead store elimination (`st_h(q); st_s(q)`!)
        let mut fn_mutated2 = HashSet::new();
        let mut fn_defs2 = HashSet::new();
        collect_mutated_and_defined(&f.body, &mut fn_mutated2, &mut fn_defs2);
        let mut addr_defs2 = HashMap::new();
        collect_imm_addr_defs(&f.body, &fn_mutated2, &mut addr_defs2);
        f.body = local_mem2reg_block(&f.body, buffers, &addr_defs2, &mut fresh, &mut stats);

        // Final cleanup pass (reassociation + fold + DCE after mem2reg/LICM)
        fold_block(&mut f.body, &mut stats);
        const_prop_and_dce_fn(f, &mut stats);
    }

    (out, stats)
}

// ============================================================================
// Pass 0: Globally Unique Local Alpha-Renaming (Eliminates All Shadowing Bugs)
// ============================================================================

fn uniquify_expr(e: &Expr, env: &HashMap<String, String>, fresh: &mut usize) -> Expr {
    match e {
        Expr::Int(v) => Expr::Int(*v),
        Expr::Var(v) => Expr::Var(env.get(v).cloned().unwrap_or_else(|| v.clone())),
        Expr::Neg(x) => Expr::Neg(Box::new(uniquify_expr(x, env, fresh))),
        Expr::Bin(op, a, b) => Expr::Bin(
            *op,
            Box::new(uniquify_expr(a, env, fresh)),
            Box::new(uniquify_expr(b, env, fresh)),
        ),
        Expr::Call(nm, args) => Expr::Call(
            nm.clone(),
            args.iter().map(|a| uniquify_expr(a, env, fresh)).collect(),
        ),
        Expr::IfExpr { cond, then_blk, else_blk } => Expr::IfExpr {
            cond: Box::new(uniquify_expr(cond, env, fresh)),
            then_blk: uniquify_block(then_blk, env, fresh),
            else_blk: uniquify_block(else_blk, env, fresh),
        },
        other => other.clone(),
    }
}

fn uniquify_block(b: &Block, env: &HashMap<String, String>, fresh: &mut usize) -> Block {
    let mut local_env = env.clone();
    let mut stmts = Vec::with_capacity(b.stmts.len());
    for s in &b.stmts {
        match s {
            Stmt::Let { name, ty, expr } => {
                let ne = uniquify_expr(expr, &local_env, fresh);
                *fresh += 1;
                let nn = format!("__l{}_{name}", *fresh);
                local_env.insert(name.clone(), nn.clone());
                stmts.push(Stmt::Let { name: nn, ty: ty.clone(), expr: ne });
            }
            Stmt::Assign { name, expr } => {
                let ne = uniquify_expr(expr, &local_env, fresh);
                let nn = local_env.get(name).cloned().unwrap_or_else(|| name.clone());
                stmts.push(Stmt::Assign { name: nn, expr: ne });
            }
            Stmt::ExprStmt(e) => stmts.push(Stmt::ExprStmt(uniquify_expr(e, &local_env, fresh))),
            Stmt::If { cond, then_blk, else_blk } => stmts.push(Stmt::If {
                cond: uniquify_expr(cond, &local_env, fresh),
                then_blk: uniquify_block(then_blk, &local_env, fresh),
                else_blk: else_blk.as_ref().map(|eb| uniquify_block(eb, &local_env, fresh)),
            }),
            Stmt::While { cond, body, unroll } => stmts.push(Stmt::While {
                cond: uniquify_expr(cond, &local_env, fresh),
                body: uniquify_block(body, &local_env, fresh),
                unroll: *unroll,
            }),
            Stmt::Return(o) => stmts.push(Stmt::Return(
                o.as_ref().map(|e| uniquify_expr(e, &local_env, fresh)),
            )),
            Stmt::Break => stmts.push(Stmt::Break),
            other => stmts.push(other.clone()),
        }
    }
    let tail = b.tail.as_ref().map(|t| Box::new(uniquify_expr(t, &local_env, fresh)));
    Block { stmts, tail }
}

// ============================================================================
// Pureness & Helpers
// ============================================================================

fn is_pure_no_mem(e: &Expr) -> bool {
    match e {
        Expr::Int(_) | Expr::Var(_) => true,
        Expr::Neg(x) => is_pure_no_mem(x),
        Expr::Bin(_, a, b) => is_pure_no_mem(a) && is_pure_no_mem(b),
        Expr::Call(nm, args) => is_pure_builtin(nm) && args.iter().all(is_pure_no_mem),
        Expr::IfExpr { cond, then_blk, else_blk } => {
            is_pure_no_mem(cond) && block_is_pure_no_mem(then_blk) && block_is_pure_no_mem(else_blk)
        }
        _ => false,
    }
}

fn block_is_pure_no_mem(b: &Block) -> bool {
    b.stmts.iter().all(|s| match s {
        Stmt::Let { expr, .. } => is_pure_no_mem(expr),
        _ => false,
    }) && b.tail.as_deref().map(is_pure_no_mem).unwrap_or(true)
}

fn block_has_return(b: &Block) -> bool {
    for s in &b.stmts {
        match s {
            Stmt::Return(_) => return true,
            Stmt::If { then_blk, else_blk, .. } => {
                if block_has_return(then_blk) || else_blk.as_ref().map(block_has_return).unwrap_or(false) {
                    return true;
                }
            }
            Stmt::While { body, .. } => {
                if block_has_return(body) {
                    return true;
                }
            }
            _ => {}
        }
    }
    false
}

fn block_has_control_or_store(b: &Block) -> bool {
    for s in &b.stmts {
        match s {
            Stmt::Let { expr, .. } => {
                if !is_pure_no_mem(expr) {
                    return true;
                }
            }
            _ => return true,
        }
    }
    b.tail.as_deref().map(|t| !is_pure_no_mem(t)).unwrap_or(false)
}

fn collect_expr_vars(e: &Expr, out: &mut HashSet<String>) {
    match e {
        Expr::Var(v) => { out.insert(v.clone()); }
        Expr::Neg(x) | Expr::Ref(x) | Expr::RefMut(x) | Expr::Field(x, _) => collect_expr_vars(x, out),
        Expr::Bin(_, a, b) | Expr::Index(a, b) => {
            collect_expr_vars(a, out);
            collect_expr_vars(b, out);
        }
        Expr::Call(_, args) => {
            for a in args { collect_expr_vars(a, out); }
        }
        Expr::IfExpr { cond, then_blk, else_blk } => {
            collect_expr_vars(cond, out);
            collect_block_vars(then_blk, out);
            collect_block_vars(else_blk, out);
        }
        _ => {}
    }
}

fn collect_block_vars(b: &Block, out: &mut HashSet<String>) {
    for s in &b.stmts {
        match s {
            Stmt::Let { expr, .. } | Stmt::Assign { expr, .. } | Stmt::ExprStmt(expr) => {
                collect_expr_vars(expr, out);
            }
            Stmt::If { cond, then_blk, else_blk } => {
                collect_expr_vars(cond, out);
                collect_block_vars(then_blk, out);
                if let Some(eb) = else_blk { collect_block_vars(eb, out); }
            }
            Stmt::While { cond, body, .. } => {
                collect_expr_vars(cond, out);
                collect_block_vars(body, out);
            }
            Stmt::Return(Some(e)) => collect_expr_vars(e, out),
            _ => {}
        }
    }
    if let Some(t) = &b.tail {
        collect_expr_vars(t, out);
    }
}

fn collect_mutated_and_defined_expr(e: &Expr, mut_vars: &mut HashSet<String>, def_vars: &mut HashSet<String>) {
    match e {
        Expr::Neg(x) | Expr::Ref(x) | Expr::RefMut(x) | Expr::Field(x, _) => {
            collect_mutated_and_defined_expr(x, mut_vars, def_vars);
        }
        Expr::Bin(_, a, b) | Expr::Index(a, b) => {
            collect_mutated_and_defined_expr(a, mut_vars, def_vars);
            collect_mutated_and_defined_expr(b, mut_vars, def_vars);
        }
        Expr::Call(_, args) => {
            for a in args {
                collect_mutated_and_defined_expr(a, mut_vars, def_vars);
            }
        }
        Expr::IfExpr { cond, then_blk, else_blk } => {
            collect_mutated_and_defined_expr(cond, mut_vars, def_vars);
            collect_mutated_and_defined(then_blk, mut_vars, def_vars);
            collect_mutated_and_defined(else_blk, mut_vars, def_vars);
        }
        _ => {}
    }
}

fn collect_mutated_and_defined(b: &Block, mut_vars: &mut HashSet<String>, def_vars: &mut HashSet<String>) {
    for s in &b.stmts {
        match s {
            Stmt::Let { name, expr, .. } => {
                def_vars.insert(name.clone());
                collect_mutated_and_defined_expr(expr, mut_vars, def_vars);
            }
            Stmt::Assign { name, expr } => {
                mut_vars.insert(name.clone());
                collect_mutated_and_defined_expr(expr, mut_vars, def_vars);
            }
            Stmt::ExprStmt(expr) => collect_mutated_and_defined_expr(expr, mut_vars, def_vars),
            Stmt::If { cond, then_blk, else_blk } => {
                collect_mutated_and_defined_expr(cond, mut_vars, def_vars);
                collect_mutated_and_defined(then_blk, mut_vars, def_vars);
                if let Some(eb) = else_blk { collect_mutated_and_defined(eb, mut_vars, def_vars); }
            }
            Stmt::While { cond, body, .. } => {
                collect_mutated_and_defined_expr(cond, mut_vars, def_vars);
                collect_mutated_and_defined(body, mut_vars, def_vars);
            }
            Stmt::Return(Some(e)) => collect_mutated_and_defined_expr(e, mut_vars, def_vars),
            _ => {}
        }
    }
    if let Some(t) = &b.tail {
        collect_mutated_and_defined_expr(t, mut_vars, def_vars);
    }
}

fn expr_structurally_eq(a: &Expr, b: &Expr) -> bool {
    match (a, b) {
        (Expr::Int(x), Expr::Int(y)) => x == y,
        (Expr::Var(x), Expr::Var(y)) => x == y,
        (Expr::Neg(x), Expr::Neg(y)) => expr_structurally_eq(x, y),
        (Expr::Bin(o1, a1, b1), Expr::Bin(o2, a2, b2)) => {
            o1 == o2 && expr_structurally_eq(a1, a2) && expr_structurally_eq(b1, b2)
        }
        (Expr::Call(n1, a1), Expr::Call(n2, a2)) => {
            n1 == n2
                && a1.len() == a2.len()
                && a1.iter().zip(a2.iter()).all(|(x, y)| expr_structurally_eq(x, y))
        }
        _ => false,
    }
}

fn expr_key(e: &Expr) -> Option<String> {
    match e {
        Expr::Int(v) => Some(format!("{v}")),
        Expr::Var(v) => Some(format!("${v}")),
        Expr::Neg(x) => Some(format!("(-{})", expr_key(x)?)),
        Expr::Bin(op, a, b) => Some(format!("({:?} {} {})", op, expr_key(a)?, expr_key(b)?)),
        Expr::Call(nm, args) if is_pure_builtin(nm) => {
            let mut parts = Vec::with_capacity(args.len());
            for a in args {
                parts.push(expr_key(a)?);
            }
            Some(format!("{nm}({})", parts.join(",")))
        }
        _ => None,
    }
}

// ============================================================================
// Pass 1: Inline-Before-Opt (void inline fns + pure-value inline fns)
// ============================================================================

fn alpha_rename_expr(e: &Expr, ren: &HashMap<String, String>) -> Expr {
    match e {
        Expr::Int(v) => Expr::Int(*v),
        Expr::Var(v) => Expr::Var(ren.get(v).cloned().unwrap_or_else(|| v.clone())),
        Expr::Neg(x) => Expr::Neg(Box::new(alpha_rename_expr(x, ren))),
        Expr::Bin(op, a, b) => Expr::Bin(
            *op,
            Box::new(alpha_rename_expr(a, ren)),
            Box::new(alpha_rename_expr(b, ren)),
        ),
        Expr::Call(nm, args) => Expr::Call(
            nm.clone(),
            args.iter().map(|a| alpha_rename_expr(a, ren)).collect(),
        ),
        Expr::IfExpr { cond, then_blk, else_blk } => Expr::IfExpr {
            cond: Box::new(alpha_rename_expr(cond, ren)),
            then_blk: alpha_rename_block(then_blk, ren),
            else_blk: alpha_rename_block(else_blk, ren),
        },
        other => other.clone(),
    }
}

fn alpha_rename_block(b: &Block, ren: &HashMap<String, String>) -> Block {
    let mut local_ren = ren.clone();
    let mut stmts = Vec::with_capacity(b.stmts.len());
    for s in &b.stmts {
        match s {
            Stmt::Let { name, ty, expr } => {
                let ne = alpha_rename_expr(expr, &local_ren);
                let new_name = ren.get("__prefix").map(|p| format!("{p}_{name}")).unwrap_or_else(|| name.clone());
                local_ren.insert(name.clone(), new_name.clone());
                stmts.push(Stmt::Let { name: new_name, ty: ty.clone(), expr: ne });
            }
            Stmt::Assign { name, expr } => {
                let ne = alpha_rename_expr(expr, &local_ren);
                let nn = local_ren.get(name).cloned().unwrap_or_else(|| name.clone());
                stmts.push(Stmt::Assign { name: nn, expr: ne });
            }
            Stmt::If { cond, then_blk, else_blk } => stmts.push(Stmt::If {
                cond: alpha_rename_expr(cond, &local_ren),
                then_blk: alpha_rename_block(then_blk, &local_ren),
                else_blk: else_blk.as_ref().map(|eb| alpha_rename_block(eb, &local_ren)),
            }),
            Stmt::While { cond, body, unroll } => stmts.push(Stmt::While {
                cond: alpha_rename_expr(cond, &local_ren),
                body: alpha_rename_block(body, &local_ren),
                unroll: *unroll,
            }),
            Stmt::Break => stmts.push(Stmt::Break),
            Stmt::Return(o) => stmts.push(Stmt::Return(o.as_ref().map(|e| alpha_rename_expr(e, &local_ren)))),
            Stmt::ExprStmt(e) => stmts.push(Stmt::ExprStmt(alpha_rename_expr(e, &local_ren))),
            other => stmts.push(other.clone()),
        }
    }
    let tail = b.tail.as_ref().map(|t| Box::new(alpha_rename_expr(t, &local_ren)));
    Block { stmts, tail }
}

fn inline_expr(
    e: &Expr,
    inline_map: &HashMap<String, FnDef>,
    cur_fn: &str,
    fresh: &mut usize,
    hoist: &mut Vec<Stmt>,
    allow_hoist: bool,
    stats: &mut OptStats,
) -> Expr {
    match e {
        Expr::Int(_) | Expr::Var(_) => e.clone(),
        Expr::Neg(x) => Expr::Neg(Box::new(inline_expr(
            x, inline_map, cur_fn, fresh, hoist, allow_hoist, stats,
        ))),
        Expr::Bin(op, a, b) => {
            let na = inline_expr(a, inline_map, cur_fn, fresh, hoist, allow_hoist, stats);
            // NEVER hoist inlined argument evaluations across short-circuit `&&`/`||` or past a
            // preceding side-effecting/trapping LHS expression!
            let b_allow = allow_hoist
                && !matches!(op, BinOp::LogAnd | BinOp::LogOr)
                && is_pure_no_mem(&na);
            let nb = inline_expr(b, inline_map, cur_fn, fresh, hoist, b_allow, stats);
            Expr::Bin(*op, Box::new(na), Box::new(nb))
        }
        Expr::Call(nm, args) => {
            let mut arg_allow = allow_hoist;
            let mut nargs = Vec::with_capacity(args.len());
            for a in args {
                let na = inline_expr(a, inline_map, cur_fn, fresh, hoist, arg_allow, stats);
                if !is_pure_no_mem(&na) {
                    arg_allow = false;
                }
                nargs.push(na);
            }
            if allow_hoist && nm != cur_fn {
                if let Some(fdef) = inline_map.get(nm) {
                    if fdef.ret != Type::Void
                        && nargs.len() == fdef.params.len()
                        && !block_has_control_or_store(&fdef.body)
                        && fdef.body.tail.is_some()
                    {
                        *fresh += 1;
                        let tag = format!("__i{}", *fresh);
                        let mut ren = HashMap::new();
                        ren.insert("__prefix".to_string(), tag.clone());
                        for ((pname, pty), arg) in fdef.params.iter().zip(nargs.into_iter()) {
                            let pn = format!("{tag}_{pname}");
                            hoist.push(Stmt::Let {
                                name: pn.clone(),
                                ty: Some(pty.clone()),
                                expr: arg,
                            });
                            ren.insert(pname.clone(), pn);
                        }
                        let renamed = alpha_rename_block(&fdef.body, &ren);
                        hoist.extend(renamed.stmts);
                        stats.inlined_calls += 1;
                        return *renamed.tail.unwrap();
                    }
                }
            }
            Expr::Call(nm.clone(), nargs)
        }
        Expr::IfExpr { cond, then_blk, else_blk } => Expr::IfExpr {
            cond: Box::new(inline_expr(cond, inline_map, cur_fn, fresh, hoist, allow_hoist, stats)),
            then_blk: inline_block(then_blk, inline_map, cur_fn, fresh, stats),
            else_blk: inline_block(else_blk, inline_map, cur_fn, fresh, stats),
        },
        other => other.clone(),
    }
}

fn inline_block(
    b: &Block,
    inline_map: &HashMap<String, FnDef>,
    cur_fn: &str,
    fresh: &mut usize,
    stats: &mut OptStats,
) -> Block {
    let mut out_stmts = Vec::with_capacity(b.stmts.len());
    for s in &b.stmts {
        match s {
            Stmt::ExprStmt(Expr::Call(nm, args)) if nm != cur_fn && inline_map.contains_key(nm) => {
                let fdef = &inline_map[nm];
                if fdef.ret == Type::Void && args.len() == fdef.params.len() {
                    let mut arg_allow = true;
                    let mut nargs = Vec::with_capacity(args.len());
                    for a in args {
                        let na = inline_expr(a, inline_map, cur_fn, fresh, &mut out_stmts, arg_allow, stats);
                        if !is_pure_no_mem(&na) {
                            arg_allow = false;
                        }
                        nargs.push(na);
                    }
                    *fresh += 1;
                    let tag = format!("__i{}", *fresh);
                    let mut ren = HashMap::new();
                    ren.insert("__prefix".to_string(), tag.clone());
                    for ((pname, pty), arg) in fdef.params.iter().zip(nargs.into_iter()) {
                        let pn = format!("{tag}_{pname}");
                        out_stmts.push(Stmt::Let {
                            name: pn.clone(),
                            ty: Some(pty.clone()),
                            expr: arg,
                        });
                        ren.insert(pname.clone(), pn);
                    }
                    let renamed = alpha_rename_block(&fdef.body, &ren);
                    out_stmts.extend(renamed.stmts);
                    stats.inlined_calls += 1;
                    continue;
                }
                let e = inline_expr(&Expr::Call(nm.clone(), args.clone()), inline_map, cur_fn, fresh, &mut out_stmts, true, stats);
                out_stmts.push(Stmt::ExprStmt(e));
            }
            Stmt::Let { name, ty, expr } => {
                let ne = inline_expr(expr, inline_map, cur_fn, fresh, &mut out_stmts, true, stats);
                out_stmts.push(Stmt::Let { name: name.clone(), ty: ty.clone(), expr: ne });
            }
            Stmt::Assign { name, expr } => {
                let ne = inline_expr(expr, inline_map, cur_fn, fresh, &mut out_stmts, true, stats);
                out_stmts.push(Stmt::Assign { name: name.clone(), expr: ne });
            }
            Stmt::ExprStmt(e) => {
                let ne = inline_expr(e, inline_map, cur_fn, fresh, &mut out_stmts, true, stats);
                out_stmts.push(Stmt::ExprStmt(ne));
            }
            Stmt::If { cond, then_blk, else_blk } => {
                let nc = inline_expr(cond, inline_map, cur_fn, fresh, &mut out_stmts, true, stats);
                let tb = inline_block(then_blk, inline_map, cur_fn, fresh, stats);
                let eb = else_blk.as_ref().map(|b| inline_block(b, inline_map, cur_fn, fresh, stats));
                out_stmts.push(Stmt::If { cond: nc, then_blk: tb, else_blk: eb });
            }
            Stmt::While { cond, body, unroll } => {
                // Do not hoist condition inline into before-loop; inline inside body
                let nb = inline_block(body, inline_map, cur_fn, fresh, stats);
                out_stmts.push(Stmt::While { cond: cond.clone(), body: nb, unroll: *unroll });
            }
            Stmt::Return(Some(e)) => {
                let ne = inline_expr(e, inline_map, cur_fn, fresh, &mut out_stmts, true, stats);
                out_stmts.push(Stmt::Return(Some(ne)));
            }
            other => out_stmts.push(other.clone()),
        }
    }
    let tail = b
        .tail
        .as_ref()
        .map(|t| Box::new(inline_expr(t, inline_map, cur_fn, fresh, &mut out_stmts, true, stats)));
    Block { stmts: out_stmts, tail }
}

// ============================================================================
// Pass 2: Algebraic / Constant Folding + Reassociation + SIMD128 Peepholes
// ============================================================================

fn safe_small_int(v: i64) -> bool {
    v >= -(1 << 28) && v <= (1 << 28)
}

fn fold_expr(e: &mut Expr, stats: &mut OptStats) {
    match e {
        Expr::Int(_) | Expr::Var(_) => return,
        Expr::Neg(x) => {
            fold_expr(x, stats);
            if let Expr::Int(v) = **x {
                if safe_small_int(v) {
                    *e = Expr::Int(-v);
                    stats.const_folds += 1;
                }
            }
            return;
        }
        Expr::Bin(op, a, b) => {
            fold_expr(a, stats);
            fold_expr(b, stats);

            // Canonicalize `const + x` -> `x + const` so constant offsets bubble right!
            if matches!(op, BinOp::Add | BinOp::Mul | BinOp::And | BinOp::Or | BinOp::Xor) {
                if matches!(**a, Expr::Int(_)) && !matches!(**b, Expr::Int(_)) {
                    std::mem::swap(a, b);
                }
            }

            // Reassociate `(x + c1) + c2` -> `x + (c1 + c2)` (feeds MemArg.offset!)
            if *op == BinOp::Add {
                if let Expr::Int(c2) = **b {
                    if let Expr::Bin(BinOp::Add, x, c1_box) = a.as_mut() {
                        if let Expr::Int(c1) = **c1_box {
                            if safe_small_int(c1) && safe_small_int(c2) {
                                let sum = c1 + c2;
                                let x_owned = std::mem::replace(x.as_mut(), Expr::Int(0));
                                *e = if sum == 0 {
                                    x_owned
                                } else {
                                    Expr::Bin(BinOp::Add, Box::new(x_owned), Box::new(Expr::Int(sum)))
                                };
                                stats.const_folds += 1;
                                return;
                            }
                        }
                    }
                }
                // Reassociate `(x + c1) + y` -> `(x + y) + c1` ONLY when pure (preserves side-effect order!)
                if !matches!(**b, Expr::Int(_)) && is_pure_no_mem(a) && is_pure_no_mem(b) {
                    if let Expr::Bin(BinOp::Add, x, c1_box) = a.as_mut() {
                        if let Expr::Int(c1) = **c1_box {
                            if safe_small_int(c1) {
                                let x_owned = std::mem::replace(x.as_mut(), Expr::Int(0));
                                let y_owned = std::mem::replace(b.as_mut(), Expr::Int(0));
                                *e = Expr::Bin(
                                    BinOp::Add,
                                    Box::new(Expr::Bin(BinOp::Add, Box::new(x_owned), Box::new(y_owned))),
                                    Box::new(Expr::Int(c1)),
                                );
                                stats.const_folds += 1;
                                return;
                            }
                        }
                    }
                }
                // Reassociate `x + (y + c1)` -> `(x + y) + c1` ONLY when pure
                if !matches!(**a, Expr::Int(_)) && is_pure_no_mem(a) && is_pure_no_mem(b) {
                    if let Expr::Bin(BinOp::Add, y, c1_box) = b.as_mut() {
                        if let Expr::Int(c1) = **c1_box {
                            if safe_small_int(c1) {
                                let x_owned = std::mem::replace(a.as_mut(), Expr::Int(0));
                                let y_owned = std::mem::replace(y.as_mut(), Expr::Int(0));
                                *e = Expr::Bin(
                                    BinOp::Add,
                                    Box::new(Expr::Bin(BinOp::Add, Box::new(x_owned), Box::new(y_owned))),
                                    Box::new(Expr::Int(c1)),
                                );
                                stats.const_folds += 1;
                                return;
                            }
                        }
                    }
                }
            }

            // Distribute `(x + c) << s` -> `(x << s) + (c << s)` (feeds free MemArg.offset!)
            if *op == BinOp::Shl {
                if let Expr::Int(sh) = **b {
                    if sh > 0 && sh < 20 {
                        if let Expr::Bin(BinOp::Add, x, c_box) = a.as_mut() {
                            if let Expr::Int(c) = **c_box {
                                if c >= 0 && (c << sh) <= (1 << 28) {
                                    let x_owned = std::mem::replace(x.as_mut(), Expr::Int(0));
                                    *e = Expr::Bin(
                                        BinOp::Add,
                                        Box::new(Expr::Bin(BinOp::Shl, Box::new(x_owned), Box::new(Expr::Int(sh)))),
                                        Box::new(Expr::Int(c << sh)),
                                    );
                                    stats.const_folds += 1;
                                    return;
                                }
                            }
                        }
                    }
                }
            }

            // Pure constant folding (safe range identical in i32 & i64!)
            if let (Expr::Int(va), Expr::Int(vb)) = (a.as_ref(), b.as_ref()) {
                let folded = match op {
                    BinOp::Add if safe_small_int(*va) && safe_small_int(*vb) => Some(va + vb),
                    BinOp::Sub if safe_small_int(*va) && safe_small_int(*vb) => Some(va - vb),
                    BinOp::Mul if va.abs() <= 32767 && vb.abs() <= 32767 => Some(va * vb),
                    BinOp::Shl if *va >= 0 && *vb >= 0 && *vb < 31 && (*va << *vb) <= 0x7FFF_FFFF => Some(va << vb),
                    BinOp::ShrS if safe_small_int(*va) && *vb >= 0 && *vb < 31 => Some(va >> vb),
                    BinOp::ShrU if *va >= 0 && *va <= 0x7FFF_FFFF && *vb >= 0 && *vb < 31 => Some(va >> vb),
                    BinOp::And if *va >= 0 && *vb >= 0 && *va <= 0x7FFF_FFFF && *vb <= 0x7FFF_FFFF => Some(va & vb),
                    BinOp::Or if *va >= 0 && *vb >= 0 && *va <= 0x7FFF_FFFF && *vb <= 0x7FFF_FFFF => Some(va | vb),
                    BinOp::Xor if *va >= 0 && *vb >= 0 && *va <= 0x7FFF_FFFF && *vb <= 0x7FFF_FFFF => Some(va ^ vb),
                    BinOp::Eq if safe_small_int(*va) && safe_small_int(*vb) => Some(if va == vb { 1 } else { 0 }),
                    BinOp::Ne if safe_small_int(*va) && safe_small_int(*vb) => Some(if va != vb { 1 } else { 0 }),
                    BinOp::LtS if safe_small_int(*va) && safe_small_int(*vb) => Some(if va < vb { 1 } else { 0 }),
                    BinOp::LeS if safe_small_int(*va) && safe_small_int(*vb) => Some(if va <= vb { 1 } else { 0 }),
                    BinOp::GtS if safe_small_int(*va) && safe_small_int(*vb) => Some(if va > vb { 1 } else { 0 }),
                    BinOp::GeS if safe_small_int(*va) && safe_small_int(*vb) => Some(if va >= vb { 1 } else { 0 }),
                    BinOp::LogAnd => Some(if *va != 0 && *vb != 0 { 1 } else { 0 }),
                    BinOp::LogOr => Some(if *va != 0 || *vb != 0 { 1 } else { 0 }),
                    _ => None,
                };
                if let Some(res) = folded {
                    *e = Expr::Int(res);
                    stats.const_folds += 1;
                    return;
                }
            }

            // Algebraic identities
            match (*op, b.as_ref()) {
                (BinOp::Add | BinOp::Sub | BinOp::Or | BinOp::Xor | BinOp::Shl | BinOp::ShrS | BinOp::ShrU, Expr::Int(0)) => {
                    *e = std::mem::replace(a.as_mut(), Expr::Int(0));
                    stats.const_folds += 1;
                    return;
                }
                (BinOp::Mul, Expr::Int(1)) => {
                    *e = std::mem::replace(a.as_mut(), Expr::Int(0));
                    stats.const_folds += 1;
                    return;
                }
                (BinOp::Mul, Expr::Int(k)) if *k > 1 && (*k as u64).is_power_of_two() && *k <= (1 << 30) => {
                    let sh = (*k as u64).trailing_zeros() as i64;
                    let lhs = std::mem::replace(a.as_mut(), Expr::Int(0));
                    *e = Expr::Bin(BinOp::Shl, Box::new(lhs), Box::new(Expr::Int(sh)));
                    stats.const_folds += 1;
                    return;
                }
                _ => {}
            }
            if matches!(op, BinOp::Xor | BinOp::Sub) && is_pure_no_mem(a) && expr_structurally_eq(a, b) {
                *e = Expr::Int(0);
                stats.const_folds += 1;
                return;
            }
        }
        Expr::Call(nm, args) => {
            for a in args.iter_mut() {
                fold_expr(a, stats);
            }
            // SIMD128 & Bitwise Peephole Fusion!
            match nm.as_str() {
                "select" if args.len() == 3 => {
                    if let Expr::Int(c) = args[0] {
                        let chosen = if c != 0 { args[1].clone() } else { args[2].clone() };
                        *e = chosen;
                        stats.const_folds += 1;
                    }
                }
                "v128_and" if args.len() == 2 => {
                    if let Expr::Call(ref n1, ref a1) = args[1] {
                        if n1 == "v128_not" && a1.len() == 1 {
                            let lhs = args[0].clone();
                            let rhs = a1[0].clone();
                            *e = Expr::Call("v128_andnot".into(), vec![lhs, rhs]);
                            stats.simd_peepholes += 1;
                            return;
                        }
                    }
                    if let Expr::Call(ref n0, ref a0) = args[0] {
                        if n0 == "v128_not" && a0.len() == 1 {
                            let lhs = args[1].clone();
                            let rhs = a0[0].clone();
                            *e = Expr::Call("v128_andnot".into(), vec![lhs, rhs]);
                            stats.simd_peepholes += 1;
                            return;
                        }
                    }
                    if is_pure_no_mem(&args[0]) && expr_structurally_eq(&args[0], &args[1]) {
                        *e = args[0].clone();
                        stats.simd_peepholes += 1;
                    }
                }
                "v128_or" if args.len() == 2 => {
                    if is_pure_no_mem(&args[0]) && expr_structurally_eq(&args[0], &args[1]) {
                        *e = args[0].clone();
                        stats.simd_peepholes += 1;
                    }
                }
                "v128_not" if args.len() == 1 => {
                    if let Expr::Call(ref n0, ref a0) = args[0] {
                        if n0 == "v128_not" && a0.len() == 1 {
                            *e = a0[0].clone();
                            stats.simd_peepholes += 1;
                        }
                    }
                }
                "v128_xor" if args.len() == 2 => {
                    if is_pure_no_mem(&args[0]) && expr_structurally_eq(&args[0], &args[1]) {
                        *e = Expr::Call("i32x4_splat".into(), vec![Expr::Int(0)]);
                        stats.simd_peepholes += 1;
                        return;
                    }
                    if let Expr::Call(ref n0, ref a0) = args[0] {
                        if n0 == "v128_xor" && a0.len() == 2 && is_pure_no_mem(&args[1]) {
                            if expr_structurally_eq(&a0[1], &args[1]) {
                                *e = a0[0].clone();
                                stats.simd_peepholes += 1;
                                return;
                            }
                            if expr_structurally_eq(&a0[0], &args[1]) {
                                *e = a0[1].clone();
                                stats.simd_peepholes += 1;
                                return;
                            }
                        }
                    }
                }
                _ => {}
            }
        }
        Expr::IfExpr { cond, then_blk, else_blk } => {
            fold_expr(cond, stats);
            fold_block(then_blk, stats);
            fold_block(else_blk, stats);
            if let Expr::Int(c) = **cond {
                if c != 0 && then_blk.stmts.is_empty() {
                    if let Some(t) = then_blk.tail.take() {
                        *e = *t;
                        stats.dead_branches += 1;
                    }
                } else if c == 0 && else_blk.stmts.is_empty() {
                    if let Some(t) = else_blk.tail.take() {
                        *e = *t;
                        stats.dead_branches += 1;
                    }
                }
            }
        }
        _ => {}
    }
}

fn fold_block(b: &mut Block, stats: &mut OptStats) {
    let mut new_stmts = Vec::with_capacity(b.stmts.len());
    for mut s in std::mem::take(&mut b.stmts) {
        match &mut s {
            Stmt::Let { expr, .. } | Stmt::Assign { expr, .. } | Stmt::ExprStmt(expr) => {
                fold_expr(expr, stats);
                new_stmts.push(s);
            }
            Stmt::Return(Some(e)) => {
                fold_expr(e, stats);
                new_stmts.push(s);
            }
            Stmt::While { cond, body, .. } => {
                fold_expr(cond, stats);
                fold_block(body, stats);
                new_stmts.push(s);
            }
            Stmt::If { cond, then_blk, else_blk } => {
                fold_expr(cond, stats);
                fold_block(then_blk, stats);
                if let Some(eb) = else_blk {
                    fold_block(eb, stats);
                }
                if let Expr::Int(c) = *cond {
                    stats.dead_branches += 1;
                    if c != 0 {
                        new_stmts.extend(std::mem::take(&mut then_blk.stmts));
                    } else if let Some(mut eb) = else_blk.take() {
                        new_stmts.extend(std::mem::take(&mut eb.stmts));
                    }
                } else {
                    new_stmts.push(s);
                }
            }
            _ => new_stmts.push(s),
        }
    }
    b.stmts = new_stmts;
    if let Some(t) = &mut b.tail {
        fold_expr(t, stats);
    }
}

// ============================================================================
// Pass 3: Immutable Constant/Copy Propagation + Dead-Let Elimination (DCE)
// ============================================================================

fn subst_expr(
    e: &mut Expr,
    consts: &HashMap<String, i64>,
    copies: &HashMap<String, String>,
) {
    match e {
        Expr::Var(nm) => {
            if let Some(&v) = consts.get(nm) {
                *e = Expr::Int(v);
            } else if let Some(src) = copies.get(nm) {
                *nm = src.clone();
            }
        }
        Expr::Neg(x) => subst_expr(x, consts, copies),
        Expr::Bin(_, a, b) => {
            subst_expr(a, consts, copies);
            subst_expr(b, consts, copies);
        }
        Expr::Call(_, args) => {
            for a in args { subst_expr(a, consts, copies); }
        }
        Expr::IfExpr { cond, then_blk, else_blk } => {
            subst_expr(cond, consts, copies);
            subst_block(then_blk, consts, copies);
            subst_block(else_blk, consts, copies);
        }
        _ => {}
    }
}

fn subst_block(
    b: &mut Block,
    consts: &HashMap<String, i64>,
    copies: &HashMap<String, String>,
) {
    let mut lc = consts.clone();
    let mut lcp = copies.clone();
    for s in &mut b.stmts {
        match s {
            Stmt::Let { name, expr, .. } => {
                subst_expr(expr, &lc, &lcp);
                // Shadowing invalidates any outer binding with the same name
                lc.remove(name);
                lcp.remove(name);
            }
            Stmt::Assign { expr, .. } | Stmt::ExprStmt(expr) => subst_expr(expr, &lc, &lcp),
            Stmt::If { cond, then_blk, else_blk } => {
                subst_expr(cond, &lc, &lcp);
                subst_block(then_blk, &lc, &lcp);
                if let Some(eb) = else_blk { subst_block(eb, &lc, &lcp); }
            }
            Stmt::While { cond, body, .. } => {
                subst_expr(cond, &lc, &lcp);
                subst_block(body, &lc, &lcp);
            }
            Stmt::Return(Some(e)) => subst_expr(e, &lc, &lcp),
            _ => {}
        }
    }
    if let Some(t) = &mut b.tail {
        subst_expr(t, &lc, &lcp);
    }
}

fn prop_block(
    b: &mut Block,
    mutated: &HashSet<String>,
    def_counts: &HashMap<String, usize>,
    consts: &HashMap<String, i64>,
    copies: &HashMap<String, String>,
) {
    let mut lc = consts.clone();
    let mut lcp = copies.clone();
    for s in &mut b.stmts {
        match s {
            Stmt::Let { name, ty, expr } => {
                subst_expr(expr, &lc, &lcp);
                let single_def = def_counts.get(name).copied().unwrap_or(0) == 1 && !mutated.contains(name);
                if single_def {
                    let is_i32_or_none = matches!(ty, None | Some(Type::I32));
                    if is_i32_or_none {
                        if let Expr::Int(v) = *expr {
                            if safe_small_int(v) {
                                lc.insert(name.clone(), v);
                            }
                        }
                    }
                    if let Expr::Var(src) = expr {
                        if !mutated.contains(src) && def_counts.get(src).copied().unwrap_or(0) <= 1 {
                            lcp.insert(name.clone(), src.clone());
                        }
                    }
                }
            }
            Stmt::Assign { expr, .. } | Stmt::ExprStmt(expr) => subst_expr(expr, &lc, &lcp),
            Stmt::If { cond, then_blk, else_blk } => {
                subst_expr(cond, &lc, &lcp);
                prop_block(then_blk, mutated, def_counts, &lc, &lcp);
                if let Some(eb) = else_blk {
                    prop_block(eb, mutated, def_counts, &lc, &lcp);
                }
            }
            Stmt::While { cond, body, .. } => {
                subst_expr(cond, &lc, &lcp);
                prop_block(body, mutated, def_counts, &lc, &lcp);
            }
            Stmt::Return(Some(e)) => subst_expr(e, &lc, &lcp),
            _ => {}
        }
    }
    if let Some(t) = &mut b.tail {
        subst_expr(t, &lc, &lcp);
    }
}

fn count_defs_expr(e: &Expr, counts: &mut HashMap<String, usize>) {
    match e {
        Expr::Neg(x) | Expr::Ref(x) | Expr::RefMut(x) | Expr::Field(x, _) => count_defs_expr(x, counts),
        Expr::Bin(_, a, b) | Expr::Index(a, b) => {
            count_defs_expr(a, counts);
            count_defs_expr(b, counts);
        }
        Expr::Call(_, args) => {
            for a in args { count_defs_expr(a, counts); }
        }
        Expr::IfExpr { cond, then_blk, else_blk } => {
            count_defs_expr(cond, counts);
            count_defs(then_blk, counts);
            count_defs(else_blk, counts);
        }
        _ => {}
    }
}

fn count_defs(b: &Block, counts: &mut HashMap<String, usize>) {
    for s in &b.stmts {
        match s {
            Stmt::Let { name, expr, .. } => {
                *counts.entry(name.clone()).or_insert(0) += 1;
                count_defs_expr(expr, counts);
            }
            Stmt::Assign { expr, .. } | Stmt::ExprStmt(expr) => count_defs_expr(expr, counts),
            Stmt::If { cond, then_blk, else_blk } => {
                count_defs_expr(cond, counts);
                count_defs(then_blk, counts);
                if let Some(eb) = else_blk { count_defs(eb, counts); }
            }
            Stmt::While { cond, body, .. } => {
                count_defs_expr(cond, counts);
                count_defs(body, counts);
            }
            Stmt::Return(Some(e)) => count_defs_expr(e, counts),
            _ => {}
        }
    }
    if let Some(t) = &b.tail {
        count_defs_expr(t, counts);
    }
}

fn dce_block(b: &mut Block, used: &HashSet<String>, mutated: &HashSet<String>, stats: &mut OptStats) {
    let mut kept = Vec::with_capacity(b.stmts.len());
    for mut s in std::mem::take(&mut b.stmts) {
        match &mut s {
            Stmt::Let { name, expr, .. } => {
                // Sound DCE: NEVER eliminate potentially trapping memory loads (`is_pure_no_mem` only)!
                if !used.contains(name) && !mutated.contains(name) && is_pure_no_mem(expr) {
                    stats.dead_lets += 1;
                    continue;
                }
                kept.push(s);
            }
            Stmt::If { then_blk, else_blk, .. } => {
                dce_block(then_blk, used, mutated, stats);
                if let Some(eb) = else_blk { dce_block(eb, used, mutated, stats); }
                kept.push(s);
            }
            Stmt::While { body, .. } => {
                dce_block(body, used, mutated, stats);
                kept.push(s);
            }
            _ => kept.push(s),
        }
    }
    b.stmts = kept;
}

fn const_prop_and_dce_fn(f: &mut FnDef, stats: &mut OptStats) {
    let mut mutated = HashSet::new();
    let mut defs_set = HashSet::new();
    collect_mutated_and_defined(&f.body, &mut mutated, &mut defs_set);
    let mut def_counts = HashMap::new();
    for (p, _) in &f.params {
        *def_counts.entry(p.clone()).or_insert(0) += 1;
    }
    count_defs(&f.body, &mut def_counts);

    prop_block(&mut f.body, &mutated, &def_counts, &HashMap::new(), &HashMap::new());
    fold_block(&mut f.body, stats);

    let mut used = HashSet::new();
    collect_block_vars(&f.body, &mut used);
    dce_block(&mut f.body, &used, &mutated, stats);
}

// ============================================================================
// Pass 4: Loop-Invariant Code Motion (LICM)
// ============================================================================

fn is_hoistable_v128_const(e: &Expr, loop_changed: &HashSet<String>) -> bool {
    match e {
        Expr::Call(nm, args) => match nm.as_str() {
            "v128_const" | "lut16" => true,
            "i8x16_splat" | "i16x8_splat" | "i32x4_splat" | "i64x2_splat" => {
                args.len() == 1
                    && is_pure_no_mem(&args[0])
                    && {
                        let mut vs = HashSet::new();
                        collect_expr_vars(&args[0], &mut vs);
                        vs.is_disjoint(loop_changed)
                    }
            }
            _ => false,
        },
        _ => false,
    }
}

fn hoist_v128_consts_in_expr(
    e: &mut Expr,
    loop_changed: &HashSet<String>,
    hoisted: &mut Vec<Stmt>,
    dedup: &mut HashMap<String, String>,
    fresh: &mut usize,
    stats: &mut OptStats,
) {
    if is_hoistable_v128_const(e, loop_changed) {
        if let Some(k) = expr_key(e) {
            if let Some(existing) = dedup.get(&k) {
                *e = Expr::Var(existing.clone());
                stats.licm_hoists += 1;
                return;
            }
            *fresh += 1;
            let nm = format!("__licm_{}", *fresh);
            hoisted.push(Stmt::Let {
                name: nm.clone(),
                ty: Some(Type::V128),
                expr: e.clone(),
            });
            dedup.insert(k, nm.clone());
            *e = Expr::Var(nm);
            stats.licm_hoists += 1;
            return;
        }
    }
    match e {
        Expr::Neg(x) => hoist_v128_consts_in_expr(x, loop_changed, hoisted, dedup, fresh, stats),
        Expr::Bin(_, a, b) => {
            hoist_v128_consts_in_expr(a, loop_changed, hoisted, dedup, fresh, stats);
            hoist_v128_consts_in_expr(b, loop_changed, hoisted, dedup, fresh, stats);
        }
        Expr::Call(_, args) => {
            for a in args {
                hoist_v128_consts_in_expr(a, loop_changed, hoisted, dedup, fresh, stats);
            }
        }
        Expr::IfExpr { cond, then_blk, else_blk } => {
            hoist_v128_consts_in_expr(cond, loop_changed, hoisted, dedup, fresh, stats);
            hoist_v128_consts_in_block(then_blk, loop_changed, hoisted, dedup, fresh, stats);
            hoist_v128_consts_in_block(else_blk, loop_changed, hoisted, dedup, fresh, stats);
        }
        _ => {}
    }
}

fn hoist_v128_consts_in_block(
    b: &mut Block,
    loop_changed: &HashSet<String>,
    hoisted: &mut Vec<Stmt>,
    dedup: &mut HashMap<String, String>,
    fresh: &mut usize,
    stats: &mut OptStats,
) {
    for s in &mut b.stmts {
        match s {
            Stmt::Let { expr, .. } | Stmt::Assign { expr, .. } | Stmt::ExprStmt(expr) => {
                hoist_v128_consts_in_expr(expr, loop_changed, hoisted, dedup, fresh, stats);
            }
            Stmt::If { cond, then_blk, else_blk } => {
                hoist_v128_consts_in_expr(cond, loop_changed, hoisted, dedup, fresh, stats);
                hoist_v128_consts_in_block(then_blk, loop_changed, hoisted, dedup, fresh, stats);
                if let Some(eb) = else_blk {
                    hoist_v128_consts_in_block(eb, loop_changed, hoisted, dedup, fresh, stats);
                }
            }
            Stmt::While { cond, body, .. } => {
                hoist_v128_consts_in_expr(cond, loop_changed, hoisted, dedup, fresh, stats);
                hoist_v128_consts_in_block(body, loop_changed, hoisted, dedup, fresh, stats);
            }
            Stmt::Return(Some(e)) => {
                hoist_v128_consts_in_expr(e, loop_changed, hoisted, dedup, fresh, stats);
            }
            _ => {}
        }
    }
    if let Some(t) = &mut b.tail {
        hoist_v128_consts_in_expr(t, loop_changed, hoisted, dedup, fresh, stats);
    }
}

fn licm_block(b: &Block, fresh: &mut usize, stats: &mut OptStats) -> Block {
    let mut out_stmts = Vec::with_capacity(b.stmts.len());
    for s in &b.stmts {
        match s {
            Stmt::While { cond, body, unroll } => {
                let mut nb = licm_block(body, fresh, stats);
                let mut mut_vars = HashSet::new();
                let mut def_vars = HashSet::new();
                collect_mutated_and_defined(&nb, &mut mut_vars, &mut def_vars);
                let mut loop_changed = mut_vars.clone();
                loop_changed.extend(def_vars.iter().cloned());

                // 1. Hoist loop-invariant `v128_const` / `lut16` / `*_splat` subexpressions!
                let mut hoisted = Vec::new();
                let mut dedup = HashMap::new();
                hoist_v128_consts_in_block(&mut nb, &loop_changed, &mut hoisted, &mut dedup, fresh, stats);

                // 2. Hoist top-level pure `let name = expr;` whose vars are invariant & not mutated!
                let mut kept = Vec::with_capacity(nb.stmts.len());
                let mut seen_defs: HashSet<String> = HashSet::new();
                for ls in nb.stmts {
                    if let Stmt::Let { ref name, ref expr, .. } = ls {
                        let mut vs = HashSet::new();
                        collect_expr_vars(expr, &mut vs);
                        let is_trivial = matches!(expr, Expr::Int(_) | Expr::Var(_));
                        if !is_trivial
                            && is_pure_no_mem(expr)
                            && !mut_vars.contains(name)
                            && !seen_defs.contains(name)
                            && vs.is_disjoint(&loop_changed)
                        {
                            // Remove `name` from `loop_changed` so subsequent dependent pure lets can hoist too!
                            loop_changed.remove(name);
                            seen_defs.insert(name.clone());
                            hoisted.push(ls);
                            stats.licm_hoists += 1;
                            continue;
                        }
                        seen_defs.insert(name.clone());
                    }
                    kept.push(ls);
                }
                nb.stmts = kept;
                out_stmts.extend(hoisted);
                out_stmts.push(Stmt::While { cond: cond.clone(), body: nb, unroll: *unroll });
            }
            Stmt::If { cond, then_blk, else_blk } => out_stmts.push(Stmt::If {
                cond: cond.clone(),
                then_blk: licm_block(then_blk, fresh, stats),
                else_blk: else_blk.as_ref().map(|eb| licm_block(eb, fresh, stats)),
            }),
            other => out_stmts.push(other.clone()),
        }
    }
    Block { stmts: out_stmts, tail: b.tail.clone() }
}

// ============================================================================
// Pass 5: Static-Buffer Disjointness + Loop mem2reg + Intra-Block Forwarding
// ============================================================================

fn collect_imm_addr_defs(b: &Block, mutated: &HashSet<String>, out: &mut HashMap<String, Expr>) {
    for s in &b.stmts {
        match s {
            Stmt::Let { name, expr, .. } => {
                if !mutated.contains(name) && is_pure_no_mem(expr) && !out.contains_key(name) {
                    out.insert(name.clone(), expr.clone());
                }
            }
            Stmt::If { then_blk, else_blk, .. } => {
                collect_imm_addr_defs(then_blk, mutated, out);
                if let Some(eb) = else_blk { collect_imm_addr_defs(eb, mutated, out); }
            }
            Stmt::While { body, .. } => collect_imm_addr_defs(body, mutated, out),
            _ => {}
        }
    }
}

fn resolve_addr_expr(e: &Expr, addr_defs: &HashMap<String, Expr>, depth: usize) -> Expr {
    if depth >= 6 {
        return e.clone();
    }
    match e {
        Expr::Var(nm) => {
            if let Some(def) = addr_defs.get(nm) {
                resolve_addr_expr(def, addr_defs, depth + 1)
            } else {
                e.clone()
            }
        }
        Expr::Bin(op, a, b) => Expr::Bin(
            *op,
            Box::new(resolve_addr_expr(a, addr_defs, depth + 1)),
            Box::new(resolve_addr_expr(b, addr_defs, depth + 1)),
        ),
        _ => e.clone(),
    }
}

fn buf_interval_of_const(addr: u32, size: u32, buffers: &[BufferLayout]) -> Option<(u32, u32)> {
    let end = addr.checked_add(size)?;
    for b in buffers {
        if addr >= b.base && end <= b.base + b.total_bytes {
            return Some((b.base, b.base + b.total_bytes));
        }
    }
    None
}

/// Returns `Some(max_u32)` ONLY when `e` is mathematically proven to be in `[0, max_u32]`.
fn expr_nonneg_upper_bound(e: &Expr) -> Option<u64> {
    match e {
        Expr::Int(v) if *v >= 0 && *v <= 0x0FFF_FFFF => Some(*v as u64),
        Expr::Bin(BinOp::And, a, b) => {
            if let Expr::Int(m) = b.as_ref() {
                if *m >= 0 && *m <= 0x0FFF_FFFF { return Some(*m as u64); }
            }
            if let Expr::Int(m) = a.as_ref() {
                if *m >= 0 && *m <= 0x0FFF_FFFF { return Some(*m as u64); }
            }
            None
        }
        Expr::Bin(BinOp::Shl, a, b) => {
            if let Expr::Int(sh) = b.as_ref() {
                if *sh >= 0 && *sh <= 16 {
                    let ub = expr_nonneg_upper_bound(a)?;
                    let shifted = ub.checked_shl(*sh as u32)?;
                    if shifted <= 0x0FFF_FFFF { return Some(shifted); }
                }
            }
            None
        }
        Expr::Bin(BinOp::Add, a, b) => {
            let ua = expr_nonneg_upper_bound(a)?;
            let ub = expr_nonneg_upper_bound(b)?;
            let sum = ua.checked_add(ub)?;
            if sum <= 0x0FFF_FFFF { Some(sum) } else { None }
        }
        _ => None,
    }
}

fn buf_interval_of_expr(e: &Expr, size: u32, buffers: &[BufferLayout], addr_defs: &HashMap<String, Expr>) -> Option<(u32, u32)> {
    let re = resolve_addr_expr(e, addr_defs, 0);
    buf_interval_of_resolved(&re, size, buffers)
}

/// Sound alias interval: NEVER assumes an arbitrary unchecked variable index stays in-bounds!
/// Only returns a buffer interval when the address is a constant inside `b`, OR `base + bounded_offset`
/// where `0 <= bounded_offset` and `base + max_offset + size <= b.base + b.total_bytes`.
fn buf_interval_of_resolved(e: &Expr, size: u32, buffers: &[BufferLayout]) -> Option<(u32, u32)> {
    match e {
        Expr::Int(v) if *v >= 0 && (*v as u64) <= u32::MAX as u64 => {
            buf_interval_of_const(*v as u32, size, buffers)
        }
        Expr::Bin(BinOp::Add, a, b) => {
            if let Expr::Int(base_v) = **a {
                if base_v >= 4096 {
                    if let Some(max_off) = expr_nonneg_upper_bound(b) {
                        let base_u = base_v as u32;
                        let max_end = (base_u as u64).checked_add(max_off)?.checked_add(size as u64)?;
                        for buf in buffers {
                            if base_u >= buf.base && max_end <= (buf.base as u64) + (buf.total_bytes as u64) {
                                return Some((buf.base, buf.base + buf.total_bytes));
                            }
                        }
                    }
                }
            }
            if let Expr::Int(base_v) = **b {
                if base_v >= 4096 {
                    if let Some(max_off) = expr_nonneg_upper_bound(a) {
                        let base_u = base_v as u32;
                        let max_end = (base_u as u64).checked_add(max_off)?.checked_add(size as u64)?;
                        for buf in buffers {
                            if base_u >= buf.base && max_end <= (buf.base as u64) + (buf.total_bytes as u64) {
                                return Some((buf.base, buf.base + buf.total_bytes));
                            }
                        }
                    }
                }
            }
            None
        }
        _ => None,
    }
}

fn intervals_disjoint(a: Option<(u32, u32)>, b: Option<(u32, u32)>) -> bool {
    match (a, b) {
        (Some((a0, a1)), Some((b0, b1))) => a1 <= b0 || b1 <= a0,
        _ => false,
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum MemKind {
    I32,
    I64,
    V128,
}

impl MemKind {
    fn from_load(nm: &str) -> Option<Self> {
        match nm {
            "load32" => Some(Self::I32),
            "load64" => Some(Self::I64),
            "v128_load" => Some(Self::V128),
            _ => None,
        }
    }
    fn from_store(nm: &str) -> Option<Self> {
        match nm {
            "store32" => Some(Self::I32),
            "store64" => Some(Self::I64),
            "v128_store" => Some(Self::V128),
            _ => None,
        }
    }
    fn load_name(self) -> &'static str {
        match self {
            Self::I32 => "load32",
            Self::I64 => "load64",
            Self::V128 => "v128_load",
        }
    }
    fn store_name(self) -> &'static str {
        match self {
            Self::I32 => "store32",
            Self::I64 => "store64",
            Self::V128 => "v128_store",
        }
    }
    fn ast_ty(self) -> Type {
        match self {
            Self::I32 => Type::I32,
            Self::I64 => Type::I64,
            Self::V128 => Type::V128,
        }
    }
    fn byte_size(self) -> u32 {
        match self {
            Self::I32 => 4,
            Self::I64 => 8,
            Self::V128 => 16,
        }
    }
}

fn mem_builtin_size(nm: &str) -> u32 {
    match nm {
        "load8u" | "store8" => 1,
        "load16u" | "store16" => 2,
        "load32" | "store32" | "v128_load32_splat" => 4,
        "load64" | "store64" | "v128_load64_splat" => 8,
        "v128_load" | "v128_store" => 16,
        _ => 16,
    }
}

fn const_ranges_overlap(a0: u32, sz_a: u32, b0: u32, sz_b: u32) -> bool {
    let a1 = (a0 as u64) + (sz_a as u64);
    let b1 = (b0 as u64) + (sz_b as u64);
    (a0 as u64) < b1 && (b0 as u64) < a1
}

#[derive(Default)]
struct LoopMemScan {
    has_impure_call: bool,
    /// Constant address -> (kind, consistent_kind, has_store, access_count)
    const_accesses: HashMap<u32, (MemKind, bool, bool, usize)>,
    /// All non-constant (or other) buffer intervals touched in the loop
    other_intervals: Vec<Option<(u32, u32)>>,
}

fn scan_loop_mem_expr(
    e: &Expr,
    buffers: &[BufferLayout],
    addr_defs: &HashMap<String, Expr>,
    scan: &mut LoopMemScan,
) {
    match e {
        Expr::Call(nm, args) => {
            for a in args { scan_loop_mem_expr(a, buffers, addr_defs, scan); }
            if let Some(mk) = MemKind::from_load(nm) {
                if let Some(a0) = args.first() {
                    if let Expr::Int(c) = resolve_addr_expr(a0, addr_defs, 0) {
                        if c >= 4096 {
                            let cu = c as u32;
                            let ent = scan.const_accesses.entry(cu).or_insert((mk, true, false, 0));
                            if ent.0 != mk { ent.1 = false; }
                            ent.3 += 1;
                            return;
                        }
                    }
                    scan.other_intervals.push(buf_interval_of_expr(a0, mk.byte_size(), buffers, addr_defs));
                }
            } else if let Some(mk) = MemKind::from_store(nm) {
                if let Some(a0) = args.first() {
                    if let Expr::Int(c) = resolve_addr_expr(a0, addr_defs, 0) {
                        if c >= 4096 {
                            let cu = c as u32;
                            let ent = scan.const_accesses.entry(cu).or_insert((mk, true, true, 0));
                            if ent.0 != mk { ent.1 = false; }
                            ent.2 = true;
                            ent.3 += 1;
                            return;
                        }
                    }
                    scan.other_intervals.push(buf_interval_of_expr(a0, mk.byte_size(), buffers, addr_defs));
                }
            } else if is_load_builtin(nm) || is_store_builtin(nm) {
                let sz = mem_builtin_size(nm);
                scan.other_intervals.push(args.first().and_then(|a| buf_interval_of_expr(a, sz, buffers, addr_defs)));
            } else if !is_pure_builtin(nm) {
                scan.has_impure_call = true;
            }
        }
        Expr::Neg(x) => scan_loop_mem_expr(x, buffers, addr_defs, scan),
        Expr::Bin(_, a, b) => {
            scan_loop_mem_expr(a, buffers, addr_defs, scan);
            scan_loop_mem_expr(b, buffers, addr_defs, scan);
        }
        Expr::IfExpr { cond, then_blk, else_blk } => {
            scan_loop_mem_expr(cond, buffers, addr_defs, scan);
            scan_loop_mem_block(then_blk, buffers, addr_defs, scan);
            scan_loop_mem_block(else_blk, buffers, addr_defs, scan);
        }
        _ => {}
    }
}

fn scan_loop_mem_block(
    b: &Block,
    buffers: &[BufferLayout],
    addr_defs: &HashMap<String, Expr>,
    scan: &mut LoopMemScan,
) {
    for s in &b.stmts {
        match s {
            Stmt::Let { expr, .. } | Stmt::Assign { expr, .. } | Stmt::ExprStmt(expr) => {
                scan_loop_mem_expr(expr, buffers, addr_defs, scan);
            }
            Stmt::If { cond, then_blk, else_blk } => {
                scan_loop_mem_expr(cond, buffers, addr_defs, scan);
                scan_loop_mem_block(then_blk, buffers, addr_defs, scan);
                if let Some(eb) = else_blk { scan_loop_mem_block(eb, buffers, addr_defs, scan); }
            }
            Stmt::While { cond, body, .. } => {
                scan_loop_mem_expr(cond, buffers, addr_defs, scan);
                scan_loop_mem_block(body, buffers, addr_defs, scan);
            }
            Stmt::Return(_) => scan.has_impure_call = true,
            _ => {}
        }
    }
    if let Some(t) = &b.tail {
        scan_loop_mem_expr(t, buffers, addr_defs, scan);
    }
}

fn rewrite_promoted_expr(
    e: &Expr,
    promoted: &HashMap<u32, (String, MemKind)>,
    addr_defs: &HashMap<String, Expr>,
) -> Expr {
    match e {
        Expr::Call(nm, args) => {
            if let Some(mk) = MemKind::from_load(nm) {
                if let Some(a0) = args.first() {
                    if let Expr::Int(c) = resolve_addr_expr(a0, addr_defs, 0) {
                        if c >= 4096 {
                            if let Some((var, pmk)) = promoted.get(&(c as u32)) {
                                if *pmk == mk {
                                    return Expr::Var(var.clone());
                                }
                            }
                        }
                    }
                }
            }
            Expr::Call(
                nm.clone(),
                args.iter().map(|a| rewrite_promoted_expr(a, promoted, addr_defs)).collect(),
            )
        }
        Expr::Neg(x) => Expr::Neg(Box::new(rewrite_promoted_expr(x, promoted, addr_defs))),
        Expr::Bin(op, a, b) => Expr::Bin(
            *op,
            Box::new(rewrite_promoted_expr(a, promoted, addr_defs)),
            Box::new(rewrite_promoted_expr(b, promoted, addr_defs)),
        ),
        Expr::IfExpr { cond, then_blk, else_blk } => Expr::IfExpr {
            cond: Box::new(rewrite_promoted_expr(cond, promoted, addr_defs)),
            then_blk: rewrite_promoted_block(then_blk, promoted, addr_defs),
            else_blk: rewrite_promoted_block(else_blk, promoted, addr_defs),
        },
        other => other.clone(),
    }
}

fn rewrite_promoted_block(
    b: &Block,
    promoted: &HashMap<u32, (String, MemKind)>,
    addr_defs: &HashMap<String, Expr>,
) -> Block {
    let mut out = Vec::with_capacity(b.stmts.len());
    for s in &b.stmts {
        match s {
            Stmt::ExprStmt(Expr::Call(nm, args)) if args.len() == 2 => {
                if let Some(mk) = MemKind::from_store(nm) {
                    if let Expr::Int(c) = resolve_addr_expr(&args[0], addr_defs, 0) {
                        if c >= 4096 {
                            if let Some((var, pmk)) = promoted.get(&(c as u32)) {
                                if *pmk == mk {
                                    out.push(Stmt::Assign {
                                        name: var.clone(),
                                        expr: rewrite_promoted_expr(&args[1], promoted, addr_defs),
                                    });
                                    continue;
                                }
                            }
                        }
                    }
                }
                out.push(Stmt::ExprStmt(rewrite_promoted_expr(
                    &Expr::Call(nm.clone(), args.clone()),
                    promoted,
                    addr_defs,
                )));
            }
            Stmt::Let { name, ty, expr } => out.push(Stmt::Let {
                name: name.clone(),
                ty: ty.clone(),
                expr: rewrite_promoted_expr(expr, promoted, addr_defs),
            }),
            Stmt::Assign { name, expr } => out.push(Stmt::Assign {
                name: name.clone(),
                expr: rewrite_promoted_expr(expr, promoted, addr_defs),
            }),
            Stmt::ExprStmt(e) => out.push(Stmt::ExprStmt(rewrite_promoted_expr(e, promoted, addr_defs))),
            Stmt::If { cond, then_blk, else_blk } => out.push(Stmt::If {
                cond: rewrite_promoted_expr(cond, promoted, addr_defs),
                then_blk: rewrite_promoted_block(then_blk, promoted, addr_defs),
                else_blk: else_blk.as_ref().map(|eb| rewrite_promoted_block(eb, promoted, addr_defs)),
            }),
            Stmt::While { cond, body, unroll } => out.push(Stmt::While {
                cond: rewrite_promoted_expr(cond, promoted, addr_defs),
                body: rewrite_promoted_block(body, promoted, addr_defs),
                unroll: *unroll,
            }),
            other => out.push(other.clone()),
        }
    }
    let tail = b.tail.as_ref().map(|t| Box::new(rewrite_promoted_expr(t, promoted, addr_defs)));
    Block { stmts: out, tail }
}

fn loop_mem2reg_block(
    b: &Block,
    buffers: &[BufferLayout],
    addr_defs: &HashMap<String, Expr>,
    fresh: &mut usize,
    stats: &mut OptStats,
) -> Block {
    let mut out = Vec::with_capacity(b.stmts.len());
    for s in &b.stmts {
        match s {
            Stmt::While { cond, body, unroll } => {
                let mut scan = LoopMemScan::default();
                scan_loop_mem_expr(cond, buffers, addr_defs, &mut scan);
                scan_loop_mem_block(body, buffers, addr_defs, &mut scan);

                let mut promoted: HashMap<u32, (String, MemKind)> = HashMap::new();
                let mut pre = Vec::new();
                let mut post = Vec::new();
                if !scan.has_impure_call && !block_has_break(body) {
                    let mut addrs: Vec<u32> = scan.const_accesses.keys().copied().collect();
                    addrs.sort();
                    for addr in addrs {
                        let (mk, consistent, has_store, count) = scan.const_accesses[&addr];
                        if !consistent || count < 1 {
                            continue;
                        }
                        let my_iv = buf_interval_of_const(addr, mk.byte_size(), buffers);
                        if my_iv.is_none() {
                            continue;
                        }
                        // Ensure no other distinct constant access overlaps this byte range!
                        let overlaps_other_const = scan.const_accesses.iter().any(|(&oa, &(omk, _, _, _))| {
                            oa != addr && const_ranges_overlap(addr, mk.byte_size(), oa, omk.byte_size())
                        });
                        if overlaps_other_const {
                            continue;
                        }
                        let disjoint_all = scan
                            .other_intervals
                            .iter()
                            .all(|&other| intervals_disjoint(my_iv, other));
                        if !disjoint_all {
                            continue;
                        }
                        *fresh += 1;
                        let reg = format!("__m2r_{}", *fresh);
                        pre.push(Stmt::Let {
                            name: reg.clone(),
                            ty: Some(mk.ast_ty()),
                            expr: Expr::Call(mk.load_name().into(), vec![Expr::Int(addr as i64)]),
                        });
                        if has_store {
                            post.push(Stmt::ExprStmt(Expr::Call(
                                mk.store_name().into(),
                                vec![Expr::Int(addr as i64), Expr::Var(reg.clone())],
                            )));
                        }
                        promoted.insert(addr, (reg, mk));
                        stats.mem2reg_loops += 1;
                    }
                }
                let mut nb = if promoted.is_empty() {
                    body.clone()
                } else {
                    rewrite_promoted_block(body, &promoted, addr_defs)
                };
                nb = loop_mem2reg_block(&nb, buffers, addr_defs, fresh, stats);
                let nc = if promoted.is_empty() {
                    cond.clone()
                } else {
                    rewrite_promoted_expr(cond, &promoted, addr_defs)
                };
                out.extend(pre);
                out.push(Stmt::While { cond: nc, body: nb, unroll: *unroll });
                out.extend(post);
            }
            Stmt::If { cond, then_blk, else_blk } => out.push(Stmt::If {
                cond: cond.clone(),
                then_blk: loop_mem2reg_block(then_blk, buffers, addr_defs, fresh, stats),
                else_blk: else_blk.as_ref().map(|eb| loop_mem2reg_block(eb, buffers, addr_defs, fresh, stats)),
            }),
            other => out.push(other.clone()),
        }
    }
    Block { stmts: out, tail: b.tail.clone() }
}

// ============================================================================
// Pass 5b: Intra-Block Store-to-Load / Load-to-Load Forwarding + Dead Store Elimination
// ============================================================================

#[derive(Clone)]
struct CachedSlot {
    var: String,
    kind: MemKind,
    interval: Option<(u32, u32)>,
    const_addr: Option<u32>,
    addr_vars: HashSet<String>,
}

fn may_alias_slot(
    slot: &CachedSlot,
    addr_iv: Option<(u32, u32)>,
    const_addr: Option<(u32, u32)>,
) -> bool {
    if let (Some(c1), Some((c2, sz2))) = (slot.const_addr, const_addr) {
        return const_ranges_overlap(c1, slot.kind.byte_size(), c2, sz2);
    }
    !intervals_disjoint(slot.interval, addr_iv)
}

fn forward_loads_expr(
    e: &Expr,
    buffers: &[BufferLayout],
    addr_defs: &HashMap<String, Expr>,
    known: &mut HashMap<String, CachedSlot>,
    pending_stores: &mut HashMap<String, (usize, Option<(u32, u32)>, Option<(u32, u32)>)>,
    hoist: &mut Vec<Stmt>,
    allow_hoist: bool,
    fresh: &mut usize,
    stats: &mut OptStats,
) -> Expr {
    match e {
        Expr::Call(nm, args) => {
            let mut arg_allow = allow_hoist;
            let mut nargs = Vec::with_capacity(args.len());
            for a in args {
                let na = forward_loads_expr(
                    a, buffers, addr_defs, known, pending_stores, hoist, arg_allow, fresh, stats,
                );
                if !is_pure_no_mem(&na) {
                    arg_allow = false;
                }
                nargs.push(na);
            }
            if let Some(mk) = MemKind::from_load(nm) {
                if let Some(addr_expr) = nargs.first() {
                    let res_addr = resolve_addr_expr(addr_expr, addr_defs, 0);
                    let sz = mk.byte_size();
                    let addr_iv = buf_interval_of_resolved(&res_addr, sz, buffers);
                    let caddr = match res_addr {
                        Expr::Int(v) if v >= 0 && (v as u64) <= u32::MAX as u64 => Some(v as u32),
                        _ => None,
                    };
                    if let Some(akey) = expr_key(&res_addr) {
                        if let Some(slot) = known.get(&akey) {
                            if slot.kind == mk {
                                // Forwarded from register: NO real memory load emitted, so pending stores remain unobserved!
                                stats.load_forwards += 1;
                                return Expr::Var(slot.var.clone());
                            }
                        }
                        // Real memory load will be emitted: any possibly-aliasing pending store is now observed!
                        pending_stores.retain(|_, &mut (_, siv, sc)| {
                            if let (Some((sa, ssz)), Some(ba)) = (sc, caddr) {
                                !const_ranges_overlap(sa, ssz, ba, sz)
                            } else {
                                intervals_disjoint(siv, addr_iv)
                            }
                        });
                        // NEVER hoist a load across a short-circuit (`&&`/`||`) or past a preceding
                        // side-effecting call (`bump() + buf[0]`)!
                        if allow_hoist && arg_allow {
                            *fresh += 1;
                            let lv = format!("__ld_{}", *fresh);
                            let mut avars = HashSet::new();
                            collect_expr_vars(&res_addr, &mut avars);
                            hoist.push(Stmt::Let {
                                name: lv.clone(),
                                ty: Some(mk.ast_ty()),
                                expr: Expr::Call(nm.clone(), nargs),
                            });
                            known.insert(
                                akey,
                                CachedSlot {
                                    var: lv.clone(),
                                    kind: mk,
                                    interval: addr_iv,
                                    const_addr: caddr,
                                    addr_vars: avars,
                                },
                            );
                            return Expr::Var(lv);
                        }
                        return Expr::Call(nm.clone(), nargs);
                    }
                    pending_stores.retain(|_, &mut (_, siv, sc)| {
                        if let (Some((sa, ssz)), Some(ba)) = (sc, caddr) {
                            !const_ranges_overlap(sa, ssz, ba, sz)
                        } else {
                            intervals_disjoint(siv, addr_iv)
                        }
                    });
                }
            } else if is_load_builtin(nm) {
                let sz = mem_builtin_size(nm);
                let addr_iv = nargs.first().and_then(|a| buf_interval_of_expr(a, sz, buffers, addr_defs));
                pending_stores.retain(|_, &mut (_, siv, _)| intervals_disjoint(siv, addr_iv));
            } else if !is_pure_builtin(nm) {
                known.clear();
                pending_stores.clear();
            }
            Expr::Call(nm.clone(), nargs)
        }
        Expr::Neg(x) => Expr::Neg(Box::new(forward_loads_expr(
            x, buffers, addr_defs, known, pending_stores, hoist, allow_hoist, fresh, stats,
        ))),
        Expr::Bin(op, a, b) => {
            let na = forward_loads_expr(
                a, buffers, addr_defs, known, pending_stores, hoist, allow_hoist, fresh, stats,
            );
            if matches!(op, BinOp::LogAnd | BinOp::LogOr) {
                // Short-circuit barrier: RHS is conditionally evaluated!
                // NEVER hoist loads out of RHS, and snapshot/conservatively invalidate after RHS.
                let mut rhs_known = known.clone();
                let mut rhs_pending = pending_stores.clone();
                let mut dummy_hoist = Vec::new();
                let nb = forward_loads_expr(
                    b, buffers, addr_defs, &mut rhs_known, &mut rhs_pending, &mut dummy_hoist, false, fresh, stats,
                );
                debug_assert!(dummy_hoist.is_empty());
                if !is_pure_no_mem(&nb) {
                    known.clear();
                    pending_stores.clear();
                }
                Expr::Bin(*op, Box::new(na), Box::new(nb))
            } else {
                // Side-effect barrier: if LHS may mutate memory or trap (`bump() + buf[0]`),
                // NEVER hoist any load from RHS before LHS!
                let b_allow = allow_hoist && is_pure_no_mem(&na);
                let nb = forward_loads_expr(
                    b, buffers, addr_defs, known, pending_stores, hoist, b_allow, fresh, stats,
                );
                Expr::Bin(*op, Box::new(na), Box::new(nb))
            }
        }
        Expr::IfExpr { cond, then_blk, else_blk } => {
            let nc = forward_loads_expr(
                cond, buffers, addr_defs, known, pending_stores, hoist, allow_hoist, fresh, stats,
            );
            known.clear();
            pending_stores.clear();
            Expr::IfExpr {
                cond: Box::new(nc),
                then_blk: local_mem2reg_block(then_blk, buffers, addr_defs, fresh, stats),
                else_blk: local_mem2reg_block(else_blk, buffers, addr_defs, fresh, stats),
            }
        }
        other => other.clone(),
    }
}

fn local_mem2reg_block(
    b: &Block,
    buffers: &[BufferLayout],
    addr_defs: &HashMap<String, Expr>,
    fresh: &mut usize,
    stats: &mut OptStats,
) -> Block {
    let mut out: Vec<Option<Stmt>> = Vec::with_capacity(b.stmts.len());
    let mut known: HashMap<String, CachedSlot> = HashMap::new();
    let mut pending_stores: HashMap<String, (usize, Option<(u32, u32)>, Option<(u32, u32)>)> = HashMap::new();

    for s in &b.stmts {
        let mut hoist = Vec::new();
        match s {
            Stmt::ExprStmt(Expr::Call(nm, args)) if args.len() == 2 && MemKind::from_store(nm).is_some() => {
                let mk = MemKind::from_store(nm).unwrap();
                let addr_e = forward_loads_expr(&args[0], buffers, addr_defs, &mut known, &mut pending_stores, &mut hoist, true, fresh, stats);
                let val_allow = is_pure_no_mem(&addr_e);
                let val_e = forward_loads_expr(&args[1], buffers, addr_defs, &mut known, &mut pending_stores, &mut hoist, val_allow, fresh, stats);
                for h in hoist { out.push(Some(h)); }

                let val_var = match &val_e {
                    Expr::Var(v) => v.clone(),
                    _ => {
                        *fresh += 1;
                        let sv = format!("__st_{}", *fresh);
                        out.push(Some(Stmt::Let {
                            name: sv.clone(),
                            ty: Some(mk.ast_ty()),
                            expr: val_e,
                        }));
                        sv
                    }
                };

                let res_addr = resolve_addr_expr(&addr_e, addr_defs, 0);
                let sz = mk.byte_size();
                let addr_iv = buf_interval_of_resolved(&res_addr, sz, buffers);
                let caddr = match res_addr {
                    Expr::Int(v) if v >= 0 && (v as u64) <= u32::MAX as u64 => Some(v as u32),
                    _ => None,
                };
                known.retain(|_, slot| !may_alias_slot(slot, addr_iv, caddr.map(|c| (c, sz))));

                let akey_opt = expr_key(&res_addr);
                if let Some(ref akey) = akey_opt {
                    if let Some((prev_idx, _, prev_c)) = pending_stores.get(akey).copied() {
                        // Only eliminate previous dead store if same exact address & same width (no partial overwrite)!
                        let same_width = prev_c.map(|(_, psz)| psz == sz).unwrap_or(true);
                        if same_width {
                            pending_stores.remove(akey);
                            out[prev_idx] = None;
                            stats.dead_stores += 1;
                        }
                    }
                }
                let store_idx = out.len();
                out.push(Some(Stmt::ExprStmt(Expr::Call(
                    nm.clone(),
                    vec![addr_e.clone(), Expr::Var(val_var.clone())],
                ))));
                if let Some(akey) = akey_opt {
                    let mut avars = HashSet::new();
                    collect_expr_vars(&res_addr, &mut avars);
                    known.insert(
                        akey.clone(),
                        CachedSlot {
                            var: val_var,
                            kind: mk,
                            interval: addr_iv,
                            const_addr: caddr,
                            addr_vars: avars,
                        },
                    );
                    pending_stores.insert(akey, (store_idx, addr_iv, caddr.map(|c| (c, sz))));
                }
            }
            Stmt::ExprStmt(Expr::Call(nm, args)) if is_store_builtin(nm) => {
                let mut arg_allow = true;
                let mut nargs = Vec::with_capacity(args.len());
                for a in args {
                    let na = forward_loads_expr(a, buffers, addr_defs, &mut known, &mut pending_stores, &mut hoist, arg_allow, fresh, stats);
                    if !is_pure_no_mem(&na) { arg_allow = false; }
                    nargs.push(na);
                }
                for h in hoist { out.push(Some(h)); }
                let sz = mem_builtin_size(nm);
                let addr_iv = nargs.first().and_then(|a| buf_interval_of_expr(a, sz, buffers, addr_defs));
                known.retain(|_, slot| !may_alias_slot(slot, addr_iv, None));
                pending_stores.clear();
                out.push(Some(Stmt::ExprStmt(Expr::Call(nm.clone(), nargs))));
            }
            Stmt::Let { name, ty, expr } => {
                let ne = forward_loads_expr(expr, buffers, addr_defs, &mut known, &mut pending_stores, &mut hoist, true, fresh, stats);
                for h in hoist { out.push(Some(h)); }
                known.retain(|_, slot| slot.var != *name && !slot.addr_vars.contains(name));
                out.push(Some(Stmt::Let { name: name.clone(), ty: ty.clone(), expr: ne }));
            }
            Stmt::Assign { name, expr } => {
                let ne = forward_loads_expr(expr, buffers, addr_defs, &mut known, &mut pending_stores, &mut hoist, true, fresh, stats);
                for h in hoist { out.push(Some(h)); }
                known.retain(|_, slot| slot.var != *name && !slot.addr_vars.contains(name));
                pending_stores.clear();
                out.push(Some(Stmt::Assign { name: name.clone(), expr: ne }));
            }
            Stmt::ExprStmt(e) => {
                let ne = forward_loads_expr(e, buffers, addr_defs, &mut known, &mut pending_stores, &mut hoist, true, fresh, stats);
                for h in hoist { out.push(Some(h)); }
                out.push(Some(Stmt::ExprStmt(ne)));
            }
            Stmt::If { cond, then_blk, else_blk } => {
                let nc = forward_loads_expr(cond, buffers, addr_defs, &mut known, &mut pending_stores, &mut hoist, true, fresh, stats);
                for h in hoist { out.push(Some(h)); }
                known.clear();
                pending_stores.clear();
                out.push(Some(Stmt::If {
                    cond: nc,
                    then_blk: local_mem2reg_block(then_blk, buffers, addr_defs, fresh, stats),
                    else_blk: else_blk.as_ref().map(|eb| local_mem2reg_block(eb, buffers, addr_defs, fresh, stats)),
                }));
            }
            Stmt::While { cond, body, unroll } => {
                known.clear();
                pending_stores.clear();
                out.push(Some(Stmt::While {
                    cond: cond.clone(),
                    body: local_mem2reg_block(body, buffers, addr_defs, fresh, stats),
                    unroll: *unroll,
                }));
            }
            Stmt::Return(opt) => {
                let nr = opt
                    .as_ref()
                    .map(|e| forward_loads_expr(e, buffers, addr_defs, &mut known, &mut pending_stores, &mut hoist, true, fresh, stats));
                for h in hoist { out.push(Some(h)); }
                known.clear();
                pending_stores.clear();
                out.push(Some(Stmt::Return(nr)));
            }
            other => {
                known.clear();
                pending_stores.clear();
                out.push(Some(other.clone()));
            }
        }
    }
    let mut tail_hoist = Vec::new();
    let tail = b.tail.as_ref().map(|t| {
        Box::new(forward_loads_expr(
            t, buffers, addr_defs, &mut known, &mut pending_stores, &mut tail_hoist, true, fresh, stats,
        ))
    });
    for h in tail_hoist { out.push(Some(h)); }
    Block {
        stmts: out.into_iter().flatten().collect(),
        tail,
    }
}

// ============================================================================
// Pass 1b: Explicit `@unroll(N)` Canonical Loop Unrolling
// ============================================================================

fn block_has_break(b: &Block) -> bool {
    for s in &b.stmts {
        match s {
            Stmt::Break | Stmt::Return(_) => return true,
            Stmt::If { then_blk, else_blk, .. } => {
                if block_has_break(then_blk) || else_blk.as_ref().map(block_has_break).unwrap_or(false) {
                    return true;
                }
            }
            Stmt::While { .. } => {}
            _ => {}
        }
    }
    false
}

fn subst_var_with_expr(e: &Expr, target: &str, repl: &Expr) -> Expr {
    match e {
        Expr::Var(v) if v == target => repl.clone(),
        Expr::Neg(x) => Expr::Neg(Box::new(subst_var_with_expr(x, target, repl))),
        Expr::Bin(op, a, b) => Expr::Bin(
            *op,
            Box::new(subst_var_with_expr(a, target, repl)),
            Box::new(subst_var_with_expr(b, target, repl)),
        ),
        Expr::Call(nm, args) => Expr::Call(
            nm.clone(),
            args.iter().map(|a| subst_var_with_expr(a, target, repl)).collect(),
        ),
        Expr::IfExpr { cond, then_blk, else_blk } => Expr::IfExpr {
            cond: Box::new(subst_var_with_expr(cond, target, repl)),
            then_blk: subst_var_with_expr_block(then_blk, target, repl),
            else_blk: subst_var_with_expr_block(else_blk, target, repl),
        },
        other => other.clone(),
    }
}

fn subst_var_with_expr_block(b: &Block, target: &str, repl: &Expr) -> Block {
    let mut out = Vec::with_capacity(b.stmts.len());
    for s in &b.stmts {
        match s {
            Stmt::Let { name, ty, expr } => out.push(Stmt::Let {
                name: name.clone(),
                ty: ty.clone(),
                expr: subst_var_with_expr(expr, target, repl),
            }),
            Stmt::Assign { name, expr } => out.push(Stmt::Assign {
                name: name.clone(),
                expr: subst_var_with_expr(expr, target, repl),
            }),
            Stmt::ExprStmt(e) => out.push(Stmt::ExprStmt(subst_var_with_expr(e, target, repl))),
            Stmt::If { cond, then_blk, else_blk } => out.push(Stmt::If {
                cond: subst_var_with_expr(cond, target, repl),
                then_blk: subst_var_with_expr_block(then_blk, target, repl),
                else_blk: else_blk.as_ref().map(|eb| subst_var_with_expr_block(eb, target, repl)),
            }),
            Stmt::While { cond, body, unroll } => out.push(Stmt::While {
                cond: subst_var_with_expr(cond, target, repl),
                body: subst_var_with_expr_block(body, target, repl),
                unroll: *unroll,
            }),
            Stmt::Return(o) => out.push(Stmt::Return(o.as_ref().map(|e| subst_var_with_expr(e, target, repl)))),
            other => out.push(other.clone()),
        }
    }
    let tail = b.tail.as_ref().map(|t| Box::new(subst_var_with_expr(t, target, repl)));
    Block { stmts: out, tail }
}

fn unroll_block(b: &Block, fresh: &mut usize, stats: &mut OptStats) -> Block {
    let mut out = Vec::with_capacity(b.stmts.len());
    for s in &b.stmts {
        match s {
            Stmt::While { cond, body, unroll: Some(n) } if *n >= 2 => {
                let nb = unroll_block(body, fresh, stats);
                // Match canonical `while iv < LIMIT { ...; iv = iv + STEP; }`
                let canonical = if let Expr::Bin(BinOp::LtS, lhs, limit) = cond {
                    if let Expr::Var(iv) = lhs.as_ref() {
                        if let Some(Stmt::Assign { name: an, expr: aexpr }) = nb.stmts.last() {
                            if an == iv && !block_has_break(&nb) {
                                if let Expr::Bin(BinOp::Add, a0, a1) = aexpr {
                                    if matches!(a0.as_ref(), Expr::Var(v) if v == iv) {
                                        if let Expr::Int(step) = *a1.as_ref() {
                                            if step > 0 {
                                                let prefix_blk = Block {
                                                    stmts: nb.stmts[..nb.stmts.len() - 1].to_vec(),
                                                    tail: None,
                                                };
                                                let mut m = HashSet::new();
                                                let mut d = HashSet::new();
                                                collect_mutated_and_defined(&prefix_blk, &mut m, &mut d);
                                                let mut lim_vars = HashSet::new();
                                                collect_expr_vars(limit, &mut lim_vars);
                                                let span_ok = ((*n as i64) - 1)
                                                    .checked_mul(step)
                                                    .map(|k| k > 0 && k <= (1 << 28))
                                                    .unwrap_or(false);
                                                // Limit MUST be pure-no-mem AND loop-invariant AND step*N cannot overflow!
                                                if span_ok
                                                    && !m.contains(iv)
                                                    && !d.contains(iv)
                                                    && is_pure_no_mem(limit)
                                                    && !lim_vars.contains(iv)
                                                    && lim_vars.is_disjoint(&m)
                                                    && lim_vars.is_disjoint(&d)
                                                {
                                                    Some((iv.clone(), limit.as_ref().clone(), step, prefix_blk))
                                                } else {
                                                    None
                                                }
                                            } else { None }
                                        } else { None }
                                    } else { None }
                                } else { None }
                            } else { None }
                        } else { None }
                    } else { None }
                } else { None };

                if let Some((iv, limit, step, prefix_blk)) = canonical {
                    let nf = *n as i64;
                    let mut unrolled_stmts = Vec::new();
                    for k in 0..nf {
                        *fresh += 1;
                        let mut ren = HashMap::new();
                        ren.insert("__prefix".to_string(), format!("__u{}", *fresh));
                        let renamed = alpha_rename_block(&prefix_blk, &ren);
                        let subbed = if k == 0 {
                            renamed
                        } else {
                            let iv_plus = Expr::Bin(
                                BinOp::Add,
                                Box::new(Expr::Var(iv.clone())),
                                Box::new(Expr::Int(k * step)),
                            );
                            subst_var_with_expr_block(&renamed, &iv, &iv_plus)
                        };
                        unrolled_stmts.extend(subbed.stmts);
                    }
                    unrolled_stmts.push(Stmt::Assign {
                        name: iv.clone(),
                        expr: Expr::Bin(
                            BinOp::Add,
                            Box::new(Expr::Var(iv.clone())),
                            Box::new(Expr::Int(nf * step)),
                        ),
                    });
                    // Overflow-free fast-loop guard (never wraps signed i32 for any iv or limit!):
                    let span = (nf - 1) * step;
                    let fast_cond = match &limit {
                        Expr::Int(lim_c) if *lim_c >= (i32::MIN as i64) + span && *lim_c <= (i32::MAX as i64) => {
                            Expr::Bin(
                                BinOp::LtS,
                                Box::new(Expr::Var(iv.clone())),
                                Box::new(Expr::Int(*lim_c - span)),
                            )
                        }
                        _ => Expr::Bin(
                            BinOp::LtS,
                            Box::new(Expr::Bin(
                                BinOp::Add,
                                Box::new(Expr::Call("i64".into(), vec![Expr::Var(iv.clone())])),
                                Box::new(Expr::Int(span)),
                            )),
                            Box::new(Expr::Call("i64".into(), vec![limit])),
                        ),
                    };
                    out.push(Stmt::While {
                        cond: fast_cond,
                        body: Block { stmts: unrolled_stmts, tail: None },
                        unroll: None,
                    });
                    // Safe remainder tail loop (executes 0 iters when bound is multiple of N*step!)
                    out.push(Stmt::While { cond: cond.clone(), body: nb, unroll: None });
                    stats.const_folds += 1;
                    continue;
                }
                out.push(Stmt::While { cond: cond.clone(), body: nb, unroll: None });
            }
            Stmt::While { cond, body, unroll } => out.push(Stmt::While {
                cond: cond.clone(),
                body: unroll_block(body, fresh, stats),
                unroll: *unroll,
            }),
            Stmt::If { cond, then_blk, else_blk } => out.push(Stmt::If {
                cond: cond.clone(),
                then_blk: unroll_block(then_blk, fresh, stats),
                else_blk: else_blk.as_ref().map(|eb| unroll_block(eb, fresh, stats)),
            }),
            other => out.push(other.clone()),
        }
    }
    Block { stmts: out, tail: b.tail.clone() }
}
