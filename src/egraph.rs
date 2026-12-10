//! Equality saturation over pure `i32` expression subtrees using `egg`.
//!
//! Performs bit-exact two's-complement 32-bit rewrites (ring axioms, factoring,
//! constant folding, power-of-2 shift conversion, shift fusion, and Canonical
//! Signed Digit constant-multiplier decomposition) with DAG-aware extraction.

use std::collections::{HashMap, HashSet};
use egg::*;

use crate::lower::IrExpr;

define_language! {
    pub enum WrelaLang {
        "+" = Add([Id; 2]),
        "-" = Sub([Id; 2]),
        "*" = Mul([Id; 2]),
        "&" = And([Id; 2]),
        "|" = Or([Id; 2]),
        "^" = Xor([Id; 2]),
        "<<" = Shl([Id; 2]),
        ">>" = ShrS([Id; 2]),
        ">>>" = ShrU([Id; 2]),
        Num(i32),
        Var(Symbol),
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Profile {
    Cpu,
    NoMul,
    Tiny,
}

impl Profile {
    pub fn op_cost(&self, node: &WrelaLang) -> usize {
        match self {
            Profile::Cpu => match node {
                WrelaLang::Num(_) | WrelaLang::Var(_) => 0,
                WrelaLang::Mul(_) => 3,
                _ => 1,
            },
            Profile::NoMul => match node {
                WrelaLang::Num(_) | WrelaLang::Var(_) => 0,
                WrelaLang::Mul(_) => 100,
                _ => 1,
            },
            Profile::Tiny => match node {
                WrelaLang::Var(_) => 0,
                WrelaLang::Num(c) => if *c >= -64 && *c <= 63 { 2 } else { 4 },
                WrelaLang::Shl(_) | WrelaLang::ShrS(_) | WrelaLang::ShrU(_) => 3,
                _ => 1,
            },
        }
    }
}

pub fn ir_to_rec(e: &IrExpr) -> RecExpr<WrelaLang> {
    let mut rec = RecExpr::default();
    fn build(e: &IrExpr, rec: &mut RecExpr<WrelaLang>) -> Id {
        match e {
            IrExpr::Var(i) => rec.add(WrelaLang::Var(Symbol::from(format!("v{i}")))),
            IrExpr::Const(c) => rec.add(WrelaLang::Num(*c)),
            IrExpr::Add(a, b) => {
                let x = build(a, rec);
                let y = build(b, rec);
                rec.add(WrelaLang::Add([x, y]))
            }
            IrExpr::Sub(a, b) => {
                let x = build(a, rec);
                let y = build(b, rec);
                rec.add(WrelaLang::Sub([x, y]))
            }
            IrExpr::Mul(a, b) => {
                let x = build(a, rec);
                let y = build(b, rec);
                rec.add(WrelaLang::Mul([x, y]))
            }
            IrExpr::BitAnd(a, b) => {
                let x = build(a, rec);
                let y = build(b, rec);
                rec.add(WrelaLang::And([x, y]))
            }
            IrExpr::BitOr(a, b) => {
                let x = build(a, rec);
                let y = build(b, rec);
                rec.add(WrelaLang::Or([x, y]))
            }
            IrExpr::BitXor(a, b) => {
                let x = build(a, rec);
                let y = build(b, rec);
                rec.add(WrelaLang::Xor([x, y]))
            }
            IrExpr::Shl(a, k) => {
                let x = build(a, rec);
                let c = rec.add(WrelaLang::Num((*k & 31) as i32));
                rec.add(WrelaLang::Shl([x, c]))
            }
            IrExpr::ShrS(a, k) => {
                let x = build(a, rec);
                let c = rec.add(WrelaLang::Num((*k & 31) as i32));
                rec.add(WrelaLang::ShrS([x, c]))
            }
            IrExpr::ShrU(a, k) => {
                let x = build(a, rec);
                let c = rec.add(WrelaLang::Num((*k & 31) as i32));
                rec.add(WrelaLang::ShrU([x, c]))
            }
        }
    }
    build(e, &mut rec);
    rec
}

pub fn rec_to_ir(rec: &RecExpr<WrelaLang>) -> Result<IrExpr, String> {
    fn conv(nodes: &[WrelaLang], id: Id) -> Result<IrExpr, String> {
        match &nodes[usize::from(id)] {
            WrelaLang::Var(sym) => {
                let s = sym.as_str();
                let idx: usize = s
                    .strip_prefix('v')
                    .ok_or_else(|| format!("bad var symbol {s}"))?
                    .parse()
                    .map_err(|e| format!("bad var index {s}: {e}"))?;
                Ok(IrExpr::Var(idx))
            }
            WrelaLang::Num(c) => Ok(IrExpr::Const(*c)),
            WrelaLang::Add([a, b]) => Ok(IrExpr::Add(
                Box::new(conv(nodes, *a)?),
                Box::new(conv(nodes, *b)?),
            )),
            WrelaLang::Sub([a, b]) => Ok(IrExpr::Sub(
                Box::new(conv(nodes, *a)?),
                Box::new(conv(nodes, *b)?),
            )),
            WrelaLang::Mul([a, b]) => Ok(IrExpr::Mul(
                Box::new(conv(nodes, *a)?),
                Box::new(conv(nodes, *b)?),
            )),
            WrelaLang::And([a, b]) => Ok(IrExpr::BitAnd(
                Box::new(conv(nodes, *a)?),
                Box::new(conv(nodes, *b)?),
            )),
            WrelaLang::Or([a, b]) => Ok(IrExpr::BitOr(
                Box::new(conv(nodes, *a)?),
                Box::new(conv(nodes, *b)?),
            )),
            WrelaLang::Xor([a, b]) => Ok(IrExpr::BitXor(
                Box::new(conv(nodes, *a)?),
                Box::new(conv(nodes, *b)?),
            )),
            WrelaLang::Shl([a, k]) => match nodes[usize::from(*k)] {
                WrelaLang::Num(c) => Ok(IrExpr::Shl(Box::new(conv(nodes, *a)?), (c as u32) & 31)),
                _ => Err("non-constant shl amount".into()),
            },
            WrelaLang::ShrS([a, k]) => match nodes[usize::from(*k)] {
                WrelaLang::Num(c) => Ok(IrExpr::ShrS(Box::new(conv(nodes, *a)?), (c as u32) & 31)),
                _ => Err("non-constant shrS amount".into()),
            },
            WrelaLang::ShrU([a, k]) => match nodes[usize::from(*k)] {
                WrelaLang::Num(c) => Ok(IrExpr::ShrU(Box::new(conv(nodes, *a)?), (c as u32) & 31)),
                _ => Err("non-constant shrU amount".into()),
            },
        }
    }
    let nodes = rec.as_ref();
    conv(nodes, Id::from(nodes.len() - 1))
}

fn csd_decompose(mut v: u32) -> Vec<(u32, i32)> {
    let mut terms = Vec::new();
    let mut k = 0u32;
    while v > 0 {
        if (v & 1) != 0 {
            if (v & 3) == 3 {
                terms.push((k, -1));
                v += 1;
            } else {
                terms.push((k, 1));
                v -= 1;
            }
        }
        v >>= 1;
        k += 1;
    }
    terms
}

fn find_const(egraph: &EGraph<WrelaLang, ()>, id: Id) -> Option<i32> {
    egraph[id].nodes.iter().find_map(|n| match n {
        WrelaLang::Num(c) => Some(*c),
        _ => None,
    })
}

fn apply_pat(
    pat: PatternAst<WrelaLang>,
    egraph: &mut EGraph<WrelaLang, ()>,
    eclass: Id,
    subst: &Subst,
    searcher_ast: Option<&PatternAst<WrelaLang>>,
    rule_name: Symbol,
) -> Vec<Id> {
    if let Some(src_ast) = searcher_ast {
        let (id, did) = egraph.union_instantiations(src_ast, &pat, subst, rule_name);
        if did { vec![id] } else { vec![] }
    } else {
        Pattern::from(pat).apply_one(egraph, eclass, subst, None, rule_name)
    }
}

/// Canonical Signed Digit shift-add decomposition for constant multipliers in `2..=65536`.
struct CsdApplier {
    var_a: Var,
    var_c: Var,
}

impl Applier<WrelaLang, ()> for CsdApplier {
    fn apply_one(
        &self,
        egraph: &mut EGraph<WrelaLang, ()>,
        eclass: Id,
        subst: &Subst,
        searcher_ast: Option<&PatternAst<WrelaLang>>,
        rule_name: Symbol,
    ) -> Vec<Id> {
        let Some(c_val) = find_const(egraph, subst[self.var_c]) else {
            return vec![];
        };
        if !(2..=65536).contains(&c_val) {
            return vec![];
        }
        let u = c_val as u32;
        if (u & (u - 1)) == 0 {
            return vec![];
        }
        let terms = csd_decompose(u);
        if terms.len() < 2 || terms.len() > 4 {
            return vec![];
        }
        let mut pat = PatternAst::default();
        let build_term = |sh: u32, pat: &mut PatternAst<WrelaLang>| -> Id {
            let va = pat.add(ENodeOrVar::Var(self.var_a));
            if sh == 0 {
                va
            } else {
                let k = pat.add(ENodeOrVar::ENode(WrelaLang::Num(sh as i32)));
                pat.add(ENodeOrVar::ENode(WrelaLang::Shl([va, k])))
            }
        };
        let (sh0, _sgn0) = terms[terms.len() - 1];
        let mut acc = build_term(sh0, &mut pat);
        for &(sh, sgn) in terms[..terms.len() - 1].iter().rev() {
            let t = build_term(sh, &mut pat);
            acc = if sgn > 0 {
                pat.add(ENodeOrVar::ENode(WrelaLang::Add([acc, t])))
            } else {
                pat.add(ENodeOrVar::ENode(WrelaLang::Sub([acc, t])))
            };
        }
        let _ = acc;
        apply_pat(pat, egraph, eclass, subst, searcher_ast, rule_name)
    }
}

/// Power-of-2 constant multiplier -> shift (`a * (1 << k) => a << k`).
struct MulPow2Applier {
    var_a: Var,
    var_c: Var,
}

impl Applier<WrelaLang, ()> for MulPow2Applier {
    fn apply_one(
        &self,
        egraph: &mut EGraph<WrelaLang, ()>,
        eclass: Id,
        subst: &Subst,
        searcher_ast: Option<&PatternAst<WrelaLang>>,
        rule_name: Symbol,
    ) -> Vec<Id> {
        let Some(c_val) = find_const(egraph, subst[self.var_c]) else {
            return vec![];
        };
        if c_val <= 1 {
            return vec![];
        }
        let u = c_val as u32;
        if (u & (u - 1)) != 0 {
            return vec![];
        }
        let k = u.trailing_zeros() as i32;
        if !(1..31).contains(&k) {
            return vec![];
        }
        let mut pat = PatternAst::default();
        let va = pat.add(ENodeOrVar::Var(self.var_a));
        let vk = pat.add(ENodeOrVar::ENode(WrelaLang::Num(k)));
        pat.add(ENodeOrVar::ENode(WrelaLang::Shl([va, vk])));
        apply_pat(pat, egraph, eclass, subst, searcher_ast, rule_name)
    }
}

/// Shift fusion `((a << k1) << k2) => (a << (k1 + k2))` when `k1 + k2 < 32`.
struct ShlFuseApplier {
    var_a: Var,
    var_k1: Var,
    var_k2: Var,
}

impl Applier<WrelaLang, ()> for ShlFuseApplier {
    fn apply_one(
        &self,
        egraph: &mut EGraph<WrelaLang, ()>,
        eclass: Id,
        subst: &Subst,
        searcher_ast: Option<&PatternAst<WrelaLang>>,
        rule_name: Symbol,
    ) -> Vec<Id> {
        let (Some(k1), Some(k2)) = (
            find_const(egraph, subst[self.var_k1]),
            find_const(egraph, subst[self.var_k2]),
        ) else {
            return vec![];
        };
        if k1 < 0 || k2 < 0 || k1 >= 32 || k2 >= 32 || k1 + k2 >= 32 {
            return vec![];
        }
        let mut pat = PatternAst::default();
        let va = pat.add(ENodeOrVar::Var(self.var_a));
        let vk = pat.add(ENodeOrVar::ENode(WrelaLang::Num(k1 + k2)));
        pat.add(ENodeOrVar::ENode(WrelaLang::Shl([va, vk])));
        apply_pat(pat, egraph, eclass, subst, searcher_ast, rule_name)
    }
}

/// Exact 32-bit wrapping constant folding.
struct ConstFoldApplier {
    op: &'static str,
    var_a: Var,
    var_b: Var,
}

impl Applier<WrelaLang, ()> for ConstFoldApplier {
    fn apply_one(
        &self,
        egraph: &mut EGraph<WrelaLang, ()>,
        eclass: Id,
        subst: &Subst,
        searcher_ast: Option<&PatternAst<WrelaLang>>,
        rule_name: Symbol,
    ) -> Vec<Id> {
        let (Some(a), Some(b)) = (
            find_const(egraph, subst[self.var_a]),
            find_const(egraph, subst[self.var_b]),
        ) else {
            return vec![];
        };
        let res = match self.op {
            "+" => a.wrapping_add(b),
            "-" => a.wrapping_sub(b),
            "*" => a.wrapping_mul(b),
            "&" => a & b,
            "|" => a | b,
            "^" => a ^ b,
            "<<" => a.wrapping_shl((b as u32) & 31),
            ">>" => a.wrapping_shr((b as u32) & 31),
            ">>>" => ((a as u32).wrapping_shr((b as u32) & 31)) as i32,
            _ => return vec![],
        };
        let mut pat = PatternAst::default();
        pat.add(ENodeOrVar::ENode(WrelaLang::Num(res)));
        apply_pat(pat, egraph, eclass, subst, searcher_ast, rule_name)
    }
}

pub fn rewrite_rules() -> Vec<Rewrite<WrelaLang, ()>> {
    let mut rules: Vec<Rewrite<WrelaLang, ()>> = vec![
        rewrite!("addComm"; "(+ ?a ?b)" => "(+ ?b ?a)"),
        rewrite!("mulComm"; "(* ?a ?b)" => "(* ?b ?a)"),
        rewrite!("addAssocR"; "(+ (+ ?a ?b) ?c)" => "(+ ?a (+ ?b ?c))"),
        rewrite!("addAssocL"; "(+ ?a (+ ?b ?c))" => "(+ (+ ?a ?b) ?c)"),
        rewrite!("mulAssocR"; "(* (* ?a ?b) ?c)" => "(* ?a (* ?b ?c))"),
        rewrite!("mulAssocL"; "(* ?a (* ?b ?c))" => "(* (* ?a ?b) ?c)"),
        rewrite!("addZeroR"; "(+ ?a 0)" => "?a"),
        rewrite!("subZeroR"; "(- ?a 0)" => "?a"),
        rewrite!("subSelf"; "(- ?a ?a)" => "0"),
        rewrite!("mulZeroR"; "(* ?a 0)" => "0"),
        rewrite!("mulOneR"; "(* ?a 1)" => "?a"),
        rewrite!("leftFactor"; "(+ (* ?a ?b) (* ?a ?c))" => "(* ?a (+ ?b ?c))"),
        rewrite!("rightFactor"; "(+ (* ?a ?c) (* ?b ?c))" => "(* (+ ?a ?b) ?c)"),
        rewrite!("rightSubFactor"; "(- (* ?a ?c) (* ?b ?c))" => "(* (- ?a ?b) ?c)"),
        rewrite!("leftSubFactor"; "(- (* ?a ?b) (* ?a ?c))" => "(* ?a (- ?b ?c))"),
        rewrite!("addSubSwap"; "(- (+ ?a ?b) ?c)" => "(+ (- ?a ?c) ?b)"),
        rewrite!("subSubSwap"; "(- (- ?a ?b) ?c)" => "(- (- ?a ?c) ?b)"),
        rewrite!("addSubCancel"; "(- (+ ?a ?b) ?b)" => "?a"),
        rewrite!("subAddCancel"; "(+ (- ?a ?b) ?b)" => "?a"),
        rewrite!("addSelfShl1"; "(+ ?a ?a)" => "(<< ?a 1)"),
        rewrite!("shlZero"; "(<< ?a 0)" => "?a"),
        rewrite!("shrSZero"; "(>> ?a 0)" => "?a"),
        rewrite!("shrUZero"; "(>>> ?a 0)" => "?a"),
        rewrite!("shlMulPull"; "(* (<< ?a ?k) ?b)" => "(<< (* ?a ?b) ?k)"),
        rewrite!("xorSelf"; "(^ ?a ?a)" => "0"),
        rewrite!("andSelf"; "(& ?a ?a)" => "?a"),
        rewrite!("orSelf"; "(| ?a ?a)" => "?a"),
        rewrite!("lerpHalve"; "(+ (* ?a (- 256 ?w)) (* ?b ?w))" => "(+ (<< ?a 8) (* (- ?b ?a) ?w))"),
        rewrite!("diffSqFactor"; "(- (* ?a ?a) (* ?b ?b))" => "(* (+ ?a ?b) (- ?a ?b))"),
    ];

    rules.push(
        Rewrite::new(
            "mulPow2ToShl",
            "(* ?a ?c)".parse::<Pattern<WrelaLang>>().unwrap(),
            MulPow2Applier {
                var_a: "?a".parse().unwrap(),
                var_c: "?c".parse().unwrap(),
            },
        )
        .unwrap(),
    );
    rules.push(
        Rewrite::new(
            "csdExpand",
            "(* ?a ?c)".parse::<Pattern<WrelaLang>>().unwrap(),
            CsdApplier {
                var_a: "?a".parse().unwrap(),
                var_c: "?c".parse().unwrap(),
            },
        )
        .unwrap(),
    );
    rules.push(
        Rewrite::new(
            "shlFuse",
            "(<< (<< ?a ?k1) ?k2)".parse::<Pattern<WrelaLang>>().unwrap(),
            ShlFuseApplier {
                var_a: "?a".parse().unwrap(),
                var_k1: "?k1".parse().unwrap(),
                var_k2: "?k2".parse().unwrap(),
            },
        )
        .unwrap(),
    );
    for (idx, op) in ["+", "-", "*", "&", "|", "^", "<<", ">>", ">>>"]
        .iter()
        .enumerate()
    {
        let pat_str = format!("({op} ?a ?b)");
        rules.push(
            Rewrite::new(
                format!("constFold_{idx}"),
                pat_str.parse::<Pattern<WrelaLang>>().unwrap(),
                ConstFoldApplier {
                    op,
                    var_a: "?a".parse().unwrap(),
                    var_b: "?b".parse().unwrap(),
                },
            )
            .unwrap(),
        );
    }
    rules
}

/// DAG-aware shared-eclass extractor (counts each shared subexpression once).
fn extract_dag_best(
    egraph: &EGraph<WrelaLang, ()>,
    root: Id,
    profile: Profile,
) -> RecExpr<WrelaLang> {
    let mut best_cost: HashMap<Id, usize> = HashMap::new();
    let mut best_node: HashMap<Id, WrelaLang> = HashMap::new();
    let mut best_dag: HashMap<Id, HashMap<Id, WrelaLang>> = HashMap::new();

    for c in egraph.classes() {
        best_cost.insert(c.id, usize::MAX / 4);
    }

    for _iter in 0..64 {
        let mut changed = false;
        for c in egraph.classes() {
            let cid = c.id;
            for node in &c.nodes {
                let mut children_ok = true;
                let mut merged: HashMap<Id, WrelaLang> = HashMap::new();
                for &ch in node.children() {
                    let rc = egraph.find(ch);
                    if rc == cid {
                        children_ok = false;
                        break;
                    }
                    if let Some(d) = best_dag.get(&rc) {
                        if d.contains_key(&cid) {
                            children_ok = false;
                            break;
                        }
                        for (k, v) in d {
                            merged.insert(*k, v.clone());
                        }
                    } else {
                        children_ok = false;
                        break;
                    }
                }
                if !children_ok {
                    continue;
                }
                let mut total = profile.op_cost(node);
                for v in merged.values() {
                    total = total.saturating_add(profile.op_cost(v));
                }
                if total < best_cost[&cid] {
                    merged.insert(cid, node.clone());
                    best_cost.insert(cid, total);
                    best_node.insert(cid, node.clone());
                    best_dag.insert(cid, merged);
                    changed = true;
                }
            }
        }
        if !changed {
            break;
        }
    }

    let mut rec = RecExpr::default();
    let mut memo: HashMap<Id, Id> = HashMap::new();
    fn emit(
        cid: Id,
        egraph: &EGraph<WrelaLang, ()>,
        best_node: &HashMap<Id, WrelaLang>,
        rec: &mut RecExpr<WrelaLang>,
        memo: &mut HashMap<Id, Id>,
    ) -> Id {
        let rc = egraph.find(cid);
        if let Some(&id) = memo.get(&rc) {
            return id;
        }
        let node = best_node[&rc].clone();
        let new_node = node.map_children(|ch| emit(ch, egraph, best_node, rec, memo));
        let id = rec.add(new_node);
        memo.insert(rc, id);
        id
    }
    emit(root, egraph, &best_node, &mut rec, &mut memo);
    rec
}

#[derive(Debug, Clone)]
pub struct OptResult {
    pub opt_expr: IrExpr,
}

pub fn optimize_kernel(src: &IrExpr, profile: Profile) -> Result<OptResult, String> {
    let src_rec = ir_to_rec(src);
    let rules = rewrite_rules();

    let runner = Runner::<WrelaLang, ()>::default()
        .with_expr(&src_rec)
        .with_iter_limit(8)
        .with_node_limit(12_000)
        .run(&rules);

    let root = runner.egraph.find(runner.roots[0]);
    let opt_rec = extract_dag_best(&runner.egraph, root, profile);
    let opt_expr = rec_to_ir(&opt_rec)?;

    Ok(OptResult { opt_expr })
}

/// Shared DAG statistics `(ops, muls, cpu_cost)` on `IrExpr`.
pub fn expr_dag_stats(e: &IrExpr) -> (usize, usize, usize) {
    let mut seen = HashSet::new();
    let mut ops = 0;
    let mut muls = 0;
    let mut cost = 0;
    fn walk(
        e: &IrExpr,
        seen: &mut HashSet<IrExpr>,
        ops: &mut usize,
        muls: &mut usize,
        cost: &mut usize,
    ) {
        if !seen.insert(e.clone()) {
            return;
        }
        match e {
            IrExpr::Var(_) | IrExpr::Const(_) => {}
            IrExpr::Mul(a, b) => {
                walk(a, seen, ops, muls, cost);
                walk(b, seen, ops, muls, cost);
                *ops += 1;
                *muls += 1;
                *cost += 3;
            }
            IrExpr::Add(a, b)
            | IrExpr::Sub(a, b)
            | IrExpr::BitAnd(a, b)
            | IrExpr::BitOr(a, b)
            | IrExpr::BitXor(a, b) => {
                walk(a, seen, ops, muls, cost);
                walk(b, seen, ops, muls, cost);
                *ops += 1;
                *cost += 1;
            }
            IrExpr::Shl(a, _) | IrExpr::ShrS(a, _) | IrExpr::ShrU(a, _) => {
                walk(a, seen, ops, muls, cost);
                *ops += 1;
                *cost += 1;
            }
        }
    }
    walk(e, &mut seen, &mut ops, &mut muls, &mut cost);
    (ops, muls, cost)
}
