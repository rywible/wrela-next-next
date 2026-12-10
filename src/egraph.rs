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

/// Shift fusion for `<<`, `>>`, `>>>`: `((a op k1) op k2) => (a op (k1 + k2))` when `k1 + k2 < 32`.
struct ShiftFuseApplier {
    op: &'static str,
    var_a: Var,
    var_k1: Var,
    var_k2: Var,
}

impl Applier<WrelaLang, ()> for ShiftFuseApplier {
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
        let node = match self.op {
            "<<" => WrelaLang::Shl([va, vk]),
            ">>" => WrelaLang::ShrS([va, vk]),
            ">>>" => WrelaLang::ShrU([va, vk]),
            _ => return vec![],
        };
        pat.add(ENodeOrVar::ENode(node));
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
        rewrite!("addNeg"; "(+ ?a (- 0 ?b))" => "(- ?a ?b)"),
        rewrite!("subNeg"; "(- ?a (- 0 ?b))" => "(+ ?a ?b)"),
        rewrite!("negNeg"; "(- 0 (- 0 ?a))" => "?a"),
        rewrite!("addSelfShl1"; "(+ ?a ?a)" => "(<< ?a 1)"),
        rewrite!("shlZero"; "(<< ?a 0)" => "?a"),
        rewrite!("shrSZero"; "(>> ?a 0)" => "?a"),
        rewrite!("shrUZero"; "(>>> ?a 0)" => "?a"),
        rewrite!("shlMulPull"; "(* (<< ?a ?k) ?b)" => "(<< (* ?a ?b) ?k)"),
        rewrite!("andComm"; "(& ?a ?b)" => "(& ?b ?a)"),
        rewrite!("orComm"; "(| ?a ?b)" => "(| ?b ?a)"),
        rewrite!("xorComm"; "(^ ?a ?b)" => "(^ ?b ?a)"),
        rewrite!("andAssocR"; "(& (& ?a ?b) ?c)" => "(& ?a (& ?b ?c))"),
        rewrite!("andAssocL"; "(& ?a (& ?b ?c))" => "(& (& ?a ?b) ?c)"),
        rewrite!("orAssocR"; "(| (| ?a ?b) ?c)" => "(| ?a (| ?b ?c))"),
        rewrite!("orAssocL"; "(| ?a (| ?b ?c))" => "(| (| ?a ?b) ?c)"),
        rewrite!("xorAssocR"; "(^ (^ ?a ?b) ?c)" => "(^ ?a (^ ?b ?c))"),
        rewrite!("xorAssocL"; "(^ ?a (^ ?b ?c))" => "(^ (^ ?a ?b) ?c)"),
        rewrite!("xorSelf"; "(^ ?a ?a)" => "0"),
        rewrite!("xorZero"; "(^ ?a 0)" => "?a"),
        rewrite!("xorCancel"; "(^ (^ ?a ?b) ?b)" => "?a"),
        rewrite!("andSelf"; "(& ?a ?a)" => "?a"),
        rewrite!("andZero"; "(& ?a 0)" => "0"),
        rewrite!("andNeg1"; "(& ?a -1)" => "?a"),
        rewrite!("orSelf"; "(| ?a ?a)" => "?a"),
        rewrite!("orZero"; "(| ?a 0)" => "?a"),
        rewrite!("orNeg1"; "(| ?a -1)" => "-1"),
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
    for (rname, op) in [("shlFuse", "<<"), ("shrSFuse", ">>"), ("shrUFuse", ">>>")] {
        let pat = format!("({op} ({op} ?a ?k1) ?k2)");
        rules.push(
            Rewrite::new(
                rname,
                pat.parse::<Pattern<WrelaLang>>().unwrap(),
                ShiftFuseApplier {
                    op,
                    var_a: "?a".parse().unwrap(),
                    var_k1: "?k1".parse().unwrap(),
                    var_k2: "?k2".parse().unwrap(),
                },
            )
            .unwrap(),
        );
    }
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

pub fn optimize_kernel_bounded(
    src: &IrExpr,
    profile: Profile,
    iter_limit: usize,
    node_limit: usize,
) -> Result<OptResult, String> {
    let src_rec = ir_to_rec(src);
    let rules = rewrite_rules();

    let runner = Runner::<WrelaLang, ()>::default()
        .with_expr(&src_rec)
        .with_iter_limit(iter_limit)
        .with_node_limit(node_limit)
        .run(&rules);

    let root = runner.egraph.find(runner.roots[0]);
    let opt_rec = extract_dag_best(&runner.egraph, root, profile);
    let opt_expr = rec_to_ir(&opt_rec)?;

    Ok(OptResult { opt_expr })
}

/// Profile-weighted shared DAG cost on `IrExpr`.
pub fn expr_dag_profile_cost(e: &IrExpr, profile: Profile) -> usize {
    let mut seen = HashSet::new();
    let mut cost = 0usize;
    fn walk(e: &IrExpr, profile: Profile, seen: &mut HashSet<IrExpr>, cost: &mut usize) {
        if !seen.insert(e.clone()) {
            return;
        }
        let dummy = [Id::from(0), Id::from(0)];
        match e {
            IrExpr::Var(_) => {}
            IrExpr::Const(c) => {
                *cost += profile.op_cost(&WrelaLang::Num(*c));
            }
            IrExpr::Add(a, b) => {
                walk(a, profile, seen, cost);
                walk(b, profile, seen, cost);
                *cost += profile.op_cost(&WrelaLang::Add(dummy));
            }
            IrExpr::Sub(a, b) => {
                walk(a, profile, seen, cost);
                walk(b, profile, seen, cost);
                *cost += profile.op_cost(&WrelaLang::Sub(dummy));
            }
            IrExpr::Mul(a, b) => {
                walk(a, profile, seen, cost);
                walk(b, profile, seen, cost);
                *cost += profile.op_cost(&WrelaLang::Mul(dummy));
            }
            IrExpr::BitAnd(a, b) => {
                walk(a, profile, seen, cost);
                walk(b, profile, seen, cost);
                *cost += profile.op_cost(&WrelaLang::And(dummy));
            }
            IrExpr::BitOr(a, b) => {
                walk(a, profile, seen, cost);
                walk(b, profile, seen, cost);
                *cost += profile.op_cost(&WrelaLang::Or(dummy));
            }
            IrExpr::BitXor(a, b) => {
                walk(a, profile, seen, cost);
                walk(b, profile, seen, cost);
                *cost += profile.op_cost(&WrelaLang::Xor(dummy));
            }
            IrExpr::Shl(a, _) => {
                walk(a, profile, seen, cost);
                *cost += profile.op_cost(&WrelaLang::Shl(dummy));
            }
            IrExpr::ShrS(a, _) => {
                walk(a, profile, seen, cost);
                *cost += profile.op_cost(&WrelaLang::ShrS(dummy));
            }
            IrExpr::ShrU(a, _) => {
                walk(a, profile, seen, cost);
                *cost += profile.op_cost(&WrelaLang::ShrU(dummy));
            }
        }
    }
    walk(e, profile, &mut seen, &mut cost);
    cost
}

// ---------------------------------------------------------------------------
// SIMD128 (`v128`) Equality Saturation
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum V128Expr {
    Var(usize),
    Splat32(i32),
    Splat16(i32),
    Not(Box<V128Expr>),
    And(Box<V128Expr>, Box<V128Expr>),
    AndNot(Box<V128Expr>, Box<V128Expr>),
    Or(Box<V128Expr>, Box<V128Expr>),
    Xor(Box<V128Expr>, Box<V128Expr>),
    Add32(Box<V128Expr>, Box<V128Expr>),
    Sub32(Box<V128Expr>, Box<V128Expr>),
    Mul32(Box<V128Expr>, Box<V128Expr>),
    Shl32(Box<V128Expr>, u32),
    ShrS32(Box<V128Expr>, u32),
    ShrU32(Box<V128Expr>, u32),
    Add16(Box<V128Expr>, Box<V128Expr>),
    Sub16(Box<V128Expr>, Box<V128Expr>),
}

define_language! {
    pub enum V128Lang {
        "splat32" = Splat32(Id),
        "splat16" = Splat16(Id),
        "vnot" = Not(Id),
        "vand" = And([Id; 2]),
        "vandnot" = AndNot([Id; 2]),
        "vor" = Or([Id; 2]),
        "vxor" = Xor([Id; 2]),
        "add32" = Add32([Id; 2]),
        "sub32" = Sub32([Id; 2]),
        "mul32" = Mul32([Id; 2]),
        "shl32" = Shl32([Id; 2]),
        "shrs32" = ShrS32([Id; 2]),
        "shru32" = ShrU32([Id; 2]),
        "add16" = Add16([Id; 2]),
        "sub16" = Sub16([Id; 2]),
        Num(i32),
        Var(Symbol),
    }
}

fn v128_op_cost(profile: Profile, node: &V128Lang) -> usize {
    match profile {
        Profile::Cpu => match node {
            V128Lang::Num(_) | V128Lang::Var(_) => 0,
            V128Lang::Mul32(_) => 4,
            V128Lang::Splat32(_) | V128Lang::Splat16(_) => 1,
            _ => 1,
        },
        Profile::NoMul => match node {
            V128Lang::Num(_) | V128Lang::Var(_) => 0,
            V128Lang::Mul32(_) => 100,
            _ => 1,
        },
        Profile::Tiny => match node {
            V128Lang::Num(_) | V128Lang::Var(_) => 0,
            V128Lang::Splat32(_) | V128Lang::Splat16(_) => 2,
            V128Lang::Shl32(_) | V128Lang::ShrS32(_) | V128Lang::ShrU32(_) => 2,
            _ => 1,
        },
    }
}

fn v128_to_rec(e: &V128Expr) -> RecExpr<V128Lang> {
    let mut rec = RecExpr::default();
    fn build(e: &V128Expr, rec: &mut RecExpr<V128Lang>) -> Id {
        match e {
            V128Expr::Var(i) => rec.add(V128Lang::Var(Symbol::from(format!("v{i}")))),
            V128Expr::Splat32(c) => {
                let n = rec.add(V128Lang::Num(*c));
                rec.add(V128Lang::Splat32(n))
            }
            V128Expr::Splat16(c) => {
                let n = rec.add(V128Lang::Num(*c));
                rec.add(V128Lang::Splat16(n))
            }
            V128Expr::Not(a) => {
                let x = build(a, rec);
                rec.add(V128Lang::Not(x))
            }
            V128Expr::And(a, b) => {
                let x = build(a, rec);
                let y = build(b, rec);
                rec.add(V128Lang::And([x, y]))
            }
            V128Expr::AndNot(a, b) => {
                let x = build(a, rec);
                let y = build(b, rec);
                rec.add(V128Lang::AndNot([x, y]))
            }
            V128Expr::Or(a, b) => {
                let x = build(a, rec);
                let y = build(b, rec);
                rec.add(V128Lang::Or([x, y]))
            }
            V128Expr::Xor(a, b) => {
                let x = build(a, rec);
                let y = build(b, rec);
                rec.add(V128Lang::Xor([x, y]))
            }
            V128Expr::Add32(a, b) => {
                let x = build(a, rec);
                let y = build(b, rec);
                rec.add(V128Lang::Add32([x, y]))
            }
            V128Expr::Sub32(a, b) => {
                let x = build(a, rec);
                let y = build(b, rec);
                rec.add(V128Lang::Sub32([x, y]))
            }
            V128Expr::Mul32(a, b) => {
                let x = build(a, rec);
                let y = build(b, rec);
                rec.add(V128Lang::Mul32([x, y]))
            }
            V128Expr::Shl32(a, k) => {
                let x = build(a, rec);
                let c = rec.add(V128Lang::Num((*k & 31) as i32));
                rec.add(V128Lang::Shl32([x, c]))
            }
            V128Expr::ShrS32(a, k) => {
                let x = build(a, rec);
                let c = rec.add(V128Lang::Num((*k & 31) as i32));
                rec.add(V128Lang::ShrS32([x, c]))
            }
            V128Expr::ShrU32(a, k) => {
                let x = build(a, rec);
                let c = rec.add(V128Lang::Num((*k & 31) as i32));
                rec.add(V128Lang::ShrU32([x, c]))
            }
            V128Expr::Add16(a, b) => {
                let x = build(a, rec);
                let y = build(b, rec);
                rec.add(V128Lang::Add16([x, y]))
            }
            V128Expr::Sub16(a, b) => {
                let x = build(a, rec);
                let y = build(b, rec);
                rec.add(V128Lang::Sub16([x, y]))
            }
        }
    }
    build(e, &mut rec);
    rec
}

fn rec_to_v128(rec: &RecExpr<V128Lang>) -> Result<V128Expr, String> {
    fn conv(nodes: &[V128Lang], id: Id) -> Result<V128Expr, String> {
        match &nodes[usize::from(id)] {
            V128Lang::Var(sym) => {
                let idx: usize = sym
                    .as_str()
                    .strip_prefix('v')
                    .ok_or_else(|| format!("bad v128 var symbol {sym}"))?
                    .parse()
                    .map_err(|e| format!("bad v128 var index: {e}"))?;
                Ok(V128Expr::Var(idx))
            }
            V128Lang::Splat32(c) => match nodes[usize::from(*c)] {
                V128Lang::Num(v) => Ok(V128Expr::Splat32(v)),
                _ => Err("non-constant splat32".into()),
            },
            V128Lang::Splat16(c) => match nodes[usize::from(*c)] {
                V128Lang::Num(v) => Ok(V128Expr::Splat16(v)),
                _ => Err("non-constant splat16".into()),
            },
            V128Lang::Not(a) => Ok(V128Expr::Not(Box::new(conv(nodes, *a)?))),
            V128Lang::And([a, b]) => Ok(V128Expr::And(Box::new(conv(nodes, *a)?), Box::new(conv(nodes, *b)?))),
            V128Lang::AndNot([a, b]) => Ok(V128Expr::AndNot(Box::new(conv(nodes, *a)?), Box::new(conv(nodes, *b)?))),
            V128Lang::Or([a, b]) => Ok(V128Expr::Or(Box::new(conv(nodes, *a)?), Box::new(conv(nodes, *b)?))),
            V128Lang::Xor([a, b]) => Ok(V128Expr::Xor(Box::new(conv(nodes, *a)?), Box::new(conv(nodes, *b)?))),
            V128Lang::Add32([a, b]) => Ok(V128Expr::Add32(Box::new(conv(nodes, *a)?), Box::new(conv(nodes, *b)?))),
            V128Lang::Sub32([a, b]) => Ok(V128Expr::Sub32(Box::new(conv(nodes, *a)?), Box::new(conv(nodes, *b)?))),
            V128Lang::Mul32([a, b]) => Ok(V128Expr::Mul32(Box::new(conv(nodes, *a)?), Box::new(conv(nodes, *b)?))),
            V128Lang::Shl32([a, k]) => match nodes[usize::from(*k)] {
                V128Lang::Num(c) => Ok(V128Expr::Shl32(Box::new(conv(nodes, *a)?), (c as u32) & 31)),
                _ => Err("non-constant shl32 amount".into()),
            },
            V128Lang::ShrS32([a, k]) => match nodes[usize::from(*k)] {
                V128Lang::Num(c) => Ok(V128Expr::ShrS32(Box::new(conv(nodes, *a)?), (c as u32) & 31)),
                _ => Err("non-constant shrs32 amount".into()),
            },
            V128Lang::ShrU32([a, k]) => match nodes[usize::from(*k)] {
                V128Lang::Num(c) => Ok(V128Expr::ShrU32(Box::new(conv(nodes, *a)?), (c as u32) & 31)),
                _ => Err("non-constant shru32 amount".into()),
            },
            V128Lang::Add16([a, b]) => Ok(V128Expr::Add16(Box::new(conv(nodes, *a)?), Box::new(conv(nodes, *b)?))),
            V128Lang::Sub16([a, b]) => Ok(V128Expr::Sub16(Box::new(conv(nodes, *a)?), Box::new(conv(nodes, *b)?))),
            V128Lang::Num(_) => Err("bare Num in v128 position".into()),
        }
    }
    let nodes = rec.as_ref();
    conv(nodes, Id::from(nodes.len() - 1))
}

fn find_v128_num(egraph: &EGraph<V128Lang, ()>, id: Id) -> Option<i32> {
    egraph[id].nodes.iter().find_map(|n| match n {
        V128Lang::Num(c) => Some(*c),
        _ => None,
    })
}

fn apply_v128_pat(
    pat: PatternAst<V128Lang>,
    egraph: &mut EGraph<V128Lang, ()>,
    eclass: Id,
    subst: &Subst,
    searcher_ast: Option<&PatternAst<V128Lang>>,
    rule_name: Symbol,
) -> Vec<Id> {
    if let Some(src_ast) = searcher_ast {
        let (id, did) = egraph.union_instantiations(src_ast, &pat, subst, rule_name);
        if did { vec![id] } else { vec![] }
    } else {
        Pattern::from(pat).apply_one(egraph, eclass, subst, None, rule_name)
    }
}

struct V128MulPow2Applier {
    var_a: Var,
    var_c: Var,
}

impl Applier<V128Lang, ()> for V128MulPow2Applier {
    fn apply_one(
        &self,
        egraph: &mut EGraph<V128Lang, ()>,
        eclass: Id,
        subst: &Subst,
        searcher_ast: Option<&PatternAst<V128Lang>>,
        rule_name: Symbol,
    ) -> Vec<Id> {
        let Some(c_val) = find_v128_num(egraph, subst[self.var_c]) else {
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
        let vk = pat.add(ENodeOrVar::ENode(V128Lang::Num(k)));
        pat.add(ENodeOrVar::ENode(V128Lang::Shl32([va, vk])));
        apply_v128_pat(pat, egraph, eclass, subst, searcher_ast, rule_name)
    }
}

struct V128CsdApplier {
    var_a: Var,
    var_c: Var,
}

impl Applier<V128Lang, ()> for V128CsdApplier {
    fn apply_one(
        &self,
        egraph: &mut EGraph<V128Lang, ()>,
        eclass: Id,
        subst: &Subst,
        searcher_ast: Option<&PatternAst<V128Lang>>,
        rule_name: Symbol,
    ) -> Vec<Id> {
        let Some(c_val) = find_v128_num(egraph, subst[self.var_c]) else {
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
        if terms.len() < 2 || terms.len() > 3 {
            return vec![];
        }
        let mut pat = PatternAst::default();
        let build_term = |sh: u32, pat: &mut PatternAst<V128Lang>| -> Id {
            let va = pat.add(ENodeOrVar::Var(self.var_a));
            if sh == 0 {
                va
            } else {
                let k = pat.add(ENodeOrVar::ENode(V128Lang::Num(sh as i32)));
                pat.add(ENodeOrVar::ENode(V128Lang::Shl32([va, k])))
            }
        };
        let (sh0, _) = terms[terms.len() - 1];
        let mut acc = build_term(sh0, &mut pat);
        for &(sh, sgn) in terms[..terms.len() - 1].iter().rev() {
            let t = build_term(sh, &mut pat);
            acc = if sgn > 0 {
                pat.add(ENodeOrVar::ENode(V128Lang::Add32([acc, t])))
            } else {
                pat.add(ENodeOrVar::ENode(V128Lang::Sub32([acc, t])))
            };
        }
        let _ = acc;
        apply_v128_pat(pat, egraph, eclass, subst, searcher_ast, rule_name)
    }
}

struct V128ShiftFuseApplier {
    op: &'static str,
    var_a: Var,
    var_k1: Var,
    var_k2: Var,
}

impl Applier<V128Lang, ()> for V128ShiftFuseApplier {
    fn apply_one(
        &self,
        egraph: &mut EGraph<V128Lang, ()>,
        eclass: Id,
        subst: &Subst,
        searcher_ast: Option<&PatternAst<V128Lang>>,
        rule_name: Symbol,
    ) -> Vec<Id> {
        let (Some(k1), Some(k2)) = (
            find_v128_num(egraph, subst[self.var_k1]),
            find_v128_num(egraph, subst[self.var_k2]),
        ) else {
            return vec![];
        };
        if k1 < 0 || k2 < 0 || k1 >= 32 || k2 >= 32 || k1 + k2 >= 32 {
            return vec![];
        }
        let mut pat = PatternAst::default();
        let va = pat.add(ENodeOrVar::Var(self.var_a));
        let vk = pat.add(ENodeOrVar::ENode(V128Lang::Num(k1 + k2)));
        let node = match self.op {
            "shl32" => V128Lang::Shl32([va, vk]),
            "shrs32" => V128Lang::ShrS32([va, vk]),
            "shru32" => V128Lang::ShrU32([va, vk]),
            _ => return vec![],
        };
        pat.add(ENodeOrVar::ENode(node));
        apply_v128_pat(pat, egraph, eclass, subst, searcher_ast, rule_name)
    }
}

fn v128_rewrite_rules() -> Vec<Rewrite<V128Lang, ()>> {
    let mut rules: Vec<Rewrite<V128Lang, ()>> = vec![
        // Bitwise identities & `v128.andnot` fusion
        rewrite!("vAndNotFuseR"; "(vand ?a (vnot ?b))" => "(vandnot ?a ?b)"),
        rewrite!("vAndNotFuseL"; "(vand (vnot ?b) ?a)" => "(vandnot ?a ?b)"),
        rewrite!("vNotNot"; "(vnot (vnot ?a))" => "?a"),
        rewrite!("vAndComm"; "(vand ?a ?b)" => "(vand ?b ?a)"),
        rewrite!("vOrComm"; "(vor ?a ?b)" => "(vor ?b ?a)"),
        rewrite!("vXorComm"; "(vxor ?a ?b)" => "(vxor ?b ?a)"),
        rewrite!("vAndAssocR"; "(vand (vand ?a ?b) ?c)" => "(vand ?a (vand ?b ?c))"),
        rewrite!("vOrAssocR"; "(vor (vor ?a ?b) ?c)" => "(vor ?a (vor ?b ?c))"),
        rewrite!("vXorAssocR"; "(vxor (vxor ?a ?b) ?c)" => "(vxor ?a (vxor ?b ?c))"),
        rewrite!("vAndSelf"; "(vand ?a ?a)" => "?a"),
        rewrite!("vOrSelf"; "(vor ?a ?a)" => "?a"),
        rewrite!("vXorSelf"; "(vxor ?a ?a)" => "(splat32 0)"),
        rewrite!("vXorZero"; "(vxor ?a (splat32 0))" => "?a"),
        rewrite!("vXorCancel"; "(vxor (vxor ?a ?b) ?b)" => "?a"),
        rewrite!("vAndZero"; "(vand ?a (splat32 0))" => "(splat32 0)"),
        rewrite!("vAndNeg1"; "(vand ?a (splat32 -1))" => "?a"),
        rewrite!("vOrZero"; "(vor ?a (splat32 0))" => "?a"),
        rewrite!("vOrNeg1"; "(vor ?a (splat32 -1))" => "(splat32 -1)"),
        rewrite!("vAndNotSelf"; "(vandnot ?a ?a)" => "(splat32 0)"),
        // i32x4 ring & shift identities
        rewrite!("vAdd32Comm"; "(add32 ?a ?b)" => "(add32 ?b ?a)"),
        rewrite!("vMul32Comm"; "(mul32 ?a ?b)" => "(mul32 ?b ?a)"),
        rewrite!("vAdd32AssocR"; "(add32 (add32 ?a ?b) ?c)" => "(add32 ?a (add32 ?b ?c))"),
        rewrite!("vAdd32AssocL"; "(add32 ?a (add32 ?b ?c))" => "(add32 (add32 ?a ?b) ?c)"),
        rewrite!("vMul32AssocR"; "(mul32 (mul32 ?a ?b) ?c)" => "(mul32 ?a (mul32 ?b ?c))"),
        rewrite!("vAdd32Zero"; "(add32 ?a (splat32 0))" => "?a"),
        rewrite!("vSub32Zero"; "(sub32 ?a (splat32 0))" => "?a"),
        rewrite!("vSub32Self"; "(sub32 ?a ?a)" => "(splat32 0)"),
        rewrite!("vMul32Zero"; "(mul32 ?a (splat32 0))" => "(splat32 0)"),
        rewrite!("vMul32One"; "(mul32 ?a (splat32 1))" => "?a"),
        rewrite!("vAdd32SubCancel"; "(sub32 (add32 ?a ?b) ?b)" => "?a"),
        rewrite!("vSub32AddCancel"; "(add32 (sub32 ?a ?b) ?b)" => "?a"),
        rewrite!("vAdd32Self"; "(add32 ?a ?a)" => "(shl32 ?a 1)"),
        rewrite!("vLeftFactor32"; "(add32 (mul32 ?a ?b) (mul32 ?a ?c))" => "(mul32 ?a (add32 ?b ?c))"),
        rewrite!("vRightFactor32"; "(add32 (mul32 ?a ?c) (mul32 ?b ?c))" => "(mul32 (add32 ?a ?b) ?c)"),
        rewrite!("vLeftSubFactor32"; "(sub32 (mul32 ?a ?b) (mul32 ?a ?c))" => "(mul32 ?a (sub32 ?b ?c))"),
        rewrite!("vRightSubFactor32"; "(sub32 (mul32 ?a ?c) (mul32 ?b ?c))" => "(mul32 (sub32 ?a ?b) ?c)"),
        rewrite!("vDiffSq32"; "(sub32 (mul32 ?a ?a) (mul32 ?b ?b))" => "(mul32 (add32 ?a ?b) (sub32 ?a ?b))"),
        rewrite!("vShl32Zero"; "(shl32 ?a 0)" => "?a"),
        rewrite!("vShrS32Zero"; "(shrs32 ?a 0)" => "?a"),
        rewrite!("vShrU32Zero"; "(shru32 ?a 0)" => "?a"),
        // i16x8 lane identities
        rewrite!("vAdd16Comm"; "(add16 ?a ?b)" => "(add16 ?b ?a)"),
        rewrite!("vAdd16AssocR"; "(add16 (add16 ?a ?b) ?c)" => "(add16 ?a (add16 ?b ?c))"),
        rewrite!("vAdd16Zero32"; "(add16 ?a (splat32 0))" => "?a"),
        rewrite!("vAdd16Zero16"; "(add16 ?a (splat16 0))" => "?a"),
        rewrite!("vSub16Zero32"; "(sub16 ?a (splat32 0))" => "?a"),
        rewrite!("vSub16Zero16"; "(sub16 ?a (splat16 0))" => "?a"),
        rewrite!("vSub16Self"; "(sub16 ?a ?a)" => "(splat32 0)"),
        rewrite!("vAdd16SubCancel"; "(sub16 (add16 ?a ?b) ?b)" => "?a"),
        rewrite!("vSub16AddCancel"; "(add16 (sub16 ?a ?b) ?b)" => "?a"),
    ];

    rules.push(
        Rewrite::new(
            "vMulPow2ToShl",
            "(mul32 ?a (splat32 ?c))".parse::<Pattern<V128Lang>>().unwrap(),
            V128MulPow2Applier {
                var_a: "?a".parse().unwrap(),
                var_c: "?c".parse().unwrap(),
            },
        )
        .unwrap(),
    );
    rules.push(
        Rewrite::new(
            "vCsdExpand",
            "(mul32 ?a (splat32 ?c))".parse::<Pattern<V128Lang>>().unwrap(),
            V128CsdApplier {
                var_a: "?a".parse().unwrap(),
                var_c: "?c".parse().unwrap(),
            },
        )
        .unwrap(),
    );
    for (rname, op) in [
        ("vShl32Fuse", "shl32"),
        ("vShrS32Fuse", "shrs32"),
        ("vShrU32Fuse", "shru32"),
    ] {
        let pat = format!("({op} ({op} ?a ?k1) ?k2)");
        rules.push(
            Rewrite::new(
                rname,
                pat.parse::<Pattern<V128Lang>>().unwrap(),
                V128ShiftFuseApplier {
                    op,
                    var_a: "?a".parse().unwrap(),
                    var_k1: "?k1".parse().unwrap(),
                    var_k2: "?k2".parse().unwrap(),
                },
            )
            .unwrap(),
        );
    }
    rules
}

fn extract_v128_dag_best(
    egraph: &EGraph<V128Lang, ()>,
    root: Id,
    profile: Profile,
) -> RecExpr<V128Lang> {
    let mut best_cost: HashMap<Id, usize> = HashMap::new();
    let mut best_node: HashMap<Id, V128Lang> = HashMap::new();
    let mut best_dag: HashMap<Id, HashMap<Id, V128Lang>> = HashMap::new();

    for c in egraph.classes() {
        best_cost.insert(c.id, usize::MAX / 4);
    }

    for _iter in 0..64 {
        let mut changed = false;
        for c in egraph.classes() {
            let cid = c.id;
            for node in &c.nodes {
                let mut children_ok = true;
                let mut merged: HashMap<Id, V128Lang> = HashMap::new();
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
                let mut total = v128_op_cost(profile, node);
                for v in merged.values() {
                    total = total.saturating_add(v128_op_cost(profile, v));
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
        egraph: &EGraph<V128Lang, ()>,
        best_node: &HashMap<Id, V128Lang>,
        rec: &mut RecExpr<V128Lang>,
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

/// Shared DAG statistics `(ops, muls, profile_cost)` on `V128Expr`.
pub fn v128_dag_stats(e: &V128Expr, profile: Profile) -> (usize, usize, usize) {
    let mut seen = HashSet::new();
    let mut ops = 0usize;
    let mut muls = 0usize;
    let mut cost = 0usize;
    let d1 = Id::from(0);
    let d2 = [d1, d1];
    fn walk(
        e: &V128Expr,
        profile: Profile,
        seen: &mut HashSet<V128Expr>,
        ops: &mut usize,
        muls: &mut usize,
        cost: &mut usize,
        d1: Id,
        d2: [Id; 2],
    ) {
        if !seen.insert(e.clone()) {
            return;
        }
        match e {
            V128Expr::Var(_) => {}
            V128Expr::Splat32(_) => {
                *ops += 1;
                *cost += v128_op_cost(profile, &V128Lang::Splat32(d1));
            }
            V128Expr::Splat16(_) => {
                *ops += 1;
                *cost += v128_op_cost(profile, &V128Lang::Splat16(d1));
            }
            V128Expr::Not(a) => {
                walk(a, profile, seen, ops, muls, cost, d1, d2);
                *ops += 1;
                *cost += v128_op_cost(profile, &V128Lang::Not(d1));
            }
            V128Expr::And(a, b) => {
                walk(a, profile, seen, ops, muls, cost, d1, d2);
                walk(b, profile, seen, ops, muls, cost, d1, d2);
                *ops += 1;
                *cost += v128_op_cost(profile, &V128Lang::And(d2));
            }
            V128Expr::AndNot(a, b) => {
                walk(a, profile, seen, ops, muls, cost, d1, d2);
                walk(b, profile, seen, ops, muls, cost, d1, d2);
                *ops += 1;
                *cost += v128_op_cost(profile, &V128Lang::AndNot(d2));
            }
            V128Expr::Or(a, b) => {
                walk(a, profile, seen, ops, muls, cost, d1, d2);
                walk(b, profile, seen, ops, muls, cost, d1, d2);
                *ops += 1;
                *cost += v128_op_cost(profile, &V128Lang::Or(d2));
            }
            V128Expr::Xor(a, b) => {
                walk(a, profile, seen, ops, muls, cost, d1, d2);
                walk(b, profile, seen, ops, muls, cost, d1, d2);
                *ops += 1;
                *cost += v128_op_cost(profile, &V128Lang::Xor(d2));
            }
            V128Expr::Add32(a, b) => {
                walk(a, profile, seen, ops, muls, cost, d1, d2);
                walk(b, profile, seen, ops, muls, cost, d1, d2);
                *ops += 1;
                *cost += v128_op_cost(profile, &V128Lang::Add32(d2));
            }
            V128Expr::Sub32(a, b) => {
                walk(a, profile, seen, ops, muls, cost, d1, d2);
                walk(b, profile, seen, ops, muls, cost, d1, d2);
                *ops += 1;
                *cost += v128_op_cost(profile, &V128Lang::Sub32(d2));
            }
            V128Expr::Mul32(a, b) => {
                walk(a, profile, seen, ops, muls, cost, d1, d2);
                walk(b, profile, seen, ops, muls, cost, d1, d2);
                *ops += 1;
                *muls += 1;
                *cost += v128_op_cost(profile, &V128Lang::Mul32(d2));
            }
            V128Expr::Shl32(a, _) => {
                walk(a, profile, seen, ops, muls, cost, d1, d2);
                *ops += 1;
                *cost += v128_op_cost(profile, &V128Lang::Shl32(d2));
            }
            V128Expr::ShrS32(a, _) => {
                walk(a, profile, seen, ops, muls, cost, d1, d2);
                *ops += 1;
                *cost += v128_op_cost(profile, &V128Lang::ShrS32(d2));
            }
            V128Expr::ShrU32(a, _) => {
                walk(a, profile, seen, ops, muls, cost, d1, d2);
                *ops += 1;
                *cost += v128_op_cost(profile, &V128Lang::ShrU32(d2));
            }
            V128Expr::Add16(a, b) => {
                walk(a, profile, seen, ops, muls, cost, d1, d2);
                walk(b, profile, seen, ops, muls, cost, d1, d2);
                *ops += 1;
                *cost += v128_op_cost(profile, &V128Lang::Add16(d2));
            }
            V128Expr::Sub16(a, b) => {
                walk(a, profile, seen, ops, muls, cost, d1, d2);
                walk(b, profile, seen, ops, muls, cost, d1, d2);
                *ops += 1;
                *cost += v128_op_cost(profile, &V128Lang::Sub16(d2));
            }
        }
    }
    walk(e, profile, &mut seen, &mut ops, &mut muls, &mut cost, d1, d2);
    (ops, muls, cost)
}

pub fn optimize_v128(src: &V128Expr, profile: Profile) -> Result<V128Expr, String> {
    let src_rec = v128_to_rec(src);
    let rules = v128_rewrite_rules();

    let runner = Runner::<V128Lang, ()>::default()
        .with_expr(&src_rec)
        .with_iter_limit(6)
        .with_node_limit(4_000)
        .run(&rules);

    let root = runner.egraph.find(runner.roots[0]);
    let opt_rec = extract_v128_dag_best(&runner.egraph, root, profile);
    rec_to_v128(&opt_rec)
}
