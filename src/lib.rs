//! `wrelac` — Deterministic integer-only WebAssembly compiler for `.Wrela`.
//!
//! Compiles `.Wrela` source files directly into freestanding `.wasm` modules
//! with zero floating-point operations, zero hardware division/remainder, and
//! zero external imports (no C, Clang, LLVM, or Binaryen).

pub mod ast;
pub mod audit;
pub mod desugar;
pub mod egraph;
pub mod imp;
pub mod lower;
pub mod opt;
pub mod parser;
pub mod wasm_emit;

use std::path::Path;

use ast::Program;
use audit::{audit_wasm, AuditReport};
use desugar::{desugar_to_core, BufferLayout};
use egraph::{expr_dag_stats, optimize_kernel, Profile};
use imp::compile_imperative_program;
use lower::{is_pure_kernel_program, lower_program};
use opt::OptStats;
use parser::{load_program, parse_source};
use wasm_emit::{compile_expr_to_wasm, emit_wasm_module};

#[derive(Debug, Clone)]
pub struct CompileOptions {
    pub profile: Profile,
    pub run_audit: bool,
}

impl Default for CompileOptions {
    fn default() -> Self {
        Self {
            profile: Profile::Cpu,
            run_audit: true,
        }
    }
}

#[derive(Debug, Clone)]
pub struct PureKernelStat {
    pub name: String,
    pub base_ops: usize,
    pub base_muls: usize,
    pub base_cost: usize,
    pub opt_ops: usize,
    pub opt_muls: usize,
    pub opt_cost: usize,
    pub wasm_ops: usize,
}

#[derive(Debug, Clone)]
pub struct CompileOutput {
    pub wasm_bytes: Vec<u8>,
    pub n_funcs: usize,
    pub total_insns: usize,
    pub buffers: Vec<BufferLayout>,
    pub total_mem_bytes: u32,
    pub opt_stats: OptStats,
    pub egraph_hits: usize,
    pub egraph_muls_saved: usize,
    pub pure_kernels: Vec<PureKernelStat>,
    pub audit: Option<AuditReport>,
}

pub fn compile_program(prog: &Program, opts: &CompileOptions) -> Result<CompileOutput, String> {
    if is_pure_kernel_program(prog) {
        let kernels = lower_program(prog)?;
        let mut pure_kernels = Vec::with_capacity(kernels.len());
        let mut compiled_funcs = Vec::with_capacity(kernels.len());
        let mut total_insns = 0usize;
        let mut egraph_muls_saved = 0usize;

        for k in &kernels {
            let (b_ops, b_mul, b_cost) = expr_dag_stats(&k.expr);
            let res = optimize_kernel(&k.expr, opts.profile)?;
            let (o_ops, o_mul, o_cost) = expr_dag_stats(&res.opt_expr);
            let func = compile_expr_to_wasm(&k.name, k.params.len() as u32, &res.opt_expr);
            total_insns += func.ops.len();
            egraph_muls_saved += b_mul.saturating_sub(o_mul);
            pure_kernels.push(PureKernelStat {
                name: k.name.clone(),
                base_ops: b_ops,
                base_muls: b_mul,
                base_cost: b_cost,
                opt_ops: o_ops,
                opt_muls: o_mul,
                opt_cost: o_cost,
                wasm_ops: func.ops.len(),
            });
            compiled_funcs.push(func);
        }

        let wasm_bytes = emit_wasm_module(&compiled_funcs);
        let audit = if opts.run_audit {
            let rep = audit_wasm(&wasm_bytes)?;
            if !rep.is_compliant() {
                return Err(format!(
                    "WASM audit failed: fp={}, div={}, imports={:?}",
                    rep.forbidden_fp, rep.forbidden_div, rep.imports
                ));
            }
            Some(rep)
        } else {
            None
        };

        return Ok(CompileOutput {
            wasm_bytes,
            n_funcs: compiled_funcs.len(),
            total_insns,
            buffers: Vec::new(),
            total_mem_bytes: 0,
            opt_stats: OptStats::default(),
            egraph_hits: pure_kernels.len(),
            egraph_muls_saved,
            pure_kernels,
            audit,
        });
    }

    let desugared = desugar_to_core(prog)?;
    let (opt_core, opt_stats) = opt::optimize_core(&desugared.core, &desugared.buffers);
    let stats = compile_imperative_program(&opt_core, opts.profile)?;

    let audit = if opts.run_audit {
        let rep = audit_wasm(&stats.wasm_bytes)?;
        if !rep.is_compliant() {
            return Err(format!(
                "WASM audit failed: fp={}, div={}, imports={:?}",
                rep.forbidden_fp, rep.forbidden_div, rep.imports
            ));
        }
        Some(rep)
    } else {
        None
    };

    Ok(CompileOutput {
        wasm_bytes: stats.wasm_bytes,
        n_funcs: stats.n_funcs,
        total_insns: stats.total_insns,
        buffers: desugared.buffers,
        total_mem_bytes: desugared.total_mem_bytes,
        opt_stats,
        egraph_hits: stats.egraph_hits,
        egraph_muls_saved: stats.egraph_muls_saved,
        pure_kernels: Vec::new(),
        audit,
    })
}

pub fn compile_file(path: &Path, opts: &CompileOptions) -> Result<CompileOutput, String> {
    let prog = load_program(path)?;
    compile_program(&prog, opts)
}

pub fn compile_source(
    src: &str,
    name: &str,
    opts: &CompileOptions,
) -> Result<CompileOutput, String> {
    let prog = parse_source(src, name)?;
    compile_program(&prog, opts)
}
