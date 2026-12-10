//! `wrelac` — Deterministic integer-only WebAssembly compiler for `.Wrela`.
//!
//! Compiles `.Wrela` source files (from disk or an in-memory VFS) directly into
//! freestanding `.wasm` modules with zero floating-point operations, zero
//! hardware division/remainder, and zero external imports (no C, Clang, LLVM,
//! or Binaryen).

pub mod ast;
pub mod audit;
pub mod builtins;
pub mod desugar;
pub mod egraph;
pub mod imp;
pub mod lower;
pub mod opt;
pub mod parser;
pub mod wasm_emit;

use std::collections::HashMap;
use std::path::Path;

use ast::Program;
use audit::{audit_wasm, AuditReport};
use desugar::{desugar_to_core, BufferLayout, MemoryLayout};
use egraph::{expr_dag_stats, optimize_kernel, Profile};
use imp::compile_imperative_program;
use lower::{is_pure_kernel_program, lower_program};
use opt::OptStats;
use parser::{load_program, load_program_in_memory, parse_source};
use serde::{Deserialize, Serialize};
use wasm_emit::{compile_expr_to_wasm, emit_wasm_module};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum OptLevel {
    /// Reference unoptimized lowering (skips IR optimizer, `egg`, and WASM peepholes).
    O0,
    /// Full optimization pipeline (`opt.rs`, `egg` i32/v128 e-graphs, and WASM peepholes).
    O2,
}

#[derive(Debug, Clone)]
pub struct CompileOptions {
    pub profile: Profile,
    pub opt_level: OptLevel,
    pub bounds_checked: bool,
    pub run_audit: bool,
}

impl Default for CompileOptions {
    fn default() -> Self {
        Self {
            profile: Profile::Cpu,
            opt_level: OptLevel::O2,
            bounds_checked: false,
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
    pub layout: MemoryLayout,
    pub buffers: Vec<BufferLayout>,
    pub total_mem_bytes: u32,
    pub opt_stats: OptStats,
    pub egraph_hits: usize,
    pub egraph_muls_saved: usize,
    pub pure_kernels: Vec<PureKernelStat>,
    pub audit: Option<AuditReport>,
}

pub fn compile_program(prog: &Program, opts: &CompileOptions) -> Result<CompileOutput, String> {
    let optimize = opts.opt_level == OptLevel::O2;

    if is_pure_kernel_program(prog) && !opts.bounds_checked {
        let kernels = lower_program(prog)?;
        let mut pure_kernels = Vec::with_capacity(kernels.len());
        let mut compiled_funcs = Vec::with_capacity(kernels.len());
        let mut total_insns = 0usize;
        let mut egraph_muls_saved = 0usize;

        for k in &kernels {
            let (b_ops, b_mul, b_cost) = expr_dag_stats(&k.expr);
            let final_expr = if optimize {
                optimize_kernel(&k.expr, opts.profile)?.opt_expr
            } else {
                k.expr.clone()
            };
            let (o_ops, o_mul, o_cost) = expr_dag_stats(&final_expr);
            let func = compile_expr_to_wasm(&k.name, k.params.len() as u32, &final_expr);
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
                    "WASM audit failed: fp={}, div={}, nondet={}, imports={:?}, ops={:?}",
                    rep.forbidden_fp, rep.forbidden_div, rep.forbidden_nondet, rep.imports, rep.forbidden_ops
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
            layout: MemoryLayout::default(),
            buffers: Vec::new(),
            total_mem_bytes: 0,
            opt_stats: OptStats::default(),
            egraph_hits: if optimize { pure_kernels.len() } else { 0 },
            egraph_muls_saved,
            pure_kernels,
            audit,
        });
    }

    let desugared = desugar_to_core(prog, opts.bounds_checked)?;
    let (core_prog, opt_stats) = if optimize {
        opt::optimize_core(&desugared.core, &desugared.layout.buffers)
    } else {
        (desugared.core, OptStats::default())
    };
    let stats = compile_imperative_program(&core_prog, opts.profile, optimize, optimize)?;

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

    let buffers = desugared.layout.buffers.clone();
    let total_mem_bytes = desugared.layout.total_mem_bytes;

    Ok(CompileOutput {
        wasm_bytes: stats.wasm_bytes,
        n_funcs: stats.n_funcs,
        total_insns: stats.total_insns,
        layout: desugared.layout,
        buffers,
        total_mem_bytes,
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

/// Compile a `.Wrela` entry source completely in memory using a virtual filesystem map
/// for `use "..."` resolution — zero filesystem I/O (designed for host + nested inner sandboxes).
pub fn compile_in_memory(
    entry_name: &str,
    entry_src: &str,
    vfs: &HashMap<String, String>,
    opts: &CompileOptions,
) -> Result<CompileOutput, String> {
    let prog = load_program_in_memory(entry_name, entry_src, vfs)?;
    compile_program(&prog, opts)
}
