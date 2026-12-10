# wrela-next-next (`wrelac`)

A small, self-contained, pure-Rust compiler for `.Wrela` that emits freestanding,
deterministic WebAssembly (`.wasm`) modules directly via `wasm-encoder` — with
no C, Clang, LLVM, or Binaryen in the pipeline.

## Hard Guarantees

Every compiled module is checked by the built-in Rust bytecode auditor (`src/audit.rs`):

- **0 floating-point instructions** (scalar or SIMD)
- **0 hardware division or remainder instructions** (`div_s/u`, `rem_s/u`)
- **0 external imports** (freestanding linear-memory WASM)

The goal is bit-identical cross-platform and multi-threaded execution for
deterministic simulation, lockstep gameplay, fixed-point DSP/graphics, and
reproducible numeric kernels.

## Workspace Structure

- `crates/wrelac`: Pure-Rust `.Wrela` -> freestanding audited `.wasm` compiler library (with `compile_in_memory()` VFS API and `MemoryLayout` JSON output)
- `crates/wrela-runtime`: Pure-Rust Wasmtime cartridge host, fuel-metered sandbox, `state` snapshot/rollback, and `-O0` vs. `-O2` differential verifier
- `crates/wrela-cli`: `wrelac` CLI (`compile`, `--audit`, `--dump-layout`, `--emit-layout-json`, `--checked`, `--O0`/`--O2`, and `wrelac verify`)
- `crates/wrela-train`: Pure-Rust trainer crate (for Milestone 3+ embodied simulation & metacognition models)
- See [DESIGN.md](DESIGN.md) and [AGENTS.md](AGENTS.md) for the full architecture and scientific integrity rules.

## Implemented Compiler Features

- **Memory lifecycle segments** (`state buffer`, `input buffer`, `table buffer`, `output buffer`,
  `scratch buffer` with `@align(N)`): contiguous segment packing, compile-time write protection
  on `input` (always read-only) and `table` (read-only outside `@init fn`), auto-exported
  `state_ptr()`, `state_len()`, and `state_hash()`, plus machine-readable JSON layout output.
- **In-memory VFS compilation (`compile_in_memory`) & `--checked` bounds mode**: compile
  `.Wrela` modules completely in RAM with `use "..."` resolution; `--checked` inserts unsigned
  bounds traps on dynamic indices and catches out-of-bounds constant indices at compile time.
- **`-O0` vs. `-O2` differential verification (`wrelac verify`)**: compiles any `.Wrela` program
  at both `-O0` and `-O2`, executes both in Wasmtime, and verifies bit-identical returns, traps,
  `state_hash()`, and `state` memory bytes.
- **Zero-cost struct & enum/match scalarization** (`struct`, `enum`, exhaustive `match`,
  and struct/enum-returning `if`/`match` expressions), lowering structs in locals,
  buffers, parameters, and inline returns to flat WASM locals.
- **Typed buffer slices (`&[T]` and `&mut [T]`)**: pass global buffers, 2D row sub-slices
  (`&rows[0]`), or existing slices to normal or inline functions with zero fat-pointer
  overhead, compile-time read-only enforcement, and non-aliasing checks.
- **Linear & affine ownership checking** (`linear struct`, `affine struct`, `@consume`,
  shared `&T` and exclusive `&mut T` borrows with compile-time non-aliasing checks).
- **Janus-style `@reversible` functions** (`^=`, `+=`, `-=`, odd-constant `*=`,
  bijective self-xorshifts `x ^= x >>> k` / `x ^= x << k`, and `swap`), checked for
  syntactic bijectivity with automatic `inv_<name>` synthesis (including 2-adic modular
  inverses and xorshift doubling chains — enough to auto-invert Murmur3 `fmix32` and `SplitMix64`).
- **Zero-DIV constant division & modulo intrinsics** (`div_const`, `mod_const`,
  `div_u_const`, `mod_u_const`, `div_exact_const`, `is_div_const`) lowered at compile
  time via Granlund–Montgomery / Warren magic wrapping multiplies and 2-adic inverses
  while keeping `0 DIV/REM` in the audited WASM binary.
- **Fixed-point, shift-width safety & `file:line:col` diagnostics** (`fix16` auto-widening
  Q16 multiply; compile-time range checks on `<<`, `>>`, `>>>`; span-annotated errors).
- **Core IR optimizer (`src/opt.rs`)**: inlining, constant folding, algebraic/SIMD
  peepholes, LICM, loop-carried buffer `mem2reg`, store-to-load forwarding, DSE, and DCE.
- **Equality saturation (`egg`, `src/egraph.rs`)** on both `i32` subtrees (including pure
  opaque leaves like buffer loads, shift fusion, ring factoring, and CSD constant-mul
  elimination) and `v128` SIMD128 subtrees (`v128.andnot` fusion, `i32x4` CSD multiply
  elimination, lane-wise factoring) with DAG-shared `local.tee` emission and
  `--profile cpu|nomul|tiny`.
- **Native WASM SIMD128 integer intrinsics** (`i32x4`, `i16x8`, `i8x16`, `i64x2`,
  `i8x16_swizzle`, `i16x8_q15mulr_sat_s`, `i8x16_avgr_u`, etc.).

## What This Is *Not*

- **Not formally verified:** There is no Lean/Coq proof assistant here. Correctness is
  enforced via compiler static checks, binary opcode auditing, and differential/runtime tests.
- **Not a general-purpose systems language:** No heap allocator, pointers to stack,
  generics, closures, or dynamic dispatch.
- **Limited e-graph scope:** `egg` optimizes pure `i32` and `v128` expression subtrees
  (including constant-splat propagation across LICM and pure opaque leaves), not whole
  control-flow graphs or loop nests.

## Usage

```bash
cargo build --release --workspace
cargo test --workspace

# Compile a .Wrela cartridge to freestanding .wasm, emit layout JSON, and audit opcodes
./target/release/wrelac examples/cartridge_segments.Wrela -o cartridge.wasm --dump-layout --emit-layout-json layout.json --audit

# Differentially verify -O0 vs -O2 parity in Wasmtime
./target/release/wrelac verify examples/cartridge_segments.Wrela --seeds 32
./target/release/wrelac verify examples/wrapping_math_and_bijections.Wrela --seeds 32
```

## Prior Work

- Reversible imperative inversion (`@reversible` / `inv_*`): Lutz & Derby (Janus, 1986);
  Yokoyama & Glück (2007).
- Equality saturation: Willsey et al. (`egg`, POPL 2021).
- Integer 5/3 lifting wavelet (`std/lifting53.Wrela`): Le Gall & Tabatabai (1988);
  Sweldens (1996).
- Constant integer division & 2-adic divisibility (`div_const`, `is_div_const`): Granlund
  & Montgomery (PLDI 1994); Warren (*Hacker's Delight*, Ch. 10).
- Multi-band spectral rendering (`std/spectral8.Wrela`): Wilkie et al. (EGSR 2014).
