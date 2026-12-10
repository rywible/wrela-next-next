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

## Implemented Compiler Features

- **Static linear-memory arena layout** (`buffer name[D0][D1]: T;` with `@align(N)`),
  automatic power-of-2 stride shifts, and `--dump-layout`.
- **Zero-cost struct & enum/match scalarization** (`struct`, `enum`, exhaustive `match`),
  lowering structs in locals, buffers, parameters, and inline returns to flat WASM locals.
- **Linear & affine ownership checking** (`linear struct`, `affine struct`, `@consume`,
  shared `&T` and exclusive `&mut T` borrows with compile-time non-aliasing checks).
- **Janus-style `@reversible` functions** (`^=`, `+=`, `-=`, `swap`), checked for
  syntactic bijectivity with automatic `inv_<name>` inverse synthesis.
- **Fixed-point & shift-width safety** (`fix16` auto-widening Q16 multiply; compile-time
  range checks on `<<`, `>>`, `>>>`).
- **Core IR optimizer (`src/opt.rs`)**: inlining, constant folding, algebraic/SIMD
  peepholes, LICM, loop-carried buffer `mem2reg`, store-to-load forwarding, DSE, and DCE.
- **Equality saturation (`egg`, `src/egraph.rs`)** on pure `i32` expression subtrees
  (ring factoring, constant folding, power-of-2 shifts, and Canonical Signed Digit
  constant-multiplier elimination) with `--profile cpu|nomul|tiny`.
- **Native WASM SIMD128 integer intrinsics** (`i32x4`, `i16x8`, `i8x16`, `i64x2`,
  `i8x16_swizzle`, `i16x8_q15mulr_sat_s`, `i8x16_avgr_u`, etc.).

## What This Is *Not*

- **Not formally verified:** There is no Lean/Coq proof assistant here. Correctness is
  enforced via compiler static checks, binary opcode auditing, and differential/runtime tests.
- **Not a general-purpose systems language:** No heap allocator, pointers to stack,
  generics, closures, or dynamic dispatch.
- **Limited e-graph scope:** `egg` optimizes pure `i32` expression subtrees (very effective
  on combinational algebraic kernels like `examples/kernels.Wrela`, modest on loop-heavy
  imperative/SIMD code).

## Usage

```bash
cargo build --release
cargo test

# Compile a .Wrela file to freestanding .wasm and print the opcode audit
./target/release/wrelac examples/kernels.Wrela -o kernels.wasm --audit
./target/release/wrelac examples/lifting53_demo.Wrela -o lifting53.wasm --dump-layout --audit
./target/release/wrelac examples/spectral8_demo.Wrela -o spectral8.wasm --audit
```

## Prior Work

- Reversible imperative inversion (`@reversible` / `inv_*`): Lutz & Derby (Janus, 1986);
  Yokoyama & Glück (2007).
- Equality saturation: Willsey et al. (`egg`, POPL 2021).
- Integer 5/3 lifting wavelet (`std/lifting53.Wrela`): Le Gall & Tabatabai (1988);
  Sweldens (1996).
- Multi-band spectral rendering (`std/spectral8.Wrela`): Wilkie et al. (EGSR 2014).
