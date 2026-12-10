# AGENTS.md — Engineering & Scientific Integrity Rules

This repository (`wrela-next-next`) is an honest, pure-Rust + `.Wrela` embodied 3D simulation,
inner-simulator calibration, and metacognition platform. Every agent working in this repository
must strictly obey the rules below.

## 1. Non-Negotiable Scientific Integrity & Anti-Cheat Rules

1. **Zero oracle leaks:**
   - Embodied agents and policies receive *only* rendered pixels/raycast observations plus honest
     proprioception (and, when explicitly enabled in Stage 4, the causal read-only meta-telemetry
     curtain).
   - Never pass hidden ground-truth object coordinates, teacher threshold booleans, secret goal
     flags, or gated clean-array cheats into any agent input.
2. **Zero hidden classical solvers credited to neural nets:**
   - Do not wrap pre-written BFS/A* planners, hardcoded physics inversions, or fixed template
     slot-printers and claim them as neural reasoning or program synthesis.
   - When an agent uses its in-world `.Wrela` computer, it edits real physical parameters,
     equations, or composable `.Wrela` code, compiles it via `wrelac` in-process, and runs it
     under strict fuel bounds.
3. **Mandatory baselines on every experiment:**
   - Every custom model experiment (`W(F4)` / ternary quantization, weight-tied recurrent ticks,
     bounded `VecSD`, adaptive compute ticks, CoW online fast weights) must be benchmarked
     head-to-head against a **clean standard FP32 neural baseline** of matched capacity on
     identical seeds (plus a simple deterministic baseline where applicable).
   - Report losses honestly when the custom model trails or ties the FP32 baseline.
4. **Causal ablations for every capability claim:**
   - Inner simulator **ON vs. OFF** on 1-shot irreversible 3D tasks.
   - Sim-to-real calibration **ON vs. fixed miscalibrated sim**.
   - Curtain / meta-telemetry **ON vs. OFF vs. scrambled** on self-perturbation tasks.
   - Adaptive compute ticks **ON vs. fixed ticks**.
5. **Plain CS/ML terminology & mechanical verification only:**
   - Pure Rust + `.Wrela` only (zero Lean, zero Python, zero C/LLVM/Binaryen).
   - Use standard CS, compiler, physics, and ML terminology — never invent physics/quantum/biology
     branding for ordinary algorithms.
   - Every compiled `.Wrela` module must pass `wrelac`'s binary opcode auditor (**0 FP, 0 DIV/REM,
     0 external imports**) and `-O0` vs. `-O2` differential verification (`wrelac verify`).

## 2. Code & Verification Hygiene

- Run `cargo test --workspace` after every change and keep builds warning-free.
- Never claim runtime results, benchmarks, or visual quality that were not directly executed and
  verified on the current commit.
- Keep `crates/wrelac` (the compiler library) free of runtime/ML dependencies so it compiles fast
  and can be embedded cleanly in both the host runner and nested inner sandboxes.
