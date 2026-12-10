# DESIGN.md — `wrela-next-next` Architecture & Milestone Plan

## Overview

`wrela-next-next` is a pure-Rust + `.Wrela` platform for studying **embodied 3D simulation,
operational reality-vs-simulation calibration, and causal metacognition ("pulling back the curtain")**.

### Core Architecture

```
+-------------------------------------------------------------------+
|  wrela-cli (`wrelac` CLI: compile / audit / layout / verify)      |
+-------------------------------------------------------------------+
|  wrela-train (pure-Rust trainer: FP32 baseline + W(F4)/VecSD/CoW) |
+-------------------------------------------------------------------+
|  wrela-runtime (Wasmtime host: fuel sandbox, state snapshots,     |
|                 nested inner compiler/runner, -O0/-O2 verifier)   |
+-------------------------------------------------------------------+
|  wrelac (pure-Rust .Wrela -> freestanding audited .wasm compiler) |
+-------------------------------------------------------------------+
```

### Hard Determinism Contract (`.Wrela` Cartridges)

Every `.Wrela` simulation cartridge compiled by `wrelac` is mechanically audited (`src/audit.rs`) for:
- **0 IEEE-754 floating-point instructions** (scalar or SIMD)
- **0 hardware division/remainder instructions** (`div_s/u`, `rem_s/u`)
- **0 external imports** (hermetic linear-memory execution)

### Memory Lifecycle Segments

Cartridges declare buffers with explicit lifecycle segments, packed contiguously in linear memory:
1. `state buffer` — persistent simulation state (`[state_ptr, state_ptr + state_len)`), with
   auto-exported `state_ptr()`, `state_len()`, and `state_hash()` for O(1) snapshot/rollback and
   bit-exact determinism verification.
2. `input buffer` — host-written observations/actions; **compile-time read-only** inside `.Wrela`.
3. `table buffer` — read-only lookup tables; writable only inside `@init fn` functions, **compile-time
   read-only** everywhere else.
4. `output buffer` — rendered pixels, raycast returns, telemetry, and rollout outputs.
5. `scratch buffer` (and bare `buffer`) — ephemeral working memory excluded from state snapshots.

### Nested Inner Computer & "Pulling Back the Curtain"

- **Outer world (`world3d.Wrela`):** Irreversible deterministic 3D physics room (fixed-point balls,
  ramps, barriers, gravity, bounce restitution, wind/friction, occluders, real raycast/pixel eye
  renderer, and an in-room 3D computer terminal).
- **Inner sandbox (in-process `wrelac` + `wrela-runtime`):** The agent edits/calibrates `.Wrela`
  simulation source in memory (`compile_in_memory`), audits it, and runs cheap, resettable,
  fuel-metered rollouts before committing to irreversible outer actions.
- **Curtain (metacognition):** Optional read-only mapping of outer host telemetry onto the inner
  screen (external third-person mirror view, live fuel/tick budget, outer `state` slice, and
  sim-vs-reality prediction error traces) tested under causal ablations (ON vs. OFF vs. scrambled)
  on self-perturbation tasks (motor bias, camera offset, altered outer physics, tick-budget crunch).

## Milestones

- **Milestone 1 — `wrelac` Cartridge Foundations & Workspace Setup:**
  Cargo workspace (`wrelac`, `wrela-runtime`, `wrela-cli`, `wrela-train`), `AGENTS.md` + `DESIGN.md`,
  memory lifecycle segments + `state_ptr`/`state_len`/`state_hash`, `compile_in_memory()` VFS API +
  machine-readable JSON layout, `--checked` bounds-checking mode, and `-O0` vs. `-O2` differential
  verification (`wrelac verify`).
- **Milestone 2 — Honest Outer 3D Physics Room + Nested Inner `.Wrela` Computer (`world3d.Wrela`):**
  Fixed-point 3D physics room + raycast/pixel eyes + nested in-process `.Wrela` compiler/runner +
  read-only curtain telemetry + deterministic self-perturbation modes.
- **Milestone 3 — Pure-Rust Trainer (`wrela-train`) & Head-to-Head Baselines:**
  Standard FP32 recurrent baseline vs. `W(F4)` / ternary + weight-tied recurrence + bounded `VecSD` +
  adaptive compute ticks + CoW fast weights on Stage 1 (embodied perception/uncertainty) and
  Stage 2–3 (inner-sim calibration for 1-shot irreversible 3D tasks).
- **Milestone 4 — Stage 4 Metacognition ("Curtain" Causal Ablations) + Frozen `.Wrela` Export:**
  Self-perturbation ablations (ON vs. OFF vs. scrambled) and bit-exact frozen policy export to
  audited `.Wrela`/`.wasm`.
