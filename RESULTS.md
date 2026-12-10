# RESULTS.md — Measured Benchmark & Causal Ablation Report

All numbers below were produced directly by `./target/release/wrela-bench 3`
(`seeds = [101, 138, 175]`, strictly disjoint train vs. test episode seeds,
counter-based deterministic `fmix32` sensor/wind/camera jitter enabled, zero oracle leaks).

## Stage 1 — Embodied 3D Landing Prediction (16×12 Raycast Eyes Only)

| Model | Bits/Elem | Test RMSE (m) | Avg Ticks | Train Time (ms) |
|---|---:|---:|---:|---:|
| FP32 Baseline (fixed 6 ticks) | 32.0000 | **0.4908** | 6.00 | 97.3 |
| WrelaCustom Ternary (1.58 b/e + VecSD + Adaptive) | 1.5850 | 0.5280 | 6.00 | 72.6 |
| WrelaCustom W(F4) (0.6875 b/e + VecSD + Fixed 6t) | 0.6875 | 0.6287 | 6.00 | 1215.1 |
| WrelaCustom W(F4) (0.6875 b/e + VecSD + Adaptive) | 0.6875 | 0.7323 | **4.66** | 1210.3 |

**Honest takeaway:** Ternary (`1.585 b/e`, 20× weight compression) lands within `0.037 m` of the
FP32 baseline and trains slightly faster (`72.6 ms` vs `97.3 ms`). Sub-1-bit `W(F4)` (`0.6875 b/e`,
46× compression) shows a real continuous-regression accuracy gap vs. FP32/Ternary, and adaptive
early stopping cuts ticks by 22% (`6.00 → 4.66`) with a measurable RMSE trade-off.

## Stage 2–3 — 1-Shot Irreversible 3D Launch + Nested Inner `.Wrela` Sim Calibration

| Regime | 1-Shot Goal Hit % | Mean Err (m) | Inner Compile (ms) | Avg Inner Fuel |
|---|---:|---:|---:|---:|
| No Inner Sim — FP32 Direct Policy | 75.6% | 0.4640 | 0.00 | 0 |
| No Inner Sim — W(F4) Direct Policy | 81.1% | 0.4310 | 0.00 | 0 |
| Fixed Miscalibrated Inner `.Wrela` Sim (Calib OFF) | 67.8% | 0.5794 | 2.70 | 1,572,214 |
| **Calibrated Inner `.Wrela` Sim (FP32 Calibrator)** | **97.8%** | **0.2658** | 2.70 | 1,572,214 |
| **Calibrated Inner `.Wrela` Sim (Ternary 1.58 b/e + CoW)** | **93.3%** | **0.2982** | 2.70 | 1,572,214 |
| Calibrated Inner `.Wrela` Sim (W(F4) 0.6875 b/e + CoW) | 76.7% | 0.4612 | 2.70 | 1,572,214 |

**Honest takeaway:**
- **Inner Sim ON + Calibration ON** jumps 1-shot accuracy from **67.8%** (miscalibrated sim) and
  **75.6%** (direct FP32 policy) to **97.8%** (FP32 calibrator) and **93.3%** (Ternary 1.58 b/e +
  Weyl-rounded CoW overlay), compiling each edited `.Wrela` inner simulator in-process in **2.70 ms**.
- A **fixed miscalibrated simulator (67.8%) performs worse than no simulator at all (75.6%)** —
  confirming that calibration, not merely having a simulator, drives the gain.

## Aleatoric Noise vs. Epistemic Mismatch Diagnostic Slice

| Condition | Est. Wind Bias | Epistemic RMS | Triggered Sim Edit % | Post-Decision Hit % | Mean Err (m) |
|---|---:|---:|---:|---:|---:|
| Pure Aleatoric Jitter (Inner Sim Already Calibrated) | 0.454 | 0.621 | **16.7%** | **95.8%** | 0.3258 |
| Epistemic Mismatch + Aleatoric Jitter (Calib Gate ON) | 0.980 | **1.390** | **83.3%** | 58.3% | 0.7870 |

**Honest takeaway:** Under heavy zero-mean sensor/wind/camera jitter (`sensor_noise_q=420`,
`wind_gust_q=0.75 m/s²`, `cam_jitter=200 BAM`), the epistemic gate keeps the already-calibrated
inner `.Wrela` simulator untouched **83.3%** of the time (`95.8%` hit rate), while detecting true
systematic physics shifts (`EpistRMS = 1.390` vs `0.621`) and triggering inner-sim edits **83.3%**
of the time.

## Stage 4 — Metacognition ("Pulling Back the Curtain") on Self-Perturbations

Hidden self-perturbations per episode: `motor_yaw_bias ∈ [-3600, +3600]` BAM (`±20°`),
`cam_yaw_offset ∈ [-2400, +2400]` BAM (`±13°`), `motor_speed_scale ∈ [0.78×, 1.22×]`,
and `tick_budget_override ∈ {2, 3, 6, 8}`.

| Model | Curtain | 1-Shot Hit % | Mean Err (m) | Avg Ticks | Budget OK % |
|---|---|---:|---:|---:|---:|
| FP32 Baseline (44→32→6) | **ON** | **83.3%** | **0.4046** | 4.40 | **100.0%** |
| FP32 Baseline (44→32→6) | OFF | 37.8% | 0.9815 | 6.00 | 56.7% |
| FP32 Baseline (44→32→6) | SCRAMBLED | 22.2% | 1.3779 | 6.00 | 56.7% |
| **WrelaCustom Ternary (1.58 b/e + VecSD + Adaptive)** | **ON** | **86.7%** | **0.4042** | 4.40 | **100.0%** |
| WrelaCustom Ternary (1.58 b/e + VecSD + Adaptive) | OFF | 40.0% | 0.9438 | 5.93 | 56.7% |
| WrelaCustom Ternary (1.58 b/e + VecSD + Adaptive) | SCRAMBLED | 31.1% | 1.1517 | 5.94 | 56.7% |
| WrelaCustom W(F4) (0.6875 b/e + VecSD + Adaptive) | **ON** | **66.7%** | **0.6366** | 4.37 | **100.0%** |
| WrelaCustom W(F4) (0.6875 b/e + VecSD + Adaptive) | OFF | 35.6% | 1.0359 | 5.98 | 56.7% |
| WrelaCustom W(F4) (0.6875 b/e + VecSD + Adaptive) | SCRAMBLED | 27.8% | 1.1752 | 5.98 | 56.7% |

**Honest takeaway:** Turning the Curtain **OFF** or **SCRAMBLED** collapses performance by
**45–61 percentage points** on FP32 and Ternary (and **31–39 points** on `W(F4)`), and drops
tick-budget compliance from **100.0% → 56.7%**. Notably, `WrelaCustom Ternary (1.58 b/e + VecSD)`
matches/slightly edges the FP32 baseline (`86.7%` vs `83.3%`, `0.4042 m` vs `0.4046 m`) at 20× lower
weight bit-width.

## Milestone 4B — Frozen Integer `.Wrela` Policy Export & Bit-Exact Parity

- **Exported model:** `W(F4) (0.6875 b/e)` trained Stage 4 policy (`44 → 32 → 6`, weight-tied
  recurrent ticks + bounded `VecSD` + `div_const` adaptive stopping).
- **Compiled WASM binary:** `16,775 bytes` (`7,445 insns`), **`audit_0FP_0DIV_0IMP = true`**.
- **Parity across 30 held-out perturbed test episodes in Wasmtime:**
  - `max_abs_lsb_diff = 0` (**100% bit-exact Q16 integer parity**)
  - `tick_matches = 30 / 30`
