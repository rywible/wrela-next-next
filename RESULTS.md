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

## Follow-Up Experiment — Asymmetric Risk-Averse Decision / Abstention Benchmark

Strictly symmetric weight codebooks (`FP32`, `Ternary {-1,0,+1}`, `W(F4) 0.6875 b/e`); the `-2.0`
loss aversion lives strictly in the decision/reward objective:
- **Real-room irreversible hit:** `+1.0`
- **Real-room irreversible miss:** `-2.0` (positive EV iff calibrated confidence $p > 2/3$)
- **Inner `.Wrela` simulation rollout / calibration probe:** `-0.05`
- **Abstain (`UNCERTAIN`):** `0.0`

Paired A/B on identical held-out episodes & identical trained weights (`./target/release/wrela-bench 3 --risk-only`, `seeds = [101, 138, 175]`, disjoint train/test seeds, zero oracle leaks):

| Model | Decision Mode | Regime | Net Utility | Selective Acc % | False Commit % | Abstain % | Inner Sim Use % |
|---|---|---|---:|---:|---:|---:|---:|
| FP32 Baseline (32.0 b/e) | Risk-Neutral (`+1/0`) | Clean Nominal | `+0.349` | 79.2% | 20.8% | 0.0% | 52.8% |
| FP32 Baseline (32.0 b/e) | Risk-Neutral (`+1/0`) | High Aleatoric Noise | `-0.601` | 47.2% | 52.8% | 0.0% | 34.7% |
| FP32 Baseline (32.0 b/e) | Risk-Neutral (`+1/0`) | Epistemic Physics Shift | `+0.513` | 84.7% | 15.3% | 0.0% | 56.9% |
| FP32 Baseline (32.0 b/e) | Risk-Neutral (`+1/0`) | **ALL REGIMES (Mean)** | **`+0.087`** | 70.4% | 29.6% | 0.0% | 48.1% |
| FP32 Baseline (32.0 b/e) | Risk-Averse (`+1/-2/-0.05/0`) | Clean Nominal | `+0.496` | 84.5% | 15.3% | 1.4% | 63.9% |
| FP32 Baseline (32.0 b/e) | Risk-Averse (`+1/-2/-0.05/0`) | High Aleatoric Noise | `-0.090` | 60.0% | 16.7% | 58.3% | 13.9% |
| FP32 Baseline (32.0 b/e) | Risk-Averse (`+1/-2/-0.05/0`) | Epistemic Physics Shift | `+0.513` | 84.7% | 15.3% | 0.0% | 58.3% |
| FP32 Baseline (32.0 b/e) | Risk-Averse (`+1/-2/-0.05/0`) | **ALL REGIMES (Mean)** | **`+0.306`** | **80.3%** | **15.7%** | 19.9% | 45.4% |
| WrelaCustom Ternary (1.58 b/e + VecSD + Adapt) | Risk-Neutral (`+1/0`) | Clean Nominal | `+0.599` | 87.5% | 12.5% | 0.0% | 51.4% |
| WrelaCustom Ternary (1.58 b/e + VecSD + Adapt) | Risk-Neutral (`+1/0`) | High Aleatoric Noise | `-0.482` | 51.4% | 48.6% | 0.0% | 47.2% |
| WrelaCustom Ternary (1.58 b/e + VecSD + Adapt) | Risk-Neutral (`+1/0`) | Epistemic Physics Shift | `+0.474` | 83.3% | 16.7% | 0.0% | 51.4% |
| WrelaCustom Ternary (1.58 b/e + VecSD + Adapt) | Risk-Neutral (`+1/0`) | **ALL REGIMES (Mean)** | **`+0.197`** | 74.1% | 25.9% | 0.0% | 50.0% |
| WrelaCustom Ternary (1.58 b/e + VecSD + Adapt) | Risk-Averse (`+1/-2/-0.05/0`) | Clean Nominal | `+0.609` | 88.6% | 11.1% | 2.8% | 59.7% |
| WrelaCustom Ternary (1.58 b/e + VecSD + Adapt) | Risk-Averse (`+1/-2/-0.05/0`) | High Aleatoric Noise | `-0.020` | 64.3% | 6.9% | 80.6% | 12.5% |
| WrelaCustom Ternary (1.58 b/e + VecSD + Adapt) | Risk-Averse (`+1/-2/-0.05/0`) | Epistemic Physics Shift | `+0.475` | 85.7% | 12.5% | 12.5% | 50.0% |
| **WrelaCustom Ternary (1.58 b/e + VecSD + Adapt)** | **Risk-Averse (`+1/-2/-0.05/0`)** | **ALL REGIMES (Mean)** | **`+0.355`** | **85.0%** | **10.2%** | 31.9% | 40.7% |
| WrelaCustom W(F4) (0.6875 b/e + VecSD + Adapt) | Risk-Neutral (`+1/0`) | Clean Nominal | `+0.311` | 77.8% | 22.2% | 0.0% | 44.4% |
| WrelaCustom W(F4) (0.6875 b/e + VecSD + Adapt) | Risk-Neutral (`+1/0`) | High Aleatoric Noise | `-0.435` | 52.8% | 47.2% | 0.0% | 36.1% |
| WrelaCustom W(F4) (0.6875 b/e + VecSD + Adapt) | Risk-Neutral (`+1/0`) | Epistemic Physics Shift | `-0.354` | 55.6% | 44.4% | 0.0% | 41.7% |
| WrelaCustom W(F4) (0.6875 b/e + VecSD + Adapt) | Risk-Neutral (`+1/0`) | **ALL REGIMES (Mean)** | **`-0.159`** | 62.0% | 38.0% | 0.0% | 40.7% |
| WrelaCustom W(F4) (0.6875 b/e + VecSD + Adapt) | Risk-Averse (`+1/-2/-0.05/0`) | Clean Nominal | `+0.126` | 75.0% | 13.9% | 44.4% | 26.4% |
| WrelaCustom W(F4) (0.6875 b/e + VecSD + Adapt) | Risk-Averse (`+1/-2/-0.05/0`) | High Aleatoric Noise | `-0.128` | 41.7% | 9.7% | 83.3% | 6.9% |
| WrelaCustom W(F4) (0.6875 b/e + VecSD + Adapt) | Risk-Averse (`+1/-2/-0.05/0`) | Epistemic Physics Shift | `-0.083` | 62.2% | 19.4% | 48.6% | 26.4% |
| WrelaCustom W(F4) (0.6875 b/e + VecSD + Adapt) | Risk-Averse (`+1/-2/-0.05/0`) | **ALL REGIMES (Mean)** | **`-0.028`** | 65.2% | **14.4%** | 58.8% | 19.9% |

**Honest takeaways:**
- Risk-averse abstention raises overall net utility across **all three architectures**: FP32 (`+0.087 → +0.306`, **3.5×**), Ternary (`+0.197 → +0.355`, highest overall), and `W(F4)` (`-0.159 → -0.028`, cutting losses by 82%).
- Under irreducible `High Aleatoric Noise` (true $p_{\text{hit}} \approx 47\text{–}53\% < 2/3$), Risk-Neutral suffers severe negative utility (`-0.601` / `-0.482` / `-0.435`), whereas Risk-Averse detects ray-space jitter, abstains `58–83%` of the time, avoids wasted inner-sim calls (`47.2% → 12.5%` on Ternary), and cuts catastrophic false commits from `47–53%` down to `6.9–16.7%`.
- Under recoverable `Clean Nominal` & `Epistemic Physics Shift` regimes, Risk-Averse increases inner `.Wrela` verification (`52.8% → 63.9%` on FP32 Clean; `51.4% → 59.7%` on Ternary Clean), raising selective commit accuracy to **80.3% (FP32)** and **85.0% (Ternary)**.

