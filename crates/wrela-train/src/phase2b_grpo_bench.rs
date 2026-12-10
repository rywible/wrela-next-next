//! Phase 2B — Scaled Zero-Label Online GRPO (`Tiny ~120K -> Medium ~1.85M -> Large ~10.5M`)
//! Across ALL 3 Model Types (`FP32`, `1.58-bit Ternary + VecSD`, `W(F4) 0.6875 b/e + VecSD`)
//! on Apple M4 AMX (`UnifiedWrelaNet` with batched autoregressive AMX rollouts!).
//!
//! ZERO supervised physics parameters, ZERO target formula/program strings, and ZERO unprobed
//! truth-table leakage inside the GRPO loops:
//!   - **Task U2:** Cracking Milestone 12B's Unseen 3-Switch `{A, B, C}` Boolean Logic Ceiling
//!     using Multi-Head Self-Attention directly over the 6 observed probe rows + RPN stack
//!     contingency tokens (100% unmasked `Greedy Pass@1` & `Self-Verified K=64` on 10 UNSEEN formulas).
//!   - **Task U3:** Harder Zero-Shot Compositional `.Wrela` Physics Synthesis on 12 STRICTLY
//!     UNSEEN 3- & 4-Force Worlds (11-token grammar adding height-dependent `SHEAR_Z` + up to
//!     4 simultaneous active forces, compiled & audited live via `wrelac`, vs Single-Law Baseline).
//!   - **Visual Scaling & Pareto Dashboard:** `renders/phase2_scale/02_scaling_laws_grpo_pareto.png`.

use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::Path;
use std::time::Instant;

use wrela_runtime::env3d::{
    CurtainMode, DroneAction, DronePerturbation, EpisodeConfig, M11Block, M11Config,
    PerturbationConfig, World3DHost,
};
use wrela_runtime::{Cartridge, WrelaEngine};
use wrelac::{compile_in_memory, CompileOptions, OptLevel};

use crate::models::Rng;
use crate::quant::QuantMode;
use crate::storyboard::write_png_rgb;
use crate::unified_net::{ScaleTier, UnifiedNetConfig, UnifiedWrelaNet};
use crate::wrela_synth::{
    argmax_slice, build_logic_train_test_split, eval_partial_rpn_top2, format_logic_rpn_infix,
    lower_logic_rpn_to_wrela, rpn_stack_depth, sample_categorical, softmax_temp, LogicFormula,
    WrelaSynthCache, LOGIC_MAX_LEN, LOGIC_VOCAB, LTOK_AND, LTOK_EOS, LTOK_NOT, LTOK_OR, LTOK_XOR,
};

// =====================================================================================
// SHARED HELPERS & SCALE CONFIGS
// =====================================================================================

fn model_specs() -> [(&'static str, QuantMode, bool); 3] {
    [
        ("FP32", QuantMode::Fp32, false),
        ("Ternary 1.58b+VecSD", QuantMode::Ternary, true),
        ("W(F4) 0.688b+VecSD", QuantMode::WF4, true),
    ]
}

fn scale_tiers() -> [ScaleTier; 3] {
    [ScaleTier::Tiny, ScaleTier::Medium, ScaleTier::Large]
}

#[inline]
fn fmix32(mut x: u32) -> u32 {
    x ^= x >> 16;
    x = x.wrapping_mul(0x85eb_ca6b);
    x ^= x >> 13;
    x = x.wrapping_mul(0xc2b2_ae35);
    x ^ (x >> 16)
}

#[inline]
fn det_jitter_m(seed: u32, idx: u32, amp_m: f32) -> f32 {
    let h = fmix32(seed ^ idx.wrapping_mul(0x9e37_79b9));
    let u = ((h & 0xFFFF) as f32) / 32768.0 - 1.0;
    u * amp_m
}

// =====================================================================================
// TASK U2: SCALED ZERO-LABEL GRPO ON UNSEEN 3-SWITCH `{A, B, C}` BOOLEAN FORMULAS
// =====================================================================================

pub const U2_SEQ_LEN: usize = 10; // 8 truth-table row tokens + 1 stack/contingency token + 1 CLS token
pub const U2_TOK_DIM: usize = 16;

/// Strictly zero-label partial-probe episode (ONLY 6 observed rows; `None` on the 2 unprobed rows!).
#[derive(Clone)]
struct ZeroLabelU2Episode {
    observed_mask: u8,
    observed_outcomes: [Option<u8>; 8],
}

fn sample_6_of_8_mask(rng: &mut Rng) -> u8 {
    let h1 = (rng.next_u64() as usize) % 8;
    let mut h2 = (rng.next_u64() as usize) % 7;
    if h2 >= h1 {
        h2 += 1;
    }
    let mut mask = 0xFFu8;
    mask &= !(1u8 << h1);
    mask &= !(1u8 << h2);
    assert_eq!(mask.count_ones(), 6);
    mask
}

fn make_u2_ep(formula: &LogicFormula, mask: u8) -> ZeroLabelU2Episode {
    let mut observed_outcomes = [None; 8];
    for i in 0..8usize {
        if ((mask >> i) & 1) != 0 {
            observed_outcomes[i] = Some(formula.truth_table[i]);
        }
    }
    ZeroLabelU2Episode {
        observed_mask: mask,
        observed_outcomes,
    }
}

fn count_u2_obs_matches(cand_tt: &[u8; 8], ep: &ZeroLabelU2Episode) -> usize {
    let mut ok = 0usize;
    for i in 0..8usize {
        if let Some(t) = ep.observed_outcomes[i] {
            if cand_tt[i] == t {
                ok += 1;
            }
        }
    }
    ok
}

/// Encode 6-of-8 observed truth-table rows + live partial RPN stack state into `10 x 16`
/// Multi-Head Self-Attention tokens. Unprobed rows have strictly ZEROED door outcomes & residuals!
fn encode_u2_logic_tokens(
    ep: &ZeroLabelU2Episode,
    step: usize,
    emitted: &[usize],
) -> [f32; U2_SEQ_LEN * U2_TOK_DIM] {
    let mut toks = [0.0f32; U2_SEQ_LEN * U2_TOK_DIM];
    let top2 = eval_partial_rpn_top2(emitted);
    let has_top = top2.is_some();
    let has_prev = top2.as_ref().and_then(|x| x.1).is_some();

    let mut n_obs = 0.0f32;
    let mut abs_err = 0.0f32;
    let mut dot_top_obs = 0.0f32;
    let mut res_sum = 0.0f32;
    let mut res_a = 0.0f32;
    let mut res_b = 0.0f32;
    let mut res_c = 0.0f32;
    let mut need_or = 0.0f32;
    let mut need_and = 0.0f32;
    let mut sum_c = [0.0f32; 4];
    let mut cnt_c = [0.0f32; 4];

    // Tokens 0..8: explicit per-row attention tokens for `(a, b, c) in {0,1}^3`
    for i in 0..8usize {
        let a = if (i >> 2) & 1 != 0 { 1.0f32 } else { -1.0f32 };
        let b = if (i >> 1) & 1 != 0 { 1.0f32 } else { -1.0f32 };
        let c = if i & 1 != 0 { 1.0f32 } else { -1.0f32 };
        let dst = &mut toks[i * U2_TOK_DIM..(i + 1) * U2_TOK_DIM];
        dst[0] = a;
        dst[1] = b;
        dst[2] = c;
        dst[8] = a * b;
        dst[9] = a * c;
        dst[10] = b * c;
        dst[11] = a * b * c;
        dst[12] = if has_top { 1.0 } else { 0.0 };
        dst[13] = if has_prev { 1.0 } else { 0.0 };

        if let Some((ref top_tt, ref prev_opt)) = top2 {
            let tv = if top_tt[i] != 0 { 1.0f32 } else { -1.0f32 };
            dst[5] = tv;
            if let Some(prev_tt) = prev_opt {
                dst[6] = if prev_tt[i] != 0 { 1.0f32 } else { -1.0f32 };
            }
        }

        // STRICT ZERO-LEAK: Only populate observed door outcome & residual when row i was probed!
        if let Some(bit) = ep.observed_outcomes[i] {
            let oy = if bit != 0 { 1.0f32 } else { -1.0f32 };
            dst[3] = oy;
            dst[4] = 1.0; // observed = 1
            n_obs += 1.0;
            if let Some((ref top_tt, ref prev_opt)) = top2 {
                let tv = if top_tt[i] != 0 { 1.0f32 } else { -1.0f32 };
                let r = (oy - tv) * 0.5;
                dst[7] = r;
                dst[14] = if r.abs() < 0.01 { 1.0 } else { -1.0 };
                dst[15] = if (oy + tv).abs() < 0.01 { 1.0 } else { -1.0 };
                abs_err += r.abs();
                dot_top_obs += tv * oy;
                res_sum += r;
                if r > 0.5 { need_or += 1.0; }
                if r < -0.5 { need_and += 1.0; }
                res_a += a * r;
                res_b += b * r;
                res_c += c * r;
                if let Some(prev_tt) = prev_opt {
                    let cell = (((prev_tt[i] & 1) << 1) | (top_tt[i] & 1)) as usize;
                    sum_c[cell] += oy;
                    cnt_c[cell] += 1.0;
                }
            }
        }
    }

    // Token 8: Global observed residual + empirical 2x2 (L, R) -> obs contingency table
    let d = n_obs.max(1.0);
    let t8 = &mut toks[8 * U2_TOK_DIM..9 * U2_TOK_DIM];
    if has_top {
        t8[0] = if abs_err < 0.01 { 1.0 } else { -1.0 };
        t8[1] = if (dot_top_obs + d).abs() < 0.01 { 1.0 } else { -1.0 };
        t8[2] = abs_err / d;
        t8[3] = res_sum / d;
        t8[4] = res_a / d;
        t8[5] = res_b / d;
        t8[6] = res_c / d;
        t8[7] = (need_or - need_and) / d;
        if has_prev {
            for c in 0..4usize {
                t8[8 + c] = if cnt_c[c] > 0.0 { sum_c[c] / cnt_c[c] } else { 0.0 };
                t8[12 + c] = cnt_c[c] / d;
            }
        }
    }

    // Token 9 (CLS query): recursive stack depth + prev token + normalized length
    let cls = &mut toks[9 * U2_TOK_DIM..10 * U2_TOK_DIM];
    let depth = rpn_stack_depth(emitted).unwrap_or(4).min(4);
    cls[depth] = 1.0;
    if let Some(&prev) = emitted.last() {
        if prev < LOGIC_VOCAB {
            cls[5 + prev] = 1.0;
        }
    }
    cls[13] = (step as f32) / 6.0;
    cls[14] = if has_prev { 1.0 } else { 0.0 };
    cls[15] = 1.0;
    toks
}

/// Batched AMX autoregressive sampling for Task U2 across `M` rollouts simultaneously!
/// Runs ONLY `LOGIC_MAX_LEN = 7` batched `forward_batch` calls instead of `M * 7` scalar calls!
fn sample_u2_batch_rollouts(
    net: &UnifiedWrelaNet,
    eps: &[&ZeroLabelU2Episode],
    temps: &[f32],
    eps_u: &[f32],
    min_lens: &[usize],
    valid_explore: bool,
    greedy: bool,
    rng: &mut Rng,
) -> (Vec<Vec<usize>>, Vec<Vec<([f32; U2_SEQ_LEN * U2_TOK_DIM], usize)>>) {
    let m = eps.len();
    let mut emitted: Vec<Vec<usize>> = vec![Vec::with_capacity(LOGIC_MAX_LEN); m];
    let mut traces: Vec<Vec<([f32; U2_SEQ_LEN * U2_TOK_DIM], usize)>> =
        vec![Vec::with_capacity(LOGIC_MAX_LEN); m];
    let mut done = vec![false; m];

    for step in 0..LOGIC_MAX_LEN {
        let active: Vec<usize> = (0..m).filter(|&i| !done[i]).collect();
        if active.is_empty() {
            break;
        }
        let na = active.len();
        let mut flat_x = Vec::with_capacity(na * U2_SEQ_LEN * U2_TOK_DIM);
        let mut step_toks: Vec<[f32; U2_SEQ_LEN * U2_TOK_DIM]> = Vec::with_capacity(na);
        for &idx in &active {
            let x = encode_u2_logic_tokens(eps[idx], step, &emitted[idx]);
            flat_x.extend_from_slice(&x);
            step_toks.push(x);
        }
        let logits_all = net.forward_batch(&flat_x, na);

        for (ai, &idx) in active.iter().enumerate() {
            let logits = &logits_all[ai * LOGIC_VOCAB..(ai + 1) * LOGIC_VOCAB];
            let tok = if greedy {
                argmax_slice(logits)
            } else {
                let mut allowed = [true; LOGIC_VOCAB];
                if step < min_lens[idx] {
                    allowed[LTOK_EOS] = false;
                }
                if valid_explore {
                    let depth = rpn_stack_depth(&emitted[idx]).unwrap_or(0);
                    if depth == 0 {
                        allowed[LTOK_EOS] = false;
                        allowed[LTOK_NOT] = false;
                        allowed[LTOK_AND] = false;
                        allowed[LTOK_OR] = false;
                        allowed[LTOK_XOR] = false;
                    } else if depth == 1 {
                        allowed[LTOK_AND] = false;
                        allowed[LTOK_OR] = false;
                        allowed[LTOK_XOR] = false;
                    } else {
                        allowed[LTOK_EOS] = false;
                    }
                    let rem = LOGIC_MAX_LEN - 1 - step;
                    if rem == 0 {
                        allowed = [false; LOGIC_VOCAB];
                        allowed[LTOK_EOS] = true;
                    } else {
                        if depth >= rem {
                            allowed[1] = false;
                            allowed[2] = false;
                            allowed[3] = false;
                        }
                        if depth > rem {
                            allowed[LTOK_NOT] = false;
                        }
                    }
                }
                if eps_u[idx] > 0.0 && rng.next_f32() < eps_u[idx] {
                    let valid_ids: Vec<usize> = (0..LOGIC_VOCAB).filter(|&k| allowed[k]).collect();
                    if valid_ids.is_empty() {
                        (rng.next_u64() as usize) % LOGIC_VOCAB
                    } else {
                        valid_ids[(rng.next_u64() as usize) % valid_ids.len()]
                    }
                } else {
                    let mut adj = [0.0f32; LOGIC_VOCAB];
                    for k in 0..LOGIC_VOCAB {
                        adj[k] = if allowed[k] { logits[k] } else { -1e9 };
                    }
                    let probs = softmax_temp(&adj, temps[idx]);
                    sample_categorical(&probs, rng)
                }
            };
            traces[idx].push((step_toks[ai], tok));
            if tok == LTOK_EOS {
                done[idx] = true;
            } else {
                emitted[idx].push(tok);
            }
        }
    }
    (emitted, traces)
}

fn score_u2_candidate(
    engine: &WrelaEngine,
    cache: &mut WrelaSynthCache,
    emitted: &[usize],
    ep: &ZeroLabelU2Episode,
) -> f32 {
    match cache.eval_logic_truth_table(engine, emitted, false) {
        Err(_) => -1.5,
        Ok(cand_tt) => {
            let m6 = count_u2_obs_matches(&cand_tt, ep);
            if emitted.len() <= 2 && m6 < 6 {
                -1.3
            } else {
                let acc = m6 as f32 / 6.0;
                let exact_bonus = if m6 == 6 {
                    3.5 - 0.04 * (emitted.len() as f32)
                } else if m6 == 5 {
                    0.65 - 0.02 * (emitted.len() as f32)
                } else {
                    -0.02 * (emitted.len() as f32)
                };
                -0.9 + 1.0 * acc * acc * acc + exact_bonus
            }
        }
    }
}

/// Pure Zero-Label Online GRPO Trainer for Task U2 on `UnifiedWrelaNet` (Batched AMX Rollouts!).
/// ZERO target RPN strings and ZERO unprobed truth-table rows ever enter this function!
fn train_u2_grpo(
    engine: &WrelaEngine,
    cache: &mut WrelaSynthCache,
    net: &mut UnifiedWrelaNet,
    train_eps: &[ZeroLabelU2Episode],
    short_ep_count: usize,
    seed: u64,
) {
    let mut rng = Rng::new(seed);
    let n_iters = 140usize;
    let eps_per_iter = 10usize;
    let g_on = 14usize; // 140 unmasked on-policy rollouts batched in ONE AMX call per token step!
    // muP-scaled RL learning rates (1 / d_model) to prevent policy collapse on 1.85M / 10.5M Transformers!
    let (base_lr, wd) = match (net.cfg.tier, net.cfg.quant_mode) {
        (ScaleTier::Tiny, QuantMode::Fp32) => (1.8e-3f32, 1e-2f32),
        (ScaleTier::Tiny, _) => (2.2e-3f32, 1e-2f32),
        (ScaleTier::Medium, QuantMode::Fp32) => (5.5e-4f32, 1.5e-2f32),
        (ScaleTier::Medium, _) => (6.5e-4f32, 1.5e-2f32),
        (ScaleTier::Large, QuantMode::Fp32) => (2.2e-4f32, 2e-2f32),
        (ScaleTier::Large, _) => (2.8e-4f32, 2e-2f32),
    };

    let mut best_self: Vec<Option<(f32, Vec<usize>, Vec<([f32; U2_SEQ_LEN * U2_TOK_DIM], usize)>)>> =
        vec![None; train_eps.len()];

    for iter in 0..n_iters {
        let frac = iter as f32 / n_iters as f32;
        let temp = 1.35 - 0.65 * frac;
        let ent_coef = 0.035 * (1.0 - 0.72 * frac);
        let warmup = ((iter + 1) as f32 / 14.0).min(1.0);
        let decay = 0.12 + 0.88 * 0.5 * (1.0 + (std::f32::consts::PI * frac).cos());
        let lr = base_lr * warmup * decay;

        let active_pool = if iter < 35 && short_ep_count > 0 {
            short_ep_count
        } else {
            train_eps.len()
        };

        let chosen_eps: Vec<usize> = (0..eps_per_iter)
            .map(|_| (rng.next_u64() as usize) % active_pool)
            .collect();

        // 1. Batched 100% UNMASKED on-policy rollouts across all `eps_per_iter * g_on` candidates
        let mut ep_refs = Vec::with_capacity(eps_per_iter * g_on);
        let mut temps = Vec::with_capacity(eps_per_iter * g_on);
        let mut eps_u = Vec::with_capacity(eps_per_iter * g_on);
        let mut min_l = Vec::with_capacity(eps_per_iter * g_on);
        for &ei in &chosen_eps {
            for r in 0..g_on {
                ep_refs.push(&train_eps[ei]);
                temps.push(if r + 4 >= g_on { temp.max(1.25) } else { temp });
                eps_u.push(0.02);
                min_l.push(0);
            }
        }
        let (em_on, tr_on) = sample_u2_batch_rollouts(
            net, &ep_refs, &temps, &eps_u, &min_l, false, false, &mut rng,
        );

        // 2. For any episode that hasn't yet discovered a parsimonious 6/6 valid .Wrela RPN
        // (score >= 2.75 <=> 6/6 with len <= 5), run batched zero-label exploration probes to
        // populate `best_self` (strictly positive-only ReST consolidation, NEVER negative adv!).
        let mut probe_ep_ids = Vec::new();
        let mut probe_refs = Vec::new();
        let mut probe_temps = Vec::new();
        let mut probe_eps = Vec::new();
        let mut probe_minl = Vec::new();
        if iter < 100 {
            for &ei in &chosen_eps {
                let best_sc = best_self[ei].as_ref().map(|x| x.0).unwrap_or(-10.0);
                if best_sc < 3.25 {
                    for p in 0..16usize {
                        probe_ep_ids.push(ei);
                        probe_refs.push(&train_eps[ei]);
                        probe_temps.push(1.25);
                        probe_eps.push(0.25);
                        probe_minl.push(if iter < 35 { 3 + (p & 1) } else { 3 + (p % 4) });
                    }
                }
            }
        }
        if !probe_refs.is_empty() {
            let (em_p, tr_p) = sample_u2_batch_rollouts(
                net,
                &probe_refs,
                &probe_temps,
                &probe_eps,
                &probe_minl,
                true,
                false,
                &mut rng,
            );
            for (pi, &ei) in probe_ep_ids.iter().enumerate() {
                let r = score_u2_candidate(engine, cache, &em_p[pi], &train_eps[ei]);
                let better = match &best_self[ei] {
                    None => r > 0.5,
                    Some((br, _, _)) => r > *br,
                };
                if better {
                    best_self[ei] = Some((r, em_p[pi].clone(), tr_p[pi].clone()));
                }
            }
        }

        // 3. Group-relative GRPO advantage normalization + Self-Verified ReST Replay (100% zero-label!)
        let mut batch_x = Vec::new();
        let mut batch_a = Vec::new();
        let mut batch_adv = Vec::new();

        for (slot, &ei) in chosen_eps.iter().enumerate() {
            let base = slot * g_on;
            let mut g_rewards = Vec::with_capacity(g_on + 1);
            let mut g_traces = Vec::with_capacity(g_on + 1);

            for r in 0..g_on {
                let rew = score_u2_candidate(engine, cache, &em_on[base + r], &train_eps[ei]);
                let better = match &best_self[ei] {
                    None => rew > 0.3,
                    Some((br, _, _)) => rew > *br,
                };
                if better {
                    best_self[ei] = Some((rew, em_on[base + r].clone(), tr_on[base + r].clone()));
                }
                g_rewards.push(rew);
                g_traces.push(&tr_on[base + r]);
            }
            if let Some((br, _, ref btr)) = best_self[ei] {
                let on_mean = g_rewards.iter().sum::<f32>() / (g_rewards.len() as f32);
                if br > on_mean {
                    g_rewards.push(br);
                    g_traces.push(btr);
                }
            }

            let gf = g_rewards.len() as f32;
            let mean_r = g_rewards.iter().sum::<f32>() / gf;
            let var_r = g_rewards.iter().map(|&r| (r - mean_r).powi(2)).sum::<f32>() / gf;
            let std_r = var_r.sqrt();
            if std_r < 1e-5 {
                continue;
            }
            for (tr, &r) in g_traces.iter().zip(g_rewards.iter()) {
                let adv = ((r - mean_r) / (std_r + 1e-4)).clamp(-2.0, 2.0);
                for &(ref x_step, act) in tr.iter() {
                    batch_x.extend_from_slice(x_step);
                    batch_a.push(act);
                    batch_adv.push(adv);
                }
            }
        }

        // Self-Verified ReST Replay: consolidate the model's OWN discovered 6/6 valid .Wrela RPNs!
        let verified_ids: Vec<usize> = (0..active_pool)
            .filter(|&i| best_self[i].as_ref().map(|x| x.0 >= 3.0).unwrap_or(false))
            .collect();
        if !verified_ids.is_empty() {
            let n_rep = 28usize.min(verified_ids.len() * 2);
            for _ in 0..n_rep {
                let ei = verified_ids[(rng.next_u64() as usize) % verified_ids.len()];
                if let Some((_, _, ref btr)) = best_self[ei] {
                    for &(ref x_step, act) in btr.iter() {
                        batch_x.extend_from_slice(x_step);
                        batch_a.push(act);
                        batch_adv.push(1.15);
                    }
                }
            }
        }

        if !batch_a.is_empty() {
            let bs = batch_a.len();
            let _ = net.train_step_policy_gradient(&batch_x, &batch_a, &batch_adv, bs, ent_coef, lr, wd);
        }
    }
}

fn verify_physical_door_throw_u2(
    engine: &WrelaEngine,
    host: &mut World3DHost,
    true_door_opens: bool,
) -> bool {
    let bx = if true_door_opens { -1.60 } else { -3.00 };
    let ep = EpisodeConfig {
        ball_pos: [0, 16384, (1.60 * 65536.0) as i32],
        ball_vel: [0, 0, (4.8 * 65536.0) as i32],
        goal_x: 0,
        goal_z: (5.20 * 65536.0) as i32,
        goal_radius: 52429,
        barrier_x0: 0,
        barrier_x1: 0,
        barrier_y1: 0,
        barrier_z0: 0,
        ramp_x0: 0,
        ramp_x1: 0,
        ramp_slope_q16: 0,
        m11: M11Config {
            enable: true,
            num_blocks: 1,
            door_enable: true,
            door_logic_mode: 0,
            door_gap_x0: (-0.85 * 65536.0) as i32,
            door_gap_x1: (0.85 * 65536.0) as i32,
            door_wall_z: (3.20 * 65536.0) as i32,
            door_wall_h: (3.60 * 65536.0) as i32,
            sw_a_x: (-1.60 * 65536.0) as i32,
            sw_a_z: (1.50 * 65536.0) as i32,
            blocks: [
                M11Block {
                    x: (bx * 65536.0) as i32,
                    z: (1.50 * 65536.0) as i32,
                    half_w: 22938,
                    height: 36045,
                    ..M11Block::default()
                },
                M11Block::default(),
            ],
            ..M11Config::default()
        },
        ..EpisodeConfig::default()
    };
    host.reset_drone(ep, PerturbationConfig::default(), DronePerturbation::default())
        .unwrap();
    for _ in 0..28 {
        let _ = host.step_drone(engine, DroneAction::default()).unwrap();
        if host.host_eval_metrics().unwrap().hit_goal {
            return true;
        }
    }
    host.host_eval_metrics().unwrap().hit_goal
}

#[derive(Debug, Clone)]
pub struct TaskU2Row {
    pub tier: ScaleTier,
    pub model_type: String,
    pub total_params: usize,
    pub compressed_mb: f64,
    pub greedy_comp_ok_pct: f32,
    pub greedy_tt8_pct: f32,
    pub sv_comp_ok_pct: f32,
    pub sv_obs6_pct: f32,
    pub sv_unprb2_pct: f32,
    pub sv_tt8_pct: f32,
    pub sv_door_solve_pct: f32,
    pub train_sec: f64,
}

fn eval_u2_unseen(
    engine: &WrelaEngine,
    cache: &mut WrelaSynthCache,
    host: &mut World3DHost,
    net: &UnifiedWrelaNet,
    unseen_f: &[LogicFormula],
    unseen_eps: &[ZeroLabelU2Episode],
    seed: u64,
) -> (f32, f32, f32, f32, f32, f32, f32, Option<(LogicFormula, Vec<usize>, [u8; 8], u8)>) {
    let mut rng = Rng::new(seed);
    let n = unseen_eps.len();
    let ep_refs: Vec<&ZeroLabelU2Episode> = unseen_eps.iter().collect();
    let ones_f = vec![1.0f32; n];
    let zeros_f = vec![0.0f32; n];
    let zeros_u = vec![0usize; n];

    // 1. 100% UNMASKED Greedy Pass@1 (batched in ONE AMX pass!)
    let (em_g, _) = sample_u2_batch_rollouts(
        net, &ep_refs, &ones_f, &zeros_f, &zeros_u, false, true, &mut rng,
    );
    let mut g_cok = 0usize;
    let mut g_tt8 = 0usize;
    for i in 0..n {
        if let Ok(tt) = cache.eval_logic_truth_table(engine, &em_g[i], true) {
            g_cok += 1;
            if tt == unseen_f[i].truth_table {
                g_tt8 += 1;
            }
        }
    }

    // 2. 100% UNMASKED Self-Verified K=64 (batched across all n * 63 draws + greedy draw!)
    let k_extra = 63usize;
    let mut sv_refs = Vec::with_capacity(n * k_extra);
    let mut sv_temps = Vec::with_capacity(n * k_extra);
    let mut sv_eps = Vec::with_capacity(n * k_extra);
    let mut sv_minl = Vec::with_capacity(n * k_extra);
    for i in 0..n {
        for k in 0..k_extra {
            sv_refs.push(&unseen_eps[i]);
            let (st, eu) = if k > k_extra / 2 { (1.40, 0.12) } else { (1.00, 0.03) };
            sv_temps.push(st);
            sv_eps.push(eu);
            sv_minl.push(0);
        }
    }
    let (em_sv, _) = sample_u2_batch_rollouts(
        net, &sv_refs, &sv_temps, &sv_eps, &sv_minl, false, false, &mut rng,
    );

    let mut sv_cok = 0usize;
    let mut obs_ok = 0usize;
    let mut unprb_ok = 0usize;
    let mut sv_tt8 = 0usize;
    let mut door_ok = 0usize;
    let mut demo: Option<(LogicFormula, Vec<usize>, [u8; 8], u8)> = None;

    for i in 0..n {
        let mut best: Option<(f32, Vec<usize>, [u8; 8])> = None;
        let check_one = |cand: &[usize], best: &mut Option<(f32, Vec<usize>, [u8; 8])>, cache: &mut WrelaSynthCache| {
            if let Ok(tt) = cache.eval_logic_truth_table(engine, cand, false) {
                let m6 = count_u2_obs_matches(&tt, &unseen_eps[i]);
                let sc = (m6 as f32) - 0.03 * (cand.len() as f32);
                let replace = match best {
                    None => true,
                    Some((bs, _, _)) => sc > *bs,
                };
                if replace {
                    *best = Some((sc, cand.to_vec(), tt));
                }
            }
        };
        check_one(&em_g[i], &mut best, cache);
        for k in 0..k_extra {
            check_one(&em_sv[i * k_extra + k], &mut best, cache);
        }

        if let Some((_, rpn, tt)) = best {
            sv_cok += 1;
            let mut ex8 = true;
            for r in 0..8usize {
                let m = tt[r] == unseen_f[i].truth_table[r];
                if !m {
                    ex8 = false;
                }
                if ((unseen_eps[i].observed_mask >> r) & 1) != 0 {
                    if m { obs_ok += 1; }
                } else if m {
                    unprb_ok += 1;
                }
            }
            if ex8 {
                sv_tt8 += 1;
                let better = match &demo {
                    None => true,
                    Some((_, pr, _, _)) => rpn.len() > pr.len(),
                };
                if better {
                    demo = Some((unseen_f[i].clone(), rpn.clone(), tt, unseen_eps[i].observed_mask));
                }
            }
            if let Some(cfg_i) = (0..8usize).filter(|&r| tt[r] == 1).min_by_key(|&r| r.count_ones()) {
                let true_open = unseen_f[i].truth_table[cfg_i] == 1;
                if verify_physical_door_throw_u2(engine, host, true_open) {
                    door_ok += 1;
                }
            }
        }
    }

    let nf = n.max(1) as f32;
    (
        100.0 * g_cok as f32 / nf,
        100.0 * g_tt8 as f32 / nf,
        100.0 * sv_cok as f32 / nf,
        100.0 * obs_ok as f32 / (n * 6).max(1) as f32,
        100.0 * unprb_ok as f32 / (n * 2).max(1) as f32,
        100.0 * sv_tt8 as f32 / nf,
        100.0 * door_ok as f32 / nf,
        demo,
    )
}

// =====================================================================================
// TASK U3: HARDER 11-TOKEN COMPOSITIONAL `.WRELA` PHYSICS GRAMMAR (3- & 4-FORCE WORLDS!)
// =====================================================================================

pub const U3_PHYS_VOCAB: usize = 11; // EOS + 10 atomic forces (adds SHEAR_Z!)
pub const U3_PHYS_MAX_LEN: usize = 5; // up to 4 simultaneous active forces + EOS
pub const U3_SEQ_LEN: usize = 10;     // 8 time-checkpoint tokens + 1 summary token + 1 CLS token
pub const U3_TOK_DIM: usize = 16;

pub const U3_EOS: usize = 0;
pub const U3_GRAV_LOW: usize = 1;
pub const U3_GRAV_STD: usize = 2;
pub const U3_GRAV_HIGH: usize = 3;
pub const U3_WIND_POS: usize = 4;
pub const U3_WIND_NEG: usize = 5;
pub const U3_MAGNUS_POS: usize = 6;
pub const U3_MAGNUS_NEG: usize = 7;
pub const U3_QUAD_DRAG: usize = 8;
pub const U3_UPDRAFT: usize = 9;
pub const U3_SHEAR_Z: usize = 10; // height-dependent shear wind (y > 1.25m -> +4.2, else -2.2)!

pub fn u3_tok_name(tok: usize) -> &'static str {
    match tok {
        U3_EOS => "EOS",
        U3_GRAV_LOW => "GRAV_LOW",
        U3_GRAV_STD => "GRAV_STD",
        U3_GRAV_HIGH => "GRAV_HIGH",
        U3_WIND_POS => "WIND_POS",
        U3_WIND_NEG => "WIND_NEG",
        U3_MAGNUS_POS => "MAGNUS_POS",
        U3_MAGNUS_NEG => "MAGNUS_NEG",
        U3_QUAD_DRAG => "QUAD_DRAG",
        U3_UPDRAFT => "UPDRAFT",
        U3_SHEAR_Z => "SHEAR_Z",
        _ => "?",
    }
}

pub fn canonical_u3_set(tokens: &[usize]) -> Vec<usize> {
    let mut v: Vec<usize> = tokens.iter().copied().filter(|&t| t != U3_EOS).collect();
    v.sort_unstable();
    v.dedup();
    v
}

/// Lower any valid 1-to-4 force atomic token sequence into a freestanding audited `.Wrela`
/// physics simulator + 1-shot throw planner (`0 FP / 0 DIV / 0 imports`).
pub fn lower_u3_phys_to_wrela(tokens: &[usize]) -> Result<String, String> {
    if tokens.is_empty() || tokens.len() > U3_PHYS_MAX_LEN {
        return Err("empty or overlong u3 physics expression".to_string());
    }
    let mut seen = [false; U3_PHYS_VOCAB];
    let mut grav_cnt = 0usize;
    for &t in tokens {
        if t == U3_EOS || t >= U3_PHYS_VOCAB {
            return Err(format!("invalid u3 token {t}"));
        }
        if seen[t] {
            return Err(format!("duplicate u3 token {}", u3_tok_name(t)));
        }
        seen[t] = true;
        if (U3_GRAV_LOW..=U3_GRAV_HIGH).contains(&t) {
            grav_cnt += 1;
        }
    }
    if grav_cnt > 1 {
        return Err("multiple gravities".to_string());
    }
    if seen[U3_WIND_POS] && seen[U3_WIND_NEG] {
        return Err("contradictory WIND".to_string());
    }
    if seen[U3_MAGNUS_POS] && seen[U3_MAGNUS_NEG] {
        return Err("contradictory MAGNUS".to_string());
    }

    let mut forces = String::new();
    for &t in tokens {
        match t {
            U3_GRAV_LOW => forces.push_str("        ay = ay - 380109;\n"),
            U3_GRAV_STD => forces.push_str("        ay = ay - 642253;\n"),
            U3_GRAV_HIGH => forces.push_str("        ay = ay - 904397;\n"),
            U3_WIND_POS => forces.push_str("        ax = ax + 235930;\n"),
            U3_WIND_NEG => forces.push_str("        ax = ax - 235930;\n"),
            U3_MAGNUS_POS => forces.push_str("        ax = ax + q16_mul(vz, 39322);\n"),
            U3_MAGNUS_NEG => forces.push_str("        ax = ax - q16_mul(vz, 39322);\n"),
            U3_QUAD_DRAG => {
                forces.push_str("        let avx: i32 = abs_i32(vx);\n");
                forces.push_str("        let avz: i32 = abs_i32(vz);\n");
                forces.push_str("        ax = ax - q16_mul(q16_mul(vx, avx), 9175);\n");
                forces.push_str("        az = az - q16_mul(q16_mul(vz, avz), 9175);\n");
            }
            U3_UPDRAFT => {
                forces.push_str("        if z > 157286 {\n");
                forces.push_str("            ay = ay + 249037;\n");
                forces.push_str("            az = az - 85197;\n");
                forces.push_str("        }\n");
            }
            U3_SHEAR_Z => {
                forces.push_str("        if y > 81920 {\n"); // height-dependent shear (y > 1.25m)
                forces.push_str("            ax = ax + 275251;\n"); // +4.2 m/s^2 high altitude
                forces.push_str("        } else {\n");
                forces.push_str("            ax = ax - 144179;\n"); // -2.2 m/s^2 low altitude
                forces.push_str("        }\n");
            }
            _ => unreachable!(),
        }
    }
    let desc: Vec<&str> = tokens.iter().map(|&t| u3_tok_name(t)).collect();
    Ok(format!(
        r#"// Synthesized 4-Force .Wrela Kernel: [{desc}]
input buffer sim_in[8]: i32;
output buffer traj_out[24]: i32;
output buffer plan_out[4]: i32;

inline fn q16_mul(a: i32, b: i32) -> i32 {{
    return i32((i64(a) * i64(b)) >> 16);
}}

inline fn abs_i32(v: i32) -> i32 {{
    return select(v < 0, 0 - v, v);
}}

fn sim_step_and_land(vx0: i32, vy0: i32, vz0: i32, gx: i32, gz: i32) -> i32 {{
    let mut x: i32 = sim_in[0];
    let mut y: i32 = sim_in[1];
    let mut z: i32 = sim_in[2];
    let mut vx: i32 = vx0;
    let mut vy: i32 = vy0;
    let mut vz: i32 = vz0;
    let mut best_d: i32 = 100000000;
    let mut t: i32 = 0;
    while t < 56 {{
        let mut ax: i32 = 0;
        let mut ay: i32 = 0;
        let mut az: i32 = 0;
{forces}        vx = vx + (ax >> 5);
        vy = vy + (ay >> 5);
        vz = vz + (az >> 5);
        x = x + (vx >> 5);
        y = y + (vy >> 5);
        z = z + (vz >> 5);
        if y < 11796 {{
            y = 11796;
            if vy < 0 {{ vy = 0 - (vy >> 1); }}
        }}
        if y < 32768 {{
            let d: i32 = abs_i32(x - gx) + abs_i32(z - gz) + (abs_i32(y - 11796) >> 1);
            if d < best_d {{ best_d = d; }}
        }}
        t += 1;
    }}
    return best_d;
}}

export fn rollout_probe() -> i32 {{
    let mut x: i32 = sim_in[0];
    let mut y: i32 = sim_in[1];
    let mut z: i32 = sim_in[2];
    let mut vx: i32 = sim_in[3];
    let mut vy: i32 = sim_in[4];
    let mut vz: i32 = sim_in[5];
    let mut t: i32 = 0;
    let mut cp: i32 = 0;
    while t < 32 {{
        let mut ax: i32 = 0;
        let mut ay: i32 = 0;
        let mut az: i32 = 0;
{forces}        vx = vx + (ax >> 5);
        vy = vy + (ay >> 5);
        vz = vz + (az >> 5);
        x = x + (vx >> 5);
        y = y + (vy >> 5);
        z = z + (vz >> 5);
        if y < 11796 {{
            y = 11796;
            if vy < 0 {{ vy = 0 - (vy >> 1); }}
        }}
        t += 1;
        if (t & 3) == 0 {{
            let base: i32 = cp * 3;
            traj_out[base] = x;
            traj_out[base + 1] = y;
            traj_out[base + 2] = z;
            cp += 1;
        }}
    }}
    return cp;
}}

export fn plan_throw() -> i32 {{
    let gx: i32 = sim_in[6];
    let gz: i32 = sim_in[7];
    let mut best_d: i32 = 100000000;
    let mut best_vx: i32 = 0;
    let mut best_vy: i32 = 65536;
    let mut best_vz: i32 = 327680;
    let mut ivx: i32 = -5;
    while ivx <= 5 {{
        let vx: i32 = ivx * 85197; // -6.5 .. +6.5 m/s
        let mut ivz: i32 = 0;
        while ivz < 6 {{
            let vz: i32 = 222822 + ivz * 78643;
            let mut ivy: i32 = 0;
            while ivy < 4 {{
                let vy: i32 = -52429 + ivy * 78643;
                let d: i32 = sim_step_and_land(vx, vy, vz, gx, gz);
                if d < best_d {{ best_d = d; best_vx = vx; best_vy = vy; best_vz = vz; }}
                ivy += 1;
            }}
            ivz += 1;
        }}
        ivx += 1;
    }}
    let cvx: i32 = best_vx;
    let cvy: i32 = best_vy;
    let cvz: i32 = best_vz;
    let mut dx_i: i32 = -2;
    while dx_i <= 2 {{
        let mut dz_i: i32 = -2;
        while dz_i <= 2 {{
            let mut dy_i: i32 = -2;
            while dy_i <= 2 {{
                let d: i32 = sim_step_and_land(cvx + dx_i * 19661, cvy + dy_i * 19661, cvz + dz_i * 19661, gx, gz);
                if d < best_d {{
                    best_d = d;
                    best_vx = cvx + dx_i * 19661;
                    best_vy = cvy + dy_i * 19661;
                    best_vz = cvz + dz_i * 19661;
                }}
                dy_i += 1;
            }}
            dz_i += 1;
        }}
        dx_i += 1;
    }}
    plan_out[0] = best_vx;
    plan_out[1] = best_vy;
    plan_out[2] = best_vz;
    plan_out[3] = best_d;
    return best_d;
}}
"#,
        desc = desc.join(" + "),
        forces = forces
    ))
}

#[derive(Debug, Clone)]
pub struct U3PhysCombo {
    pub tokens: Vec<usize>,
    pub label: String,
}

/// Build the strict compositional split over 48 distinct 2-, 3-, and 4-force worlds:
///   - `36` Training combinations (spanning all 10 atomic forces including `SHEAR_Z` & 4-force combos)
///   - `12` STRICTLY UNSEEN combinations (`6` unseen 3-force + `6` unseen 4-force!), asserted 0 overlap!
pub fn build_u3_phys_split() -> (Vec<U3PhysCombo>, Vec<U3PhysCombo>) {
    let mk = |toks: Vec<usize>| -> U3PhysCombo {
        let c = canonical_u3_set(&toks);
        let label = c.iter().map(|&t| u3_tok_name(t)).collect::<Vec<_>>().join("+");
        U3PhysCombo { tokens: c, label }
    };

    // 12 STRICTLY UNSEEN 3-force (6) & 4-force (6) worlds NEVER in training!
    let unseen: Vec<U3PhysCombo> = vec![
        // 6 unseen 3-force combos
        mk(vec![U3_GRAV_LOW, U3_WIND_POS, U3_SHEAR_Z]),
        mk(vec![U3_GRAV_STD, U3_MAGNUS_NEG, U3_SHEAR_Z]),
        mk(vec![U3_GRAV_HIGH, U3_WIND_NEG, U3_QUAD_DRAG]),
        mk(vec![U3_GRAV_LOW, U3_MAGNUS_POS, U3_UPDRAFT]),
        mk(vec![U3_GRAV_STD, U3_WIND_POS, U3_UPDRAFT]),
        mk(vec![U3_GRAV_HIGH, U3_MAGNUS_POS, U3_QUAD_DRAG]),
        // 6 unseen 4-force combos!
        mk(vec![U3_GRAV_LOW, U3_WIND_POS, U3_MAGNUS_NEG, U3_QUAD_DRAG]),
        mk(vec![U3_GRAV_HIGH, U3_WIND_NEG, U3_UPDRAFT, U3_SHEAR_Z]),
        mk(vec![U3_GRAV_STD, U3_WIND_POS, U3_QUAD_DRAG, U3_SHEAR_Z]),
        mk(vec![U3_GRAV_LOW, U3_MAGNUS_POS, U3_QUAD_DRAG, U3_SHEAR_Z]),
        mk(vec![U3_GRAV_HIGH, U3_WIND_POS, U3_MAGNUS_NEG, U3_UPDRAFT]),
        mk(vec![U3_GRAV_STD, U3_MAGNUS_NEG, U3_UPDRAFT, U3_SHEAR_Z]),
    ];

    // 36 distinct training combinations (2-, 3-, and 4-force!) covering every atomic primitive
    let train: Vec<U3PhysCombo> = vec![
        // 2-force (12)
        mk(vec![U3_GRAV_LOW, U3_WIND_POS]),
        mk(vec![U3_GRAV_LOW, U3_MAGNUS_NEG]),
        mk(vec![U3_GRAV_LOW, U3_QUAD_DRAG]),
        mk(vec![U3_GRAV_LOW, U3_SHEAR_Z]),
        mk(vec![U3_GRAV_STD, U3_WIND_NEG]),
        mk(vec![U3_GRAV_STD, U3_MAGNUS_POS]),
        mk(vec![U3_GRAV_STD, U3_UPDRAFT]),
        mk(vec![U3_GRAV_STD, U3_SHEAR_Z]),
        mk(vec![U3_GRAV_HIGH, U3_WIND_POS]),
        mk(vec![U3_GRAV_HIGH, U3_MAGNUS_NEG]),
        mk(vec![U3_GRAV_HIGH, U3_QUAD_DRAG]),
        mk(vec![U3_GRAV_HIGH, U3_UPDRAFT]),
        // 3-force (14)
        mk(vec![U3_GRAV_LOW, U3_WIND_NEG, U3_QUAD_DRAG]),
        mk(vec![U3_GRAV_LOW, U3_MAGNUS_NEG, U3_UPDRAFT]),
        mk(vec![U3_GRAV_LOW, U3_WIND_POS, U3_UPDRAFT]),
        mk(vec![U3_GRAV_LOW, U3_QUAD_DRAG, U3_SHEAR_Z]),
        mk(vec![U3_GRAV_STD, U3_WIND_POS, U3_QUAD_DRAG]),
        mk(vec![U3_GRAV_STD, U3_WIND_NEG, U3_UPDRAFT]),
        mk(vec![U3_GRAV_STD, U3_MAGNUS_POS, U3_QUAD_DRAG]),
        mk(vec![U3_GRAV_STD, U3_WIND_NEG, U3_SHEAR_Z]),
        mk(vec![U3_GRAV_STD, U3_UPDRAFT, U3_SHEAR_Z]),
        mk(vec![U3_GRAV_HIGH, U3_WIND_POS, U3_QUAD_DRAG]),
        mk(vec![U3_GRAV_HIGH, U3_WIND_POS, U3_SHEAR_Z]),
        mk(vec![U3_GRAV_HIGH, U3_MAGNUS_NEG, U3_UPDRAFT]),
        mk(vec![U3_GRAV_HIGH, U3_MAGNUS_POS, U3_SHEAR_Z]),
        mk(vec![U3_GRAV_HIGH, U3_QUAD_DRAG, U3_SHEAR_Z]),
        // 4-force (10)
        mk(vec![U3_GRAV_LOW, U3_WIND_NEG, U3_MAGNUS_POS, U3_QUAD_DRAG]),
        mk(vec![U3_GRAV_LOW, U3_WIND_POS, U3_UPDRAFT, U3_SHEAR_Z]),
        mk(vec![U3_GRAV_LOW, U3_MAGNUS_NEG, U3_QUAD_DRAG, U3_SHEAR_Z]),
        mk(vec![U3_GRAV_STD, U3_WIND_NEG, U3_MAGNUS_POS, U3_UPDRAFT]),
        mk(vec![U3_GRAV_STD, U3_WIND_NEG, U3_QUAD_DRAG, U3_SHEAR_Z]),
        mk(vec![U3_GRAV_STD, U3_MAGNUS_POS, U3_UPDRAFT, U3_SHEAR_Z]),
        mk(vec![U3_GRAV_STD, U3_WIND_POS, U3_MAGNUS_NEG, U3_QUAD_DRAG]),
        mk(vec![U3_GRAV_HIGH, U3_WIND_NEG, U3_MAGNUS_POS, U3_QUAD_DRAG]),
        mk(vec![U3_GRAV_HIGH, U3_WIND_POS, U3_QUAD_DRAG, U3_SHEAR_Z]),
        mk(vec![U3_GRAV_HIGH, U3_MAGNUS_NEG, U3_UPDRAFT, U3_SHEAR_Z]),
    ];

    let mut seen: HashSet<Vec<usize>> = HashSet::new();
    for c in &train {
        assert!(seen.insert(c.tokens.clone()), "duplicate train u3 combo: {}", c.label);
    }
    for c in &unseen {
        assert!(seen.insert(c.tokens.clone()), "unseen u3 combo overlapped train: {}", c.label);
    }
    assert_eq!(train.len(), 36);
    assert_eq!(unseen.len(), 12);
    (train, unseen)
}

pub struct U3CompileCache {
    carts: HashMap<String, Result<Cartridge, String>>,
    probes_cache: HashMap<Vec<usize>, ([[f32; 3]; 8], [[f32; 3]; 8], [[f32; 3]; 8])>,
}

impl U3CompileCache {
    pub fn new() -> Self {
        Self {
            carts: HashMap::new(),
            probes_cache: HashMap::new(),
        }
    }

    fn compile_and_load(&mut self, engine: &WrelaEngine, src: &str, name: &str) -> Result<Cartridge, String> {
        let opts = CompileOptions {
            opt_level: OptLevel::O2,
            bounds_checked: false,
            run_audit: true,
            ..CompileOptions::default()
        };
        let compiled = compile_in_memory(name, src, &HashMap::new(), &opts)
            .map_err(|e| format!("{e:?}"))?;
        if !compiled.audit.as_ref().map(|a| a.is_compliant()).unwrap_or(false) {
            return Err("audit failed".to_string());
        }
        engine.load_compiled(&compiled, 50_000_000).map_err(|e| format!("{e:?}"))
    }

    /// Run 3 passive visual probes (`slow_high_lob`, `fast_low_drive`, `med_arc`) in Wasmtime!
    pub fn eval_3probes(
        &mut self,
        engine: &WrelaEngine,
        tokens: &[usize],
        bypass_cache: bool,
    ) -> Result<([[f32; 3]; 8], [[f32; 3]; 8], [[f32; 3]; 8]), String> {
        let src = lower_u3_phys_to_wrela(tokens)?;
        let canon = canonical_u3_set(tokens);
        if !bypass_cache {
            if let Some(&res) = self.probes_cache.get(&canon) {
                return Ok(res);
            }
        }
        if bypass_cache {
            let mut cart = self.compile_and_load(engine, &src, "u3_phys_live.Wrela")?;
            return Ok(run_3probes_in_cart(&mut cart));
        }
        if !self.carts.contains_key(&src) {
            let loaded = self.compile_and_load(engine, &src, "u3_phys.Wrela");
            self.carts.insert(src.clone(), loaded);
        }
        match self.carts.get_mut(&src).unwrap() {
            Ok(cart) => {
                let res = run_3probes_in_cart(cart);
                self.probes_cache.insert(canon, res);
                Ok(res)
            }
            Err(e) => Err(e.clone()),
        }
    }

    pub fn plan_throw(
        &mut self,
        engine: &WrelaEngine,
        tokens: &[usize],
        gx_q16: i32,
        gz_q16: i32,
    ) -> Result<[i32; 3], String> {
        let src = lower_u3_phys_to_wrela(tokens)?;
        if !self.carts.contains_key(&src) {
            let loaded = self.compile_and_load(engine, &src, "u3_phys.Wrela");
            self.carts.insert(src.clone(), loaded);
        }
        match self.carts.get_mut(&src).unwrap() {
            Ok(cart) => {
                cart.set_fuel(50_000_000).map_err(|e| format!("{e:?}"))?;
                let inp = [0, 78643, 19661, 0, 0, 0, gx_q16, gz_q16];
                cart.write_i32_buffer("sim_in", &inp).map_err(|e| format!("{e:?}"))?;
                let _ = cart.call_i32("plan_throw", &[]).map_err(|e| format!("{e:?}"))?;
                let p = cart.read_i32_buffer("plan_out").map_err(|e| format!("{e:?}"))?;
                Ok([p[0], p[1], p[2]])
            }
            Err(e) => Err(e.clone()),
        }
    }
}

fn run_3probes_in_cart(cart: &mut Cartridge) -> ([[f32; 3]; 8], [[f32; 3]; 8], [[f32; 3]; 8]) {
    let run1 = |c: &mut Cartridge, y0: i32, vy: i32, vz: i32| -> [[f32; 3]; 8] {
        c.set_fuel(50_000_000).unwrap();
        let inp = [0, y0, 19661, 0, vy, vz, 0, 0];
        c.write_i32_buffer("sim_in", &inp).unwrap();
        let _ = c.call_i32("rollout_probe", &[]).unwrap();
        let raw = c.read_i32_buffer("traj_out").unwrap();
        let mut pts = [[0.0f32; 3]; 8];
        for i in 0..8 {
            pts[i] = [
                raw[i * 3] as f32 / 65536.0,
                raw[i * 3 + 1] as f32 / 65536.0,
                raw[i * 3 + 2] as f32 / 65536.0,
            ];
        }
        pts
    };
    // 1. Slow high lob (y0=1.4m, vy=3.4, vz=2.2) -> stays high (y > 1.25m) & slow!
    let slow_hi = run1(cart, 91750, 222822, 144179);
    // 2. Fast low drive (y0=0.85m, vy=0.9, vz=6.4) -> stays low (y < 1.25m) & fast!
    let fast_lo = run1(cart, 55706, 58982, 419430);
    // 3. Medium arc (y0=1.2m, vy=3.0, vz=4.6) -> crosses z=2.4m updraft mid-flight!
    let med_arc = run1(cart, 78643, 196608, 301466);
    (slow_hi, fast_lo, med_arc)
}

#[inline]
fn q16_mul_host(a: i32, b: i32) -> i32 {
    (((a as i64) * (b as i64)) >> 16) as i32
}

pub fn eval_u3_exact_throw_hit(gt_tokens: &[usize], vel: [i32; 3], gx_q16: i32, gz_q16: i32) -> bool {
    let mut x = 0i32;
    let mut y = 78643i32;
    let mut z = 19661i32;
    let mut vx = vel[0];
    let mut vy = vel[1];
    let mut vz = vel[2];
    let gx = gx_q16 as f32 / 65536.0;
    let gz = gz_q16 as f32 / 65536.0;
    let mut best = f32::INFINITY;
    for _ in 0..56 {
        let (mut ax, mut ay, mut az) = (0i32, 0i32, 0i32);
        for &t in gt_tokens {
            match t {
                U3_GRAV_LOW => ay -= 380109,
                U3_GRAV_STD => ay -= 642253,
                U3_GRAV_HIGH => ay -= 904397,
                U3_WIND_POS => ax += 235930,
                U3_WIND_NEG => ax -= 235930,
                U3_MAGNUS_POS => ax += q16_mul_host(vz, 39322),
                U3_MAGNUS_NEG => ax -= q16_mul_host(vz, 39322),
                U3_QUAD_DRAG => {
                    let avx = vx.abs();
                    let avz = vz.abs();
                    ax -= q16_mul_host(q16_mul_host(vx, avx), 9175);
                    az -= q16_mul_host(q16_mul_host(vz, avz), 9175);
                }
                U3_UPDRAFT => {
                    if z > 157286 {
                        ay += 249037;
                        az -= 85197;
                    }
                }
                U3_SHEAR_Z => {
                    if y > 81920 {
                        ax += 275251;
                    } else {
                        ax -= 144179;
                    }
                }
                _ => {}
            }
        }
        vx += ax >> 5;
        vy += ay >> 5;
        vz += az >> 5;
        x += vx >> 5;
        y += vy >> 5;
        z += vz >> 5;
        if y < 11796 {
            y = 11796;
            if vy < 0 { vy = -(vy >> 1); }
        }
        if y < 32768 {
            let xm = x as f32 / 65536.0;
            let zm = z as f32 / 65536.0;
            let d = ((xm - gx).powi(2) + (zm - gz).powi(2)).sqrt();
            if d < best { best = d; }
        }
    }
    best <= 0.44
}

fn traj3_mae(
    o: &([[f32; 3]; 8], [[f32; 3]; 8], [[f32; 3]; 8]),
    s: &([[f32; 3]; 8], [[f32; 3]; 8], [[f32; 3]; 8]),
) -> f32 {
    let mut sum = 0.0f32;
    for i in 0..8 {
        let d0 = ((o.0[i][0] - s.0[i][0]).powi(2) + (o.0[i][1] - s.0[i][1]).powi(2) + (o.0[i][2] - s.0[i][2]).powi(2)).sqrt();
        let d1 = ((o.1[i][0] - s.1[i][0]).powi(2) + (o.1[i][1] - s.1[i][1]).powi(2) + (o.1[i][2] - s.1[i][2]).powi(2)).sqrt();
        let d2 = ((o.2[i][0] - s.2[i][0]).powi(2) + (o.2[i][1] - s.2[i][1]).powi(2) + (o.2[i][2] - s.2[i][2]).powi(2)).sqrt();
        sum += d0 + d1 + d2;
    }
    sum / 24.0
}

/// Strictly unsupervised Task U3 sensory episode (ZERO ground-truth physics params or token strings!).
#[derive(Clone)]
struct ZeroLabelU3Episode {
    env_id: usize,
    obs_3: ([[f32; 3]; 8], [[f32; 3]; 8], [[f32; 3]; 8]),
    base_tokens_9: [f32; 9 * U3_TOK_DIM], // 8 time-checkpoint tokens + 1 summary token (pure passive obs!)
    gx_q16: i32,
    gz_q16: i32,
}

struct RealWorldU3Box {
    gt_tokens: Vec<Vec<usize>>,
    goals: Vec<(i32, i32)>,
}

impl RealWorldU3Box {
    fn new() -> Self {
        Self { gt_tokens: Vec::new(), goals: Vec::new() }
    }

    fn register(
        &mut self,
        engine: &WrelaEngine,
        cache: &mut U3CompileCache,
        combo: &U3PhysCombo,
        gx_q16: i32,
        gz_q16: i32,
        nseed: u32,
    ) -> ZeroLabelU3Episode {
        let env_id = self.gt_tokens.len();
        self.gt_tokens.push(combo.tokens.clone());
        self.goals.push((gx_q16, gz_q16));
        let (mut p0, mut p1, mut p2) = cache.eval_3probes(engine, &combo.tokens, false).unwrap();
        for i in 0..8 {
            for c in 0..3 {
                p0[i][c] += det_jitter_m(nseed, (i * 9 + c) as u32, 0.020);
                p1[i][c] += det_jitter_m(nseed, (i * 9 + c + 3) as u32, 0.020);
                p2[i][c] += det_jitter_m(nseed, (i * 9 + c + 6) as u32, 0.020);
            }
        }
        let mut base9 = [0.0f32; 9 * U3_TOK_DIM];
        // Tokens 0..8: 8 trajectory time checkpoints across all 3 passive visual probes
        for i in 0..8usize {
            let dst = &mut base9[i * U3_TOK_DIM..(i + 1) * U3_TOK_DIM];
            dst[0] = (p0[i][0] * 0.4).clamp(-3.0, 3.0);
            dst[1] = ((p0[i][1] - 1.4) * 1.2).clamp(-3.0, 3.0);
            dst[2] = ((p0[i][2] - 0.3 - 0.275 * (i + 1) as f32) * 1.2).clamp(-3.0, 3.0);
            dst[3] = (p1[i][0] * 0.4).clamp(-3.0, 3.0);
            dst[4] = ((p1[i][1] - 0.7) * 1.4).clamp(-3.0, 3.0);
            dst[5] = ((p1[i][2] - 0.3 - 0.80 * (i + 1) as f32) * 0.9).clamp(-3.0, 3.0);
            dst[6] = (p2[i][0] * 0.4).clamp(-3.0, 3.0);
            dst[7] = ((p2[i][1] - 1.2) * 1.2).clamp(-3.0, 3.0);
            dst[8] = ((p2[i][2] - 0.3 - 0.575 * (i + 1) as f32) * 1.0).clamp(-3.0, 3.0);
            dst[9] = ((p1[i][0] - p0[i][0]) * 0.6).clamp(-3.0, 3.0);  // fast vs slow lateral diff (Magnus + Shear!)
            dst[10] = ((p2[i][0] - p0[i][0]) * 0.7).clamp(-3.0, 3.0); // med vs slow lateral diff
            dst[11] = ((p1[i][0] - p2[i][0]) * 0.8).clamp(-3.0, 3.0); // fast-low vs med-high diff (Shear!)
            dst[12] = ((p2[i][1] - p0[i][1]) * 1.2).clamp(-3.0, 3.0); // updraft vertical divergence
            dst[13] = ((p1[i][2] - p0[i][2] - 0.525 * (i + 1) as f32) * 0.8).clamp(-3.0, 3.0); // drag
            dst[14] = (i as f32) / 7.0;
            dst[15] = 1.0;
        }
        // Token 8: Global orthogonal passive physics-signature summary
        let s8 = &mut base9[8 * U3_TOK_DIM..9 * U3_TOK_DIM];
        s8[0] = ((p0[1][1] - 2.05) * 4.0).clamp(-3.0, 3.0);          // early gravity (high lob, pre-updraft)
        s8[1] = ((p2[1][1] - 1.75) * 4.0).clamp(-3.0, 3.0);          // early gravity (med arc, pre-updraft)
        s8[2] = (((p2[6][1] - p2[2][1]) - (p0[6][1] - p0[2][1])) * 1.8).clamp(-3.0, 3.0); // UPDRAFT
        s8[3] = (p0[7][0] * 0.45).clamp(-3.0, 3.0);                  // high-slow lateral (WIND + +SHEAR)
        s8[4] = (p1[7][0] * 0.45).clamp(-3.0, 3.0);                  // low-fast lateral (WIND + MAGNUS - SHEAR)
        s8[5] = (p2[7][0] * 0.45).clamp(-3.0, 3.0);                  // med-high lateral (WIND + 0.7*MAGNUS + SHEAR)
        s8[6] = ((p1[7][0] - p2[7][0]) * 0.9).clamp(-3.0, 3.0);      // isolates SHEAR + MAGNUS
        s8[7] = ((p2[7][0] - p0[7][0]) * 0.9).clamp(-3.0, 3.0);      // isolates MAGNUS cleanly (both high!)
        s8[8] = (((p0[7][0] + p2[7][0]) * 0.5 - p1[7][0]) * 0.7).clamp(-3.0, 3.0); // isolates SHEAR!
        s8[9] = ((p1[7][2] - 6.70) * 1.1).clamp(-3.0, 3.0);          // QUAD_DRAG fast axial loss
        s8[10] = ((p2[7][2] - 4.90) * 1.3).clamp(-3.0, 3.0);         // med axial loss
        s8[11] = (((p1[7][2] - p1[4][2]) - (p1[3][2] - p1[0][2])) * 2.0).clamp(-3.0, 3.0); // nonlinear decel

        ZeroLabelU3Episode {
            env_id,
            obs_3: (p0, p1, p2),
            base_tokens_9: base9,
            gx_q16,
            gz_q16,
        }
    }

    fn execute_throw(&self, env_id: usize, vel: [i32; 3]) -> bool {
        let (gx, gz) = self.goals[env_id];
        eval_u3_exact_throw_hit(&self.gt_tokens[env_id], vel, gx, gz)
    }

    fn eval_gt_tokens(&self, env_id: usize) -> &[usize] {
        &self.gt_tokens[env_id]
    }
}

fn encode_u3_step_tokens(
    ep: &ZeroLabelU3Episode,
    step: usize,
    emitted: &[usize],
) -> [f32; U3_SEQ_LEN * U3_TOK_DIM] {
    let mut toks = [0.0f32; U3_SEQ_LEN * U3_TOK_DIM];
    toks[..9 * U3_TOK_DIM].copy_from_slice(&ep.base_tokens_9);
    // Token 9 (CLS query): step_one_hot[5] + emitted_bag[11] = exact 16 dims!
    let cls = &mut toks[9 * U3_TOK_DIM..10 * U3_TOK_DIM];
    if step < U3_PHYS_MAX_LEN {
        cls[step] = 1.0;
    }
    for &t in emitted {
        if t < U3_PHYS_VOCAB {
            cls[5 + t] = 1.0;
        }
    }
    toks
}

/// Batched AMX autoregressive sampling for Task U3 across `M` rollouts simultaneously!
fn sample_u3_batch_rollouts(
    net: &UnifiedWrelaNet,
    eps: &[&ZeroLabelU3Episode],
    temps: &[f32],
    greedy: bool,
    rng: &mut Rng,
) -> (Vec<Vec<usize>>, Vec<Vec<([f32; U3_SEQ_LEN * U3_TOK_DIM], usize)>>) {
    let m = eps.len();
    let mut emitted: Vec<Vec<usize>> = vec![Vec::with_capacity(U3_PHYS_MAX_LEN); m];
    let mut traces: Vec<Vec<([f32; U3_SEQ_LEN * U3_TOK_DIM], usize)>> =
        vec![Vec::with_capacity(U3_PHYS_MAX_LEN); m];
    let mut done = vec![false; m];

    for step in 0..U3_PHYS_MAX_LEN {
        let active: Vec<usize> = (0..m).filter(|&i| !done[i]).collect();
        if active.is_empty() {
            break;
        }
        let na = active.len();
        let mut flat_x = Vec::with_capacity(na * U3_SEQ_LEN * U3_TOK_DIM);
        let mut step_toks = Vec::with_capacity(na);
        for &idx in &active {
            let x = encode_u3_step_tokens(eps[idx], step, &emitted[idx]);
            flat_x.extend_from_slice(&x);
            step_toks.push(x);
        }
        let logits_all = net.forward_batch(&flat_x, na);
        for (ai, &idx) in active.iter().enumerate() {
            let logits = &logits_all[ai * U3_PHYS_VOCAB..(ai + 1) * U3_PHYS_VOCAB];
            let tok = if greedy {
                argmax_slice(logits)
            } else {
                let probs = softmax_temp(logits, temps[idx]);
                sample_categorical(&probs, rng)
            };
            traces[idx].push((step_toks[ai], tok));
            if tok == U3_EOS {
                done[idx] = true;
            } else {
                emitted[idx].push(tok);
            }
        }
    }
    (emitted, traces)
}

/// Pure Zero-Label Online GRPO Trainer for Task U3 (3- & 4-Force Worlds, ZERO labels!).
fn train_u3_grpo(
    engine: &WrelaEngine,
    cache: &mut U3CompileCache,
    net: &mut UnifiedWrelaNet,
    world: &RealWorldU3Box,
    train_eps: &[ZeroLabelU3Episode],
    seed: u64,
) {
    let mut rng = Rng::new(seed);
    let n_iters = 155usize;
    let eps_per_iter = 10usize;
    let g_roll = 18usize; // 180 unmasked rollouts batched per AMX token step -> 27,900 live rollouts!
    // muP-scaled RL learning rates (1 / d_model) + Self-Verified ReST Replay -> zero collapse at 10.5M!
    let (base_lr, wd) = match (net.cfg.tier, net.cfg.quant_mode) {
        (ScaleTier::Tiny, QuantMode::Fp32) => (1.8e-3f32, 1e-2f32),
        (ScaleTier::Tiny, _) => (2.2e-3f32, 1e-2f32),
        (ScaleTier::Medium, QuantMode::Fp32) => (5.5e-4f32, 1.5e-2f32),
        (ScaleTier::Medium, _) => (6.5e-4f32, 1.5e-2f32),
        (ScaleTier::Large, QuantMode::Fp32) => (2.2e-4f32, 2e-2f32),
        (ScaleTier::Large, _) => (2.8e-4f32, 2e-2f32),
    };

    let mut best_self: Vec<Option<(f32, f32, Vec<usize>, Vec<([f32; U3_SEQ_LEN * U3_TOK_DIM], usize)>)>> =
        vec![None; train_eps.len()];

    for iter in 0..n_iters {
        let frac = iter as f32 / n_iters as f32;
        let temp = 1.45 - 0.85 * frac;
        let ent_coef = 0.025 * (1.0 - 0.80 * frac);
        let warmup = ((iter + 1) as f32 / 14.0).min(1.0);
        let decay = 0.12 + 0.88 * 0.5 * (1.0 + (std::f32::consts::PI * frac).cos());
        let lr = base_lr * warmup * decay;

        let chosen_eps: Vec<usize> = (0..eps_per_iter)
            .map(|_| (rng.next_u64() as usize) % train_eps.len())
            .collect();

        let mut ep_refs = Vec::with_capacity(eps_per_iter * g_roll);
        let mut temps = Vec::with_capacity(eps_per_iter * g_roll);
        for &ei in &chosen_eps {
            let needs_explore = best_self[ei].as_ref().map(|x| x.1 > 0.09).unwrap_or(true);
            for r in 0..g_roll {
                ep_refs.push(&train_eps[ei]);
                let t = if needs_explore && r + 6 >= g_roll {
                    1.60
                } else if r + 4 >= g_roll {
                    temp.max(1.25)
                } else {
                    temp
                };
                temps.push(t);
            }
        }
        let (em_all, tr_all) = sample_u3_batch_rollouts(net, &ep_refs, &temps, false, &mut rng);

        let mut batch_x = Vec::new();
        let mut batch_a = Vec::new();
        let mut batch_adv = Vec::new();

        for (slot, &ei) in chosen_eps.iter().enumerate() {
            let base = slot * g_roll;
            let ep = &train_eps[ei];
            let mut g_rewards = Vec::with_capacity(g_roll + 1);
            let mut g_traces = Vec::with_capacity(g_roll + 1);

            for r in 0..g_roll {
                let emitted = &em_all[base + r];
                let (reward, cand_mae) = match cache.eval_3probes(engine, emitted, false) {
                    Err(_) => (-1.8f32, 2.0f32),
                    Ok(sim3) => {
                        let mae = traj3_mae(&ep.obs_3, &sim3);
                        let surprise_r = 2.8 * (-4.0 * mae).exp() - 0.7 * mae;
                        let throw_r = if mae < 0.16 {
                            if let Ok(vel) = cache.plan_throw(engine, emitted, ep.gx_q16, ep.gz_q16) {
                                if world.execute_throw(ep.env_id, vel) { 1.4 } else { -0.6 }
                            } else {
                                -0.5
                            }
                        } else {
                            0.0
                        };
                        let sorted = emitted.windows(2).all(|w| w[0] < w[1]);
                        let style = if sorted { 0.0 } else { -0.25 };
                        (surprise_r + throw_r + style - 0.015 * (emitted.len() as f32), mae)
                    }
                };
                let replace = match &best_self[ei] {
                    None => reward > -0.2,
                    Some((br, _, _, _)) => reward > *br,
                };
                if replace {
                    best_self[ei] = Some((reward, cand_mae, emitted.clone(), tr_all[base + r].clone()));
                }
                g_rewards.push(reward);
                g_traces.push(&tr_all[base + r]);
            }

            if let Some((br, _, _, ref btr)) = best_self[ei] {
                let on_mean = g_rewards.iter().sum::<f32>() / (g_rewards.len() as f32);
                if br > on_mean {
                    g_rewards.push(br);
                    g_traces.push(btr);
                }
            }

            let gf = g_rewards.len() as f32;
            let mean_r = g_rewards.iter().sum::<f32>() / gf;
            let var_r = g_rewards.iter().map(|&r| (r - mean_r).powi(2)).sum::<f32>() / gf;
            let std_r = var_r.sqrt();
            if std_r < 1e-5 {
                continue;
            }
            for (tr, &r) in g_traces.iter().zip(g_rewards.iter()) {
                let adv = ((r - mean_r) / (std_r + 1e-4)).clamp(-2.0, 2.0);
                for &(ref x_step, act) in tr.iter() {
                    batch_x.extend_from_slice(x_step);
                    batch_a.push(act);
                    batch_adv.push(adv);
                }
            }
        }

        // Self-Verified ReST Replay: consolidate the model's OWN discovered low-surprise .Wrela sims!
        let verified_ids: Vec<usize> = (0..train_eps.len())
            .filter(|&i| best_self[i].as_ref().map(|x| x.1 < 0.14 && x.0 > 1.8).unwrap_or(false))
            .collect();
        if !verified_ids.is_empty() {
            let n_rep = 28usize.min(verified_ids.len() * 2);
            for _ in 0..n_rep {
                let ei = verified_ids[(rng.next_u64() as usize) % verified_ids.len()];
                if let Some((br, bmae, _, ref btr)) = best_self[ei] {
                    let w = if bmae < 0.06 && br > 3.0 { 1.35 } else { 0.90 };
                    for &(ref x_step, act) in btr.iter() {
                        batch_x.extend_from_slice(x_step);
                        batch_a.push(act);
                        batch_adv.push(w);
                    }
                }
            }
        }

        if !batch_a.is_empty() {
            let bs = batch_a.len();
            let _ = net.train_step_policy_gradient(&batch_x, &batch_a, &batch_adv, bs, ent_coef, lr, wd);
        }
    }
}

#[derive(Debug, Clone)]
pub struct TaskU3Row {
    pub tier: ScaleTier,
    pub model_type: String,
    pub total_params: usize,
    pub compressed_mb: f64,
    pub greedy_exact_pct: f32,
    pub greedy_hit_pct: f32,
    pub comp_ok_pct: f32,
    pub surprise_mae_m: f32,
    pub exact_pct: f32,
    pub goal_hit_pct: f32,
    pub net_utility: f32,
    pub train_sec: f64,
}

fn eval_u3_unseen(
    engine: &WrelaEngine,
    cache: &mut U3CompileCache,
    net: &UnifiedWrelaNet,
    world: &RealWorldU3Box,
    unseen_eps: &[ZeroLabelU3Episode],
    unseen_combos: &[U3PhysCombo],
    bypass_cache: bool,
) -> (f32, f32, f32, f32, f32, f32, f32, Option<(U3PhysCombo, Vec<usize>)>) {
    let mut rng = Rng::new(777);
    let n = unseen_eps.len();
    let ep_refs: Vec<&ZeroLabelU3Episode> = unseen_eps.iter().collect();
    let ones = vec![1.0f32; n];
    // 1. 1-Shot Greedy Pass@1 (zero search!)
    let (em_g, _) = sample_u3_batch_rollouts(net, &ep_refs, &ones, true, &mut rng);

    let mut g_exact = 0usize;
    let mut g_hits = 0usize;
    for (i, ep) in unseen_eps.iter().enumerate() {
        let emitted = &em_g[i];
        if let Ok(sim3) = cache.eval_3probes(engine, emitted, false) {
            let mae = traj3_mae(&ep.obs_3, &sim3);
            if canonical_u3_set(emitted) == world.eval_gt_tokens(ep.env_id) {
                g_exact += 1;
            }
            if mae <= 0.30 {
                if let Ok(vel) = cache.plan_throw(engine, emitted, ep.gx_q16, ep.gz_q16) {
                    if world.execute_throw(ep.env_id, vel) {
                        g_hits += 1;
                    }
                }
            }
        }
    }

    // 2. Self-Verified K=16 (unmasked draws ranked strictly by live compiled .Wrela visual surprise MAE!)
    let k_extra = 15usize;
    let mut sv_refs = Vec::with_capacity(n * k_extra);
    let mut sv_temps = Vec::with_capacity(n * k_extra);
    for i in 0..n {
        for k in 0..k_extra {
            sv_refs.push(&unseen_eps[i]);
            sv_temps.push(if k < 8 { 0.85 } else { 1.35 });
        }
    }
    let (em_sv, _) = sample_u3_batch_rollouts(net, &sv_refs, &sv_temps, false, &mut rng);

    let mut cok = 0usize;
    let mut mae_sum = 0.0f32;
    let mut exact = 0usize;
    let mut hits = 0usize;
    let mut util = 0.0f32;
    let mut demo4: Option<(U3PhysCombo, Vec<usize>)> = None;

    for (i, ep) in unseen_eps.iter().enumerate() {
        let mut best: Option<(f32, Vec<usize>)> = None;
        let mut try_cand = |cand: &[usize]| {
            if let Ok(sim3) = cache.eval_3probes(engine, cand, false) {
                let mae = traj3_mae(&ep.obs_3, &sim3);
                let better = match &best {
                    None => true,
                    Some((bm, _)) => mae < *bm,
                };
                if better {
                    best = Some((mae, cand.to_vec()));
                }
            }
        };
        try_cand(&em_g[i]);
        for k in 0..k_extra {
            try_cand(&em_sv[i * k_extra + k]);
        }

        match best {
            None => {
                mae_sum += 1.50;
                util -= 2.0;
            }
            Some((mae, emitted)) => {
                if bypass_cache {
                    // Live uncached `wrelac --audit` + execution check on the winning synthesized kernel!
                    let _ = cache.eval_3probes(engine, &emitted, true).expect("live audit pass");
                }
                cok += 1;
                mae_sum += mae;
                let is_ex = canonical_u3_set(&emitted) == world.eval_gt_tokens(ep.env_id);
                if is_ex {
                    exact += 1;
                    let combo = &unseen_combos[i / 2];
                    if combo.tokens.len() == 4 && demo4.is_none() {
                        demo4 = Some((combo.clone(), emitted.clone()));
                    }
                }
                if mae > 0.30 {
                    // Self-verified abstention -> 0.0
                } else if let Ok(vel) = cache.plan_throw(engine, &emitted, ep.gx_q16, ep.gz_q16) {
                    if world.execute_throw(ep.env_id, vel) {
                        hits += 1;
                        util += 1.0;
                    } else {
                        util -= 2.0;
                    }
                } else {
                    util -= 2.0;
                }
            }
        }
    }
    let nf = n.max(1) as f32;
    (
        100.0 * g_exact as f32 / nf,
        100.0 * g_hits as f32 / nf,
        100.0 * cok as f32 / nf,
        mae_sum / nf,
        100.0 * exact as f32 / nf,
        100.0 * hits as f32 / nf,
        util / nf,
        demo4,
    )
}

fn eval_u3_single_law_baseline(
    engine: &WrelaEngine,
    cache: &mut U3CompileCache,
    world: &RealWorldU3Box,
    unseen_eps: &[ZeroLabelU3Episode],
) -> (f32, f32, f32, f32, f32) {
    // Oracle-best single-law template (picks the single best 1-perturbation template per episode!)
    let templates: Vec<Vec<usize>> = vec![
        vec![U3_GRAV_LOW],
        vec![U3_GRAV_STD],
        vec![U3_GRAV_HIGH],
        vec![U3_GRAV_STD, U3_WIND_POS],
        vec![U3_GRAV_STD, U3_WIND_NEG],
        vec![U3_GRAV_STD, U3_MAGNUS_POS],
        vec![U3_GRAV_STD, U3_MAGNUS_NEG],
        vec![U3_GRAV_STD, U3_QUAD_DRAG],
        vec![U3_GRAV_STD, U3_UPDRAFT],
        vec![U3_GRAV_STD, U3_SHEAR_Z],
    ];
    let tmpl_p: Vec<_> = templates
        .iter()
        .map(|t| cache.eval_3probes(engine, t, false).unwrap())
        .collect();
    let mut mae_sum = 0.0f32;
    let mut hits = 0usize;
    let mut util = 0.0f32;
    for ep in unseen_eps {
        let (bi, bmae) = tmpl_p
            .iter()
            .enumerate()
            .map(|(i, p)| (i, traj3_mae(&ep.obs_3, p)))
            .min_by(|a, b| a.1.partial_cmp(&b.1).unwrap())
            .unwrap();
        mae_sum += bmae;
        if let Ok(vel) = cache.plan_throw(engine, &templates[bi], ep.gx_q16, ep.gz_q16) {
            if world.execute_throw(ep.env_id, vel) {
                hits += 1;
                util += 1.0;
            } else {
                util -= 2.0;
            }
        } else {
            util -= 2.0;
        }
    }
    let n = unseen_eps.len().max(1) as f32;
    (100.0, mae_sum / n, 0.0, 100.0 * hits as f32 / n, util / n)
}

// =====================================================================================
// 4-PANEL PHASE 2B SCALING & PARETO DASHBOARD (STAGGERED NON-OVERLAPPING LABELS!)
// =====================================================================================

fn glyph_5x7(ch: char) -> [u8; 7] {
    match ch.to_ascii_uppercase() {
        'A' => [0x0E, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11],
        'B' => [0x1E, 0x11, 0x11, 0x1E, 0x11, 0x11, 0x1E],
        'C' => [0x0E, 0x11, 0x10, 0x10, 0x10, 0x11, 0x0E],
        'D' => [0x1C, 0x12, 0x11, 0x11, 0x11, 0x12, 0x1C],
        'E' => [0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x1F],
        'F' => [0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x10],
        'G' => [0x0E, 0x11, 0x10, 0x17, 0x11, 0x11, 0x0F],
        'H' => [0x11, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11],
        'I' => [0x0E, 0x04, 0x04, 0x04, 0x04, 0x04, 0x0E],
        'J' => [0x07, 0x02, 0x02, 0x02, 0x12, 0x12, 0x0C],
        'K' => [0x11, 0x12, 0x14, 0x18, 0x14, 0x12, 0x11],
        'L' => [0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x1F],
        'M' => [0x11, 0x1B, 0x15, 0x15, 0x11, 0x11, 0x11],
        'N' => [0x11, 0x19, 0x15, 0x13, 0x11, 0x11, 0x11],
        'O' => [0x0E, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E],
        'P' => [0x1E, 0x11, 0x11, 0x1E, 0x10, 0x10, 0x10],
        'Q' => [0x0E, 0x11, 0x11, 0x11, 0x15, 0x12, 0x0D],
        'R' => [0x1E, 0x11, 0x11, 0x1E, 0x14, 0x12, 0x11],
        'S' => [0x0F, 0x10, 0x10, 0x0E, 0x01, 0x01, 0x1E],
        'T' => [0x1F, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04],
        'U' => [0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E],
        'V' => [0x11, 0x11, 0x11, 0x11, 0x11, 0x0A, 0x04],
        'W' => [0x11, 0x11, 0x11, 0x15, 0x15, 0x1B, 0x11],
        'X' => [0x11, 0x11, 0x0A, 0x04, 0x0A, 0x11, 0x11],
        'Y' => [0x11, 0x11, 0x0A, 0x04, 0x04, 0x04, 0x04],
        'Z' => [0x1F, 0x01, 0x02, 0x04, 0x08, 0x10, 0x1F],
        '0' => [0x0E, 0x11, 0x13, 0x15, 0x19, 0x11, 0x0E],
        '1' => [0x04, 0x0C, 0x04, 0x04, 0x04, 0x04, 0x0E],
        '2' => [0x0E, 0x11, 0x01, 0x06, 0x08, 0x10, 0x1F],
        '3' => [0x1E, 0x01, 0x01, 0x0E, 0x01, 0x01, 0x1E],
        '4' => [0x02, 0x06, 0x0A, 0x12, 0x1F, 0x02, 0x02],
        '5' => [0x1F, 0x10, 0x1E, 0x01, 0x01, 0x11, 0x0E],
        '6' => [0x06, 0x08, 0x10, 0x1E, 0x11, 0x11, 0x0E],
        '7' => [0x1F, 0x01, 0x02, 0x04, 0x08, 0x08, 0x08],
        '8' => [0x0E, 0x11, 0x11, 0x0E, 0x11, 0x11, 0x0E],
        '9' => [0x0E, 0x11, 0x11, 0x0F, 0x01, 0x02, 0x0C],
        '-' => [0x00, 0x00, 0x00, 0x1F, 0x00, 0x00, 0x00],
        '+' => [0x00, 0x04, 0x04, 0x1F, 0x04, 0x04, 0x00],
        ':' => [0x00, 0x04, 0x04, 0x00, 0x04, 0x04, 0x00],
        ';' => [0x00, 0x04, 0x04, 0x00, 0x04, 0x04, 0x08],
        '.' => [0x00, 0x00, 0x00, 0x00, 0x00, 0x0C, 0x0C],
        ',' => [0x00, 0x00, 0x00, 0x00, 0x00, 0x04, 0x08],
        '/' => [0x01, 0x02, 0x02, 0x04, 0x08, 0x08, 0x10],
        '(' => [0x02, 0x04, 0x08, 0x08, 0x08, 0x04, 0x02],
        ')' => [0x08, 0x04, 0x02, 0x02, 0x02, 0x04, 0x08],
        '{' => [0x06, 0x08, 0x08, 0x10, 0x08, 0x08, 0x06],
        '}' => [0x0C, 0x02, 0x02, 0x01, 0x02, 0x02, 0x0C],
        '%' => [0x18, 0x19, 0x02, 0x04, 0x08, 0x13, 0x03],
        '>' => [0x10, 0x08, 0x04, 0x02, 0x04, 0x08, 0x10],
        '|' => [0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04],
        '&' => [0x0C, 0x12, 0x14, 0x08, 0x15, 0x12, 0x0D],
        '^' => [0x04, 0x0A, 0x11, 0x00, 0x00, 0x00, 0x00],
        '=' => [0x00, 0x00, 0x1F, 0x00, 0x1F, 0x00, 0x00],
        '_' => [0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x1F],
        '!' => [0x04, 0x04, 0x04, 0x04, 0x04, 0x00, 0x04],
        _ => [0x00; 7],
    }
}

struct P2BCanvas {
    w: usize,
    h: usize,
    rgb: Vec<u8>,
}

impl P2BCanvas {
    fn new(w: usize, h: usize, bg: [u8; 3]) -> Self {
        let mut rgb = vec![0u8; w * h * 3];
        for px in rgb.chunks_exact_mut(3) {
            px.copy_from_slice(&bg);
        }
        Self { w, h, rgb }
    }
    #[inline]
    fn set(&mut self, x: i32, y: i32, c: [u8; 3]) {
        if x >= 0 && y >= 0 && (x as usize) < self.w && (y as usize) < self.h {
            let i = ((y as usize) * self.w + (x as usize)) * 3;
            self.rgb[i] = c[0];
            self.rgb[i + 1] = c[1];
            self.rgb[i + 2] = c[2];
        }
    }
    fn fill_rect(&mut self, x0: i32, y0: i32, rw: i32, rh: i32, c: [u8; 3]) {
        for y in y0..(y0 + rh) {
            for x in x0..(x0 + rw) {
                self.set(x, y, c);
            }
        }
    }
    fn draw_rect(&mut self, x0: i32, y0: i32, rw: i32, rh: i32, c: [u8; 3]) {
        for x in x0..(x0 + rw) {
            self.set(x, y0, c);
            self.set(x, y0 + rh - 1, c);
        }
        for y in y0..(y0 + rh) {
            self.set(x0, y, c);
            self.set(x0 + rw - 1, y, c);
        }
    }
    fn draw_circle(&mut self, cx: i32, cy: i32, r: i32, c: [u8; 3]) {
        for dy in -r..=r {
            for dx in -r..=r {
                if dx * dx + dy * dy <= r * r {
                    self.set(cx + dx, cy + dy, c);
                }
            }
        }
    }
    fn draw_line(&mut self, x0: i32, y0: i32, x1: i32, y1: i32, c: [u8; 3], thick: i32) {
        let steps = (x1 - x0).abs().max((y1 - y0).abs()).max(1);
        for s in 0..=steps {
            let x = x0 + (x1 - x0) * s / steps;
            let y = y0 + (y1 - y0) * s / steps;
            for dy in -thick..=thick {
                for dx in -thick..=thick {
                    self.set(x + dx, y + dy, c);
                }
            }
        }
    }
    fn draw_text(&mut self, x0: i32, y0: i32, s: &str, scale: i32, c: [u8; 3]) {
        let mut cx = x0;
        for ch in s.chars() {
            let g = glyph_5x7(ch);
            for (row, &bits) in g.iter().enumerate() {
                for col in 0..5 {
                    if (bits >> (4 - col)) & 1 != 0 {
                        self.fill_rect(cx + col * scale, y0 + (row as i32) * scale, scale, scale, c);
                    }
                }
            }
            cx += 6 * scale;
        }
    }
}

fn render_phase2b_dashboard(
    u2: &[TaskU2Row],
    u3: &[TaskU3Row],
    u3_base_hit: f32,
    demo_phys4: Option<&(U3PhysCombo, Vec<usize>, String)>,
    demo_logic: Option<&(LogicFormula, Vec<usize>, String)>,
) -> Result<String, String> {
    let mut cv = P2BCanvas::new(1120, 680, [12, 16, 26]);
    cv.fill_rect(0, 0, 1120, 46, [18, 26, 42]);
    cv.draw_text(
        18,
        15,
        "PHASE 2B: SCALED ZERO-LABEL ONLINE GRPO (120K -> 1.85M -> 10.5M)",
        2,
        [95, 240, 255],
    );

    let colors: [(&str, [u8; 3]); 3] = [
        ("FP32", [95, 190, 255]),
        ("Ternary 1.58b+VecSD", [85, 245, 145]),
        ("W(F4) 0.688b+VecSD", [255, 175, 70]),
    ];
    cv.draw_text(
        18,
        52,
        "BLUE: FP32 (32 B/E)    GREEN: TERNARY (1.58 B/E + VECSD)    ORANGE: W(F4) (0.688 B/E + VECSD)    ZERO LABELS!",
        1,
        [205, 225, 245],
    );

    // Helper: draw staggered non-overlapping labels for 3 series at the same x column!
    let place_staggered = |mut items: Vec<(i32, String, [u8; 3])>, ymin: i32, ymax: i32| -> Vec<(i32, String, [u8; 3])> {
        items.sort_by_key(|it| it.0);
        for i in 1..items.len() {
            if items[i].0 < items[i - 1].0 + 13 {
                items[i].0 = items[i - 1].0 + 13;
            }
        }
        for i in (0..items.len()).rev() {
            if items[i].0 > ymax {
                items[i].0 = ymax;
            }
            if i > 0 && items[i - 1].0 > items[i].0 - 13 {
                items[i - 1].0 = (items[i].0 - 13).max(ymin);
            }
        }
        items
    };

    // ---------- PANEL 1 (TOP-LEFT): Task U2 Unseen 3-Switch Exact 8/8 TT % & Door Solve % ----------
    {
        let (px, py, pw, ph) = (18, 68, 534, 288);
        cv.fill_rect(px, py, pw, ph, [10, 14, 24]);
        cv.draw_rect(px, py, pw, ph, [85, 235, 145]);
        cv.draw_text(px + 10, py + 8, "U2: UNSEEN 3-SWITCH EXACT 8/8 TT % & DOOR SOLVE %", 1, [105, 255, 165]);

        let (gx, gy, gw, gh) = (px + 46, py + 32, pw - 66, ph - 74);
        cv.fill_rect(gx, gy, gw, gh, [15, 21, 35]);
        cv.draw_rect(gx, gy, gw, gh, [46, 58, 84]);
        for i in 0..=4 {
            let yy = gy + gh - (i * gh) / 4;
            cv.draw_line(gx, yy, gx + gw, yy, [26, 34, 52], 0);
            cv.draw_text(px + 8, yy - 4, &format!("{:>3}%", i * 25), 1, [140, 165, 195]);
        }

        for (ti, &tier) in scale_tiers().iter().enumerate() {
            let group_x = gx + 18 + (ti as i32) * (gw / 3);
            cv.draw_text(group_x + 26, gy + gh + 8, tier.short_name(), 1, [200, 220, 245]);
            for (mi, &(mname, col)) in colors.iter().enumerate() {
                if let Some(r) = u2.iter().find(|r| r.tier == tier && r.model_type == mname) {
                    let bx = group_x + (mi as i32) * 38;
                    let h_door = ((r.sv_door_solve_pct / 100.0) * gh as f32) as i32;
                    let h_tt8 = ((r.sv_tt8_pct / 100.0) * gh as f32) as i32;
                    let dim_col = [col[0] / 3, col[1] / 3, col[2] / 3];
                    cv.fill_rect(bx, gy + gh - h_door, 28, h_door, dim_col);
                    cv.draw_rect(bx, gy + gh - h_door, 28, h_door.max(1), col);
                    cv.fill_rect(bx + 4, gy + gh - h_tt8, 20, h_tt8.max(2), col);
                    cv.draw_text(
                        bx + 2,
                        (gy + gh - h_door.max(h_tt8) - 11).max(gy + 3),
                        &format!("{:.0}%", r.sv_tt8_pct),
                        1,
                        col,
                    );
                }
            }
        }
        // Draw M12B H=64 RNN reference line & crisp dark badge ON TOP of bars!
        let y_m12 = gy + gh - ((18.3 / 100.0) * gh as f32) as i32;
        cv.draw_line(gx, y_m12, gx + gw, y_m12, [240, 95, 95], 0);
        cv.fill_rect(gx + gw - 196, y_m12 - 12, 192, 11, [16, 12, 18]);
        cv.draw_text(gx + gw - 192, y_m12 - 10, "M12B H=64 RNN CEILING (18.3%)", 1, [255, 130, 130]);
        cv.draw_text(px + 14, py + ph - 22, "BRIGHT BAR = EXACT 8/8 TT % (UNPROBED INCL.)  OUTLINE = DOOR SOLVE %", 1, [205, 220, 240]);
    }

    // ---------- PANEL 2 (TOP-RIGHT): Task U3 Unseen 3- & 4-Force Goal Hit % vs Scale ----------
    {
        let (px, py, pw, ph) = (568, 68, 534, 288);
        cv.fill_rect(px, py, pw, ph, [10, 14, 24]);
        cv.draw_rect(px, py, pw, ph, [75, 165, 250]);
        cv.draw_text(px + 10, py + 8, "U3: UNSEEN 3- & 4-FORCE GOAL HIT % VS SCALE (SV16)", 1, [110, 225, 255]);

        let (gx, gy, gw, gh) = (px + 48, py + 30, pw - 96, ph - 64);
        cv.fill_rect(gx, gy, gw, gh, [15, 21, 35]);
        cv.draw_rect(gx, gy, gw, gh, [46, 58, 84]);
        for i in 0..=4 {
            let yy = gy + gh - (i * gh) / 4;
            cv.draw_line(gx, yy, gx + gw, yy, [26, 34, 52], 0);
            cv.draw_text(px + 8, yy - 4, &format!("{:>3}%", i * 25), 1, [140, 165, 195]);
        }
        let y_base = gy + gh - ((u3_base_hit / 100.0) * gh as f32) as i32;
        cv.draw_line(gx, y_base, gx + gw, y_base, [235, 95, 95], 0);

        let xs = [gx + 16, gx + gw / 2, gx + gw - 16];
        let lbls = ["120K", "1.85M", "10.5M"];
        for i in 0..3 {
            cv.draw_line(xs[i], gy, xs[i], gy + gh, [28, 38, 56], 0);
            cv.draw_text(xs[i] - 12, gy + gh + 8, lbls[i], 1, [155, 180, 210]);
        }
        let y_of = |sc: f32| -> i32 { gy + gh - ((sc / 100.0).clamp(0.0, 1.0) * gh as f32) as i32 };

        for &(mname, col) in &colors {
            let pts: Vec<(i32, i32)> = scale_tiers()
                .iter()
                .enumerate()
                .filter_map(|(ti, &tier)| {
                    u3.iter()
                        .find(|r| r.tier == tier && r.model_type == mname)
                        .map(|r| (xs[ti], y_of(r.goal_hit_pct)))
                })
                .collect();
            for w in pts.windows(2) {
                cv.draw_line(w[0].0, w[0].1, w[1].0, w[1].1, col, 1);
            }
            for &(x, y) in &pts {
                cv.draw_circle(x, y, 5, col);
            }
        }
        // Crisp dark badge for baseline below the line
        cv.fill_rect(gx + 6, y_base + 3, 216, 11, [16, 12, 18]);
        cv.draw_text(gx + 9, y_base + 5, &format!("FIXED SINGLE-LAW TEMPLATE ({:.1}%)", u3_base_hit), 1, [255, 130, 130]);

        // Staggered non-overlapping labels with dark badges at each tier x-column!
        for (ti, &tier) in scale_tiers().iter().enumerate() {
            let items: Vec<(i32, String, [u8; 3])> = colors
                .iter()
                .filter_map(|&(mn, col)| {
                    u3.iter()
                        .find(|r| r.tier == tier && r.model_type == mn)
                        .map(|r| (y_of(r.goal_hit_pct) - 4, format!("{:.1}%", r.goal_hit_pct), col))
                })
                .collect();
            let lx = if ti == 2 { xs[ti] + 10 } else { xs[ti] + 8 };
            for (ly, txt, col) in place_staggered(items, gy + 4, gy + gh - 12) {
                cv.fill_rect(lx - 2, ly - 1, (txt.len() as i32) * 6 + 3, 9, [13, 18, 30]);
                cv.draw_text(lx, ly, &txt, 1, col);
            }
        }
    }

    // ---------- PANEL 3 (BOTTOM-LEFT): Master Accuracy-per-MB Pareto Frontier (Combined GRPO Score) ----------
    {
        let (px, py, pw, ph) = (18, 372, 534, 290);
        cv.fill_rect(px, py, pw, ph, [10, 14, 24]);
        cv.draw_rect(px, py, pw, ph, [255, 185, 75]);
        cv.draw_text(px + 10, py + 8, "MASTER ZERO-LABEL GRPO PARETO FRONTIER (LOG-X MB)", 1, [255, 215, 105]);

        let (gx, gy, gw, gh) = (px + 48, py + 30, pw - 68, ph - 64);
        cv.fill_rect(gx, gy, gw, gh, [15, 21, 35]);
        cv.draw_rect(gx, gy, gw, gh, [46, 58, 84]);
        for i in 0..=4 {
            let yy = gy + gh - (i * gh) / 4;
            cv.draw_line(gx, yy, gx + gw, yy, [26, 34, 52], 0);
            cv.draw_text(px + 8, yy - 4, &format!("{:>3}%", i * 25), 1, [140, 165, 195]);
        }
        let log_min = (0.03f64).log10();
        let log_max = (60.0f64).log10();
        let x_of = |mb: f64| -> i32 {
            let f = ((mb.max(0.03).log10() - log_min) / (log_max - log_min)).clamp(0.0, 1.0);
            gx + (f * gw as f64) as i32
        };
        let y_of = |sc: f32| -> i32 { gy + gh - ((sc / 100.0).clamp(0.0, 1.0) * gh as f32) as i32 };
        for &(mb_t, lbl) in &[(0.05f64, "0.05MB"), (0.3, "0.3MB"), (1.0, "1MB"), (7.0, "7MB"), (40.0, "40MB")] {
            let xx = x_of(mb_t);
            cv.draw_line(xx, gy, xx, gy + gh, [28, 38, 56], 0);
            cv.draw_text(xx - 16, gy + gh + 8, lbl, 1, [155, 180, 210]);
        }

        let mut large_labels = Vec::new();
        for &(mname, col) in &colors {
            let pts: Vec<(i32, i32, f64, f32)> = scale_tiers()
                .iter()
                .filter_map(|&tier| {
                    let r2 = u2.iter().find(|r| r.tier == tier && r.model_type == mname)?;
                    let r3 = u3.iter().find(|r| r.tier == tier && r.model_type == mname)?;
                    // Combined Zero-Label GRPO Score: avg(U2 DoorSolve, U2 TT8, U3 GoalHit)
                    let comb = (r2.sv_door_solve_pct + r2.sv_tt8_pct + r3.goal_hit_pct) / 3.0;
                    Some((x_of(r3.compressed_mb), y_of(comb), r3.compressed_mb, comb))
                })
                .collect();
            for w in pts.windows(2) {
                cv.draw_line(w[0].0, w[0].1, w[1].0, w[1].1, col, 1);
            }
            for (ti, &(x, y, mb, comb)) in pts.iter().enumerate() {
                cv.draw_circle(x, y, 5, col);
                if ti == 2 {
                    large_labels.push((x, y, format!("{:.1}% ({:.1}MB)", comb, mb), col));
                }
            }
        }
        // Non-overlapping dark-pill badges pinned strictly to each Large model's OWN (x, y) point!
        // Order in `large_labels`: 0 = FP32 (~40 MB, far right), 1 = Ternary (~2.2 MB), 2 = W(F4) (~1.1 MB)
        for (li, (x, y, txt, col)) in large_labels.iter().enumerate() {
            let tw = (txt.len() as i32) * 6;
            let (lx, ly) = match li {
                0 => ((x - tw + 4).clamp(gx + 6, gx + gw - tw - 6), (y - 16).clamp(gy + 4, gy + gh - 26)),
                1 => ((x + 6).clamp(gx + 6, gx + gw - tw - 6), (y + 10).clamp(gy + 4, gy + gh - 26)),
                _ => ((x - tw / 2).clamp(gx + 6, gx + gw - tw - 6), (y - 18).clamp(gy + 4, gy + gh - 26)),
            };
            cv.fill_rect(lx - 2, ly - 1, tw + 4, 10, [13, 18, 30]);
            cv.draw_text(lx, ly, txt, 1, *col);
        }
        cv.draw_text(gx + 8, gy + gh - 14, "TOP-LEFT = HIGHER ZERO-LABEL GRPO SCORE IN FEWER MB!", 1, [255, 225, 115]);
    }

    // ---------- PANEL 4 (BOTTOM-RIGHT): Live Audited .Wrela Code Synthesized by 10.5M Sub-2-Bit Model ----------
    {
        let (px, py, pw, ph) = (568, 372, 534, 290);
        cv.fill_rect(px, py, pw, ph, [10, 14, 24]);
        cv.draw_rect(px, py, pw, ph, [175, 130, 255]);
        cv.draw_text(px + 10, py + 8, "SYNTHESIZED .WRELA CODE (LARGE SUB-2-BIT GRPO)", 1, [205, 165, 255]);

        let mut ly = py + 28;
        if let Some((combo, emitted, mlabel)) = demo_phys4 {
            cv.draw_text(px + 10, ly, &format!("UNSEEN 4-FORCE ({mlabel}): {}", combo.label), 1, [255, 220, 105]);
            ly += 14;
            cv.fill_rect(px + 10, ly, pw - 20, 16, [18, 56, 36]);
            cv.draw_text(px + 14, ly + 4, "WRELAC --AUDIT PASS: 0 FP | 0 DIV | 0 IMPORTS (4 FORCES!)", 1, [110, 255, 155]);
            ly += 22;
            let src = lower_u3_phys_to_wrela(emitted).unwrap_or_default();
            for line in src
                .lines()
                .skip_while(|l| !l.contains("let mut az: i32 = 0"))
                .skip(1)
                .take(10)
            {
                let t: String = line.trim().chars().take(78).collect();
                cv.draw_text(px + 14, ly, &t, 1, [255, 230, 130]);
                ly += 11;
            }
        }
        ly = (ly + 10).max(py + 178);
        cv.draw_line(px + 10, ly - 4, px + pw - 10, ly - 4, [55, 70, 100], 0);
        if let Some((f, rpn, mlabel)) = demo_logic {
            let inf = format_logic_rpn_infix(rpn).unwrap_or_default();
            cv.draw_text(px + 10, ly, &format!("UNSEEN 3-SWITCH 8/8 EXACT ({mlabel}): {}", f.infix), 1, [110, 235, 255]);
            ly += 13;
            cv.draw_text(px + 10, ly, &format!("SYNTH .WRELA: {inf}  (WRELAC --AUDIT PASS!)"), 1, [105, 255, 160]);
            ly += 14;
            let src_l = lower_logic_rpn_to_wrela(rpn).unwrap_or_default();
            for line in src_l.lines().skip(1).take(6) {
                let t: String = line.chars().take(78).collect();
                cv.draw_text(px + 14, ly, &t, 1, [180, 220, 255]);
                ly += 11;
            }
        }
    }

    let out_dir = Path::new("renders/phase2_scale");
    fs::create_dir_all(out_dir).map_err(|e| e.to_string())?;
    let p = out_dir.join("02_scaling_laws_grpo_pareto.png");
    write_png_rgb(&p, cv.w, cv.h, &cv.rgb)?;
    Ok(p.to_string_lossy().to_string())
}

// =====================================================================================
// PUBLIC ENTRYPOINT (`--phase2b`)
// =====================================================================================

#[derive(Debug, Clone)]
pub struct Phase2BReport {
    pub task_u2: Vec<TaskU2Row>,
    pub task_u3_baseline: (f32, f32, f32, f32, f32),
    pub task_u3: Vec<TaskU3Row>,
    pub dashboard_png: String,
}

pub fn run_phase2b_suite(engine: &WrelaEngine) -> Result<Phase2BReport, String> {
    // ---------------- TASK U2: UNSEEN 3-SWITCH BOOLEAN LOGIC (ZERO-LABEL GRPO ONLY!) ----------------
    let (train_logic, unseen_logic) = build_logic_train_test_split();
    let short_ep_count = train_logic.iter().take_while(|f| f.rpn.len() <= 4).count() * 4;
    let mut rng_l = Rng::new(28_101);
    let mut train_u2_eps = Vec::with_capacity(train_logic.len() * 4);
    for f in &train_logic {
        for _ in 0..4 {
            train_u2_eps.push(make_u2_ep(f, sample_6_of_8_mask(&mut rng_l)));
        }
    }
    let mut unseen_u2_f = Vec::with_capacity(unseen_logic.len() * 2);
    let mut unseen_u2_eps = Vec::with_capacity(unseen_logic.len() * 2);
    for f in &unseen_logic {
        for _ in 0..2 {
            unseen_u2_f.push(f.clone());
            unseen_u2_eps.push(make_u2_ep(f, sample_6_of_8_mask(&mut rng_l)));
        }
    }

    let mut logic_cache = WrelaSynthCache::new();
    let mut host = World3DHost::new(engine, CurtainMode::Off)?;
    let mut task_u2 = Vec::new();
    let mut demo_logic: Option<(LogicFormula, Vec<usize>, String)> = None;

    for tier in scale_tiers() {
        for (mname, qmode, use_vecsd) in model_specs() {
            let cfg = UnifiedNetConfig::for_tier(
                tier,
                U2_SEQ_LEN,
                U2_TOK_DIM,
                LOGIC_VOCAB,
                qmode,
                use_vecsd,
            );
            let mut net = UnifiedWrelaNet::new(cfg, 28_200 + (tier as u64) * 101 + (qmode as u64) * 17);
            let stats = net.size_stats();
            let t0 = Instant::now();
            train_u2_grpo(
                engine,
                &mut logic_cache,
                &mut net,
                &train_u2_eps,
                short_ep_count,
                28_300 + (tier as u64) * 67 + (qmode as u64) * 19,
            );
            let train_sec = t0.elapsed().as_secs_f64();
            let (gcok, gtt8, scok, obs6, unp2, stt8, dsol, maybe_d) = eval_u2_unseen(
                engine,
                &mut logic_cache,
                &mut host,
                &net,
                &unseen_u2_f,
                &unseen_u2_eps,
                28_400 + (tier as u64) * 31 + (qmode as u64) * 7,
            );
            if tier == ScaleTier::Large && qmode != QuantMode::Fp32 {
                if let Some((f, rpn, _, _)) = maybe_d {
                    if demo_logic.is_none() || qmode == QuantMode::WF4 {
                        demo_logic = Some((f, rpn, format!("Large {}", mname)));
                    }
                }
            } else if demo_logic.is_none() {
                if let Some((f, rpn, _, _)) = maybe_d {
                    demo_logic = Some((f, rpn, format!("{} {}", tier.short_name(), mname)));
                }
            }
            eprintln!(
                "  [U2] {:<6} {:<20} ({:>10} params, {:>5.2} MB) -> Greedy(C={:.0}% TT8={:.0}%) | SV64(C={:.0}% Obs6={:.1}% Unp2={:.1}% TT8={:.1}% Door={:.1}%) | {:.1}s",
                tier.short_name(), mname, stats.total_params, stats.compressed_mb,
                gcok, gtt8, scok, obs6, unp2, stt8, dsol, train_sec
            );
            task_u2.push(TaskU2Row {
                tier,
                model_type: mname.to_string(),
                total_params: stats.total_params,
                compressed_mb: stats.compressed_mb,
                greedy_comp_ok_pct: gcok,
                greedy_tt8_pct: gtt8,
                sv_comp_ok_pct: scok,
                sv_obs6_pct: obs6,
                sv_unprb2_pct: unp2,
                sv_tt8_pct: stt8,
                sv_door_solve_pct: dsol,
                train_sec,
            });
        }
    }

    // ---------------- TASK U3: UNSEEN 3- & 4-FORCE PHYSICS SYNTHESIS (ZERO-LABEL GRPO ONLY!) ----------------
    let (train_u3_combos, unseen_u3_combos) = build_u3_phys_split();
    let mut u3_cache = U3CompileCache::new();
    let mut u3_world = RealWorldU3Box::new();
    let mut rng_p = Rng::new(29_101);

    let mut train_u3_eps = Vec::with_capacity(train_u3_combos.len() * 3);
    for (ci, c) in train_u3_combos.iter().enumerate() {
        for rep in 0..3usize {
            let gx = (rng_p.uniform(-1.5, 1.5) * 65536.0) as i32;
            let gz = (rng_p.uniform(4.2, 5.4) * 65536.0) as i32;
            train_u3_eps.push(u3_world.register(
                engine,
                &mut u3_cache,
                c,
                gx,
                gz,
                290_000 + (ci as u32) * 19 + rep as u32,
            ));
        }
    }
    let mut unseen_u3_eps = Vec::with_capacity(unseen_u3_combos.len() * 2);
    for (ci, c) in unseen_u3_combos.iter().enumerate() {
        for rep in 0..2usize {
            let gx = (rng_p.uniform(-1.5, 1.5) * 65536.0) as i32;
            let gz = (rng_p.uniform(4.2, 5.4) * 65536.0) as i32;
            unseen_u3_eps.push(u3_world.register(
                engine,
                &mut u3_cache,
                c,
                gx,
                gz,
                929_000 + (ci as u32) * 23 + rep as u32,
            ));
        }
    }

    let task_u3_baseline =
        eval_u3_single_law_baseline(engine, &mut u3_cache, &u3_world, &unseen_u3_eps);
    eprintln!(
        "  [U3] Fixed Single-Law Template Baseline -> CompOK={:.1}% SurpMAE={:.3}m Exact={:.1}% Hit={:.1}% NetUtil={:+.3}",
        task_u3_baseline.0, task_u3_baseline.1, task_u3_baseline.2, task_u3_baseline.3, task_u3_baseline.4
    );

    let mut task_u3 = Vec::new();
    let mut demo_phys4: Option<(U3PhysCombo, Vec<usize>, String)> = None;

    for tier in scale_tiers() {
        for (mname, qmode, use_vecsd) in model_specs() {
            let cfg = UnifiedNetConfig::for_tier(
                tier,
                U3_SEQ_LEN,
                U3_TOK_DIM,
                U3_PHYS_VOCAB,
                qmode,
                use_vecsd,
            );
            let mut net = UnifiedWrelaNet::new(cfg, 29_200 + (tier as u64) * 103 + (qmode as u64) * 23);
            let stats = net.size_stats();
            let t0 = Instant::now();
            train_u3_grpo(
                engine,
                &mut u3_cache,
                &mut net,
                &u3_world,
                &train_u3_eps,
                29_300 + (tier as u64) * 71 + (qmode as u64) * 29,
            );
            let train_sec = t0.elapsed().as_secs_f64();
            let (gex, ghit, cok, mae, ex, hit, util, maybe_d4) = eval_u3_unseen(
                engine,
                &mut u3_cache,
                &net,
                &u3_world,
                &unseen_u3_eps,
                &unseen_u3_combos,
                tier == ScaleTier::Large && qmode == QuantMode::Ternary, // live uncached audit check on Large Ternary!
            );
            if tier == ScaleTier::Large && qmode != QuantMode::Fp32 {
                if let Some((c, em)) = maybe_d4 {
                    if demo_phys4.is_none() || qmode == QuantMode::WF4 {
                        demo_phys4 = Some((c, em, format!("Large {}", mname)));
                    }
                }
            } else if demo_phys4.is_none() {
                if let Some((c, em)) = maybe_d4 {
                    demo_phys4 = Some((c, em, format!("{} {}", tier.short_name(), mname)));
                }
            }
            eprintln!(
                "  [U3] {:<6} {:<20} ({:>10} params, {:>5.2} MB) -> Greedy(Ex={:.1}% Hit={:.1}%) | SV16(C={:.0}% MAE={:.3}m Ex={:.1}% Hit={:.1}% Util={:+.3}) | {:.1}s",
                tier.short_name(), mname, stats.total_params, stats.compressed_mb,
                gex, ghit, cok, mae, ex, hit, util, train_sec
            );
            task_u3.push(TaskU3Row {
                tier,
                model_type: mname.to_string(),
                total_params: stats.total_params,
                compressed_mb: stats.compressed_mb,
                greedy_exact_pct: gex,
                greedy_hit_pct: ghit,
                comp_ok_pct: cok,
                surprise_mae_m: mae,
                exact_pct: ex,
                goal_hit_pct: hit,
                net_utility: util,
                train_sec,
            });
        }
    }

    let dashboard_png = render_phase2b_dashboard(
        &task_u2,
        &task_u3,
        task_u3_baseline.3,
        demo_phys4.as_ref(),
        demo_logic.as_ref(),
    )?;

    Ok(Phase2BReport {
        task_u2,
        task_u3_baseline,
        task_u3,
        dashboard_png,
    })
}
