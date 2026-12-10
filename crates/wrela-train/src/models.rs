//! Pure-Rust recurrent models with exact analytical BPTT + Adam:
//!   - `Fp32RecurrentModel`: clean standard FP32 recurrent baseline (fixed ticks, tanh)
//!   - `WrelaCustomModel`: weight-tied recurrent thinking ticks + `W(F4)` / Ternary STE
//!     quantization + bounded `VecSD` across ticks + adaptive compute ticks + Copy-on-Write
//!     online fast weights (`FastWeightOverlay`).

use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::quant::{quantize_matrix, QuantMode, QuantizedMatrix};

#[derive(Debug, Clone)]
pub struct Rng {
    state: u64,
}

impl Rng {
    pub fn new(seed: u64) -> Self {
        Self {
            state: seed.wrapping_add(0x9e37_79b9_7f4a_7c15),
        }
    }

    pub fn next_u64(&mut self) -> u64 {
        let mut z = self.state;
        self.state = self.state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    pub fn next_f32(&mut self) -> f32 {
        ((self.next_u64() >> 40) as f32) / ((1u32 << 24) as f32)
    }

    pub fn uniform(&mut self, lo: f32, hi: f32) -> f32 {
        lo + (hi - lo) * self.next_f32()
    }
}

#[derive(Debug, Clone)]
struct AdamParam {
    data: Vec<f32>,
    m: Vec<f32>,
    v: Vec<f32>,
}

impl AdamParam {
    fn zeros(n: usize) -> Self {
        Self {
            data: vec![0.0; n],
            m: vec![0.0; n],
            v: vec![0.0; n],
        }
    }

    fn xavier(rows: usize, cols: usize, rng: &mut Rng) -> Self {
        let limit = (6.0 / ((rows + cols) as f32)).sqrt();
        let data = (0..rows * cols)
            .map(|_| rng.uniform(-limit, limit))
            .collect();
        Self {
            data,
            m: vec![0.0; rows * cols],
            v: vec![0.0; rows * cols],
        }
    }

    fn step(&mut self, grad: &[f32], lr: f32, t: usize, wd: f32) {
        let b1 = 0.9f32;
        let b2 = 0.999f32;
        let eps = 1e-8f32;
        let bc1 = 1.0 - b1.powi(t as i32);
        let bc2 = 1.0 - b2.powi(t as i32);
        for i in 0..self.data.len() {
            let g = grad[i].clamp(-2.0, 2.0) + wd * self.data[i];
            self.m[i] = b1 * self.m[i] + (1.0 - b1) * g;
            self.v[i] = b2 * self.v[i] + (1.0 - b2) * g * g;
            let mh = self.m[i] / bc1;
            let vh = self.v[i] / bc2;
            self.data[i] -= lr * mh / (vh.sqrt() + eps);
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelConfig {
    pub in_dim: usize,
    pub hidden_dim: usize,
    pub out_dim: usize,
    pub max_ticks: usize,
    pub min_ticks: usize,
    pub quant_mode: QuantMode,
    pub use_vecsd: bool,
    pub adaptive_ticks: bool,
    pub stop_delta_thresh: f32,
}

/// Copy-on-Write online fast-weight overlay (never mutates frozen base weights).
/// Uses low-bit Q8 fixed-point updates with golden-ratio Weyl stochastic rounding
/// to prevent zero-gradient stalling on small online residuals.
#[derive(Debug, Clone)]
pub struct FastWeightOverlay {
    pub rows: usize,
    pub cols: usize,
    pub dw: Vec<f32>,
    pub db: Vec<f32>,
    weyl_step: u32,
}

#[inline]
fn weyl_stochastic_round_q8(val: f32, step: u32, idx: u32) -> f32 {
    // Low-discrepancy golden-ratio Weyl sequence in [0, 1) for unbiased stochastic rounding at 1/256 LSB.
    let phase = step
        .wrapping_mul(0x9E37_79B9)
        .wrapping_add(idx.wrapping_mul(0x85EB_CA6B));
    let u = ((phase >> 8) as f32) * (1.0 / 16_777_216.0); // [0, 1)
    let scaled = val * 256.0;
    let lo = scaled.floor();
    let frac = scaled - lo;
    let rounded = if u < frac { lo + 1.0 } else { lo };
    rounded * (1.0 / 256.0)
}

impl FastWeightOverlay {
    pub fn zeros(out_dim: usize, hidden_dim: usize) -> Self {
        Self {
            rows: out_dim,
            cols: hidden_dim,
            dw: vec![0.0; out_dim * hidden_dim],
            db: vec![0.0; out_dim],
            weyl_step: 1,
        }
    }

    /// Online delta-rule fast-weight update from a local observation error `(target - pred)`
    /// with Weyl-sequence stochastic rounding at Q8 precision.
    pub fn update_online(&mut self, h: &[f32], err: &[f32], lr_fast: f32, decay: f32) {
        let h_norm2: f32 = h.iter().map(|v| v * v).sum::<f32>().max(1.0);
        let step = lr_fast / h_norm2;
        self.weyl_step = self.weyl_step.wrapping_add(1);
        let ws = self.weyl_step;
        for r in 0..self.rows {
            let e = err[r].clamp(-2.0, 2.0);
            let raw_b = decay * self.db[r] + lr_fast * 0.25 * e;
            self.db[r] = weyl_stochastic_round_q8(raw_b, ws, r as u32).clamp(-1.5, 1.5);
            let row = &mut self.dw[r * self.cols..(r + 1) * self.cols];
            for c in 0..self.cols {
                let raw_w = decay * row[c] + step * e * h[c];
                let idx = ((r * self.cols + c) as u32).wrapping_add(1024);
                row[c] = weyl_stochastic_round_q8(raw_w, ws, idx).clamp(-1.5, 1.5);
            }
        }
    }
}

#[derive(Debug, Clone)]
pub struct ForwardOutput {
    pub y: Vec<f32>,
    pub ticks_used: usize,
    pub final_delta: f32,
    pub final_hidden: Vec<f32>,
}

#[derive(Debug, Clone)]
pub struct FrozenQuantizedWeights {
    pub cfg: ModelConfig,
    pub w_in: QuantizedMatrix,
    pub b_in: Vec<f32>,
    pub w_rec: QuantizedMatrix,
    pub w_out: QuantizedMatrix,
    pub b_out: Vec<f32>,
    pub g_sd: Vec<f32>,
}

/// Unified recurrent neural model supporting both:
///   1. Clean FP32 standard recurrent baseline (`quant_mode = Fp32`, `use_vecsd = false`, `adaptive_ticks = false`)
///   2. Custom `W(F4)` / `Ternary` + weight-tied ticks + bounded `VecSD` + adaptive compute ticks + CoW fast weights.
#[derive(Debug, Clone)]
pub struct RecurrentModel {
    pub cfg: ModelConfig,
    w_in: AdamParam,
    b_in: AdamParam,
    w_rec: AdamParam,
    w_out: AdamParam,
    b_out: AdamParam,
    g_sd: AdamParam, // Bounded VecSD diagonal gain across ticks
    step_count: usize,
}

#[inline]
fn hard_tanh(x: f32) -> f32 {
    x.clamp(-1.0, 1.0)
}

#[inline]
fn hard_tanh_deriv(pre: f32) -> f32 {
    if pre > -1.0 && pre < 1.0 { 1.0 } else { 0.0 }
}

impl RecurrentModel {
    pub fn new(cfg: ModelConfig, seed: u64) -> Self {
        let mut rng = Rng::new(seed);
        let h = cfg.hidden_dim;
        let mut g_sd = AdamParam::zeros(h);
        if cfg.use_vecsd {
            for v in &mut g_sd.data {
                *v = 0.25;
            }
        }
        Self {
            w_in: AdamParam::xavier(h, cfg.in_dim, &mut rng),
            b_in: AdamParam::zeros(h),
            w_rec: AdamParam::xavier(h, h, &mut rng),
            w_out: AdamParam::xavier(cfg.out_dim, h, &mut rng),
            b_out: AdamParam::zeros(cfg.out_dim),
            g_sd,
            cfg,
            step_count: 0,
        }
    }

    pub fn param_count(&self) -> usize {
        self.w_in.data.len()
            + self.b_in.data.len()
            + self.w_rec.data.len()
            + self.w_out.data.len()
            + self.b_out.data.len()
            + if self.cfg.use_vecsd { self.g_sd.data.len() } else { 0 }
    }

    /// Snapshot quantized weights for frozen `.Wrela` export or fast evaluation.
    pub fn freeze_quantized(&self) -> FrozenQuantizedWeights {
        let h = self.cfg.hidden_dim;
        let (q_in, _) = quantize_matrix(&self.w_in.data, h, self.cfg.in_dim, self.cfg.quant_mode);
        let (q_rec, _) = quantize_matrix(&self.w_rec.data, h, h, self.cfg.quant_mode);
        let (q_out, _) = quantize_matrix(&self.w_out.data, self.cfg.out_dim, h, self.cfg.quant_mode);
        FrozenQuantizedWeights {
            cfg: self.cfg.clone(),
            w_in: q_in,
            b_in: self.b_in.data.clone(),
            w_rec: q_rec,
            w_out: q_out,
            b_out: self.b_out.data.clone(),
            g_sd: self.g_sd.data.clone(),
        }
    }

    pub fn effective_weights(&self) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
        let h = self.cfg.hidden_dim;
        let (_, wi) = quantize_matrix(&self.w_in.data, h, self.cfg.in_dim, self.cfg.quant_mode);
        let (_, wr) = quantize_matrix(&self.w_rec.data, h, h, self.cfg.quant_mode);
        let (_, wo) = quantize_matrix(&self.w_out.data, self.cfg.out_dim, h, self.cfg.quant_mode);
        (wi, wr, wo)
    }

    pub fn forward_with_budget(
        &self,
        x: &[f32],
        tick_budget: Option<usize>,
        fast: Option<&FastWeightOverlay>,
    ) -> ForwardOutput {
        let (wi, wr, wo) = self.effective_weights();
        self.forward_raw(x, &wi, &wr, &wo, tick_budget, fast)
    }

    pub fn forward_raw(
        &self,
        x: &[f32],
        wi: &[f32],
        wr: &[f32],
        wo: &[f32],
        tick_budget: Option<usize>,
        fast: Option<&FastWeightOverlay>,
    ) -> ForwardOutput {
        let h = self.cfg.hidden_dim;
        let d_in = self.cfg.in_dim;
        let d_out = self.cfg.out_dim;
        let max_t = tick_budget.unwrap_or(self.cfg.max_ticks).clamp(1, self.cfg.max_ticks);
        let use_tanh = self.cfg.quant_mode == QuantMode::Fp32 && !self.cfg.use_vecsd;

        // Precompute W_in * x + b_in once (weight-tied across all thinking ticks!)
        let mut in_proj = vec![0.0f32; h];
        for r in 0..h {
            let mut sum = self.b_in.data[r];
            let row = &wi[r * d_in..(r + 1) * d_in];
            for c in 0..d_in {
                sum += row[c] * x[c];
            }
            in_proj[r] = sum;
        }

        let mut h_prev = vec![0.0f32; h];
        let mut h_cur = vec![0.0f32; h];
        let mut h_next = vec![0.0f32; h];
        let mut ticks_used = 0usize;
        let mut last_delta = 1.0f32;

        for t in 0..max_t {
            ticks_used = t + 1;
            let mut delta_sum = 0.0f32;
            for r in 0..h {
                let mut u = in_proj[r];
                let row = &wr[r * h..(r + 1) * h];
                for c in 0..h {
                    u += row[c] * h_cur[c];
                }
                if self.cfg.use_vecsd && t > 0 {
                    let sd = (h_cur[r] - h_prev[r]).clamp(-1.0, 1.0);
                    u += self.g_sd.data[r].clamp(-1.0, 1.0) * sd;
                }
                let act = if use_tanh { u.tanh() } else { hard_tanh(u) };
                delta_sum += (act - h_cur[r]).abs();
                h_next[r] = act;
            }
            last_delta = delta_sum / (h as f32);
            h_prev.copy_from_slice(&h_cur);
            h_cur.copy_from_slice(&h_next);

            if self.cfg.adaptive_ticks
                && ticks_used >= self.cfg.min_ticks
                && last_delta < self.cfg.stop_delta_thresh
            {
                break;
            }
        }

        let mut y = vec![0.0f32; d_out];
        for r in 0..d_out {
            let mut sum = self.b_out.data[r];
            let row = &wo[r * h..(r + 1) * h];
            for c in 0..h {
                sum += row[c] * h_cur[c];
            }
            if let Some(fw) = fast {
                sum += fw.db[r];
                let frow = &fw.dw[r * h..(r + 1) * h];
                for c in 0..h {
                    sum += frow[c] * h_cur[c];
                }
            }
            y[r] = sum;
        }

        ForwardOutput {
            y,
            ticks_used,
            final_delta: last_delta,
            final_hidden: h_cur,
        }
    }

    /// Mini-batch MSE training step using exact analytical BPTT + STE through quantized weights.
    /// Returns mean batch MSE loss.
    pub fn train_batch(
        &mut self,
        xs: &[&[f32]],
        ys: &[&[f32]],
        lr: f32,
        weight_decay: f32,
    ) -> f32 {
        let bs = xs.len().max(1);
        let h = self.cfg.hidden_dim;
        let d_in = self.cfg.in_dim;
        let d_out = self.cfg.out_dim;
        let max_t = self.cfg.max_ticks;
        let use_tanh = self.cfg.quant_mode == QuantMode::Fp32 && !self.cfg.use_vecsd;

        let (wi, wr, wo) = self.effective_weights();

        let inv_bs = 1.0 / (bs as f32);
        let b_in_ref = &self.b_in.data;
        let b_out_ref = &self.b_out.data;
        let g_sd_ref = &self.g_sd.data;
        let use_vecsd = self.cfg.use_vecsd;

        let compute_sample_grad = |x: &[f32], target: &[f32]| -> (
            f32,
            Vec<f32>,
            Vec<f32>,
            Vec<f32>,
            Vec<f32>,
            Vec<f32>,
            Vec<f32>,
        ) {
            let mut s_wi = vec![0.0f32; h * d_in];
            let mut s_bi = vec![0.0f32; h];
            let mut s_wr = vec![0.0f32; h * h];
            let mut s_wo = vec![0.0f32; d_out * h];
            let mut s_bo = vec![0.0f32; d_out];
            let mut s_sd = vec![0.0f32; h];
            let mut s_loss = 0.0f32;

            let mut in_proj = vec![0.0f32; h];
            for r in 0..h {
                let mut sum = b_in_ref[r];
                let row = &wi[r * d_in..(r + 1) * d_in];
                for c in 0..d_in {
                    sum += row[c] * x[c];
                }
                in_proj[r] = sum;
            }

            let mut hs: Vec<Vec<f32>> = Vec::with_capacity(max_t + 1);
            let mut pres: Vec<Vec<f32>> = Vec::with_capacity(max_t);
            hs.push(vec![0.0f32; h]);

            for t in 0..max_t {
                let mut pre = vec![0.0f32; h];
                let mut nxt = vec![0.0f32; h];
                let h_cur = &hs[t];
                for r in 0..h {
                    let mut u = in_proj[r];
                    let row = &wr[r * h..(r + 1) * h];
                    for c in 0..h {
                        u += row[c] * h_cur[c];
                    }
                    if use_vecsd && t > 0 {
                        let sd = (h_cur[r] - hs[t - 1][r]).clamp(-1.0, 1.0);
                        u += g_sd_ref[r].clamp(-1.0, 1.0) * sd;
                    }
                    pre[r] = u;
                    nxt[r] = if use_tanh { u.tanh() } else { hard_tanh(u) };
                }
                pres.push(pre);
                hs.push(nxt);
            }

            let h_final = &hs[max_t];
            let mut dy = vec![0.0f32; d_out];
            for r in 0..d_out {
                let mut pred = b_out_ref[r];
                let row = &wo[r * h..(r + 1) * h];
                for c in 0..h {
                    pred += row[c] * h_final[c];
                }
                let diff = pred - target[r];
                s_loss += diff * diff / (d_out as f32);
                dy[r] = (2.0 / (d_out as f32)) * diff * inv_bs;
                s_bo[r] += dy[r];
                let gw_row = &mut s_wo[r * h..(r + 1) * h];
                for c in 0..h {
                    gw_row[c] += dy[r] * h_final[c];
                }
            }

            let mut dh_cur = vec![0.0f32; h];
            for r in 0..d_out {
                let row = &wo[r * h..(r + 1) * h];
                for c in 0..h {
                    dh_cur[c] += dy[r] * row[c];
                }
            }
            let mut dh_prev_extra = vec![0.0f32; h];
            let mut d_in_proj = vec![0.0f32; h];

            for t in (0..max_t).rev() {
                let pre = &pres[t];
                let h_in = &hs[t];
                let mut du = vec![0.0f32; h];
                for r in 0..h {
                    let act_d = if use_tanh {
                        let a = hs[t + 1][r];
                        1.0 - a * a
                    } else {
                        hard_tanh_deriv(pre[r])
                    };
                    du[r] = dh_cur[r] * act_d;
                    d_in_proj[r] += du[r];
                }

                let mut dh_next = dh_prev_extra;
                dh_prev_extra = vec![0.0f32; h];

                for r in 0..h {
                    let dur = du[r];
                    if dur == 0.0 {
                        continue;
                    }
                    let gwr_row = &mut s_wr[r * h..(r + 1) * h];
                    let wr_row = &wr[r * h..(r + 1) * h];
                    for c in 0..h {
                        gwr_row[c] += dur * h_in[c];
                        dh_next[c] += dur * wr_row[c];
                    }
                    if use_vecsd && t > 0 {
                        let diff = h_in[r] - hs[t - 1][r];
                        let sd = diff.clamp(-1.0, 1.0);
                        s_sd[r] += dur * sd;
                        if diff > -1.0 && diff < 1.0 {
                            let gain = g_sd_ref[r].clamp(-1.0, 1.0);
                            dh_next[r] += dur * gain;
                            dh_prev_extra[r] -= dur * gain;
                        }
                    }
                }
                dh_cur = dh_next;
            }

            for r in 0..h {
                let d = d_in_proj[r];
                s_bi[r] += d;
                let gwi_row = &mut s_wi[r * d_in..(r + 1) * d_in];
                for c in 0..d_in {
                    gwi_row[c] += d * x[c];
                }
            }
            (s_loss, s_wi, s_bi, s_wr, s_wo, s_bo, s_sd)
        };

        let mut g_wi = vec![0.0f32; h * d_in];
        let mut g_bi = vec![0.0f32; h];
        let mut g_wr = vec![0.0f32; h * h];
        let mut g_wo = vec![0.0f32; d_out * h];
        let mut g_bo = vec![0.0f32; d_out];
        let mut g_sd = vec![0.0f32; h];
        let mut total_loss = 0.0f32;

        // Deterministic multi-threaded mini-batch gradient accumulation for wide models (`H >= 64`)
        if h >= 64 && bs >= 4 {
            let per_sample: Vec<_> = (0..xs.len())
                .into_par_iter()
                .map(|i| compute_sample_grad(xs[i], ys[i]))
                .collect();
            for (sl, swi, sbi, swr, swo, sbo, ssd) in per_sample {
                total_loss += sl;
                for i in 0..g_wi.len() { g_wi[i] += swi[i]; }
                for i in 0..g_bi.len() { g_bi[i] += sbi[i]; }
                for i in 0..g_wr.len() { g_wr[i] += swr[i]; }
                for i in 0..g_wo.len() { g_wo[i] += swo[i]; }
                for i in 0..g_bo.len() { g_bo[i] += sbo[i]; }
                for i in 0..g_sd.len() { g_sd[i] += ssd[i]; }
            }
        } else {
            for (&x, &target) in xs.iter().zip(ys.iter()) {
                let (sl, swi, sbi, swr, swo, sbo, ssd) = compute_sample_grad(x, target);
                total_loss += sl;
                for i in 0..g_wi.len() { g_wi[i] += swi[i]; }
                for i in 0..g_bi.len() { g_bi[i] += sbi[i]; }
                for i in 0..g_wr.len() { g_wr[i] += swr[i]; }
                for i in 0..g_wo.len() { g_wo[i] += swo[i]; }
                for i in 0..g_bo.len() { g_bo[i] += sbo[i]; }
                for i in 0..g_sd.len() { g_sd[i] += ssd[i]; }
            }
        }

        self.step_count += 1;
        self.w_in.step(&g_wi, lr, self.step_count, weight_decay);
        self.b_in.step(&g_bi, lr, self.step_count, 0.0);
        self.w_rec.step(&g_wr, lr, self.step_count, weight_decay);
        self.w_out.step(&g_wo, lr, self.step_count, weight_decay);
        self.b_out.step(&g_bo, lr, self.step_count, 0.0);
        if self.cfg.use_vecsd {
            self.g_sd.step(&g_sd, lr, self.step_count, 0.0);
        }

        total_loss * inv_bs
    }

    /// Exact analytical Softmax Policy-Gradient + Entropy Regularization step through BPTT + STE.
    ///
    /// Objective per sample `i`:
    ///   `L_i = -advantage_i * log softmax(y_i)[action_i] - entropy_coef * H(softmax(y_i))`
    ///
    /// - When `advantage_i = +1.0` and `entropy_coef = 0.0`, this is exact supervised cross-entropy.
    /// - When `advantage_i = (R_i - mean(R)) / (std(R) + eps)` from online GRPO rollouts, this is
    ///   exact group-relative policy optimization through FP32, Ternary (`1.58 b/e`), or `W(F4)` STE!
    /// Returns `(mean_loss, mean_entropy)`.
    pub fn train_policy_gradient_batch(
        &mut self,
        xs: &[&[f32]],
        actions: &[usize],
        advantages: &[f32],
        entropy_coef: f32,
        lr: f32,
        weight_decay: f32,
    ) -> (f32, f32) {
        assert_eq!(xs.len(), actions.len());
        assert_eq!(xs.len(), advantages.len());
        if xs.is_empty() {
            return (0.0, 0.0);
        }
        let bs = xs.len();
        let h = self.cfg.hidden_dim;
        let d_in = self.cfg.in_dim;
        let d_out = self.cfg.out_dim;
        let max_t = self.cfg.max_ticks;
        let use_tanh = self.cfg.quant_mode == QuantMode::Fp32 && !self.cfg.use_vecsd;

        let (wi, wr, wo) = self.effective_weights();
        let inv_bs = 1.0 / (bs as f32);
        let b_in_ref = &self.b_in.data;
        let b_out_ref = &self.b_out.data;
        let g_sd_ref = &self.g_sd.data;
        let use_vecsd = self.cfg.use_vecsd;

        let compute_sample_grad = |x: &[f32], act: usize, adv: f32| -> (
            f32,
            f32,
            Vec<f32>,
            Vec<f32>,
            Vec<f32>,
            Vec<f32>,
            Vec<f32>,
            Vec<f32>,
        ) {
            let mut s_wi = vec![0.0f32; h * d_in];
            let mut s_bi = vec![0.0f32; h];
            let mut s_wr = vec![0.0f32; h * h];
            let mut s_wo = vec![0.0f32; d_out * h];
            let mut s_bo = vec![0.0f32; d_out];
            let mut s_sd = vec![0.0f32; h];

            let mut in_proj = vec![0.0f32; h];
            for r in 0..h {
                let mut sum = b_in_ref[r];
                let row = &wi[r * d_in..(r + 1) * d_in];
                for c in 0..d_in {
                    sum += row[c] * x[c];
                }
                in_proj[r] = sum;
            }

            let mut hs: Vec<Vec<f32>> = Vec::with_capacity(max_t + 1);
            let mut pres: Vec<Vec<f32>> = Vec::with_capacity(max_t);
            hs.push(vec![0.0f32; h]);

            for t in 0..max_t {
                let mut pre = vec![0.0f32; h];
                let mut nxt = vec![0.0f32; h];
                let h_cur = &hs[t];
                for r in 0..h {
                    let mut u = in_proj[r];
                    let row = &wr[r * h..(r + 1) * h];
                    for c in 0..h {
                        u += row[c] * h_cur[c];
                    }
                    if use_vecsd && t > 0 {
                        let sd = (h_cur[r] - hs[t - 1][r]).clamp(-1.0, 1.0);
                        u += g_sd_ref[r].clamp(-1.0, 1.0) * sd;
                    }
                    pre[r] = u;
                    nxt[r] = if use_tanh { u.tanh() } else { hard_tanh(u) };
                }
                pres.push(pre);
                hs.push(nxt);
            }

            let h_final = &hs[max_t];
            let mut logits = vec![0.0f32; d_out];
            let mut max_l = f32::NEG_INFINITY;
            for r in 0..d_out {
                let mut pred = b_out_ref[r];
                let row = &wo[r * h..(r + 1) * h];
                for c in 0..h {
                    pred += row[c] * h_final[c];
                }
                logits[r] = pred;
                if pred > max_l {
                    max_l = pred;
                }
            }

            let mut sum_exp = 0.0f32;
            let mut probs = vec![0.0f32; d_out];
            for r in 0..d_out {
                let e = (logits[r] - max_l).exp();
                probs[r] = e;
                sum_exp += e;
            }
            let log_z = max_l + sum_exp.ln();
            let mut ent = 0.0f32;
            let mut log_p = vec![0.0f32; d_out];
            for r in 0..d_out {
                probs[r] /= sum_exp;
                log_p[r] = logits[r] - log_z;
                ent -= probs[r] * log_p[r];
            }
            let s_loss = -adv * log_p[act] - entropy_coef * ent;

            let mut dy = vec![0.0f32; d_out];
            for r in 0..d_out {
                let ind = if r == act { 1.0 } else { 0.0 };
                let g_pg = adv * (probs[r] - ind);
                let g_ent = entropy_coef * probs[r] * (log_p[r] + ent);
                dy[r] = (g_pg + g_ent) * inv_bs;
                s_bo[r] += dy[r];
                let gw_row = &mut s_wo[r * h..(r + 1) * h];
                for c in 0..h {
                    gw_row[c] += dy[r] * h_final[c];
                }
            }

            let mut dh_cur = vec![0.0f32; h];
            for r in 0..d_out {
                let row = &wo[r * h..(r + 1) * h];
                for c in 0..h {
                    dh_cur[c] += dy[r] * row[c];
                }
            }
            let mut dh_prev_extra = vec![0.0f32; h];
            let mut d_in_proj = vec![0.0f32; h];

            for t in (0..max_t).rev() {
                let pre = &pres[t];
                let h_in = &hs[t];
                let mut du = vec![0.0f32; h];
                for r in 0..h {
                    let act_d = if use_tanh {
                        let a = hs[t + 1][r];
                        1.0 - a * a
                    } else {
                        hard_tanh_deriv(pre[r])
                    };
                    du[r] = dh_cur[r] * act_d;
                    d_in_proj[r] += du[r];
                }

                let mut dh_next = dh_prev_extra;
                dh_prev_extra = vec![0.0f32; h];

                for r in 0..h {
                    let dur = du[r];
                    if dur == 0.0 {
                        continue;
                    }
                    let gwr_row = &mut s_wr[r * h..(r + 1) * h];
                    let wr_row = &wr[r * h..(r + 1) * h];
                    for c in 0..h {
                        gwr_row[c] += dur * h_in[c];
                        dh_next[c] += dur * wr_row[c];
                    }
                    if use_vecsd && t > 0 {
                        let diff = h_in[r] - hs[t - 1][r];
                        let sd = diff.clamp(-1.0, 1.0);
                        s_sd[r] += dur * sd;
                        if diff > -1.0 && diff < 1.0 {
                            let gain = g_sd_ref[r].clamp(-1.0, 1.0);
                            dh_next[r] += dur * gain;
                            dh_prev_extra[r] -= dur * gain;
                        }
                    }
                }
                dh_cur = dh_next;
            }

            for r in 0..h {
                let d = d_in_proj[r];
                s_bi[r] += d;
                let gwi_row = &mut s_wi[r * d_in..(r + 1) * d_in];
                for c in 0..d_in {
                    gwi_row[c] += d * x[c];
                }
            }
            (s_loss, ent, s_wi, s_bi, s_wr, s_wo, s_bo, s_sd)
        };

        let mut g_wi = vec![0.0f32; h * d_in];
        let mut g_bi = vec![0.0f32; h];
        let mut g_wr = vec![0.0f32; h * h];
        let mut g_wo = vec![0.0f32; d_out * h];
        let mut g_bo = vec![0.0f32; d_out];
        let mut g_sd = vec![0.0f32; h];
        let mut total_loss = 0.0f32;
        let mut total_ent = 0.0f32;

        if h >= 64 && bs >= 8 {
            let per_sample: Vec<_> = (0..bs)
                .into_par_iter()
                .map(|i| compute_sample_grad(xs[i], actions[i], advantages[i]))
                .collect();
            for (sl, se, swi, sbi, swr, swo, sbo, ssd) in per_sample {
                total_loss += sl;
                total_ent += se;
                for i in 0..g_wi.len() { g_wi[i] += swi[i]; }
                for i in 0..g_bi.len() { g_bi[i] += sbi[i]; }
                for i in 0..g_wr.len() { g_wr[i] += swr[i]; }
                for i in 0..g_wo.len() { g_wo[i] += swo[i]; }
                for i in 0..g_bo.len() { g_bo[i] += sbo[i]; }
                for i in 0..g_sd.len() { g_sd[i] += ssd[i]; }
            }
        } else {
            for i in 0..bs {
                let (sl, se, swi, sbi, swr, swo, sbo, ssd) =
                    compute_sample_grad(xs[i], actions[i], advantages[i]);
                total_loss += sl;
                total_ent += se;
                for j in 0..g_wi.len() { g_wi[j] += swi[j]; }
                for j in 0..g_bi.len() { g_bi[j] += sbi[j]; }
                for j in 0..g_wr.len() { g_wr[j] += swr[j]; }
                for j in 0..g_wo.len() { g_wo[j] += swo[j]; }
                for j in 0..g_bo.len() { g_bo[j] += sbo[j]; }
                for j in 0..g_sd.len() { g_sd[j] += ssd[j]; }
            }
        }

        self.step_count += 1;
        self.w_in.step(&g_wi, lr, self.step_count, weight_decay);
        self.b_in.step(&g_bi, lr, self.step_count, 0.0);
        self.w_rec.step(&g_wr, lr, self.step_count, weight_decay);
        self.w_out.step(&g_wo, lr, self.step_count, weight_decay);
        self.b_out.step(&g_bo, lr, self.step_count, 0.0);
        if self.cfg.use_vecsd {
            self.g_sd.step(&g_sd, lr, self.step_count, 0.0);
        }

        (total_loss * inv_bs, total_ent * inv_bs)
    }
}
