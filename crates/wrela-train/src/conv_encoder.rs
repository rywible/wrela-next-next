//! Milestone 9: Pure-Rust Differentiable Learned 2D Patch-Conv + Recurrent Encoder
//! & Bit-Exact SIMD128 `.Wrela` WASM Exporter (ZERO hand-coded centroids or back-projection!).
//!
//! Consumes raw multi-channel pixel/ray grids directly (`16x12` RGBD eyes, `48x32` RGBD fovea,
//! or `32x4` Range+Doppler Lidar depth+Doppler+normal+RGB+IR strips) through:
//!   1. Shared 2D strided Patch-Conv stem (`W_conv: [conv_c x patch_dim]`, quantized via FP32 / Ternary / W(F4))
//!   2. Spatial-preserving projection into weight-tied recurrent backbone (`W_in`, `W_rec`, bounded `VecSD`)
//!   3. Linear readout (`W_out`, `b_out`)
//!
//! Supports exact analytical BPTT + STE + Adam training in Rust AND bit-exact (`0 LSB diff`)
//! 2-bit-packed WASM SIMD128 export (`0 FP`, `0 DIV/REM`, `0 imports`).

use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::export_wrela::f32_to_q16;
use crate::models::Rng;
use crate::quant::{quantize_matrix, QuantMode, QuantizedMatrix};

/// Physical camera RGB albedo palette used solely to convert material IDs into raw physical
/// RGB photon intensities (modulated by `shade / 255.0`; pitch dark `shade=0` yields `[0,0,0]`).
#[inline]
pub fn material_rgb_albedo(mat: i32) -> [f32; 3] {
    match mat {
        0 => [0.22, 0.25, 0.30], // ceiling / sky
        1 => [0.72, 0.75, 0.80], // floor checker A
        2 => [0.46, 0.50, 0.56], // floor checker B
        3 => [0.58, 0.62, 0.68], // walls
        4 => [0.96, 0.24, 0.24], // red ball
        5 => [0.16, 0.86, 0.38], // green goal cup
        6 => [0.38, 0.42, 0.50], // solid barrier
        7 => [1.00, 0.48, 0.08], // unified fire flame / ramp
        8 => [0.28, 0.34, 0.44], // console housing
        9 => [0.22, 0.54, 0.96], // blue drone chassis
        10 => [0.99, 0.84, 0.10], // yellow stylus nub tip
        11 => [0.76, 0.34, 0.96], // cam beacon
        12 => [0.68, 0.72, 0.78], // silver mirror bezel / matte panel
        14 => [0.15, 0.94, 0.42], // monitor bright green pixel / OK
        15 => [0.98, 0.45, 0.16], // monitor bright amber/red pixel / ERR
        16 => [0.94, 0.95, 0.97], // whiteboard clean white surface
        17 => [0.16, 0.48, 0.98], // whiteboard blue ink (safe/path)
        18 => [0.96, 0.20, 0.22], // whiteboard red ink (hazard)
        19 => [0.12, 0.84, 0.36], // whiteboard green ink (target)
        m if (20..40).contains(&m) => [0.40, 0.72, 0.86],
        _ => [0.45, 0.45, 0.45],
    }
}

/// Pure memory reshape: pack a pixel-major `[grid_h, grid_w, in_c]` raw grid into
/// patch-major `[num_patches, patch_h * patch_w * in_c]` with ZERO feature engineering.
pub fn pack_raw_grid_to_patches(
    grid: &[f32],
    grid_w: usize,
    grid_h: usize,
    in_c: usize,
    patch_w: usize,
    patch_h: usize,
) -> Vec<f32> {
    assert_eq!(grid.len(), grid_w * grid_h * in_c);
    assert_eq!(grid_w % patch_w, 0);
    assert_eq!(grid_h % patch_h, 0);
    let nx = grid_w / patch_w;
    let ny = grid_h / patch_h;
    let mut out = Vec::with_capacity(grid.len());
    for py in 0..ny {
        for px in 0..nx {
            for dy in 0..patch_h {
                let y = py * patch_h + dy;
                for dx in 0..patch_w {
                    let x = px * patch_w + dx;
                    let base = (y * grid_w + x) * in_c;
                    out.extend_from_slice(&grid[base..base + in_c]);
                }
            }
        }
    }
    out
}

/// Convert raw optical `(mat, shade, depth)` frame (`w x h`) into raw physical 4-channel
/// `[R_lit, G_lit, B_lit, depth_norm]` pixel grid (ZERO centroids, ZERO material one-hots!).
/// In pitch dark (`shade == 0`), all 4 channels are identically `0.0`.
pub fn encode_raw_rgbd_grid(
    mat: &[i32],
    shade: &[i32],
    depth: &[i32],
    w: usize,
    h: usize,
) -> Vec<f32> {
    let n = w * h;
    assert_eq!(mat.len(), n);
    assert_eq!(shade.len(), n);
    assert_eq!(depth.len(), n);
    let mut grid = Vec::with_capacity(n * 4);
    for i in 0..n {
        let s = (shade[i].clamp(0, 255) as f32) / 255.0;
        if s <= 0.0 {
            grid.extend_from_slice(&[0.0, 0.0, 0.0, 0.0]);
        } else {
            let alb = material_rgb_albedo(mat[i]);
            let d_norm = ((depth[i] as f32) / 4096.0 / 8.0).clamp(0.0, 1.0);
            grid.push(alb[0] * s);
            grid.push(alb[1] * s);
            grid.push(alb[2] * s);
            grid.push(d_norm);
        }
    }
    grid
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
pub struct PatchConvConfig {
    pub grid_w: usize,
    pub grid_h: usize,
    pub in_c: usize,
    pub patch_w: usize,
    pub patch_h: usize,
    pub conv_c: usize,
    pub hidden_dim: usize,
    pub out_dim: usize,
    pub max_ticks: usize,
    pub min_ticks: usize,
    pub quant_mode: QuantMode,
    pub use_vecsd: bool,
    pub adaptive_ticks: bool,
    pub stop_delta_thresh: f32,
}

impl PatchConvConfig {
    pub fn num_patches(&self) -> usize {
        (self.grid_w / self.patch_w) * (self.grid_h / self.patch_h)
    }

    pub fn patch_dim(&self) -> usize {
        self.patch_w * self.patch_h * self.in_c
    }

    pub fn flat_conv_dim(&self) -> usize {
        self.num_patches() * self.conv_c
    }
}

#[derive(Debug, Clone)]
pub struct FrozenPatchConvWeights {
    pub cfg: PatchConvConfig,
    pub w_conv: QuantizedMatrix,
    pub b_conv: Vec<f32>,
    pub w_in: QuantizedMatrix,
    pub b_in: Vec<f32>,
    pub w_rec: QuantizedMatrix,
    pub w_out: QuantizedMatrix,
    pub b_out: Vec<f32>,
    pub g_sd: Vec<f32>,
}

#[derive(Debug, Clone)]
pub struct PatchConvRecurrentModel {
    pub cfg: PatchConvConfig,
    w_conv: AdamParam,
    b_conv: AdamParam,
    w_in: AdamParam,
    b_in: AdamParam,
    w_rec: AdamParam,
    w_out: AdamParam,
    b_out: AdamParam,
    g_sd: AdamParam,
    step_count: usize,
}

#[inline]
fn hard_tanh(x: f32) -> f32 {
    x.clamp(-1.0, 1.0)
}

#[inline]
fn hard_tanh_deriv(pre: f32) -> f32 {
    // Leaky straight-through slope (0.05) outside [-1, +1] prevents permanent dying-hard-tanh
    // under coarse Ternary / W(F4) STE updates while keeping forward clamp(-1, 1) bit-exact!
    if pre > -1.0 && pre < 1.0 { 1.0 } else { 0.05 }
}

impl PatchConvRecurrentModel {
    pub fn new(cfg: PatchConvConfig, seed: u64) -> Self {
        assert_eq!(cfg.grid_w % cfg.patch_w, 0);
        assert_eq!(cfg.grid_h % cfg.patch_h, 0);
        let mut rng = Rng::new(seed);
        let pdim = cfg.patch_dim();
        let fdim = cfg.flat_conv_dim();
        let h = cfg.hidden_dim;
        let mut g_sd = AdamParam::zeros(h);
        if cfg.use_vecsd {
            for v in &mut g_sd.data {
                *v = 0.25;
            }
        }
        Self {
            w_conv: AdamParam::xavier(cfg.conv_c, pdim, &mut rng),
            b_conv: AdamParam::zeros(cfg.conv_c),
            w_in: AdamParam::xavier(h, fdim, &mut rng),
            b_in: AdamParam::zeros(h),
            w_rec: AdamParam::xavier(h, h, &mut rng),
            w_out: AdamParam::xavier(cfg.out_dim, h, &mut rng),
            b_out: AdamParam::zeros(cfg.out_dim),
            g_sd,
            cfg,
            step_count: 0,
        }
    }

    pub fn freeze_quantized(&self) -> FrozenPatchConvWeights {
        let pdim = self.cfg.patch_dim();
        let fdim = self.cfg.flat_conv_dim();
        let h = self.cfg.hidden_dim;
        let (q_conv, _) = quantize_matrix(&self.w_conv.data, self.cfg.conv_c, pdim, self.cfg.quant_mode);
        let (q_in, _) = quantize_matrix(&self.w_in.data, h, fdim, self.cfg.quant_mode);
        let (q_rec, _) = quantize_matrix(&self.w_rec.data, h, h, self.cfg.quant_mode);
        let (q_out, _) = quantize_matrix(&self.w_out.data, self.cfg.out_dim, h, self.cfg.quant_mode);
        FrozenPatchConvWeights {
            cfg: self.cfg.clone(),
            w_conv: q_conv,
            b_conv: self.b_conv.data.clone(),
            w_in: q_in,
            b_in: self.b_in.data.clone(),
            w_rec: q_rec,
            w_out: q_out,
            b_out: self.b_out.data.clone(),
            g_sd: self.g_sd.data.clone(),
        }
    }

    fn effective_weights(&self) -> (Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>) {
        let pdim = self.cfg.patch_dim();
        let fdim = self.cfg.flat_conv_dim();
        let h = self.cfg.hidden_dim;
        let (_, wc) = quantize_matrix(&self.w_conv.data, self.cfg.conv_c, pdim, self.cfg.quant_mode);
        let (_, wi) = quantize_matrix(&self.w_in.data, h, fdim, self.cfg.quant_mode);
        let (_, wr) = quantize_matrix(&self.w_rec.data, h, h, self.cfg.quant_mode);
        let (_, wo) = quantize_matrix(&self.w_out.data, self.cfg.out_dim, h, self.cfg.quant_mode);
        (wc, wi, wr, wo)
    }

    pub fn forward(&self, patch_x: &[f32]) -> Vec<f32> {
        let (wc, wi, wr, wo) = self.effective_weights();
        self.forward_with_weights(patch_x, &wc, &wi, &wr, &wo)
    }

    pub fn forward_batch(&self, xs: &[Vec<f32>]) -> Vec<Vec<f32>> {
        let (wc, wi, wr, wo) = self.effective_weights();
        xs.par_iter()
            .map(|x| self.forward_with_weights(x, &wc, &wi, &wr, &wo))
            .collect()
    }

    fn forward_with_weights(
        &self,
        patch_x: &[f32],
        wc: &[f32],
        wi: &[f32],
        wr: &[f32],
        wo: &[f32],
    ) -> Vec<f32> {
        let np = self.cfg.num_patches();
        let pdim = self.cfg.patch_dim();
        let cc = self.cfg.conv_c;
        let fdim = self.cfg.flat_conv_dim();
        let h = self.cfg.hidden_dim;
        let d_out = self.cfg.out_dim;
        let max_t = self.cfg.max_ticks;
        let use_tanh = self.cfg.quant_mode == QuantMode::Fp32 && !self.cfg.use_vecsd;

        // 1. Shared 2D Patch-Conv across all spatial patches
        let mut feat = vec![0.0f32; fdim];
        for p in 0..np {
            let x_p = &patch_x[p * pdim..(p + 1) * pdim];
            let f_base = p * cc;
            for f in 0..cc {
                let mut sum = self.b_conv.data[f];
                let wrow = &wc[f * pdim..(f + 1) * pdim];
                for k in 0..pdim {
                    sum += wrow[k] * x_p[k];
                }
                feat[f_base + f] = if use_tanh { sum.tanh() } else { hard_tanh(sum) };
            }
        }

        // 2. Spatial-preserving projection into recurrent backbone
        let mut in_proj = vec![0.0f32; h];
        for r in 0..h {
            let mut sum = self.b_in.data[r];
            let row = &wi[r * fdim..(r + 1) * fdim];
            for c in 0..fdim {
                sum += row[c] * feat[c];
            }
            in_proj[r] = sum;
        }

        // 3. Weight-tied recurrent thinking ticks
        let mut h_prev = vec![0.0f32; h];
        let mut h_cur = vec![0.0f32; h];
        let mut h_next = vec![0.0f32; h];
        for t in 0..max_t {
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
            h_prev.copy_from_slice(&h_cur);
            h_cur.copy_from_slice(&h_next);
            if self.cfg.adaptive_ticks
                && (t + 1) >= self.cfg.min_ticks
                && (delta_sum / (h as f32)) < self.cfg.stop_delta_thresh
            {
                break;
            }
        }

        // 4. Readout
        let mut y = vec![0.0f32; d_out];
        for r in 0..d_out {
            let mut sum = self.b_out.data[r];
            let row = &wo[r * h..(r + 1) * h];
            for c in 0..h {
                sum += row[c] * h_cur[c];
            }
            y[r] = sum;
        }
        y
    }

    /// Exact analytical BPTT + STE mini-batch training step backpropagating all the way
    /// through the shared 2D Patch-Conv filters `W_conv` & `b_conv`.
    pub fn train_batch(
        &mut self,
        xs: &[&[f32]],
        ys: &[&[f32]],
        lr: f32,
        weight_decay: f32,
    ) -> f32 {
        let bs = xs.len().max(1);
        let inv_bs = 1.0 / (bs as f32);
        let np = self.cfg.num_patches();
        let pdim = self.cfg.patch_dim();
        let cc = self.cfg.conv_c;
        let fdim = self.cfg.flat_conv_dim();
        let h = self.cfg.hidden_dim;
        let d_out = self.cfg.out_dim;
        let max_t = self.cfg.max_ticks;
        let use_tanh = self.cfg.quant_mode == QuantMode::Fp32 && !self.cfg.use_vecsd;
        let use_vecsd = self.cfg.use_vecsd;

        let (wc, wi, wr, wo) = self.effective_weights();
        let b_conv_ref = &self.b_conv.data;
        let b_in_ref = &self.b_in.data;
        let b_out_ref = &self.b_out.data;
        let g_sd_ref = &self.g_sd.data;

        let per_sample: Vec<_> = (0..xs.len())
            .into_par_iter()
            .map(|idx| {
                let x = xs[idx];
                let target = ys[idx];

                let mut s_wc = vec![0.0f32; cc * pdim];
                let mut s_bc = vec![0.0f32; cc];
                let mut s_wi = vec![0.0f32; h * fdim];
                let mut s_bi = vec![0.0f32; h];
                let mut s_wr = vec![0.0f32; h * h];
                let mut s_wo = vec![0.0f32; d_out * h];
                let mut s_bo = vec![0.0f32; d_out];
                let mut s_sd = vec![0.0f32; h];

                // 1. Forward shared Patch-Conv
                let mut conv_pre = vec![0.0f32; fdim];
                let mut feat = vec![0.0f32; fdim];
                for p in 0..np {
                    let x_p = &x[p * pdim..(p + 1) * pdim];
                    let f_base = p * cc;
                    for f in 0..cc {
                        let mut sum = b_conv_ref[f];
                        let wrow = &wc[f * pdim..(f + 1) * pdim];
                        for k in 0..pdim {
                            sum += wrow[k] * x_p[k];
                        }
                        conv_pre[f_base + f] = sum;
                        feat[f_base + f] = if use_tanh { sum.tanh() } else { hard_tanh(sum) };
                    }
                }

                // 2. Forward W_in * feat + b_in
                let mut in_proj = vec![0.0f32; h];
                for r in 0..h {
                    let mut sum = b_in_ref[r];
                    let row = &wi[r * fdim..(r + 1) * fdim];
                    for c in 0..fdim {
                        sum += row[c] * feat[c];
                    }
                    in_proj[r] = sum;
                }

                // 3. Forward recurrent ticks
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

                // 4. Loss & readout grads
                let h_final = &hs[max_t];
                let mut s_loss = 0.0f32;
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

                // 5. BPTT through recurrent ticks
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

                // 6. Backprop through W_in into spatial patch features `d_feat`
                let mut d_feat = vec![0.0f32; fdim];
                for r in 0..h {
                    let d = d_in_proj[r];
                    if d == 0.0 {
                        continue;
                    }
                    s_bi[r] += d;
                    let gwi_row = &mut s_wi[r * fdim..(r + 1) * fdim];
                    let wi_row = &wi[r * fdim..(r + 1) * fdim];
                    for c in 0..fdim {
                        gwi_row[c] += d * feat[c];
                        d_feat[c] += d * wi_row[c];
                    }
                }

                // 7. Backprop through shared 2D Patch-Conv across all spatial patches!
                for p in 0..np {
                    let x_p = &x[p * pdim..(p + 1) * pdim];
                    let f_base = p * cc;
                    for f in 0..cc {
                        let df = d_feat[f_base + f];
                        if df == 0.0 {
                            continue;
                        }
                        let act_d = if use_tanh {
                            let a = feat[f_base + f];
                            1.0 - a * a
                        } else {
                            hard_tanh_deriv(conv_pre[f_base + f])
                        };
                        let dpre = df * act_d;
                        if dpre == 0.0 {
                            continue;
                        }
                        s_bc[f] += dpre;
                        let gwc_row = &mut s_wc[f * pdim..(f + 1) * pdim];
                        for k in 0..pdim {
                            gwc_row[k] += dpre * x_p[k];
                        }
                    }
                }

                (s_loss, s_wc, s_bc, s_wi, s_bi, s_wr, s_wo, s_bo, s_sd)
            })
            .collect();

        let mut total_loss = 0.0f32;
        let mut g_wc = vec![0.0f32; cc * pdim];
        let mut g_bc = vec![0.0f32; cc];
        let mut g_wi = vec![0.0f32; h * fdim];
        let mut g_bi = vec![0.0f32; h];
        let mut g_wr = vec![0.0f32; h * h];
        let mut g_wo = vec![0.0f32; d_out * h];
        let mut g_bo = vec![0.0f32; d_out];
        let mut g_sd = vec![0.0f32; h];

        for (sl, swc, sbc, swi, sbi, swr, swo, sbo, ssd) in per_sample {
            total_loss += sl;
            for i in 0..g_wc.len() { g_wc[i] += swc[i]; }
            for i in 0..g_bc.len() { g_bc[i] += sbc[i]; }
            for i in 0..g_wi.len() { g_wi[i] += swi[i]; }
            for i in 0..g_bi.len() { g_bi[i] += sbi[i]; }
            for i in 0..g_wr.len() { g_wr[i] += swr[i]; }
            for i in 0..g_wo.len() { g_wo[i] += swo[i]; }
            for i in 0..g_bo.len() { g_bo[i] += sbo[i]; }
            for i in 0..g_sd.len() { g_sd[i] += ssd[i]; }
        }

        self.step_count += 1;
        self.w_conv.step(&g_wc, lr, self.step_count, weight_decay);
        self.b_conv.step(&g_bc, lr, self.step_count, 0.0);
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
}

// ==================== BIT-EXACT Q16 REFERENCE & PURE SIMD128 .WRELA EXPORTER ====================

#[inline]
fn q16_mul_i32(a: i32, b: i32) -> i32 {
    (((a as i64) * (b as i64)) >> 16) as i32
}

/// Bit-exact Rust Q16 reference matching `export_frozen_patch_conv_simd128_wrela` at `0 LSB diff`.
pub fn eval_frozen_patch_conv_q16_reference(
    fw: &FrozenPatchConvWeights,
    patch_in_q16: &[i32],
    max_ticks_override: Option<usize>,
) -> (Vec<i32>, usize) {
    assert_ne!(fw.cfg.quant_mode, QuantMode::Fp32);
    let np = fw.cfg.num_patches();
    let pdim = fw.cfg.patch_dim();
    let cc = fw.cfg.conv_c;
    let fdim = fw.cfg.flat_conv_dim();
    let h = fw.cfg.hidden_dim;
    let d_out = fw.cfg.out_dim;
    let max_t = max_ticks_override
        .unwrap_or(fw.cfg.max_ticks)
        .clamp(1, fw.cfg.max_ticks);
    let stop_q16 = f32_to_q16(fw.cfg.stop_delta_thresh);

    // 1. Shared Patch-Conv
    let mut feat = vec![0i32; fdim];
    for p in 0..np {
        let x_p = &patch_in_q16[p * pdim..(p + 1) * pdim];
        for f in 0..cc {
            let mut acc = 0i32;
            let row = &fw.w_conv.codes[f * pdim..(f + 1) * pdim];
            for k in 0..pdim {
                match row[k] {
                    1 => acc = acc.wrapping_add(x_p[k]),
                    -1 => acc = acc.wrapping_sub(x_p[k]),
                    _ => {}
                }
            }
            let sc = f32_to_q16(fw.w_conv.row_scales[f]);
            let bi = f32_to_q16(fw.b_conv[f]);
            feat[p * cc + f] = q16_mul_i32(acc, sc).wrapping_add(bi).clamp(-65536, 65536);
        }
    }

    // 2. W_in * feat + b_in
    let mut in_proj = vec![0i32; h];
    for r in 0..h {
        let mut acc = 0i32;
        let row = &fw.w_in.codes[r * fdim..(r + 1) * fdim];
        for c in 0..fdim {
            match row[c] {
                1 => acc = acc.wrapping_add(feat[c]),
                -1 => acc = acc.wrapping_sub(feat[c]),
                _ => {}
            }
        }
        let sc = f32_to_q16(fw.w_in.row_scales[r]);
        let bi = f32_to_q16(fw.b_in[r]);
        in_proj[r] = q16_mul_i32(acc, sc).wrapping_add(bi);
    }

    // 3. Recurrent thinking ticks
    let mut h_prev = vec![0i32; h];
    let mut h_cur = vec![0i32; h];
    let mut h_next = vec![0i32; h];
    let mut ticks_used = 0usize;
    for t in 0..max_t {
        ticks_used = t + 1;
        let mut delta_sum = 0i32;
        for r in 0..h {
            let mut acc = 0i32;
            let row = &fw.w_rec.codes[r * h..(r + 1) * h];
            for c in 0..h {
                match row[c] {
                    1 => acc = acc.wrapping_add(h_cur[c]),
                    -1 => acc = acc.wrapping_sub(h_cur[c]),
                    _ => {}
                }
            }
            let sc = f32_to_q16(fw.w_rec.row_scales[r]);
            let mut u = in_proj[r].wrapping_add(q16_mul_i32(acc, sc));
            if fw.cfg.use_vecsd && t > 0 {
                let sd = h_cur[r].wrapping_sub(h_prev[r]).clamp(-65536, 65536);
                let g = f32_to_q16(fw.g_sd[r].clamp(-1.0, 1.0));
                u = u.wrapping_add(q16_mul_i32(g, sd));
            }
            let act = u.clamp(-65536, 65536);
            delta_sum = delta_sum.wrapping_add(act.wrapping_sub(h_cur[r]).abs());
            h_next[r] = act;
        }
        h_prev.copy_from_slice(&h_cur);
        h_cur.copy_from_slice(&h_next);
        if fw.cfg.adaptive_ticks && ticks_used >= fw.cfg.min_ticks {
            if (delta_sum / (h as i32)) < stop_q16 {
                break;
            }
        }
    }

    // 4. Readout
    let mut out = vec![0i32; d_out];
    for r in 0..d_out {
        let mut acc = 0i32;
        let row = &fw.w_out.codes[r * h..(r + 1) * h];
        for c in 0..h {
            match row[c] {
                1 => acc = acc.wrapping_add(h_cur[c]),
                -1 => acc = acc.wrapping_sub(h_cur[c]),
                _ => {}
            }
        }
        let sc = f32_to_q16(fw.w_out.row_scales[r]);
        let bi = f32_to_q16(fw.b_out[r]);
        out[r] = q16_mul_i32(acc, sc).wrapping_add(bi);
    }
    (out, ticks_used)
}

#[derive(Debug, Clone)]
pub struct Simd128PatchConvTables {
    pub w_conv_pos: Vec<i32>,
    pub w_conv_neg: Vec<i32>,
    pub w_conv_scale: Vec<i32>,
    pub b_conv: Vec<i32>,
    pub w_in_pos: Vec<i32>,
    pub w_in_neg: Vec<i32>,
    pub w_in_scale: Vec<i32>,
    pub b_in: Vec<i32>,
    pub w_rec_pos: Vec<i32>,
    pub w_rec_neg: Vec<i32>,
    pub w_rec_scale: Vec<i32>,
    pub g_sd: Vec<i32>,
    pub w_out_pos: Vec<i32>,
    pub w_out_neg: Vec<i32>,
    pub w_out_scale: Vec<i32>,
    pub b_out: Vec<i32>,
}

impl Simd128PatchConvTables {
    pub fn load_into_cartridge(&self, cart: &mut wrela_runtime::Cartridge) -> Result<(), String> {
        cart.write_i32_buffer("w_conv_pos", &self.w_conv_pos)?;
        cart.write_i32_buffer("w_conv_neg", &self.w_conv_neg)?;
        cart.write_i32_buffer("w_conv_scale", &self.w_conv_scale)?;
        cart.write_i32_buffer("b_conv_tbl", &self.b_conv)?;
        cart.write_i32_buffer("w_in_pos", &self.w_in_pos)?;
        cart.write_i32_buffer("w_in_neg", &self.w_in_neg)?;
        cart.write_i32_buffer("w_in_scale", &self.w_in_scale)?;
        cart.write_i32_buffer("b_in_tbl", &self.b_in)?;
        cart.write_i32_buffer("w_rec_pos", &self.w_rec_pos)?;
        cart.write_i32_buffer("w_rec_neg", &self.w_rec_neg)?;
        cart.write_i32_buffer("w_rec_scale", &self.w_rec_scale)?;
        cart.write_i32_buffer("g_sd_tbl", &self.g_sd)?;
        cart.write_i32_buffer("w_out_pos", &self.w_out_pos)?;
        cart.write_i32_buffer("w_out_neg", &self.w_out_neg)?;
        cart.write_i32_buffer("w_out_scale", &self.w_out_scale)?;
        cart.write_i32_buffer("b_out_tbl", &self.b_out)?;
        Ok(())
    }

    pub fn total_table_bytes(&self) -> usize {
        (self.w_conv_pos.len()
            + self.w_conv_neg.len()
            + self.w_conv_scale.len()
            + self.b_conv.len()
            + self.w_in_pos.len()
            + self.w_in_neg.len()
            + self.w_in_scale.len()
            + self.b_in.len()
            + self.w_rec_pos.len()
            + self.w_rec_neg.len()
            + self.w_rec_scale.len()
            + self.g_sd.len()
            + self.w_out_pos.len()
            + self.w_out_neg.len()
            + self.w_out_scale.len()
            + self.b_out.len())
            * 4
    }
}

fn pack_ternary_4row_32col(mat: &QuantizedMatrix) -> (Vec<i32>, Vec<i32>, Vec<i32>) {
    let r4 = (mat.rows + 3) / 4;
    let c32 = (mat.cols + 31) / 32;
    let mut pos = vec![0i32; r4 * c32 * 4];
    let mut neg = vec![0i32; r4 * c32 * 4];
    let mut scales = vec![0i32; r4 * 4];
    for rb in 0..r4 {
        for lane in 0..4 {
            let r = rb * 4 + lane;
            if r < mat.rows {
                scales[rb * 4 + lane] = f32_to_q16(mat.row_scales[r]);
                let row = &mat.codes[r * mat.cols..(r + 1) * mat.cols];
                for cb in 0..c32 {
                    let c0 = cb * 32;
                    let len = (mat.cols - c0).min(32);
                    let mut p_word = 0u32;
                    let mut n_word = 0u32;
                    for b in 0..len {
                        match row[c0 + b] {
                            1 => p_word |= 1u32 << (31 - b),
                            -1 => n_word |= 1u32 << (31 - b),
                            _ => {}
                        }
                    }
                    let idx = (rb * c32 + cb) * 4 + lane;
                    pos[idx] = p_word as i32;
                    neg[idx] = n_word as i32;
                }
            }
        }
    }
    (pos, neg, scales)
}

fn pack_vec_q16_padded4(vals: &[f32], clamp_unit: bool) -> Vec<i32> {
    let n4 = (vals.len() + 3) / 4;
    let mut out = vec![0i32; n4 * 4];
    for (i, &v) in vals.iter().enumerate() {
        let vc = if clamp_unit { v.clamp(-1.0, 1.0) } else { v };
        out[i] = f32_to_q16(vc);
    }
    out
}

/// Export a trained `PatchConvRecurrentModel` (`Ternary` or `W(F4)`) to a freestanding,
/// 0-FP / 0-DIV / 0-import WASM SIMD128 `.Wrela` module matching Rust Q16 at `0 LSB diff`!
pub fn export_frozen_patch_conv_simd128_wrela(
    fw: &FrozenPatchConvWeights,
) -> Result<(String, Simd128PatchConvTables), String> {
    if fw.cfg.quant_mode == QuantMode::Fp32 {
        return Err("cannot export FP32 PatchConv to integer-only SIMD128 .Wrela".into());
    }
    let cc = fw.cfg.conv_c;
    let h = fw.cfg.hidden_dim;
    if cc % 4 != 0 || h % 4 != 0 {
        return Err(format!(
            "SIMD128 PatchConv export requires conv_c % 4 == 0 and hidden_dim % 4 == 0, got cc={cc}, h={h}"
        ));
    }
    let np = fw.cfg.num_patches();
    let pdim = fw.cfg.patch_dim();
    let total_in = np * pdim;
    let fdim = fw.cfg.flat_conv_dim();
    let d_out = fw.cfg.out_dim;

    let cc4 = cc / 4;
    let p_c32 = (pdim + 31) / 32;
    let f4 = fdim / 4;
    let f_c32 = (fdim + 31) / 32;
    let h4 = h / 4;
    let h_c32 = (h + 31) / 32;
    let out4 = (d_out + 3) / 4;
    let stop_q16 = f32_to_q16(fw.cfg.stop_delta_thresh);

    let (w_conv_pos, w_conv_neg, w_conv_scale) = pack_ternary_4row_32col(&fw.w_conv);
    let b_conv = pack_vec_q16_padded4(&fw.b_conv, false);
    let (w_in_pos, w_in_neg, w_in_scale) = pack_ternary_4row_32col(&fw.w_in);
    let b_in = pack_vec_q16_padded4(&fw.b_in, false);
    let (w_rec_pos, w_rec_neg, w_rec_scale) = pack_ternary_4row_32col(&fw.w_rec);
    let g_sd = pack_vec_q16_padded4(&fw.g_sd, true);
    let (w_out_pos, w_out_neg, w_out_scale) = pack_ternary_4row_32col(&fw.w_out);
    let b_out = pack_vec_q16_padded4(&fw.b_out, false);

    let tables = Simd128PatchConvTables {
        w_conv_pos,
        w_conv_neg,
        w_conv_scale,
        b_conv,
        w_in_pos,
        w_in_neg,
        w_in_scale,
        b_in,
        w_rec_pos,
        w_rec_neg,
        w_rec_scale,
        g_sd,
        w_out_pos,
        w_out_neg,
        w_out_scale,
        b_out,
    };

    let vecsd_block = if fw.cfg.use_vecsd {
        r#"            if t > 0 {
                let sd: v128 = i32x4_max(neg_one, i32x4_min(pos_one, i32x4_sub(hidden_v[rb2], hidden_prev_v[rb2])));
                u = i32x4_add(u, q16_mul_x4(g_sd_tbl[rb2], sd));
            }"#
    } else {
        ""
    };

    let adapt_block = if fw.cfg.adaptive_ticks {
        format!(
            r#"        if ticks_used >= {min_t} {{
            let delta_sum: i32 = i32x4_extract(delta_v, 0)
                + i32x4_extract(delta_v, 1)
                + i32x4_extract(delta_v, 2)
                + i32x4_extract(delta_v, 3);
            if div_const(delta_sum, {h}) < {stop_q16} {{
                break;
            }}
        }}"#,
            min_t = fw.cfg.min_ticks
        )
    } else {
        String::new()
    };

    let src = format!(
        r#"// Auto-exported WASM SIMD128 Learned Patch-Conv + Recurrent Policy ({qname})
// Raw multi-channel pixel/ray grid -> Shared 2D Patch-Conv -> Weight-Tied Recurrent + VecSD.
// 0 multiplies in ternary dot products, 0 FP, 0 DIV/REM, 0 external imports!

const NUM_PATCHES: i32 = {np};
const PATCH_DIM: i32 = {pdim};
const CC4: i32 = {cc4};
const P_C32: i32 = {p_c32};
const F4: i32 = {f4};
const F_C32: i32 = {f_c32};
const H4: i32 = {h4};
const H_C32: i32 = {h_c32};
const OUT4: i32 = {out4};
const D_OUT: i32 = {d_out};

input buffer patch_in[{total_in}]: i32;
scratch buffer conv_feat_v[{f4}]: v128;
state buffer hidden_v[{h4}]: v128;
state buffer hidden_prev_v[{h4}]: v128;
scratch buffer in_proj_v[{h4}]: v128;
scratch buffer hidden_next_v[{h4}]: v128;
output buffer act_out[{d_out}]: i32;

table buffer w_conv_pos[{w_conv_v}]: v128;
table buffer w_conv_neg[{w_conv_v}]: v128;
table buffer w_conv_scale[{cc4}]: v128;
table buffer b_conv_tbl[{cc4}]: v128;

table buffer w_in_pos[{w_in_v}]: v128;
table buffer w_in_neg[{w_in_v}]: v128;
table buffer w_in_scale[{h4}]: v128;
table buffer b_in_tbl[{h4}]: v128;

table buffer w_rec_pos[{w_rec_v}]: v128;
table buffer w_rec_neg[{w_rec_v}]: v128;
table buffer w_rec_scale[{h4}]: v128;
table buffer g_sd_tbl[{h4}]: v128;

table buffer w_out_pos[{w_out_v}]: v128;
table buffer w_out_neg[{w_out_v}]: v128;
table buffer w_out_scale[{out4}]: v128;
table buffer b_out_tbl[{out4}]: v128;

inline fn q16_mul_x4(a: v128, b: v128) -> v128 {{
    let lo: v128 = i64x2_shr_s(i64x2_extmul_lo(a, b), 16);
    let hi: v128 = i64x2_shr_s(i64x2_extmul_hi(a, b), 16);
    i32x4_pack64(lo, hi)
}}

export fn infer_policy(max_ticks: i32) -> i32 {{
    let lim: i32 = max(1, min({max_t}, max_ticks));
    let z4: v128 = i32x4_splat(0);
    let pos_one: v128 = i32x4_splat(65536);
    let neg_one: v128 = i32x4_splat(-65536);

    // 1. Shared 2D Patch-Conv across all spatial patches (4 filters in parallel per SIMD lane!)
    let mut p: i32 = 0;
    while p < NUM_PATCHES {{
        let p_in_base: i32 = p * PATCH_DIM;
        let p_out_base: i32 = p * CC4;
        let mut fb: i32 = 0;
        while fb < CC4 {{
            let mut acc: v128 = z4;
            let row_base: i32 = fb * P_C32;
            let mut cb: i32 = 0;
            while cb < P_C32 {{
                let mut pw: v128 = w_conv_pos[row_base + cb];
                let mut nw: v128 = w_conv_neg[row_base + cb];
                let mut k: i32 = cb << 5;
                let k_end: i32 = min(PATCH_DIM, k + 32);
                while k < k_end {{
                    let xv: v128 = i32x4_splat(patch_in[p_in_base + k]);
                    acc = i32x4_add(acc, v128_and(xv, i32x4_shr_s(pw, 31)));
                    acc = i32x4_sub(acc, v128_and(xv, i32x4_shr_s(nw, 31)));
                    pw = i32x4_shl(pw, 1);
                    nw = i32x4_shl(nw, 1);
                    k += 1;
                }}
                cb += 1;
            }}
            let u: v128 = i32x4_add(q16_mul_x4(acc, w_conv_scale[fb]), b_conv_tbl[fb]);
            conv_feat_v[p_out_base + fb] = i32x4_max(neg_one, i32x4_min(pos_one, u));
            fb += 1;
        }}
        p += 1;
    }}

    // 2. Spatial-preserving projection W_in * conv_feat + b_in (4 rows x 4 cols unrolled!)
    let mut rb: i32 = 0;
    while rb < H4 {{
        hidden_v[rb] = z4;
        hidden_prev_v[rb] = z4;
        let mut acc: v128 = z4;
        let row_base: i32 = rb * F_C32;
        let mut cb: i32 = 0;
        while cb < F_C32 {{
            let mut pw: v128 = w_in_pos[row_base + cb];
            let mut nw: v128 = w_in_neg[row_base + cb];
            let mut c4: i32 = cb << 3;
            let c4_end: i32 = min(F4, c4 + 8);
            while c4 < c4_end {{
                let fv: v128 = conv_feat_v[c4];
                let x0: v128 = i32x4_splat(i32x4_extract(fv, 0));
                acc = i32x4_add(acc, v128_and(x0, i32x4_shr_s(pw, 31)));
                acc = i32x4_sub(acc, v128_and(x0, i32x4_shr_s(nw, 31)));
                pw = i32x4_shl(pw, 1);
                nw = i32x4_shl(nw, 1);

                let x1: v128 = i32x4_splat(i32x4_extract(fv, 1));
                acc = i32x4_add(acc, v128_and(x1, i32x4_shr_s(pw, 31)));
                acc = i32x4_sub(acc, v128_and(x1, i32x4_shr_s(nw, 31)));
                pw = i32x4_shl(pw, 1);
                nw = i32x4_shl(nw, 1);

                let x2: v128 = i32x4_splat(i32x4_extract(fv, 2));
                acc = i32x4_add(acc, v128_and(x2, i32x4_shr_s(pw, 31)));
                acc = i32x4_sub(acc, v128_and(x2, i32x4_shr_s(nw, 31)));
                pw = i32x4_shl(pw, 1);
                nw = i32x4_shl(nw, 1);

                let x3: v128 = i32x4_splat(i32x4_extract(fv, 3));
                acc = i32x4_add(acc, v128_and(x3, i32x4_shr_s(pw, 31)));
                acc = i32x4_sub(acc, v128_and(x3, i32x4_shr_s(nw, 31)));
                pw = i32x4_shl(pw, 1);
                nw = i32x4_shl(nw, 1);
                c4 += 1;
            }}
            cb += 1;
        }}
        in_proj_v[rb] = i32x4_add(q16_mul_x4(acc, w_in_scale[rb]), b_in_tbl[rb]);
        rb += 1;
    }}

    // 3. Weight-tied recurrent thinking ticks + bounded VecSD
    let mut t: i32 = 0;
    let mut ticks_used: i32 = 0;
    while t < lim {{
        ticks_used = t + 1;
        let mut delta_v: v128 = z4;
        let mut rb2: i32 = 0;
        while rb2 < H4 {{
            let mut acc: v128 = z4;
            let row_base: i32 = rb2 * H_C32;
            let mut cb: i32 = 0;
            while cb < H_C32 {{
                let mut pw: v128 = w_rec_pos[row_base + cb];
                let mut nw: v128 = w_rec_neg[row_base + cb];
                let mut c4: i32 = cb << 3;
                let c4_end: i32 = min(H4, c4 + 8);
                while c4 < c4_end {{
                    let hv: v128 = hidden_v[c4];
                    let x0: v128 = i32x4_splat(i32x4_extract(hv, 0));
                    acc = i32x4_add(acc, v128_and(x0, i32x4_shr_s(pw, 31)));
                    acc = i32x4_sub(acc, v128_and(x0, i32x4_shr_s(nw, 31)));
                    pw = i32x4_shl(pw, 1);
                    nw = i32x4_shl(nw, 1);

                    let x1: v128 = i32x4_splat(i32x4_extract(hv, 1));
                    acc = i32x4_add(acc, v128_and(x1, i32x4_shr_s(pw, 31)));
                    acc = i32x4_sub(acc, v128_and(x1, i32x4_shr_s(nw, 31)));
                    pw = i32x4_shl(pw, 1);
                    nw = i32x4_shl(nw, 1);

                    let x2: v128 = i32x4_splat(i32x4_extract(hv, 2));
                    acc = i32x4_add(acc, v128_and(x2, i32x4_shr_s(pw, 31)));
                    acc = i32x4_sub(acc, v128_and(x2, i32x4_shr_s(nw, 31)));
                    pw = i32x4_shl(pw, 1);
                    nw = i32x4_shl(nw, 1);

                    let x3: v128 = i32x4_splat(i32x4_extract(hv, 3));
                    acc = i32x4_add(acc, v128_and(x3, i32x4_shr_s(pw, 31)));
                    acc = i32x4_sub(acc, v128_and(x3, i32x4_shr_s(nw, 31)));
                    pw = i32x4_shl(pw, 1);
                    nw = i32x4_shl(nw, 1);
                    c4 += 1;
                }}
                cb += 1;
            }}
            let mut u: v128 = i32x4_add(in_proj_v[rb2], q16_mul_x4(acc, w_rec_scale[rb2]));
{vecsd_block}
            let act: v128 = i32x4_max(neg_one, i32x4_min(pos_one, u));
            delta_v = i32x4_add(delta_v, i32x4_abs(i32x4_sub(act, hidden_v[rb2])));
            hidden_next_v[rb2] = act;
            rb2 += 1;
        }}
        let mut k: i32 = 0;
        while k < H4 {{
            hidden_prev_v[k] = hidden_v[k];
            hidden_v[k] = hidden_next_v[k];
            k += 1;
        }}
{adapt_block}
        t += 1;
    }}

    // 4. Readout W_out * hidden + b_out
    let mut ob: i32 = 0;
    while ob < OUT4 {{
        let mut acc: v128 = z4;
        let row_base: i32 = ob * H_C32;
        let mut cb: i32 = 0;
        while cb < H_C32 {{
            let mut pw: v128 = w_out_pos[row_base + cb];
            let mut nw: v128 = w_out_neg[row_base + cb];
            let mut c4: i32 = cb << 3;
            let c4_end: i32 = min(H4, c4 + 8);
            while c4 < c4_end {{
                let hv: v128 = hidden_v[c4];
                let x0: v128 = i32x4_splat(i32x4_extract(hv, 0));
                acc = i32x4_add(acc, v128_and(x0, i32x4_shr_s(pw, 31)));
                acc = i32x4_sub(acc, v128_and(x0, i32x4_shr_s(nw, 31)));
                pw = i32x4_shl(pw, 1);
                nw = i32x4_shl(nw, 1);

                let x1: v128 = i32x4_splat(i32x4_extract(hv, 1));
                acc = i32x4_add(acc, v128_and(x1, i32x4_shr_s(pw, 31)));
                acc = i32x4_sub(acc, v128_and(x1, i32x4_shr_s(nw, 31)));
                pw = i32x4_shl(pw, 1);
                nw = i32x4_shl(nw, 1);

                let x2: v128 = i32x4_splat(i32x4_extract(hv, 2));
                acc = i32x4_add(acc, v128_and(x2, i32x4_shr_s(pw, 31)));
                acc = i32x4_sub(acc, v128_and(x2, i32x4_shr_s(nw, 31)));
                pw = i32x4_shl(pw, 1);
                nw = i32x4_shl(nw, 1);

                let x3: v128 = i32x4_splat(i32x4_extract(hv, 3));
                acc = i32x4_add(acc, v128_and(x3, i32x4_shr_s(pw, 31)));
                acc = i32x4_sub(acc, v128_and(x3, i32x4_shr_s(nw, 31)));
                pw = i32x4_shl(pw, 1);
                nw = i32x4_shl(nw, 1);
                c4 += 1;
            }}
            cb += 1;
        }}
        let yv: v128 = i32x4_add(q16_mul_x4(acc, w_out_scale[ob]), b_out_tbl[ob]);
        let r0: i32 = ob << 2;
        if r0 < D_OUT {{ act_out[r0] = i32x4_extract(yv, 0); }}
        if (r0 + 1) < D_OUT {{ act_out[r0 + 1] = i32x4_extract(yv, 1); }}
        if (r0 + 2) < D_OUT {{ act_out[r0 + 2] = i32x4_extract(yv, 2); }}
        if (r0 + 3) < D_OUT {{ act_out[r0 + 3] = i32x4_extract(yv, 3); }}
        ob += 1;
    }}
    ticks_used
}}
"#,
        qname = fw.cfg.quant_mode.name(),
        w_conv_v = cc4 * p_c32,
        w_in_v = h4 * f_c32,
        w_rec_v = h4 * h_c32,
        w_out_v = out4 * h_c32,
        max_t = fw.cfg.max_ticks,
    );

    Ok((src, tables))
}
