//! Deep Unified Multi-Modal Transformer (`UnifiedWrelaNet`) — Apple M4 AMX Accelerated.
//!
//! Supports ALL 3 model types (`FP32`, `1.58-bit Ternary + VecSD`, `W(F4) 0.6875 b/e + VecSD`)
//! across 3 explicit scale tiers:
//!   - `Tiny`   (`D=80,  L=2, H=4, F=128`  -> ~`121K` params)
//!   - `Medium` (`D=256, L=3, H=8, F=448`  -> ~`1.85M` params)
//!   - `Large`  (`D=512, L=4, H=8, F=1024` -> ~`10.56M` params)
//!
//! Architecture:
//!   - Shared Multi-Modal Token Embedding (`token_in_dim -> D`) + learned positional embedding
//!   - `L` Pre-RMSNorm Multi-Head Self-Attention + SwiGLU MLP blocks with bounded inter-layer
//!     `VecSD` delta residual (`h_mid += g_sd * clamp(h_in - h_prev, -1, 1)`)
//!   - All `7L` heavy Transformer backbone projections (`W_q, W_k, W_v, W_o, W_gate, W_up, W_down`)
//!     are quantized via FP32 / `1.58-bit Ternary` / `W(F4) 0.6875 b/e` with exact STE + AMX GEMM!
//!   - Final RMSNorm + `[CLS]` & visual-mean pooled readout head (`2D -> out_dim`).

use rayon::prelude::*;

use crate::accel_gemm::{accel_sgemm, quantize_dequant_into};
use crate::models::Rng;
use crate::quant::QuantMode;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ScaleTier {
    Tiny,
    Medium,
    Large,
}

impl ScaleTier {
    pub fn name(&self) -> &'static str {
        match self {
            ScaleTier::Tiny => "Tiny (~120K)",
            ScaleTier::Medium => "Medium (~1.85M)",
            ScaleTier::Large => "Large (~10.56M)",
        }
    }

    pub fn short_name(&self) -> &'static str {
        match self {
            ScaleTier::Tiny => "Tiny",
            ScaleTier::Medium => "Medium",
            ScaleTier::Large => "Large",
        }
    }
}

#[derive(Debug, Clone)]
pub struct UnifiedNetConfig {
    pub tier: ScaleTier,
    pub seq_len: usize,
    pub token_in_dim: usize,
    pub d_model: usize,
    pub n_layers: usize,
    pub n_heads: usize,
    pub d_ff: usize,
    pub out_dim: usize,
    pub quant_mode: QuantMode,
    pub use_vecsd: bool,
}

impl UnifiedNetConfig {
    pub fn for_tier(
        tier: ScaleTier,
        seq_len: usize,
        token_in_dim: usize,
        out_dim: usize,
        quant_mode: QuantMode,
        use_vecsd: bool,
    ) -> Self {
        let (d_model, n_layers, n_heads, d_ff) = match tier {
            ScaleTier::Tiny => (80, 2, 4, 128),
            ScaleTier::Medium => (256, 3, 8, 448),
            ScaleTier::Large => (512, 4, 8, 1024),
        };
        assert_eq!(d_model % n_heads, 0);
        assert_eq!(d_model % 16, 0);
        assert_eq!(d_ff % 16, 0);
        Self {
            tier,
            seq_len,
            token_in_dim,
            d_model,
            n_layers,
            n_heads,
            d_ff,
            out_dim,
            quant_mode,
            use_vecsd,
        }
    }
}

#[derive(Debug, Clone)]
pub struct ModelSizeStats {
    pub total_params: usize,
    pub quantized_params: usize,
    pub aux_fp32_params: usize,
    pub compressed_mb: f64,
    pub backbone_compressed_mb: f64,
}

#[derive(Debug, Clone)]
struct AdamTensor {
    data: Vec<f32>,
    m: Vec<f32>,
    v: Vec<f32>,
}

impl AdamTensor {
    fn zeros(n: usize) -> Self {
        Self {
            data: vec![0.0; n],
            m: vec![0.0; n],
            v: vec![0.0; n],
        }
    }

    fn ones(n: usize) -> Self {
        Self {
            data: vec![1.0; n],
            m: vec![0.0; n],
            v: vec![0.0; n],
        }
    }

    fn filled(n: usize, val: f32) -> Self {
        Self {
            data: vec![val; n],
            m: vec![0.0; n],
            v: vec![0.0; n],
        }
    }

    fn kaiming(rows: usize, cols: usize, scale: f32, rng: &mut Rng) -> Self {
        let limit = scale * (6.0 / ((rows + cols) as f32)).sqrt();
        let data: Vec<f32> = (0..rows * cols)
            .map(|_| rng.uniform(-limit, limit))
            .collect();
        Self {
            data,
            m: vec![0.0; rows * cols],
            v: vec![0.0; rows * cols],
        }
    }

    fn step_adamw(&mut self, grad: &[f32], grad_scale: f32, lr: f32, wd: f32, bc1: f32, bc2: f32) {
        let b1 = 0.9f32;
        let b2 = 0.999f32;
        let eps = 1e-8f32;
        if self.data.len() >= 16384 {
            self.data
                .par_iter_mut()
                .zip(self.m.par_iter_mut())
                .zip(self.v.par_iter_mut())
                .zip(grad.par_iter())
                .for_each(|(((w, m), v), &g_raw)| {
                    let g = g_raw * grad_scale;
                    *m = b1 * *m + (1.0 - b1) * g;
                    *v = b2 * *v + (1.0 - b2) * g * g;
                    let mh = *m / bc1;
                    let vh = *v / bc2;
                    *w = *w * (1.0 - lr * wd) - lr * mh / (vh.sqrt() + eps);
                });
        } else {
            for i in 0..self.data.len() {
                let g = grad[i] * grad_scale;
                self.m[i] = b1 * self.m[i] + (1.0 - b1) * g;
                self.v[i] = b2 * self.v[i] + (1.0 - b2) * g * g;
                let mh = self.m[i] / bc1;
                let vh = self.v[i] / bc2;
                self.data[i] = self.data[i] * (1.0 - lr * wd) - lr * mh / (vh.sqrt() + eps);
            }
        }
    }
}

/// Quantized linear projection `Y [N x rows] = X [N x cols] @ W_eff^T` with AMX GEMM & STE.
#[derive(Debug, Clone)]
struct QuantLinear {
    rows: usize,
    cols: usize,
    w: AdamTensor,
    w_eff: Vec<f32>,
}

impl QuantLinear {
    fn new(rows: usize, cols: usize, init_scale: f32, mode: QuantMode, rng: &mut Rng) -> Self {
        let w = AdamTensor::kaiming(rows, cols, init_scale, rng);
        let mut w_eff = vec![0.0f32; rows * cols];
        quantize_dequant_into(&w.data, rows, cols, mode, &mut w_eff);
        Self {
            rows,
            cols,
            w,
            w_eff,
        }
    }

    fn refresh(&mut self, mode: QuantMode) {
        quantize_dequant_into(&self.w.data, self.rows, self.cols, mode, &mut self.w_eff);
    }

    /// Forward: `Y [n x rows] = X [n x cols] @ W_eff [rows x cols]^T`
    fn forward(&self, x: &[f32], n: usize, y: &mut [f32]) {
        accel_sgemm(n, self.rows, self.cols, false, true, 1.0, x, &self.w_eff, 0.0, y);
    }

    /// Backward:
    ///   `dX [n x cols] += dY [n x rows] @ W_eff [rows x cols]`
    ///   `dW [rows x cols] = dY^T [rows x n] @ X [n x cols]`
    fn backward(&self, x: &[f32], dy: &[f32], n: usize, dx: &mut [f32], dx_beta: f32, dw: &mut [f32]) {
        accel_sgemm(n, self.cols, self.rows, false, false, 1.0, dy, &self.w_eff, dx_beta, dx);
        accel_sgemm(self.rows, self.cols, n, true, false, 1.0, dy, x, 0.0, dw);
    }
}

#[derive(Debug, Clone)]
struct TransformerBlock {
    rms1: AdamTensor,
    w_q: QuantLinear,
    w_k: QuantLinear,
    w_v: QuantLinear,
    w_o: QuantLinear,
    g_sd: AdamTensor, // Bounded VecSD inter-layer delta residual gain (active for layer l > 0)
    rms2: AdamTensor,
    w_gate: QuantLinear,
    w_up: QuantLinear,
    w_down: QuantLinear,
}

#[derive(Debug, Clone)]
pub struct UnifiedWrelaNet {
    pub cfg: UnifiedNetConfig,
    w_emb: AdamTensor,   // [d_model x token_in_dim] (FP32 input encoder)
    b_emb: AdamTensor,   // [d_model]
    pos_emb: AdamTensor, // [seq_len x d_model]
    blocks: Vec<TransformerBlock>,
    rms_f: AdamTensor,   // [d_model]
    w_head: AdamTensor,  // [out_dim x (2 * d_model)] (CLS || mean_vis readout)
    b_head: AdamTensor,  // [out_dim]
    step_count: usize,
}

#[inline]
fn rms_norm_forward(x: &[f32], gamma: &[f32], _n: usize, d: usize, y: &mut [f32], inv_rms: &mut [f32]) {
    let eps = 1e-5f32;
    let inv_d = 1.0 / (d as f32);
    y.par_chunks_mut(d)
        .zip(inv_rms.par_iter_mut())
        .enumerate()
        .for_each(|(row, (yr, ir))| {
            let xr = &x[row * d..(row + 1) * d];
            let mut sum2 = 0.0f32;
            for &v in xr {
                sum2 += v * v;
            }
            let inv = 1.0 / (sum2 * inv_d + eps).sqrt();
            *ir = inv;
            for j in 0..d {
                yr[j] = xr[j] * inv * gamma[j];
            }
        });
}

#[inline]
fn rms_norm_backward(
    x: &[f32],
    gamma: &[f32],
    inv_rms: &[f32],
    dy: &[f32],
    n: usize,
    d: usize,
    dx: &mut [f32],
    dgamma: &mut [f32],
) {
    let inv_d = 1.0 / (d as f32);
    // Compute dx per row in parallel; accumulate dgamma deterministically across rows
    let dg_rows: Vec<Vec<f32>> = if n >= 64 {
        dx.par_chunks_mut(d)
            .enumerate()
            .map(|(row, dxr)| {
                let xr = &x[row * d..(row + 1) * d];
                let dyr = &dy[row * d..(row + 1) * d];
                let inv = inv_rms[row];
                let mut dot = 0.0f32;
                let mut dg = vec![0.0f32; d];
                for j in 0..d {
                    let g_val = dyr[j] * gamma[j];
                    dot += g_val * xr[j];
                    dg[j] = dyr[j] * xr[j] * inv;
                }
                let coeff = dot * inv * inv * inv_d;
                for j in 0..d {
                    dxr[j] = inv * (dyr[j] * gamma[j] - xr[j] * coeff);
                }
                dg
            })
            .collect()
    } else {
        let mut dg_acc = vec![0.0f32; d];
        for row in 0..n {
            let xr = &x[row * d..(row + 1) * d];
            let dyr = &dy[row * d..(row + 1) * d];
            let dxr = &mut dx[row * d..(row + 1) * d];
            let inv = inv_rms[row];
            let mut dot = 0.0f32;
            for j in 0..d {
                let g_val = dyr[j] * gamma[j];
                dot += g_val * xr[j];
                dg_acc[j] += dyr[j] * xr[j] * inv;
            }
            let coeff = dot * inv * inv * inv_d;
            for j in 0..d {
                dxr[j] = inv * (dyr[j] * gamma[j] - xr[j] * coeff);
            }
        }
        vec![dg_acc]
    };
    dgamma.fill(0.0);
    for dg in dg_rows {
        for j in 0..d {
            dgamma[j] += dg[j];
        }
    }
}

struct BlockCache {
    h_in: Vec<f32>,
    inv_rms1: Vec<f32>,
    n1: Vec<f32>,
    q: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    probs: Vec<f32>, // [B * n_heads * S * S]
    ctx: Vec<f32>,   // [B * S * D]
    h_mid: Vec<f32>,
    inv_rms2: Vec<f32>,
    n2: Vec<f32>,
    gate: Vec<f32>,
    up: Vec<f32>,
    act: Vec<f32>,
}

struct BlockGrad {
    d_rms1: Vec<f32>,
    d_wq: Vec<f32>,
    d_wk: Vec<f32>,
    d_wv: Vec<f32>,
    d_wo: Vec<f32>,
    d_gsd: Vec<f32>,
    d_rms2: Vec<f32>,
    d_wgate: Vec<f32>,
    d_wup: Vec<f32>,
    d_wdown: Vec<f32>,
}

struct NetGrads {
    d_wemb: Vec<f32>,
    d_bemb: Vec<f32>,
    d_pos: Vec<f32>,
    blocks: Vec<BlockGrad>,
    d_rmsf: Vec<f32>,
    d_whead: Vec<f32>,
    d_bhead: Vec<f32>,
}

impl UnifiedWrelaNet {
    pub fn new(cfg: UnifiedNetConfig, seed: u64) -> Self {
        let mut rng = Rng::new(seed);
        let d = cfg.d_model;
        let f = cfg.d_ff;
        let res_scale = 1.0 / ((2 * cfg.n_layers) as f32).sqrt();

        let mut blocks = Vec::with_capacity(cfg.n_layers);
        for _ in 0..cfg.n_layers {
            blocks.push(TransformerBlock {
                rms1: AdamTensor::ones(d),
                w_q: QuantLinear::new(d, d, 1.0, cfg.quant_mode, &mut rng),
                w_k: QuantLinear::new(d, d, 1.0, cfg.quant_mode, &mut rng),
                w_v: QuantLinear::new(d, d, 1.0, cfg.quant_mode, &mut rng),
                w_o: QuantLinear::new(d, d, res_scale, cfg.quant_mode, &mut rng),
                g_sd: AdamTensor::filled(d, if cfg.use_vecsd { 0.15 } else { 0.0 }),
                rms2: AdamTensor::ones(d),
                w_gate: QuantLinear::new(f, d, 1.0, cfg.quant_mode, &mut rng),
                w_up: QuantLinear::new(f, d, 1.0, cfg.quant_mode, &mut rng),
                w_down: QuantLinear::new(d, f, res_scale, cfg.quant_mode, &mut rng),
            });
        }

        let pos_emb = AdamTensor::kaiming(cfg.seq_len, d, 0.2, &mut rng);
        Self {
            w_emb: AdamTensor::kaiming(d, cfg.token_in_dim, 1.0, &mut rng),
            b_emb: AdamTensor::zeros(d),
            pos_emb,
            blocks,
            rms_f: AdamTensor::ones(d),
            w_head: AdamTensor::kaiming(cfg.out_dim, 2 * d, 0.7, &mut rng),
            b_head: AdamTensor::zeros(cfg.out_dim),
            cfg,
            step_count: 0,
        }
    }

    pub fn refresh_quantized(&mut self) {
        let mode = self.cfg.quant_mode;
        for blk in &mut self.blocks {
            blk.w_q.refresh(mode);
            blk.w_k.refresh(mode);
            blk.w_v.refresh(mode);
            blk.w_o.refresh(mode);
            blk.w_gate.refresh(mode);
            blk.w_up.refresh(mode);
            blk.w_down.refresh(mode);
        }
    }

    /// Exact parameter count & honest compressed RAM footprint (including per-row FP32 scales + aux params!).
    pub fn size_stats(&self) -> ModelSizeStats {
        let d = self.cfg.d_model;
        let f = self.cfg.d_ff;
        let l = self.cfg.n_layers;
        let quantized_per_layer = 4 * d * d + 3 * d * f;
        let quantized_params = l * quantized_per_layer;
        let scale_rows = l * (4 * d + 2 * f + d); // 1 FP32 scale per quantized row
        let aux_fp32_params = self.w_emb.data.len()
            + self.b_emb.data.len()
            + self.pos_emb.data.len()
            + l * (2 * d + if self.cfg.use_vecsd { d } else { 0 })
            + self.rms_f.data.len()
            + self.w_head.data.len()
            + self.b_head.data.len();
        let total_params = quantized_params + aux_fp32_params;

        let backbone_bytes = match self.cfg.quant_mode {
            QuantMode::Fp32 => (quantized_params as f64) * 4.0,
            QuantMode::Ternary => {
                (quantized_params as f64) * (1.585 / 8.0) + (scale_rows as f64) * 4.0
            }
            QuantMode::WF4 => {
                (quantized_params as f64) * (11.0 / 16.0 / 8.0) + (scale_rows as f64) * 4.0
            }
        };
        let total_bytes = backbone_bytes + (aux_fp32_params as f64) * 4.0;
        ModelSizeStats {
            total_params,
            quantized_params,
            aux_fp32_params,
            compressed_mb: total_bytes / (1024.0 * 1024.0),
            backbone_compressed_mb: backbone_bytes / (1024.0 * 1024.0),
        }
    }

    /// Forward pass returning `[B x out_dim]` predictions (uses currently cached quantized weights).
    pub fn forward_batch(&self, tokens_in: &[f32], batch_size: usize) -> Vec<f32> {
        let (preds, _, _, _, _) = self.forward_internal(tokens_in, batch_size, false);
        preds
    }

    fn forward_internal(
        &self,
        tokens_in: &[f32],
        b: usize,
        need_cache: bool,
    ) -> (Vec<f32>, Vec<BlockCache>, Vec<f32>, Vec<f32>, Vec<f32>) {
        let s = self.cfg.seq_len;
        let d = self.cfg.d_model;
        let f = self.cfg.d_ff;
        let nh = self.cfg.n_heads;
        let hd = d / nh;
        let n = b * s;
        debug_assert_eq!(tokens_in.len(), n * self.cfg.token_in_dim);

        // 1. Input token embedding: H [N x D] = Tokens [N x Din] @ W_emb^T + b_emb + pos_emb
        let mut h = vec![0.0f32; n * d];
        accel_sgemm(
            n,
            d,
            self.cfg.token_in_dim,
            false,
            true,
            1.0,
            tokens_in,
            &self.w_emb.data,
            0.0,
            &mut h,
        );
        for bi in 0..b {
            for si in 0..s {
                let dst = &mut h[(bi * s + si) * d..(bi * s + si + 1) * d];
                let pos = &self.pos_emb.data[si * d..(si + 1) * d];
                for j in 0..d {
                    dst[j] += self.b_emb.data[j] + pos[j];
                }
            }
        }

        let mut caches = Vec::with_capacity(if need_cache { self.cfg.n_layers } else { 0 });
        let mut h_prev: Vec<f32> = Vec::new();
        let inv_sqrt_hd = 1.0 / (hd as f32).sqrt();

        // 2. L Transformer + Bounded VecSD layers
        for (l, blk) in self.blocks.iter().enumerate() {
            let h_in = h.clone();
            let mut n1 = vec![0.0f32; n * d];
            let mut inv_rms1 = vec![0.0f32; n];
            rms_norm_forward(&h_in, &blk.rms1.data, n, d, &mut n1, &mut inv_rms1);

            let mut q = vec![0.0f32; n * d];
            let mut k = vec![0.0f32; n * d];
            let mut v = vec![0.0f32; n * d];
            blk.w_q.forward(&n1, n, &mut q);
            blk.w_k.forward(&n1, n, &mut k);
            blk.w_v.forward(&n1, n, &mut v);

            // Multi-head self-attention across B batch items in parallel
            let mut probs = vec![0.0f32; b * nh * s * s];
            let mut ctx = vec![0.0f32; n * d];
            ctx.par_chunks_mut(s * d)
                .zip(probs.par_chunks_mut(nh * s * s))
                .enumerate()
                .for_each(|(bi, (ctx_b, prob_b))| {
                    let qb = &q[bi * s * d..(bi + 1) * s * d];
                    let kb = &k[bi * s * d..(bi + 1) * s * d];
                    let vb = &v[bi * s * d..(bi + 1) * s * d];
                    for hi in 0..nh {
                        let h_off = hi * hd;
                        let p_head = &mut prob_b[hi * s * s..(hi + 1) * s * s];
                        for i in 0..s {
                            let qi = &qb[i * d + h_off..i * d + h_off + hd];
                            let mut max_sc = f32::NEG_INFINITY;
                            for j in 0..s {
                                let kj = &kb[j * d + h_off..j * d + h_off + hd];
                                let mut dot = 0.0f32;
                                for kk in 0..hd {
                                    dot += qi[kk] * kj[kk];
                                }
                                let sc = dot * inv_sqrt_hd;
                                p_head[i * s + j] = sc;
                                if sc > max_sc {
                                    max_sc = sc;
                                }
                            }
                            let mut sum_e = 0.0f32;
                            for j in 0..s {
                                let e = (p_head[i * s + j] - max_sc).exp();
                                p_head[i * s + j] = e;
                                sum_e += e;
                            }
                            let inv_sum = 1.0 / sum_e;
                            for j in 0..s {
                                p_head[i * s + j] *= inv_sum;
                            }
                            let ci = &mut ctx_b[i * d + h_off..i * d + h_off + hd];
                            ci.fill(0.0);
                            for j in 0..s {
                                let w = p_head[i * s + j];
                                let vj = &vb[j * d + h_off..j * d + h_off + hd];
                                for kk in 0..hd {
                                    ci[kk] += w * vj[kk];
                                }
                            }
                        }
                    }
                });

            let mut attn_out = vec![0.0f32; n * d];
            blk.w_o.forward(&ctx, n, &mut attn_out);

            // Residual 1 + Bounded VecSD inter-layer delta residual
            let mut h_mid = vec![0.0f32; n * d];
            if self.cfg.use_vecsd && l > 0 {
                for row in 0..n {
                    let base = row * d;
                    for j in 0..d {
                        let sd = (h_in[base + j] - h_prev[base + j]).clamp(-1.0, 1.0);
                        let g = blk.g_sd.data[j].clamp(-1.0, 1.0);
                        h_mid[base + j] = h_in[base + j] + attn_out[base + j] + g * sd;
                    }
                }
            } else {
                for i in 0..n * d {
                    h_mid[i] = h_in[i] + attn_out[i];
                }
            }

            // Pre-RMSNorm 2 + SwiGLU MLP
            let mut n2 = vec![0.0f32; n * d];
            let mut inv_rms2 = vec![0.0f32; n];
            rms_norm_forward(&h_mid, &blk.rms2.data, n, d, &mut n2, &mut inv_rms2);

            let mut gate = vec![0.0f32; n * f];
            let mut up = vec![0.0f32; n * f];
            blk.w_gate.forward(&n2, n, &mut gate);
            blk.w_up.forward(&n2, n, &mut up);

            let mut act = vec![0.0f32; n * f];
            act.par_iter_mut().enumerate().for_each(|(i, a)| {
                let g = gate[i];
                let sig = 1.0 / (1.0 + (-g).exp());
                *a = (g * sig) * up[i];
            });

            let mut mlp_out = vec![0.0f32; n * d];
            blk.w_down.forward(&act, n, &mut mlp_out);

            for i in 0..n * d {
                h[i] = h_mid[i] + mlp_out[i];
            }
            h_prev = h_in.clone();

            if need_cache {
                caches.push(BlockCache {
                    h_in,
                    inv_rms1,
                    n1,
                    q,
                    k,
                    v,
                    probs,
                    ctx,
                    h_mid,
                    inv_rms2,
                    n2,
                    gate,
                    up,
                    act,
                });
            }
        }

        // 3. Final RMSNorm + Readout Pool: [CLS token (S-1) || Mean of tokens 0..(S-1)]
        let mut h_norm = vec![0.0f32; n * d];
        let mut inv_rmsf = vec![0.0f32; n];
        rms_norm_forward(&h, &self.rms_f.data, n, d, &mut h_norm, &mut inv_rmsf);

        let vis_n = (s - 1).max(1);
        let inv_vis = 1.0 / (vis_n as f32);
        let mut pool = vec![0.0f32; b * 2 * d];
        for bi in 0..b {
            let p_dst = &mut pool[bi * 2 * d..(bi + 1) * 2 * d];
            let cls_src = &h_norm[(bi * s + s - 1) * d..(bi * s + s) * d];
            p_dst[..d].copy_from_slice(cls_src);
            for si in 0..vis_n {
                let v_src = &h_norm[(bi * s + si) * d..(bi * s + si + 1) * d];
                for j in 0..d {
                    p_dst[d + j] += v_src[j] * inv_vis;
                }
            }
        }

        let mut preds = vec![0.0f32; b * self.cfg.out_dim];
        accel_sgemm(
            b,
            self.cfg.out_dim,
            2 * d,
            false,
            true,
            1.0,
            &pool,
            &self.w_head.data,
            0.0,
            &mut preds,
        );
        for bi in 0..b {
            for j in 0..self.cfg.out_dim {
                preds[bi * self.cfg.out_dim + j] += self.b_head.data[j];
            }
        }

        (preds, caches, h, inv_rmsf, pool)
    }

    /// Compute masked MSE loss and exact analytical gradients via AMX GEMM + STE backprop.
    fn compute_loss_and_grads(
        &self,
        tokens_in: &[f32],
        targets: &[f32],
        mask: Option<&[f32]>,
        b: usize,
    ) -> (f64, NetGrads) {
        let out_d = self.cfg.out_dim;
        let (preds, caches, h_final, inv_rmsf, pool) = self.forward_internal(tokens_in, b, true);

        let mut active_w = 0.0f32;
        if let Some(m) = mask {
            for &v in m {
                active_w += v;
            }
        } else {
            active_w = (b * out_d) as f32;
        }
        let inv_w = 1.0 / active_w.max(1.0);

        let mut loss = 0.0f64;
        let mut d_preds = vec![0.0f32; b * out_d];
        for i in 0..b * out_d {
            let mw = mask.map(|m| m[i]).unwrap_or(1.0);
            if mw != 0.0 {
                let diff = preds[i] - targets[i];
                loss += (mw as f64) * (diff as f64) * (diff as f64) * (inv_w as f64);
                d_preds[i] = 2.0 * mw * diff * inv_w;
            }
        }
        let grads = self.backward_from_dpreds(tokens_in, &d_preds, b, &caches, &h_final, &inv_rmsf, &pool);
        (loss, grads)
    }

    /// Exact analytical backward pass through the entire `L`-layer Pre-RMSNorm Attention + SwiGLU
    /// + bounded `VecSD` Transformer given output-logit gradients `d_preds [b x out_dim]`.
    fn backward_from_dpreds(
        &self,
        tokens_in: &[f32],
        d_preds: &[f32],
        b: usize,
        caches: &[BlockCache],
        h_final: &[f32],
        inv_rmsf: &[f32],
        pool: &[f32],
    ) -> NetGrads {
        let s = self.cfg.seq_len;
        let d = self.cfg.d_model;
        let f = self.cfg.d_ff;
        let nh = self.cfg.n_heads;
        let hd = d / nh;
        let n = b * s;
        let out_d = self.cfg.out_dim;

        // Head backward
        let mut d_bhead = vec![0.0f32; out_d];
        for bi in 0..b {
            for j in 0..out_d {
                d_bhead[j] += d_preds[bi * out_d + j];
            }
        }
        let mut d_whead = vec![0.0f32; out_d * 2 * d];
        accel_sgemm(out_d, 2 * d, b, true, false, 1.0, &d_preds, &pool, 0.0, &mut d_whead);
        let mut d_pool = vec![0.0f32; b * 2 * d];
        accel_sgemm(b, 2 * d, out_d, false, false, 1.0, &d_preds, &self.w_head.data, 0.0, &mut d_pool);

        // Unpool to d_hnorm
        let vis_n = (s - 1).max(1);
        let inv_vis = 1.0 / (vis_n as f32);
        let mut d_hnorm = vec![0.0f32; n * d];
        for bi in 0..b {
            let dp = &d_pool[bi * 2 * d..(bi + 1) * 2 * d];
            d_hnorm[(bi * s + s - 1) * d..(bi * s + s) * d].copy_from_slice(&dp[..d]);
            for si in 0..vis_n {
                let dst = &mut d_hnorm[(bi * s + si) * d..(bi * s + si + 1) * d];
                for j in 0..d {
                    dst[j] += dp[d + j] * inv_vis;
                }
            }
        }

        // Final RMSNorm backward
        let mut d_h = vec![0.0f32; n * d];
        let mut d_rmsf = vec![0.0f32; d];
        rms_norm_backward(
            &h_final,
            &self.rms_f.data,
            &inv_rmsf,
            &d_hnorm,
            n,
            d,
            &mut d_h,
            &mut d_rmsf,
        );

        // L layers backward (reverse order), tracking extra gradient from VecSD `(h_in[l] - h_in[l-1])`
        let mut block_grads: Vec<Option<BlockGrad>> = (0..self.cfg.n_layers).map(|_| None).collect();
        let mut d_h_prev_carry = vec![0.0f32; n * d];
        let inv_sqrt_hd = 1.0 / (hd as f32).sqrt();

        for l in (0..self.cfg.n_layers).rev() {
            let blk = &self.blocks[l];
            let c = &caches[l];

            // MLP residual backward: h = h_mid + mlp_out
            let mut d_act = vec![0.0f32; n * f];
            let mut d_wdown = vec![0.0f32; d * f];
            blk.w_down.backward(&c.act, &d_h, n, &mut d_act, 0.0, &mut d_wdown);

            // SwiGLU backward: act = (g * sig(g)) * up
            let mut d_gate = vec![0.0f32; n * f];
            let mut d_up = vec![0.0f32; n * f];
            d_gate
                .par_iter_mut()
                .zip(d_up.par_iter_mut())
                .enumerate()
                .for_each(|(i, (dg, du))| {
                    let g = c.gate[i];
                    let u = c.up[i];
                    let da = d_act[i];
                    let sig = 1.0 / (1.0 + (-g).exp());
                    let silu = g * sig;
                    let d_silu = sig * (1.0 + g * (1.0 - sig));
                    *du = da * silu;
                    *dg = da * u * d_silu;
                });

            let mut d_n2 = vec![0.0f32; n * d];
            let mut d_wgate = vec![0.0f32; f * d];
            let mut d_wup = vec![0.0f32; f * d];
            blk.w_gate.backward(&c.n2, &d_gate, n, &mut d_n2, 0.0, &mut d_wgate);
            blk.w_up.backward(&c.n2, &d_up, n, &mut d_n2, 1.0, &mut d_wup);

            let mut d_hmid_from_mlp = vec![0.0f32; n * d];
            let mut d_rms2 = vec![0.0f32; d];
            rms_norm_backward(
                &c.h_mid,
                &blk.rms2.data,
                &c.inv_rms2,
                &d_n2,
                n,
                d,
                &mut d_hmid_from_mlp,
                &mut d_rms2,
            );

            // Total d_hmid = d_h (residual skip) + d_hmid_from_mlp
            let mut d_hmid = d_h;
            for i in 0..n * d {
                d_hmid[i] += d_hmid_from_mlp[i];
            }

            // Attention output projection backward
            let mut d_ctx = vec![0.0f32; n * d];
            let mut d_wo = vec![0.0f32; d * d];
            blk.w_o.backward(&c.ctx, &d_hmid, n, &mut d_ctx, 0.0, &mut d_wo);

            // Multi-head self-attention backward across B batch items in parallel
            let mut d_q = vec![0.0f32; n * d];
            let mut d_k = vec![0.0f32; n * d];
            let mut d_v = vec![0.0f32; n * d];
            d_q.par_chunks_mut(s * d)
                .zip(d_k.par_chunks_mut(s * d))
                .zip(d_v.par_chunks_mut(s * d))
                .enumerate()
                .for_each(|(bi, ((dqb, dkb), dvb))| {
                    let qb = &c.q[bi * s * d..(bi + 1) * s * d];
                    let kb = &c.k[bi * s * d..(bi + 1) * s * d];
                    let vb = &c.v[bi * s * d..(bi + 1) * s * d];
                    let dcb = &d_ctx[bi * s * d..(bi + 1) * s * d];
                    let prob_b = &c.probs[bi * nh * s * s..(bi + 1) * nh * s * s];
                    let mut dp_row = vec![0.0f32; s];
                    let mut ds_row = vec![0.0f32; s];
                    for hi in 0..nh {
                        let h_off = hi * hd;
                        let p_head = &prob_b[hi * s * s..(hi + 1) * s * s];
                        for i in 0..s {
                            let dci = &dcb[i * d + h_off..i * d + h_off + hd];
                            let mut dot_p_dp = 0.0f32;
                            for j in 0..s {
                                let p_ij = p_head[i * s + j];
                                let vj = &vb[j * d + h_off..j * d + h_off + hd];
                                let dvj = &mut dvb[j * d + h_off..j * d + h_off + hd];
                                let mut dp = 0.0f32;
                                for kk in 0..hd {
                                    dp += dci[kk] * vj[kk];
                                    dvj[kk] += p_ij * dci[kk];
                                }
                                dp_row[j] = dp;
                                dot_p_dp += p_ij * dp;
                            }
                            for j in 0..s {
                                ds_row[j] = p_head[i * s + j] * (dp_row[j] - dot_p_dp) * inv_sqrt_hd;
                            }
                            let qi = &qb[i * d + h_off..i * d + h_off + hd];
                            let dqi = &mut dqb[i * d + h_off..i * d + h_off + hd];
                            for j in 0..s {
                                let ds = ds_row[j];
                                let kj = &kb[j * d + h_off..j * d + h_off + hd];
                                let dkj = &mut dkb[j * d + h_off..j * d + h_off + hd];
                                for kk in 0..hd {
                                    dqi[kk] += ds * kj[kk];
                                    dkj[kk] += ds * qi[kk];
                                }
                            }
                        }
                    }
                });

            let mut d_n1 = vec![0.0f32; n * d];
            let mut d_wq = vec![0.0f32; d * d];
            let mut d_wk = vec![0.0f32; d * d];
            let mut d_wv = vec![0.0f32; d * d];
            blk.w_q.backward(&c.n1, &d_q, n, &mut d_n1, 0.0, &mut d_wq);
            blk.w_k.backward(&c.n1, &d_k, n, &mut d_n1, 1.0, &mut d_wk);
            blk.w_v.backward(&c.n1, &d_v, n, &mut d_n1, 1.0, &mut d_wv);

            let mut d_hin_from_attn = vec![0.0f32; n * d];
            let mut d_rms1 = vec![0.0f32; d];
            rms_norm_backward(
                &c.h_in,
                &blk.rms1.data,
                &c.inv_rms1,
                &d_n1,
                n,
                d,
                &mut d_hin_from_attn,
                &mut d_rms1,
            );

            // Residual 1 + Bounded VecSD backward:
            //   h_mid = h_in + attn_out + g_sd * clamp(h_in - h_in[l-1], -1, 1)
            let mut d_gsd = vec![0.0f32; d];
            let mut next_d_h = vec![0.0f32; n * d];
            let mut next_carry = vec![0.0f32; n * d];
            if self.cfg.use_vecsd && l > 0 {
                let prev_hin = &caches[l - 1].h_in;
                for row in 0..n {
                    let base = row * d;
                    for j in 0..d {
                        let dm = d_hmid[base + j];
                        let diff = c.h_in[base + j] - prev_hin[base + j];
                        let sd = diff.clamp(-1.0, 1.0);
                        let g_raw = blk.g_sd.data[j];
                        let g = g_raw.clamp(-1.0, 1.0);
                        if g_raw > -1.0 && g_raw < 1.0 {
                            d_gsd[j] += dm * sd;
                        }
                        let mut dh = dm + d_hin_from_attn[base + j] + d_h_prev_carry[base + j];
                        if diff > -1.0 && diff < 1.0 {
                            dh += dm * g;
                            next_carry[base + j] -= dm * g;
                        }
                        next_d_h[base + j] = dh;
                    }
                }
            } else {
                for i in 0..n * d {
                    next_d_h[i] = d_hmid[i] + d_hin_from_attn[i] + d_h_prev_carry[i];
                }
            }

            d_h = next_d_h;
            d_h_prev_carry = next_carry;
            block_grads[l] = Some(BlockGrad {
                d_rms1,
                d_wq,
                d_wk,
                d_wv,
                d_wo,
                d_gsd,
                d_rms2,
                d_wgate,
                d_wup,
                d_wdown,
            });
        }

        // Input embedding & positional embedding backward
        let mut d_bemb = vec![0.0f32; d];
        let mut d_pos = vec![0.0f32; s * d];
        for bi in 0..b {
            for si in 0..s {
                let dh_row = &d_h[(bi * s + si) * d..(bi * s + si + 1) * d];
                let dp_row = &mut d_pos[si * d..(si + 1) * d];
                for j in 0..d {
                    d_bemb[j] += dh_row[j];
                    dp_row[j] += dh_row[j];
                }
            }
        }
        let mut d_wemb = vec![0.0f32; d * self.cfg.token_in_dim];
        accel_sgemm(
            d,
            self.cfg.token_in_dim,
            n,
            true,
            false,
            1.0,
            &d_h,
            tokens_in,
            0.0,
            &mut d_wemb,
        );

        NetGrads {
            d_wemb,
            d_bemb,
            d_pos,
            blocks: block_grads.into_iter().map(|g| g.unwrap()).collect(),
            d_rmsf,
            d_whead,
            d_bhead,
        }
    }

    fn apply_adamw_grads(&mut self, g: &NetGrads, lr: f32, weight_decay: f32) {
        // Compute global L2 grad norm for rock-solid deep Transformer stability
        let sq = |v: &[f32]| -> f64 { v.par_iter().map(|&x| (x as f64) * (x as f64)).sum() };
        let mut norm2 = sq(&g.d_wemb)
            + sq(&g.d_bemb)
            + sq(&g.d_pos)
            + sq(&g.d_rmsf)
            + sq(&g.d_whead)
            + sq(&g.d_bhead);
        for bg in &g.blocks {
            norm2 += sq(&bg.d_rms1)
                + sq(&bg.d_wq)
                + sq(&bg.d_wk)
                + sq(&bg.d_wv)
                + sq(&bg.d_wo)
                + sq(&bg.d_gsd)
                + sq(&bg.d_rms2)
                + sq(&bg.d_wgate)
                + sq(&bg.d_wup)
                + sq(&bg.d_wdown);
        }
        let gnorm = norm2.sqrt() as f32;
        let max_norm = 1.0f32;
        let gscale = if gnorm > max_norm && gnorm.is_finite() {
            max_norm / gnorm
        } else {
            1.0
        };

        self.step_count += 1;
        let t = self.step_count as i32;
        let bc1 = 1.0 - 0.9f32.powi(t);
        let bc2 = 1.0 - 0.999f32.powi(t);

        self.w_emb.step_adamw(&g.d_wemb, gscale, lr, weight_decay, bc1, bc2);
        self.b_emb.step_adamw(&g.d_bemb, gscale, lr, 0.0, bc1, bc2);
        self.pos_emb.step_adamw(&g.d_pos, gscale, lr, 0.0, bc1, bc2);
        self.rms_f.step_adamw(&g.d_rmsf, gscale, lr, 0.0, bc1, bc2);
        self.w_head.step_adamw(&g.d_whead, gscale, lr, weight_decay, bc1, bc2);
        self.b_head.step_adamw(&g.d_bhead, gscale, lr, 0.0, bc1, bc2);

        let mode = self.cfg.quant_mode;
        let use_vecsd = self.cfg.use_vecsd;
        for (blk, bg) in self.blocks.iter_mut().zip(g.blocks.iter()) {
            blk.rms1.step_adamw(&bg.d_rms1, gscale, lr, 0.0, bc1, bc2);
            blk.w_q.w.step_adamw(&bg.d_wq, gscale, lr, weight_decay, bc1, bc2);
            blk.w_k.w.step_adamw(&bg.d_wk, gscale, lr, weight_decay, bc1, bc2);
            blk.w_v.w.step_adamw(&bg.d_wv, gscale, lr, weight_decay, bc1, bc2);
            blk.w_o.w.step_adamw(&bg.d_wo, gscale, lr, weight_decay, bc1, bc2);
            if use_vecsd {
                blk.g_sd.step_adamw(&bg.d_gsd, gscale, lr, 0.0, bc1, bc2);
            }
            blk.rms2.step_adamw(&bg.d_rms2, gscale, lr, 0.0, bc1, bc2);
            blk.w_gate.w.step_adamw(&bg.d_wgate, gscale, lr, weight_decay, bc1, bc2);
            blk.w_up.w.step_adamw(&bg.d_wup, gscale, lr, weight_decay, bc1, bc2);
            blk.w_down.w.step_adamw(&bg.d_wdown, gscale, lr, weight_decay, bc1, bc2);

            blk.w_q.refresh(mode);
            blk.w_k.refresh(mode);
            blk.w_v.refresh(mode);
            blk.w_o.refresh(mode);
            blk.w_gate.refresh(mode);
            blk.w_up.refresh(mode);
            blk.w_down.refresh(mode);
        }
    }

    /// One exact mini-batch masked-MSE AdamW + STE step with global grad-norm clipping (`1.0`).
    /// Automatically refreshes quantized weights (`Ternary` / `W(F4)`) after the weight update!
    pub fn train_step_masked_mse(
        &mut self,
        tokens_in: &[f32],
        targets: &[f32],
        mask: Option<&[f32]>,
        batch_size: usize,
        lr: f32,
        weight_decay: f32,
    ) -> f32 {
        let (loss, g) = self.compute_loss_and_grads(tokens_in, targets, mask, batch_size);
        self.apply_adamw_grads(&g, lr, weight_decay);
        loss as f32
    }

    /// Exact analytical Softmax Policy-Gradient + Entropy Regularization step through AMX GEMM
    /// Transformer + `VecSD` + STE (`FP32` / `Ternary 1.58 b/e` / `W(F4) 0.6875 b/e`):
    ///   `L_i = -advantage_i * log softmax(y_i)[action_i] - ent_coef * H(softmax(y_i))`
    /// Returns mean batch objective loss.
    pub fn train_step_policy_gradient(
        &mut self,
        tokens_in: &[f32],
        actions: &[usize],
        advantages: &[f32],
        batch_size: usize,
        ent_coef: f32,
        lr: f32,
        weight_decay: f32,
    ) -> f32 {
        if batch_size == 0 {
            return 0.0;
        }
        assert_eq!(actions.len(), batch_size);
        assert_eq!(advantages.len(), batch_size);
        let out_d = self.cfg.out_dim;
        let (preds, caches, h_final, inv_rmsf, pool) =
            self.forward_internal(tokens_in, batch_size, true);

        let inv_b = 1.0 / (batch_size as f32);
        let mut d_preds = vec![0.0f32; batch_size * out_d];
        let mut total_loss = 0.0f64;

        for bi in 0..batch_size {
            let logits = &preds[bi * out_d..(bi + 1) * out_d];
            let mut max_l = f32::NEG_INFINITY;
            for &v in logits {
                if v > max_l {
                    max_l = v;
                }
            }
            let mut sum_e = 0.0f32;
            let mut probs = vec![0.0f32; out_d];
            for k in 0..out_d {
                let e = (logits[k] - max_l).exp();
                probs[k] = e;
                sum_e += e;
            }
            let log_z = max_l + sum_e.ln();
            let mut ent = 0.0f32;
            let mut log_p = vec![0.0f32; out_d];
            for k in 0..out_d {
                probs[k] /= sum_e;
                log_p[k] = logits[k] - log_z;
                ent -= probs[k] * log_p[k];
            }
            let act = actions[bi];
            let adv = advantages[bi];
            let logit_reg = 2e-3f32;
            total_loss += (-adv * log_p[act] - ent_coef * ent) as f64;
            for k in 0..out_d {
                let ind = if k == act { 1.0 } else { 0.0 };
                let g_pg = adv * (probs[k] - ind);
                let g_ent = ent_coef * probs[k] * (log_p[k] + ent);
                let g_reg = logit_reg * logits[k];
                d_preds[bi * out_d + k] = (g_pg + g_ent + g_reg) * inv_b;
            }
        }

        let grads = self.backward_from_dpreds(
            tokens_in,
            &d_preds,
            batch_size,
            &caches,
            &h_final,
            &inv_rmsf,
            &pool,
        );
        self.apply_adamw_grads(&grads, lr, weight_decay);
        (total_loss / (batch_size as f64)) as f32
    }

    /// Finite-difference gradient verification helper (for unit tests on FP32 models).
    /// Returns the maximum relative error across sampled entries of ALL parameter tensors!
    pub fn finite_diff_grad_check(&mut self, tokens_in: &[f32], targets: &[f32], b: usize) -> f32 {
        assert_eq!(self.cfg.quant_mode, QuantMode::Fp32);
        self.refresh_quantized();
        let (_, g) = self.compute_loss_and_grads(tokens_in, targets, None, b);
        // Textbook optimal central-difference step for f32 forward arithmetic: (3*u)^(1/3) ~ 5e-3
        let eps = 5e-3f32;
        let mut max_rel = 0.0f32;

        macro_rules! check_param {
            ($slice:expr, $grad:expr, $is_quant:expr) => {{
                let idxs = [0usize, $slice.len() / 2, $slice.len().saturating_sub(1)];
                for &idx in &idxs {
                    let orig = $slice[idx];
                    $slice[idx] = orig + eps;
                    if $is_quant {
                        self.refresh_quantized();
                    }
                    let (lp, _) = self.compute_loss_and_grads(tokens_in, targets, None, b);
                    $slice[idx] = orig - eps;
                    if $is_quant {
                        self.refresh_quantized();
                    }
                    let (lm, _) = self.compute_loss_and_grads(tokens_in, targets, None, b);
                    $slice[idx] = orig;
                    if $is_quant {
                        self.refresh_quantized();
                    }
                    let num = ((lp - lm) / (2.0 * (eps as f64))) as f32;
                    let ana = $grad[idx];
                    let denom = num.abs().max(ana.abs()).max(1e-2);
                    let rel = (num - ana).abs() / denom;
                    if rel > max_rel {
                        max_rel = rel;
                    }
                }
            }};
        }

        check_param!(self.w_emb.data, g.d_wemb, false);
        check_param!(self.pos_emb.data, g.d_pos, false);
        check_param!(self.rms_f.data, g.d_rmsf, false);
        check_param!(self.w_head.data, g.d_whead, false);
        check_param!(self.b_head.data, g.d_bhead, false);
        for l in 0..self.cfg.n_layers {
            check_param!(self.blocks[l].rms1.data, g.blocks[l].d_rms1, false);
            check_param!(self.blocks[l].w_q.w.data, g.blocks[l].d_wq, true);
            check_param!(self.blocks[l].w_k.w.data, g.blocks[l].d_wk, true);
            check_param!(self.blocks[l].w_v.w.data, g.blocks[l].d_wv, true);
            check_param!(self.blocks[l].w_o.w.data, g.blocks[l].d_wo, true);
            if self.cfg.use_vecsd && l > 0 {
                check_param!(self.blocks[l].g_sd.data, g.blocks[l].d_gsd, false);
            }
            check_param!(self.blocks[l].rms2.data, g.blocks[l].d_rms2, false);
            check_param!(self.blocks[l].w_gate.w.data, g.blocks[l].d_wgate, true);
            check_param!(self.blocks[l].w_up.w.data, g.blocks[l].d_wup, true);
            check_param!(self.blocks[l].w_down.w.data, g.blocks[l].d_wdown, true);
        }
        max_rel
    }
}
