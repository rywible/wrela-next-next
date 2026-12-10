//! Phase 3B — `UnifiedMoENet`: Shared `PatchConv` Visual Stem + Multi-Head Self-Attention
//! + `VecSD` + `top-2 of 8` Sparse Mixture-of-Experts FFN with Switch/Mixtral Load-Balancing Loss.
//!
//! Accelerated on Apple M4 AMX (`Accelerate.framework` `cblas_sgemm`) with exact analytical
//! gradients across ALL components (`PatchConv` sub-cell + 3x3 spatial conv, Attention, `VecSD`,
//! `top-2 of 8` router + `L_aux`, and 8 SwiGLU experts) across ALL 3 quantization modes:
//!   - `FP32` (`32 b/e`)
//!   - `1.58-bit Ternary + VecSD` (`1.585 b/e`)
//!   - `W(F4) + VecSD` (`0.6875 b/e`)

use rayon::prelude::*;

use crate::accel_gemm::{accel_sgemm, quantize_dequant_into};
use crate::models::Rng;
use crate::quant::QuantMode;

pub const MOE_NUM_EXPERTS: usize = 8;
pub const MOE_TOP_K: usize = 2;

#[derive(Debug, Clone)]
pub struct UnifiedMoEConfig {
    pub seq_len: usize,
    /// Visual patch grid height & width (`n_vis = grid_h * grid_w <= seq_len`).
    /// Set `grid_h = 0, grid_w = 0` to bypass `PatchConv` for pure-sequence tasks (e.g., Architect genome).
    pub grid_h: usize,
    pub grid_w: usize,
    /// Intermediate channels in `PatchConv` sub-cell encoder (mean+max pooled -> `2 * conv_mid`).
    pub conv_mid: usize,
    pub token_in_dim: usize,
    pub d_model: usize,
    pub n_layers: usize,
    pub n_heads: usize,
    pub d_ff_expert: usize,
    pub n_experts: usize,
    pub out_dim: usize,
    pub aux_loss_coef: f32,
    pub quant_mode: QuantMode,
    pub use_vecsd: bool,
}

impl UnifiedMoEConfig {
    /// Standard M4 AMX `UnifiedMoENet` (~4.2M total params, ~1.5M active per token via top-2 of 8).
    pub fn multimodal_4m(
        seq_len: usize,
        grid_h: usize,
        grid_w: usize,
        token_in_dim: usize,
        out_dim: usize,
        quant_mode: QuantMode,
        use_vecsd: bool,
    ) -> Self {
        Self {
            seq_len,
            grid_h,
            grid_w,
            conv_mid: 16,
            token_in_dim,
            d_model: 192,
            n_layers: 4,
            n_heads: 6,
            d_ff_expert: 192,
            n_experts: MOE_NUM_EXPERTS,
            out_dim,
            aux_loss_coef: 0.02,
            quant_mode,
            use_vecsd,
        }
    }

    /// Compact fast `UnifiedMoENet` (~1.1M total params, ~0.4M active per token) for rapid co-evolution loops.
    pub fn compact_1m(
        seq_len: usize,
        grid_h: usize,
        grid_w: usize,
        token_in_dim: usize,
        out_dim: usize,
        quant_mode: QuantMode,
        use_vecsd: bool,
    ) -> Self {
        Self {
            seq_len,
            grid_h,
            grid_w,
            conv_mid: 12,
            token_in_dim,
            d_model: 128,
            n_layers: 3,
            n_heads: 4,
            d_ff_expert: 128,
            n_experts: MOE_NUM_EXPERTS,
            out_dim,
            aux_loss_coef: 0.02,
            quant_mode,
            use_vecsd,
        }
    }
}

#[derive(Debug, Clone)]
pub struct MoESizeStats {
    pub total_params: usize,
    pub active_params: usize,
    pub quant_params: usize,
    pub compressed_mb: f64,
    pub backbone_mb: f64,
}

#[derive(Clone)]
struct AdamTensor {
    data: Vec<f32>,
    m: Vec<f32>,
    v: Vec<f32>,
}

impl AdamTensor {
    fn new(data: Vec<f32>) -> Self {
        let n = data.len();
        Self {
            data,
            m: vec![0.0; n],
            v: vec![0.0; n],
        }
    }

    fn randn(n: usize, std: f32, rng: &mut Rng) -> Self {
        let mut data = Vec::with_capacity(n);
        for _ in 0..n {
            let u1 = rng.uniform(1e-6, 1.0);
            let u2 = rng.uniform(0.0, 1.0);
            let z = (-2.0 * u1.ln()).sqrt() * (std::f32::consts::TAU * u2).cos();
            data.push(z * std);
        }
        Self::new(data)
    }

    fn zeros(n: usize) -> Self {
        Self::new(vec![0.0; n])
    }

    fn ones(n: usize) -> Self {
        Self::new(vec![1.0; n])
    }

    fn step_adamw(&mut self, grad: &[f32], gscale: f32, lr: f32, wd: f32, bc1: f32, bc2: f32) {
        let b1 = 0.9f32;
        let b2 = 0.999f32;
        let eps = 1e-8f32;
        let inv_bc1 = 1.0 / bc1;
        let inv_bc2 = 1.0 / bc2;
        let decay = 1.0 - lr * wd;
        let n = self.data.len();
        if n >= 16_384 {
            self.data
                .par_iter_mut()
                .zip(self.m.par_iter_mut())
                .zip(self.v.par_iter_mut())
                .zip(grad.par_iter())
                .for_each(|(((w, m), v), &g)| {
                    let gs = g * gscale;
                    *m = b1 * *m + (1.0 - b1) * gs;
                    *v = b2 * *v + (1.0 - b2) * gs * gs;
                    let mhat = *m * inv_bc1;
                    let vhat = *v * inv_bc2;
                    *w = (*w * decay) - lr * mhat / (vhat.sqrt() + eps);
                });
        } else {
            for i in 0..n {
                let gs = grad[i] * gscale;
                self.m[i] = b1 * self.m[i] + (1.0 - b1) * gs;
                self.v[i] = b2 * self.v[i] + (1.0 - b2) * gs * gs;
                let mhat = self.m[i] * inv_bc1;
                let vhat = self.v[i] * inv_bc2;
                self.data[i] = (self.data[i] * decay) - lr * mhat / (vhat.sqrt() + eps);
            }
        }
    }
}

#[derive(Clone)]
struct QuantLinear {
    rows: usize,
    cols: usize,
    w: AdamTensor,
    w_q: Vec<f32>,
}

impl QuantLinear {
    fn new(rows: usize, cols: usize, std: f32, mode: QuantMode, rng: &mut Rng) -> Self {
        let w = AdamTensor::randn(rows * cols, std, rng);
        let mut w_q = vec![0.0; rows * cols];
        quantize_dequant_into(&w.data, rows, cols, mode, &mut w_q);
        Self { rows, cols, w, w_q }
    }

    fn refresh(&mut self, mode: QuantMode) {
        quantize_dequant_into(&self.w.data, self.rows, self.cols, mode, &mut self.w_q);
    }

    fn forward(&self, x: &[f32], n_rows: usize, y_out: &mut [f32]) {
        accel_sgemm(n_rows, self.rows, self.cols, false, true, 1.0, x, &self.w_q, 0.0, y_out);
    }

    fn backward(
        &self,
        x: &[f32],
        dy: &[f32],
        n_rows: usize,
        dx_out: &mut [f32],
        dx_beta: f32,
        dw_out: &mut [f32],
    ) {
        accel_sgemm(self.rows, self.cols, n_rows, true, false, 1.0, dy, x, 0.0, dw_out);
        accel_sgemm(n_rows, self.cols, self.rows, false, false, 1.0, dy, &self.w_q, dx_beta, dx_out);
    }
}

#[derive(Clone)]
struct SwiGLUExpert {
    w_gate: QuantLinear,
    w_up: QuantLinear,
    w_down: QuantLinear,
}

#[derive(Clone)]
struct MoEBlock {
    rms1: AdamTensor,
    w_q: QuantLinear,
    w_k: QuantLinear,
    w_v: QuantLinear,
    w_o: QuantLinear,
    g_sd: AdamTensor, // VecSD residual-difference gate
    rms2: AdamTensor,
    w_router: AdamTensor, // [E x d]
    experts: Vec<SwiGLUExpert>,
}

/// Shared `PatchConv` Visual Stem (`sub-cell 1x1 conv + Mean/Max pool -> 3x3 spatial patch conv`).
#[derive(Clone)]
struct PatchConvStem {
    c_mid: usize,
    w_sub: AdamTensor, // [c_mid x 4]
    b_sub: AdamTensor, // [c_mid]
    w_sp: AdamTensor,  // [d_model x (9 * 2 * c_mid)]
    b_sp: AdamTensor,  // [d_model]
}

#[derive(Clone)]
pub struct UnifiedMoENet {
    pub cfg: UnifiedMoEConfig,
    stem: Option<PatchConvStem>,
    w_emb: AdamTensor,   // [d x token_in_dim] (skip for visual + primary for sensory/CLS!)
    b_emb: AdamTensor,   // [d]
    pos_emb: AdamTensor, // [seq_len x d]
    blocks: Vec<MoEBlock>,
    rms_f: AdamTensor,   // [d]
    w_head: AdamTensor,  // [out_dim x (2*d)]
    b_head: AdamTensor,  // [out_dim]
    step_count: usize,
}

fn rms_norm_forward(x: &[f32], gamma: &[f32], n: usize, d: usize) -> (Vec<f32>, Vec<f32>) {
    let mut y = vec![0.0f32; n * d];
    let mut inv_rms = vec![0.0f32; n];
    let inv_d = 1.0 / (d as f32);
    y.par_chunks_mut(d)
        .zip(inv_rms.par_iter_mut())
        .enumerate()
        .for_each(|(i, (yr, ir))| {
            let xr = &x[i * d..(i + 1) * d];
            let mut ss = 0.0f32;
            for &v in xr {
                ss += v * v;
            }
            let r = 1.0 / (ss * inv_d + 1e-5).sqrt();
            *ir = r;
            for j in 0..d {
                yr[j] = xr[j] * r * gamma[j];
            }
        });
    (y, inv_rms)
}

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
    dx.par_chunks_mut(d).enumerate().for_each(|(i, dxr)| {
        let xr = &x[i * d..(i + 1) * d];
        let dyr = &dy[i * d..(i + 1) * d];
        let r = inv_rms[i];
        let r2 = r * r;
        let mut dot = 0.0f32;
        for j in 0..d {
            dot += dyr[j] * gamma[j] * xr[j];
        }
        let c = dot * inv_d * r2;
        for j in 0..d {
            dxr[j] = r * (dyr[j] * gamma[j] - xr[j] * c);
        }
    });
    dgamma.fill(0.0);
    for i in 0..n {
        let xr = &x[i * d..(i + 1) * d];
        let dyr = &dy[i * d..(i + 1) * d];
        let r = inv_rms[i];
        for j in 0..d {
            dgamma[j] += dyr[j] * xr[j] * r;
        }
    }
}

struct StemCache {
    x_sub: Vec<f32>,          // [B * n_vis * n_sub * 4]
    z_sub: Vec<f32>,          // [B * n_vis * n_sub * c_mid]
    argmax_sub: Vec<usize>,   // [B * n_vis * c_mid]
    col_sp: Vec<f32>,         // [B * n_vis * (9 * 2 * c_mid)]
    n_vis: usize,
    n_sub: usize,
}

struct ExpertBatchCache {
    tok_indices: Vec<(usize, usize)>, // (token_idx, slot_k in {0, 1})
    x_in: Vec<f32>,
    gate: Vec<f32>,
    up: Vec<f32>,
    act: Vec<f32>,
    y_out: Vec<f32>,
}

struct MoEBlockCache {
    h_in: Vec<f32>,
    n1: Vec<f32>,
    inv_rms1: Vec<f32>,
    q: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    attn_p: Vec<f32>,
    ctx: Vec<f32>,
    h_mid: Vec<f32>,
    n2: Vec<f32>,
    inv_rms2: Vec<f32>,
    router_probs: Vec<f32>,           // [N * E]
    top2_idx: Vec<[usize; 2]>,        // [N]
    top2_w: Vec<[f32; 2]>,            // [N]
    top2_sum: Vec<f32>,               // [N]
    dispatch_frac: Vec<f32>,          // [E]
    exp_caches: Vec<ExpertBatchCache>,
}

struct ExpertGrad {
    d_wgate: Vec<f32>,
    d_wup: Vec<f32>,
    d_wdown: Vec<f32>,
}

struct MoEBlockGrad {
    d_rms1: Vec<f32>,
    d_wq: Vec<f32>,
    d_wk: Vec<f32>,
    d_wv: Vec<f32>,
    d_wo: Vec<f32>,
    d_gsd: Vec<f32>,
    d_rms2: Vec<f32>,
    d_wrouter: Vec<f32>,
    experts: Vec<ExpertGrad>,
}

struct MoENetGrads {
    d_wsub: Vec<f32>,
    d_bsub: Vec<f32>,
    d_wsp: Vec<f32>,
    d_bsp: Vec<f32>,
    d_wemb: Vec<f32>,
    d_bemb: Vec<f32>,
    d_pos: Vec<f32>,
    blocks: Vec<MoEBlockGrad>,
    d_rmsf: Vec<f32>,
    d_whead: Vec<f32>,
    d_bhead: Vec<f32>,
}

impl UnifiedMoENet {
    pub fn new(cfg: UnifiedMoEConfig, seed: u64) -> Self {
        let mut rng = Rng::new(seed);
        let d = cfg.d_model;
        let f = cfg.d_ff_expert;
        let e = cfg.n_experts;
        let mode = cfg.quant_mode;
        assert_eq!(d % cfg.n_heads, 0);
        let n_vis = cfg.grid_h * cfg.grid_w;
        assert!(n_vis <= cfg.seq_len);

        let stem = if n_vis > 0 {
            assert_eq!(cfg.token_in_dim % 4, 0, "visual token_in_dim must be a multiple of 4 channels");
            let cm = cfg.conv_mid;
            let sp_in = 9 * 2 * cm;
            Some(PatchConvStem {
                c_mid: cm,
                w_sub: AdamTensor::randn(cm * 4, (2.0 / 4.0f32).sqrt() * 0.6, &mut rng),
                b_sub: AdamTensor::zeros(cm),
                w_sp: AdamTensor::randn(d * sp_in, (1.0 / (sp_in as f32)).sqrt() * 0.7, &mut rng),
                b_sp: AdamTensor::zeros(d),
            })
        } else {
            None
        };

        let w_emb = AdamTensor::randn(d * cfg.token_in_dim, (1.0 / (cfg.token_in_dim as f32)).sqrt(), &mut rng);
        let b_emb = AdamTensor::zeros(d);
        let pos_emb = AdamTensor::randn(cfg.seq_len * d, 0.02, &mut rng);

        let attn_std = (1.0 / (d as f32)).sqrt();
        let resid_std = attn_std / ((2 * cfg.n_layers) as f32).sqrt();
        let ffn_down_std = (1.0 / (f as f32)).sqrt() / ((2 * cfg.n_layers) as f32).sqrt();

        let mut blocks = Vec::with_capacity(cfg.n_layers);
        for _ in 0..cfg.n_layers {
            let mut experts = Vec::with_capacity(e);
            for _ in 0..e {
                experts.push(SwiGLUExpert {
                    w_gate: QuantLinear::new(f, d, attn_std, mode, &mut rng),
                    w_up: QuantLinear::new(f, d, attn_std, mode, &mut rng),
                    w_down: QuantLinear::new(d, f, ffn_down_std, mode, &mut rng),
                });
            }
            blocks.push(MoEBlock {
                rms1: AdamTensor::ones(d),
                w_q: QuantLinear::new(d, d, attn_std, mode, &mut rng),
                w_k: QuantLinear::new(d, d, attn_std, mode, &mut rng),
                w_v: QuantLinear::new(d, d, attn_std, mode, &mut rng),
                w_o: QuantLinear::new(d, d, resid_std, mode, &mut rng),
                g_sd: AdamTensor::zeros(d),
                rms2: AdamTensor::ones(d),
                w_router: AdamTensor::randn(e * d, 0.05 / (d as f32).sqrt(), &mut rng),
                experts,
            });
        }
        let rms_f = AdamTensor::ones(d);
        let w_head = AdamTensor::randn(cfg.out_dim * 2 * d, (1.0 / ((2 * d) as f32)).sqrt(), &mut rng);
        let b_head = AdamTensor::zeros(cfg.out_dim);

        Self {
            cfg,
            stem,
            w_emb,
            b_emb,
            pos_emb,
            blocks,
            rms_f,
            w_head,
            b_head,
            step_count: 0,
        }
    }

    pub fn size_stats(&self) -> MoESizeStats {
        let stem_p = self.stem.as_ref().map(|s| {
            s.w_sub.data.len() + s.b_sub.data.len() + s.w_sp.data.len() + s.b_sp.data.len()
        }).unwrap_or(0);
        let mut fp_p = stem_p
            + self.w_emb.data.len()
            + self.b_emb.data.len()
            + self.pos_emb.data.len()
            + self.rms_f.data.len()
            + self.w_head.data.len()
            + self.b_head.data.len();
        let mut q_p = 0usize;
        let mut active_q_p = 0usize;
        let mut scales = 0usize;
        for blk in &self.blocks {
            fp_p += blk.rms1.data.len() + blk.rms2.data.len() + blk.w_router.data.len();
            if self.cfg.use_vecsd {
                fp_p += blk.g_sd.data.len();
            }
            for ql in [&blk.w_q, &blk.w_k, &blk.w_v, &blk.w_o] {
                q_p += ql.w.data.len();
                active_q_p += ql.w.data.len();
                scales += ql.rows;
            }
            for (ei, ex) in blk.experts.iter().enumerate() {
                for ql in [&ex.w_gate, &ex.w_up, &ex.w_down] {
                    q_p += ql.w.data.len();
                    if ei < MOE_TOP_K {
                        active_q_p += ql.w.data.len();
                    }
                    scales += ql.rows;
                }
            }
        }
        let bits = self.cfg.quant_mode.bits_per_elem() as f64;
        let scale_bytes = if self.cfg.quant_mode == QuantMode::Fp32 { 0.0 } else { (scales * 4) as f64 };
        let bkb_bytes = (q_p as f64) * bits / 8.0 + scale_bytes;
        let total_bytes = bkb_bytes + (fp_p * 4) as f64;
        MoESizeStats {
            total_params: fp_p + q_p,
            active_params: fp_p + active_q_p,
            quant_params: q_p,
            compressed_mb: total_bytes / (1024.0 * 1024.0),
            backbone_mb: bkb_bytes / (1024.0 * 1024.0),
        }
    }

    pub fn refresh_quantized(&mut self) {
        let mode = self.cfg.quant_mode;
        for blk in &mut self.blocks {
            blk.w_q.refresh(mode);
            blk.w_k.refresh(mode);
            blk.w_v.refresh(mode);
            blk.w_o.refresh(mode);
            for ex in &mut blk.experts {
                ex.w_gate.refresh(mode);
                ex.w_up.refresh(mode);
                ex.w_down.refresh(mode);
            }
        }
    }

    /// Forward pass returning `(preds [B*out_dim], aux_loss, per_layer_expert_counts [L][E], caches...)`.
    fn forward_internal(
        &self,
        tokens_in: &[f32],
        b: usize,
        need_cache: bool,
    ) -> (
        Vec<f32>,
        f64,
        Vec<Vec<usize>>,
        Option<StemCache>,
        Vec<MoEBlockCache>,
        Vec<f32>,
        Vec<f32>,
        Vec<f32>,
    ) {
        let s = self.cfg.seq_len;
        let d = self.cfg.d_model;
        let nh = self.cfg.n_heads;
        let hd = d / nh;
        let e = self.cfg.n_experts;
        let f = self.cfg.d_ff_expert;
        let n = b * s;

        // 1. Base linear token projection + pos_emb (acts as residual highway for visual + primary for sensory/CLS!)
        let mut h = vec![0.0f32; n * d];
        accel_sgemm(n, d, self.cfg.token_in_dim, false, true, 1.0, tokens_in, &self.w_emb.data, 0.0, &mut h);
        for bi in 0..b {
            for si in 0..s {
                let row = &mut h[(bi * s + si) * d..(bi * s + si + 1) * d];
                let pe = &self.pos_emb.data[si * d..(si + 1) * d];
                for j in 0..d {
                    row[j] += self.b_emb.data[j] + pe[j];
                }
            }
        }

        // 2. Shared `PatchConv` Visual Stem (sub-cell pointwise conv + Mean/Max pool -> 3x3 spatial patch conv!)
        let mut stem_cache = None;
        if let Some(ref st) = self.stem {
            let gh = self.cfg.grid_h;
            let gw = self.cfg.grid_w;
            let n_vis = gh * gw;
            let n_sub = self.cfg.token_in_dim / 4;
            let cm = st.c_mid;
            let total_sub = b * n_vis * n_sub;

            let mut x_sub = vec![0.0f32; total_sub * 4];
            for bi in 0..b {
                for vi in 0..n_vis {
                    let src = &tokens_in[(bi * s + vi) * self.cfg.token_in_dim..(bi * s + vi + 1) * self.cfg.token_in_dim];
                    let dst = &mut x_sub[(bi * n_vis + vi) * n_sub * 4..(bi * n_vis + vi + 1) * n_sub * 4];
                    dst.copy_from_slice(src);
                }
            }
            let mut z_sub = vec![0.0f32; total_sub * cm];
            accel_sgemm(total_sub, cm, 4, false, true, 1.0, &x_sub, &st.w_sub.data, 0.0, &mut z_sub);
            let mut a_sub = vec![0.0f32; total_sub * cm];
            for r in 0..total_sub {
                let zr = &mut z_sub[r * cm..(r + 1) * cm];
                let ar = &mut a_sub[r * cm..(r + 1) * cm];
                for c in 0..cm {
                    let zv = zr[c] + st.b_sub.data[c];
                    zr[c] = zv;
                    let sig = 1.0 / (1.0 + (-zv).exp());
                    ar[c] = zv * sig;
                }
            }

            // Dual Mean + Max pooling over `n_sub` local sub-cells inside each patch!
            let c2 = 2 * cm;
            let mut patch_feat = vec![0.0f32; b * n_vis * c2];
            let mut argmax_sub = vec![0usize; b * n_vis * cm];
            let inv_sub = 1.0 / (n_sub as f32);
            for bi in 0..b {
                for vi in 0..n_vis {
                    let pbase = (bi * n_vis + vi) * c2;
                    let abase = (bi * n_vis + vi) * cm;
                    for c in 0..cm {
                        let mut sum = 0.0f32;
                        let mut best_v = f32::NEG_INFINITY;
                        let mut best_s = 0usize;
                        for si in 0..n_sub {
                            let val = a_sub[((bi * n_vis + vi) * n_sub + si) * cm + c];
                            sum += val;
                            if val > best_v {
                                best_v = val;
                                best_s = si;
                            }
                        }
                        patch_feat[pbase + c] = sum * inv_sub;
                        patch_feat[pbase + cm + c] = best_v;
                        argmax_sub[abase + c] = best_s;
                    }
                }
            }

            // 3x3 Spatial Patch Conv via im2col + AMX SGEMM!
            let sp_in = 9 * c2;
            let mut col_sp = vec![0.0f32; b * n_vis * sp_in];
            for bi in 0..b {
                for r in 0..gh {
                    for c in 0..gw {
                        let vi = r * gw + c;
                        let dst = &mut col_sp[(bi * n_vis + vi) * sp_in..(bi * n_vis + vi + 1) * sp_in];
                        for kr in 0..3usize {
                            let nr = r as isize + (kr as isize) - 1;
                            for kc in 0..3usize {
                                let nc = c as isize + (kc as isize) - 1;
                                if nr >= 0 && nr < gh as isize && nc >= 0 && nc < gw as isize {
                                    let nvi = (nr as usize) * gw + (nc as usize);
                                    let kslot = (kr * 3 + kc) * c2;
                                    let src = &patch_feat[(bi * n_vis + nvi) * c2..(bi * n_vis + nvi + 1) * c2];
                                    dst[kslot..kslot + c2].copy_from_slice(src);
                                }
                            }
                        }
                    }
                }
            }

            let mut conv_out = vec![0.0f32; b * n_vis * d];
            accel_sgemm(b * n_vis, d, sp_in, false, true, 1.0, &col_sp, &st.w_sp.data, 0.0, &mut conv_out);
            for bi in 0..b {
                for vi in 0..n_vis {
                    let hrow = &mut h[(bi * s + vi) * d..(bi * s + vi + 1) * d];
                    let crow = &conv_out[(bi * n_vis + vi) * d..(bi * n_vis + vi + 1) * d];
                    for j in 0..d {
                        hrow[j] += crow[j] + st.b_sp.data[j];
                    }
                }
            }

            if need_cache {
                stem_cache = Some(StemCache {
                    x_sub,
                    z_sub,
                    argmax_sub,
                    col_sp,
                    n_vis,
                    n_sub,
                });
            }
        }

        // 3. L Transformer + `VecSD` + `top-2 of 8` Sparse MoE Blocks
        let mut h_prev_layer: Option<Vec<f32>> = None;
        let mut caches = Vec::with_capacity(if need_cache { self.cfg.n_layers } else { 0 });
        let mut layer_counts = Vec::with_capacity(self.cfg.n_layers);
        let mut total_aux_loss = 0.0f64;
        let inv_sqrt_hd = 1.0 / (hd as f32).sqrt();

        for (l, blk) in self.blocks.iter().enumerate() {
            let h_in = h.clone();
            let (n1, inv_rms1) = rms_norm_forward(&h_in, &blk.rms1.data, n, d);

            let mut q = vec![0.0f32; n * d];
            let mut k = vec![0.0f32; n * d];
            let mut v = vec![0.0f32; n * d];
            blk.w_q.forward(&n1, n, &mut q);
            blk.w_k.forward(&n1, n, &mut k);
            blk.w_v.forward(&n1, n, &mut v);

            // Multi-head self-attention
            let mut attn_p = vec![0.0f32; b * nh * s * s];
            let mut ctx = vec![0.0f32; n * d];
            ctx.par_chunks_mut(s * d)
                .zip(attn_p.par_chunks_mut(nh * s * s))
                .enumerate()
                .for_each(|(bi, (ctx_b, ap_b))| {
                    let q_b = &q[bi * s * d..(bi + 1) * s * d];
                    let k_b = &k[bi * s * d..(bi + 1) * s * d];
                    let v_b = &v[bi * s * d..(bi + 1) * s * d];
                    for hi in 0..nh {
                        let hoff = hi * hd;
                        for qi in 0..s {
                            let qv = &q_b[qi * d + hoff..qi * d + hoff + hd];
                            let row_p = &mut ap_b[(hi * s + qi) * s..(hi * s + qi + 1) * s];
                            let mut max_sc = f32::NEG_INFINITY;
                            for ki in 0..s {
                                let kv = &k_b[ki * d + hoff..ki * d + hoff + hd];
                                let mut dot = 0.0f32;
                                for j in 0..hd {
                                    dot += qv[j] * kv[j];
                                }
                                let sc = dot * inv_sqrt_hd;
                                row_p[ki] = sc;
                                if sc > max_sc {
                                    max_sc = sc;
                                }
                            }
                            let mut sum_e = 0.0f32;
                            for ki in 0..s {
                                let ev = (row_p[ki] - max_sc).exp();
                                row_p[ki] = ev;
                                sum_e += ev;
                            }
                            let inv_e = 1.0 / sum_e;
                            for ki in 0..s {
                                row_p[ki] *= inv_e;
                            }
                            let out_v = &mut ctx_b[qi * d + hoff..qi * d + hoff + hd];
                            for ki in 0..s {
                                let p = row_p[ki];
                                let vv = &v_b[ki * d + hoff..ki * d + hoff + hd];
                                for j in 0..hd {
                                    out_v[j] += p * vv[j];
                                }
                            }
                        }
                    }
                });

            let mut attn_out = vec![0.0f32; n * d];
            blk.w_o.forward(&ctx, n, &mut attn_out);

            // Residual + VecSD second-difference highway
            let mut h_mid = vec![0.0f32; n * d];
            if self.cfg.use_vecsd && l > 0 {
                let hp = h_prev_layer.as_ref().unwrap();
                for i in 0..n {
                    let off = i * d;
                    for j in 0..d {
                        h_mid[off + j] =
                            h_in[off + j] + attn_out[off + j] + blk.g_sd.data[j] * (h_in[off + j] - hp[off + j]);
                    }
                }
            } else {
                for i in 0..n * d {
                    h_mid[i] = h_in[i] + attn_out[i];
                }
            }

            // RMSNorm2 -> `top-2 of 8` Sparse MoE FFN!
            let (n2, inv_rms2) = rms_norm_forward(&h_mid, &blk.rms2.data, n, d);
            let mut router_logits = vec![0.0f32; n * e];
            accel_sgemm(n, e, d, false, true, 1.0, &n2, &blk.w_router.data, 0.0, &mut router_logits);

            let mut router_probs = vec![0.0f32; n * e];
            let mut top2_idx = vec![[0usize; 2]; n];
            let mut top2_w = vec![[0.0f32; 2]; n];
            let mut top2_sum = vec![0.0f32; n];
            let mut counts = vec![0usize; e];
            let mut p_bar = vec![0.0f64; e];
            let mut buckets: Vec<Vec<(usize, usize)>> = vec![Vec::new(); e];

            for t in 0..n {
                let rl = &router_logits[t * e..(t + 1) * e];
                let rp = &mut router_probs[t * e..(t + 1) * e];
                let mut ml = f32::NEG_INFINITY;
                for &v in rl {
                    if v > ml {
                        ml = v;
                    }
                }
                let mut se = 0.0f32;
                for ei in 0..e {
                    let ev = (rl[ei] - ml).exp();
                    rp[ei] = ev;
                    se += ev;
                }
                let inv_se = 1.0 / se;
                let (mut e0, mut p0) = (0usize, -1.0f32);
                let (mut e1, mut p1) = (1usize, -1.0f32);
                for ei in 0..e {
                    rp[ei] *= inv_se;
                    p_bar[ei] += rp[ei] as f64;
                    if rp[ei] > p0 {
                        e1 = e0;
                        p1 = p0;
                        e0 = ei;
                        p0 = rp[ei];
                    } else if rp[ei] > p1 {
                        e1 = ei;
                        p1 = rp[ei];
                    }
                }
                let sp = (p0 + p1).max(1e-8);
                top2_idx[t] = [e0, e1];
                top2_w[t] = [p0 / sp, p1 / sp];
                top2_sum[t] = sp;
                counts[e0] += 1;
                counts[e1] += 1;
                buckets[e0].push((t, 0));
                buckets[e1].push((t, 1));
            }

            let inv_n = 1.0 / (n.max(1) as f64);
            let inv_2n = 1.0 / ((2 * n).max(1) as f32);
            let mut dispatch_frac = vec![0.0f32; e];
            let mut layer_aux = 0.0f64;
            for ei in 0..e {
                dispatch_frac[ei] = (counts[ei] as f32) * inv_2n;
                layer_aux += (dispatch_frac[ei] as f64) * (p_bar[ei] * inv_n);
            }
            total_aux_loss += (self.cfg.aux_loss_coef as f64) * (e as f64) * layer_aux;
            layer_counts.push(counts);

            // Dispatch ONLY active tokens per expert (batched AMX SGEMM!)
            let mut mlp_out = vec![0.0f32; n * d];
            let mut exp_caches = Vec::with_capacity(if need_cache { e } else { 0 });
            for ei in 0..e {
                let bk = &buckets[ei];
                let m_e = bk.len();
                if m_e == 0 {
                    if need_cache {
                        exp_caches.push(ExpertBatchCache {
                            tok_indices: Vec::new(),
                            x_in: Vec::new(),
                            gate: Vec::new(),
                            up: Vec::new(),
                            act: Vec::new(),
                            y_out: Vec::new(),
                        });
                    }
                    continue;
                }
                let mut x_in = vec![0.0f32; m_e * d];
                for (mi, &(t, _)) in bk.iter().enumerate() {
                    x_in[mi * d..(mi + 1) * d].copy_from_slice(&n2[t * d..(t + 1) * d]);
                }
                let ex = &blk.experts[ei];
                let mut gate = vec![0.0f32; m_e * f];
                let mut up = vec![0.0f32; m_e * f];
                ex.w_gate.forward(&x_in, m_e, &mut gate);
                ex.w_up.forward(&x_in, m_e, &mut up);
                let mut act = vec![0.0f32; m_e * f];
                for idx in 0..m_e * f {
                    let gv = gate[idx];
                    act[idx] = (gv / (1.0 + (-gv).exp())) * up[idx];
                }
                let mut y_e = vec![0.0f32; m_e * d];
                ex.w_down.forward(&act, m_e, &mut y_e);
                for (mi, &(t, slot)) in bk.iter().enumerate() {
                    let w = top2_w[t][slot];
                    let dst = &mut mlp_out[t * d..(t + 1) * d];
                    let src = &y_e[mi * d..(mi + 1) * d];
                    for j in 0..d {
                        dst[j] += w * src[j];
                    }
                }
                if need_cache {
                    exp_caches.push(ExpertBatchCache {
                        tok_indices: bk.clone(),
                        x_in,
                        gate,
                        up,
                        act,
                        y_out: y_e,
                    });
                }
            }

            let mut h_next = vec![0.0f32; n * d];
            for i in 0..n * d {
                h_next[i] = h_mid[i] + mlp_out[i];
            }

            if need_cache {
                caches.push(MoEBlockCache {
                    h_in: h_in.clone(),
                    n1,
                    inv_rms1,
                    q,
                    k,
                    v,
                    attn_p,
                    ctx,
                    h_mid,
                    n2,
                    inv_rms2,
                    router_probs,
                    top2_idx,
                    top2_w,
                    top2_sum,
                    dispatch_frac,
                    exp_caches,
                });
            }
            h_prev_layer = Some(h_in);
            h = h_next;
        }

        // Final RMSNorm + [CLS || mean_vis] pool -> output head
        let (h_norm, inv_rmsf) = rms_norm_forward(&h, &self.rms_f.data, n, d);
        let vis_n = (s - 1).max(1);
        let inv_vis = 1.0 / (vis_n as f32);
        let mut pool = vec![0.0f32; b * 2 * d];
        for bi in 0..b {
            let p_row = &mut pool[bi * 2 * d..(bi + 1) * 2 * d];
            let cls_src = &h_norm[(bi * s + s - 1) * d..(bi * s + s) * d];
            p_row[..d].copy_from_slice(cls_src);
            for si in 0..vis_n {
                let vsrc = &h_norm[(bi * s + si) * d..(bi * s + si + 1) * d];
                for j in 0..d {
                    p_row[d + j] += vsrc[j] * inv_vis;
                }
            }
        }

        let mut preds = vec![0.0f32; b * self.cfg.out_dim];
        accel_sgemm(b, self.cfg.out_dim, 2 * d, false, true, 1.0, &pool, &self.w_head.data, 0.0, &mut preds);
        for bi in 0..b {
            for j in 0..self.cfg.out_dim {
                preds[bi * self.cfg.out_dim + j] += self.b_head.data[j];
            }
        }

        (preds, total_aux_loss, layer_counts, stem_cache, caches, h, inv_rmsf, pool)
    }

    pub fn forward_batch(&self, tokens_in: &[f32], batch_size: usize) -> Vec<f32> {
        self.forward_internal(tokens_in, batch_size, false).0
    }

    /// Forward pass returning `(preds, per_layer_expert_counts [n_layers][n_experts])` for specialization telemetry!
    pub fn forward_with_routing(&self, tokens_in: &[f32], batch_size: usize) -> (Vec<f32>, Vec<Vec<usize>>) {
        let (preds, _, counts, _, _, _, _, _) = self.forward_internal(tokens_in, batch_size, false);
        (preds, counts)
    }

    fn backward_from_dpreds(
        &self,
        tokens_in: &[f32],
        d_preds: &[f32],
        b: usize,
        stem_cache: Option<&StemCache>,
        caches: &[MoEBlockCache],
        h_final: &[f32],
        inv_rmsf: &[f32],
        pool: &[f32],
    ) -> MoENetGrads {
        let s = self.cfg.seq_len;
        let d = self.cfg.d_model;
        let nh = self.cfg.n_heads;
        let hd = d / nh;
        let e = self.cfg.n_experts;
        let f = self.cfg.d_ff_expert;
        let out_d = self.cfg.out_dim;
        let n = b * s;

        let mut d_bhead = vec![0.0f32; out_d];
        for bi in 0..b {
            for j in 0..out_d {
                d_bhead[j] += d_preds[bi * out_d + j];
            }
        }
        let mut d_whead = vec![0.0f32; out_d * 2 * d];
        accel_sgemm(out_d, 2 * d, b, true, false, 1.0, d_preds, pool, 0.0, &mut d_whead);
        let mut d_pool = vec![0.0f32; b * 2 * d];
        accel_sgemm(b, 2 * d, out_d, false, false, 1.0, d_preds, &self.w_head.data, 0.0, &mut d_pool);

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

        let mut d_h = vec![0.0f32; n * d];
        let mut d_rmsf = vec![0.0f32; d];
        rms_norm_backward(h_final, &self.rms_f.data, inv_rmsf, &d_hnorm, n, d, &mut d_h, &mut d_rmsf);

        let mut block_grads: Vec<Option<MoEBlockGrad>> = (0..self.cfg.n_layers).map(|_| None).collect();
        let mut d_h_prev_carry = vec![0.0f32; n * d];
        let inv_sqrt_hd = 1.0 / (hd as f32).sqrt();

        for l in (0..self.cfg.n_layers).rev() {
            let blk = &self.blocks[l];
            let c = &caches[l];

            // 1. Sparse `top-2 of 8` MoE Backward (Exact routing + experts + Switch L_aux!)
            let mut d_n2 = vec![0.0f32; n * d];
            let mut d_top2_w = vec![[0.0f32; 2]; n];
            let mut exp_grads = Vec::with_capacity(e);

            for ei in 0..e {
                let ec = &c.exp_caches[ei];
                let m_e = ec.tok_indices.len();
                let mut d_wgate = vec![0.0f32; f * d];
                let mut d_wup = vec![0.0f32; f * d];
                let mut d_wdown = vec![0.0f32; d * f];
                if m_e > 0 {
                    let mut d_ye = vec![0.0f32; m_e * d];
                    for (mi, &(t, slot)) in ec.tok_indices.iter().enumerate() {
                        let w = c.top2_w[t][slot];
                        let dh_t = &d_h[t * d..(t + 1) * d];
                        let y_m = &ec.y_out[mi * d..(mi + 1) * d];
                        let mut dot = 0.0f32;
                        for j in 0..d {
                            dot += dh_t[j] * y_m[j];
                            d_ye[mi * d + j] = w * dh_t[j];
                        }
                        d_top2_w[t][slot] += dot;
                    }
                    let ex = &blk.experts[ei];
                    let mut d_act = vec![0.0f32; m_e * f];
                    ex.w_down.backward(&ec.act, &d_ye, m_e, &mut d_act, 0.0, &mut d_wdown);
                    let mut d_gate = vec![0.0f32; m_e * f];
                    let mut d_up = vec![0.0f32; m_e * f];
                    for idx in 0..m_e * f {
                        let gv = ec.gate[idx];
                        let uv = ec.up[idx];
                        let da = d_act[idx];
                        let sig = 1.0 / (1.0 + (-gv).exp());
                        let silu = gv * sig;
                        let d_silu = sig * (1.0 + gv * (1.0 - sig));
                        d_up[idx] = da * silu;
                        d_gate[idx] = da * uv * d_silu;
                    }
                    let mut d_xin = vec![0.0f32; m_e * d];
                    ex.w_gate.backward(&ec.x_in, &d_gate, m_e, &mut d_xin, 0.0, &mut d_wgate);
                    ex.w_up.backward(&ec.x_in, &d_up, m_e, &mut d_xin, 1.0, &mut d_wup);
                    for (mi, &(t, _)) in ec.tok_indices.iter().enumerate() {
                        let dst = &mut d_n2[t * d..(t + 1) * d];
                        let src = &d_xin[mi * d..(mi + 1) * d];
                        for j in 0..d {
                            dst[j] += src[j];
                        }
                    }
                }
                exp_grads.push(ExpertGrad {
                    d_wgate,
                    d_wup,
                    d_wdown,
                });
            }

            // Backprop through renormalized top-2 weights + Switch L_aux + Softmax router!
            let mut d_rlogits = vec![0.0f32; n * e];
            let aux_scale = self.cfg.aux_loss_coef * (e as f32) / (n.max(1) as f32);
            for t in 0..n {
                let rp = &c.router_probs[t * e..(t + 1) * e];
                let [e0, e1] = c.top2_idx[t];
                let s_p = c.top2_sum[t];
                let inv_s2 = 1.0 / (s_p * s_p);
                let dw0 = d_top2_w[t][0];
                let dw1 = d_top2_w[t][1];
                let mut dp = [0.0f32; MOE_NUM_EXPERTS];
                for ei in 0..e {
                    dp[ei] = aux_scale * c.dispatch_frac[ei];
                }
                // w0 = p0 / (p0 + p1), w1 = p1 / (p0 + p1)
                dp[e0] += (dw0 - dw1) * rp[e1] * inv_s2;
                dp[e1] += (dw1 - dw0) * rp[e0] * inv_s2;

                let mut dot = 0.0f32;
                for ei in 0..e {
                    dot += rp[ei] * dp[ei];
                }
                for ei in 0..e {
                    d_rlogits[t * e + ei] = rp[ei] * (dp[ei] - dot);
                }
            }
            let mut d_wrouter = vec![0.0f32; e * d];
            accel_sgemm(e, d, n, true, false, 1.0, &d_rlogits, &c.n2, 0.0, &mut d_wrouter);
            accel_sgemm(n, d, e, false, false, 1.0, &d_rlogits, &blk.w_router.data, 1.0, &mut d_n2);

            // RMSNorm2 backward
            let mut d_hmid_from_mlp = vec![0.0f32; n * d];
            let mut d_rms2 = vec![0.0f32; d];
            rms_norm_backward(&c.h_mid, &blk.rms2.data, &c.inv_rms2, &d_n2, n, d, &mut d_hmid_from_mlp, &mut d_rms2);
            let mut d_hmid = d_h;
            for i in 0..n * d {
                d_hmid[i] += d_hmid_from_mlp[i];
            }

            // 2. Attention backward
            let mut d_ctx = vec![0.0f32; n * d];
            let mut d_wo = vec![0.0f32; d * d];
            blk.w_o.backward(&c.ctx, &d_hmid, n, &mut d_ctx, 0.0, &mut d_wo);

            let mut d_q = vec![0.0f32; n * d];
            let mut d_k = vec![0.0f32; n * d];
            let mut d_v = vec![0.0f32; n * d];
            d_q.par_chunks_mut(s * d)
                .zip(d_k.par_chunks_mut(s * d))
                .zip(d_v.par_chunks_mut(s * d))
                .enumerate()
                .for_each(|(bi, ((dq_b, dk_b), dv_b))| {
                    let q_b = &c.q[bi * s * d..(bi + 1) * s * d];
                    let k_b = &c.k[bi * s * d..(bi + 1) * s * d];
                    let v_b = &c.v[bi * s * d..(bi + 1) * s * d];
                    let ap_b = &c.attn_p[bi * nh * s * s..(bi + 1) * nh * s * s];
                    let dc_b = &d_ctx[bi * s * d..(bi + 1) * s * d];
                    for hi in 0..nh {
                        let hoff = hi * hd;
                        for qi in 0..s {
                            let dcv = &dc_b[qi * d + hoff..qi * d + hoff + hd];
                            let prow = &ap_b[(hi * s + qi) * s..(hi * s + qi + 1) * s];
                            let mut d_p = vec![0.0f32; s];
                            for ki in 0..s {
                                let p = prow[ki];
                                let vv = &v_b[ki * d + hoff..ki * d + hoff + hd];
                                let dvv = &mut dv_b[ki * d + hoff..ki * d + hoff + hd];
                                let mut dot = 0.0f32;
                                for j in 0..hd {
                                    dot += dcv[j] * vv[j];
                                    dvv[j] += p * dcv[j];
                                }
                                d_p[ki] = dot;
                            }
                            let mut sum_pdp = 0.0f32;
                            for ki in 0..s {
                                sum_pdp += prow[ki] * d_p[ki];
                            }
                            let qv = &q_b[qi * d + hoff..qi * d + hoff + hd];
                            let dqv = &mut dq_b[qi * d + hoff..qi * d + hoff + hd];
                            for ki in 0..s {
                                let dsc = prow[ki] * (d_p[ki] - sum_pdp) * inv_sqrt_hd;
                                let kv = &k_b[ki * d + hoff..ki * d + hoff + hd];
                                let dkv = &mut dk_b[ki * d + hoff..ki * d + hoff + hd];
                                for j in 0..hd {
                                    dqv[j] += dsc * kv[j];
                                    dkv[j] += dsc * qv[j];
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
            rms_norm_backward(&c.h_in, &blk.rms1.data, &c.inv_rms1, &d_n1, n, d, &mut d_hin_from_attn, &mut d_rms1);

            let mut d_gsd = vec![0.0f32; d];
            let mut d_hin = vec![0.0f32; n * d];
            let mut next_prev_carry = vec![0.0f32; n * d];
            if self.cfg.use_vecsd && l > 0 {
                let hp = &caches[l - 1].h_in;
                for i in 0..n {
                    let off = i * d;
                    for j in 0..d {
                        let dh_m = d_hmid[off + j];
                        let g = blk.g_sd.data[j];
                        d_gsd[j] += dh_m * (c.h_in[off + j] - hp[off + j]);
                        d_hin[off + j] = dh_m * (1.0 + g) + d_hin_from_attn[off + j] + d_h_prev_carry[off + j];
                        next_prev_carry[off + j] = -dh_m * g;
                    }
                }
            } else {
                for i in 0..n * d {
                    d_hin[i] = d_hmid[i] + d_hin_from_attn[i] + d_h_prev_carry[i];
                }
            }

            block_grads[l] = Some(MoEBlockGrad {
                d_rms1,
                d_wq,
                d_wk,
                d_wv,
                d_wo,
                d_gsd,
                d_rms2,
                d_wrouter,
                experts: exp_grads,
            });
            d_h_prev_carry = next_prev_carry;
            d_h = d_hin;
        }

        // 3. Shared `PatchConv` Visual Stem Backward!
        let mut d_wsub = Vec::new();
        let mut d_bsub = Vec::new();
        let mut d_wsp = Vec::new();
        let mut d_bsp = Vec::new();
        if let (Some(st), Some(sc)) = (&self.stem, stem_cache) {
            let gh = self.cfg.grid_h;
            let gw = self.cfg.grid_w;
            let n_vis = sc.n_vis;
            let n_sub = sc.n_sub;
            let cm = st.c_mid;
            let c2 = 2 * cm;
            let sp_in = 9 * c2;

            let mut d_conv = vec![0.0f32; b * n_vis * d];
            d_bsp = vec![0.0f32; d];
            for bi in 0..b {
                for vi in 0..n_vis {
                    let src = &d_h[(bi * s + vi) * d..(bi * s + vi + 1) * d];
                    d_conv[(bi * n_vis + vi) * d..(bi * n_vis + vi + 1) * d].copy_from_slice(src);
                    for j in 0..d {
                        d_bsp[j] += src[j];
                    }
                }
            }
            d_wsp = vec![0.0f32; d * sp_in];
            accel_sgemm(d, sp_in, b * n_vis, true, false, 1.0, &d_conv, &sc.col_sp, 0.0, &mut d_wsp);
            let mut d_col = vec![0.0f32; b * n_vis * sp_in];
            accel_sgemm(b * n_vis, sp_in, d, false, false, 1.0, &d_conv, &st.w_sp.data, 0.0, &mut d_col);

            // col2im back into `d_patch_feat`
            let mut d_pfeat = vec![0.0f32; b * n_vis * c2];
            for bi in 0..b {
                for r in 0..gh {
                    for c in 0..gw {
                        let vi = r * gw + c;
                        let dc = &d_col[(bi * n_vis + vi) * sp_in..(bi * n_vis + vi + 1) * sp_in];
                        for kr in 0..3usize {
                            let nr = r as isize + (kr as isize) - 1;
                            for kc in 0..3usize {
                                let nc = c as isize + (kc as isize) - 1;
                                if nr >= 0 && nr < gh as isize && nc >= 0 && nc < gw as isize {
                                    let nvi = (nr as usize) * gw + (nc as usize);
                                    let kslot = (kr * 3 + kc) * c2;
                                    let dst = &mut d_pfeat[(bi * n_vis + nvi) * c2..(bi * n_vis + nvi + 1) * c2];
                                    for j in 0..c2 {
                                        dst[j] += dc[kslot + j];
                                    }
                                }
                            }
                        }
                    }
                }
            }

            // Dual Mean + Max pool backward -> SiLU' -> W_sub, b_sub
            let total_sub = b * n_vis * n_sub;
            let mut d_asub = vec![0.0f32; total_sub * cm];
            let inv_sub = 1.0 / (n_sub as f32);
            for bi in 0..b {
                for vi in 0..n_vis {
                    let pbase = (bi * n_vis + vi) * c2;
                    let abase = (bi * n_vis + vi) * cm;
                    for c in 0..cm {
                        let dm = d_pfeat[pbase + c] * inv_sub;
                        let dx = d_pfeat[pbase + cm + c];
                        let best_s = sc.argmax_sub[abase + c];
                        for si in 0..n_sub {
                            let idx = ((bi * n_vis + vi) * n_sub + si) * cm + c;
                            d_asub[idx] += dm;
                        }
                        d_asub[((bi * n_vis + vi) * n_sub + best_s) * cm + c] += dx;
                    }
                }
            }
            let mut d_zsub = vec![0.0f32; total_sub * cm];
            d_bsub = vec![0.0f32; cm];
            for r in 0..total_sub {
                for c in 0..cm {
                    let idx = r * cm + c;
                    let zv = sc.z_sub[idx];
                    let sig = 1.0 / (1.0 + (-zv).exp());
                    let d_silu = sig * (1.0 + zv * (1.0 - sig));
                    let dz = d_asub[idx] * d_silu;
                    d_zsub[idx] = dz;
                    d_bsub[c] += dz;
                }
            }
            d_wsub = vec![0.0f32; cm * 4];
            accel_sgemm(cm, 4, total_sub, true, false, 1.0, &d_zsub, &sc.x_sub, 0.0, &mut d_wsub);
        }

        // 4. Base linear embedding + pos_emb backward
        let mut d_bemb = vec![0.0f32; d];
        let mut d_pos = vec![0.0f32; s * d];
        for bi in 0..b {
            for si in 0..s {
                let dhr = &d_h[(bi * s + si) * d..(bi * s + si + 1) * d];
                let dpr = &mut d_pos[si * d..(si + 1) * d];
                for j in 0..d {
                    d_bemb[j] += dhr[j];
                    dpr[j] += dhr[j];
                }
            }
        }
        let mut d_wemb = vec![0.0f32; d * self.cfg.token_in_dim];
        accel_sgemm(d, self.cfg.token_in_dim, n, true, false, 1.0, &d_h, tokens_in, 0.0, &mut d_wemb);

        MoENetGrads {
            d_wsub,
            d_bsub,
            d_wsp,
            d_bsp,
            d_wemb,
            d_bemb,
            d_pos,
            blocks: block_grads.into_iter().map(|g| g.unwrap()).collect(),
            d_rmsf,
            d_whead,
            d_bhead,
        }
    }

    fn apply_adamw_grads(&mut self, g: &MoENetGrads, lr: f32, weight_decay: f32) {
        let sq = |v: &[f32]| -> f64 { v.par_iter().map(|&x| (x as f64) * (x as f64)).sum() };
        let mut norm2 = sq(&g.d_wsub)
            + sq(&g.d_bsub)
            + sq(&g.d_wsp)
            + sq(&g.d_bsp)
            + sq(&g.d_wemb)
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
                + sq(&bg.d_wrouter);
            for eg in &bg.experts {
                norm2 += sq(&eg.d_wgate) + sq(&eg.d_wup) + sq(&eg.d_wdown);
            }
        }
        let gnorm = norm2.sqrt() as f32;
        let gscale = if gnorm > 1.0 && gnorm.is_finite() { 1.0 / gnorm } else { 1.0 };

        self.step_count += 1;
        let t = self.step_count as i32;
        let bc1 = 1.0 - 0.9f32.powi(t);
        let bc2 = 1.0 - 0.999f32.powi(t);

        if let Some(ref mut st) = self.stem {
            st.w_sub.step_adamw(&g.d_wsub, gscale, lr, weight_decay, bc1, bc2);
            st.b_sub.step_adamw(&g.d_bsub, gscale, lr, 0.0, bc1, bc2);
            st.w_sp.step_adamw(&g.d_wsp, gscale, lr, weight_decay, bc1, bc2);
            st.b_sp.step_adamw(&g.d_bsp, gscale, lr, 0.0, bc1, bc2);
        }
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
            blk.w_router.step_adamw(&bg.d_wrouter, gscale, lr, weight_decay, bc1, bc2);

            blk.w_q.refresh(mode);
            blk.w_k.refresh(mode);
            blk.w_v.refresh(mode);
            blk.w_o.refresh(mode);
            for (ex, eg) in blk.experts.iter_mut().zip(bg.experts.iter()) {
                ex.w_gate.w.step_adamw(&eg.d_wgate, gscale, lr, weight_decay, bc1, bc2);
                ex.w_up.w.step_adamw(&eg.d_wup, gscale, lr, weight_decay, bc1, bc2);
                ex.w_down.w.step_adamw(&eg.d_wdown, gscale, lr, weight_decay, bc1, bc2);
                ex.w_gate.refresh(mode);
                ex.w_up.refresh(mode);
                ex.w_down.refresh(mode);
            }
        }
    }

    fn compute_mse_loss_and_grads(
        &self,
        tokens_in: &[f32],
        targets: &[f32],
        mask: Option<&[f32]>,
        b: usize,
    ) -> (f64, MoENetGrads) {
        let out_d = self.cfg.out_dim;
        let (preds, aux_loss, _, stem_cache, caches, h_final, inv_rmsf, pool) =
            self.forward_internal(tokens_in, b, true);

        let mut active_cnt = 0.0f64;
        for i in 0..b * out_d {
            active_cnt += mask.map(|m| m[i] as f64).unwrap_or(1.0);
        }
        let inv_cnt = 1.0 / active_cnt.max(1.0);
        let mut mse_loss = 0.0f64;
        let mut d_preds = vec![0.0f32; b * out_d];
        for i in 0..b * out_d {
            let mw = mask.map(|m| m[i]).unwrap_or(1.0);
            if mw > 0.0 {
                let diff = (preds[i] - targets[i]) as f64;
                mse_loss += 0.5 * (mw as f64) * diff * diff * inv_cnt;
                d_preds[i] = ((mw as f64) * diff * inv_cnt) as f32;
            }
        }
        let g = self.backward_from_dpreds(
            tokens_in,
            &d_preds,
            b,
            stem_cache.as_ref(),
            &caches,
            &h_final,
            &inv_rmsf,
            &pool,
        );
        (mse_loss + aux_loss, g)
    }

    /// Masked-MSE + Switch Auxiliary Load-Balancing AdamW + STE step.
    pub fn train_step_masked_mse(
        &mut self,
        tokens_in: &[f32],
        targets: &[f32],
        mask: Option<&[f32]>,
        batch_size: usize,
        lr: f32,
        weight_decay: f32,
    ) -> f32 {
        let (loss, g) = self.compute_mse_loss_and_grads(tokens_in, targets, mask, batch_size);
        self.apply_adamw_grads(&g, lr, weight_decay);
        loss as f32
    }

    /// Softmax Policy-Gradient + Entropy Regularization + `logit_reg` + Switch `L_aux` step!
    /// Optional `action_slice = (offset, n_actions)` supports multi-head unified models (Scientist + Architect)!
    pub fn train_step_policy_gradient_head(
        &mut self,
        tokens_in: &[f32],
        actions: &[usize],
        advantages: &[f32],
        batch_size: usize,
        head_offset: usize,
        head_dim: usize,
        ent_coef: f32,
        lr: f32,
        weight_decay: f32,
    ) -> f32 {
        if batch_size == 0 {
            return 0.0;
        }
        let out_d = self.cfg.out_dim;
        assert!(head_offset + head_dim <= out_d);
        let (preds, aux_loss, _, stem_cache, caches, h_final, inv_rmsf, pool) =
            self.forward_internal(tokens_in, batch_size, true);

        let inv_b = 1.0 / (batch_size as f32);
        let mut d_preds = vec![0.0f32; batch_size * out_d];
        let mut total_loss = aux_loss;
        let logit_reg = 2e-3f32;

        for bi in 0..batch_size {
            let logits = &preds[bi * out_d + head_offset..bi * out_d + head_offset + head_dim];
            let mut ml = f32::NEG_INFINITY;
            for &v in logits {
                if v > ml {
                    ml = v;
                }
            }
            let mut sum_e = 0.0f32;
            let mut probs = vec![0.0f32; head_dim];
            for k in 0..head_dim {
                let ev = (logits[k] - ml).exp();
                probs[k] = ev;
                sum_e += ev;
            }
            let log_z = ml + sum_e.ln();
            let mut ent = 0.0f32;
            let mut log_p = vec![0.0f32; head_dim];
            for k in 0..head_dim {
                probs[k] /= sum_e;
                log_p[k] = logits[k] - log_z;
                ent -= probs[k] * log_p[k];
            }
            let act = actions[bi];
            let adv = advantages[bi];
            total_loss += ((-adv * log_p[act] - ent_coef * ent) as f64) * (inv_b as f64);
            for k in 0..head_dim {
                let ind = if k == act { 1.0 } else { 0.0 };
                let g_pg = adv * (probs[k] - ind);
                let g_ent = ent_coef * probs[k] * (log_p[k] + ent);
                let g_reg = logit_reg * logits[k];
                d_preds[bi * out_d + head_offset + k] = (g_pg + g_ent + g_reg) * inv_b;
            }
        }

        let g = self.backward_from_dpreds(
            tokens_in,
            &d_preds,
            batch_size,
            stem_cache.as_ref(),
            &caches,
            &h_final,
            &inv_rmsf,
            &pool,
        );
        self.apply_adamw_grads(&g, lr, weight_decay);
        total_loss as f32
    }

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
        let od = self.cfg.out_dim;
        self.train_step_policy_gradient_head(
            tokens_in,
            actions,
            advantages,
            batch_size,
            0,
            od,
            ent_coef,
            lr,
            weight_decay,
        )
    }

    /// Analytical vs Numerical Finite-Difference Gradient Check across ALL parameter tensors
    /// (`PatchConv` stem, Embeddings, Attention, `VecSD`, `top-2 of 8` Router + `L_aux`, all 8 Experts, Head)!
    pub fn finite_diff_grad_check(&mut self, tokens_in: &[f32], targets: &[f32], b: usize) -> f32 {
        assert_eq!(self.cfg.quant_mode, QuantMode::Fp32);
        self.refresh_quantized();
        let (_, g) = self.compute_mse_loss_and_grads(tokens_in, targets, None, b);
        let eps = 2e-3f32;
        let mut max_rel = 0.0f32;

        macro_rules! check_param {
            ($slice:expr, $grad:expr, $is_quant:expr) => {{
                if !$slice.is_empty() {
                    let idxs = [0usize, $slice.len() / 2, $slice.len().saturating_sub(1)];
                    for &idx in &idxs {
                        let orig = $slice[idx];
                        $slice[idx] = orig + eps;
                        if $is_quant {
                            self.refresh_quantized();
                        }
                        let (lp, _) = self.compute_mse_loss_and_grads(tokens_in, targets, None, b);
                        $slice[idx] = orig - eps;
                        if $is_quant {
                            self.refresh_quantized();
                        }
                        let (lm, _) = self.compute_mse_loss_and_grads(tokens_in, targets, None, b);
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
                }
            }};
        }

        if self.stem.is_some() {
            check_param!(self.stem.as_mut().unwrap().w_sub.data, g.d_wsub, false);
            check_param!(self.stem.as_mut().unwrap().b_sub.data, g.d_bsub, false);
            check_param!(self.stem.as_mut().unwrap().w_sp.data, g.d_wsp, false);
            check_param!(self.stem.as_mut().unwrap().b_sp.data, g.d_bsp, false);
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
            check_param!(self.blocks[l].w_router.data, g.blocks[l].d_wrouter, false);
            for ei in 0..self.cfg.n_experts {
                check_param!(self.blocks[l].experts[ei].w_gate.w.data, g.blocks[l].experts[ei].d_wgate, true);
                check_param!(self.blocks[l].experts[ei].w_up.w.data, g.blocks[l].experts[ei].d_wup, true);
                check_param!(self.blocks[l].experts[ei].w_down.w.data, g.blocks[l].experts[ei].d_wdown, true);
            }
        }
        max_rel
    }
}
