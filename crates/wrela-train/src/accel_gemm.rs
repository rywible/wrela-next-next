//! Optional Hardware-Accelerated GEMM (`Accelerate.framework` `cblas_sgemm` behind `--features accelerate`)
//! & Pure-Rust `rayon` GEMM + Batched `W(F4)` (`0.6875 b/e`) / Ternary (`1.585 b/e`) Quantizers.
//!
//! Default builds use 100% pure-Rust `rayon` GEMM with zero native FFI.
//! On macOS with `--features accelerate`, links to system `Accelerate.framework` `cblas_sgemm`.
//!
//! Key algorithmic innovation for `W(F4)` at `10M+` parameters:
//!   Instead of a scalar loop over 1,024 codewords per 16-element block, we tile
//!   `W` into `[chunk_blocks x 16]` blocks and run ONE batched `sgemm`:
//!       `dots [chunk_blocks x 1024] = W_blocks [chunk_blocks x 16] @ CB_T [16 x 1024]`
//!   followed by parallel `rayon` row-wise argmax of `(dot^2) * inv_norm2[k]` and exact
//!   optimal row-scale computation.

use std::sync::OnceLock;
use std::time::Instant;

use rayon::prelude::*;

use crate::quant::{wf4_codebook, QuantMode, QuantizedMatrix};

#[cfg(all(target_os = "macos", feature = "accelerate"))]
#[link(name = "Accelerate", kind = "framework")]
unsafe extern "C" {
    fn cblas_sgemm(
        order: i32,
        trans_a: i32,
        trans_b: i32,
        m: i32,
        n: i32,
        k: i32,
        alpha: f32,
        a: *const f32,
        lda: i32,
        b: *const f32,
        ldb: i32,
        beta: f32,
        c: *mut f32,
        ldc: i32,
    );
}

#[cfg(all(target_os = "macos", feature = "accelerate"))]
const CBLAS_ROW_MAJOR: i32 = 101;
#[cfg(all(target_os = "macos", feature = "accelerate"))]
const CBLAS_NO_TRANS: i32 = 111;
#[cfg(all(target_os = "macos", feature = "accelerate"))]
const CBLAS_TRANS: i32 = 112;

/// Row-major FP32 general matrix multiplication:
///   `C [m x n] = alpha * op(A) [m x k] @ op(B) [k x n] + beta * C [m x n]`
/// where:
///   - if `!trans_a`: `A` has shape `[m x k]` (`lda = k`), else `[k x m]` (`lda = m`)
///   - if `!trans_b`: `B` has shape `[k x n]` (`ldb = n`), else `[n x k]` (`ldb = k`)
///   - `C` always has shape `[m x n]` (`ldc = n`).
#[inline]
pub fn accel_sgemm(
    m: usize,
    n: usize,
    k: usize,
    trans_a: bool,
    trans_b: bool,
    alpha: f32,
    a: &[f32],
    b: &[f32],
    beta: f32,
    c: &mut [f32],
) {
    if m == 0 || n == 0 || k == 0 {
        return;
    }
    debug_assert_eq!(a.len(), m * k);
    debug_assert_eq!(b.len(), k * n);
    debug_assert_eq!(c.len(), m * n);

    #[cfg(all(target_os = "macos", feature = "accelerate"))]
    unsafe {
        let ta = if trans_a { CBLAS_TRANS } else { CBLAS_NO_TRANS };
        let tb = if trans_b { CBLAS_TRANS } else { CBLAS_NO_TRANS };
        let lda = if trans_a { m as i32 } else { k as i32 };
        let ldb = if trans_b { k as i32 } else { n as i32 };
        let ldc = n as i32;
        cblas_sgemm(
            CBLAS_ROW_MAJOR,
            ta,
            tb,
            m as i32,
            n as i32,
            k as i32,
            alpha,
            a.as_ptr(),
            lda,
            b.as_ptr(),
            ldb,
            beta,
            c.as_mut_ptr(),
            ldc,
        );
    }

    #[cfg(not(all(target_os = "macos", feature = "accelerate")))]
    {
        c.par_chunks_mut(n).enumerate().for_each(|(i, c_row)| {
            let mut acc = vec![0.0f64; n];
            if beta != 0.0 {
                let b64 = beta as f64;
                for j in 0..n {
                    acc[j] = (c_row[j] as f64) * b64;
                }
            }
            let alpha64 = alpha as f64;
            for p in 0..k {
                let a_val = alpha64
                    * (if trans_a { a[p * m + i] } else { a[i * k + p] }) as f64;
                if !trans_b {
                    let b_row = &b[p * n..(p + 1) * n];
                    for j in 0..n {
                        acc[j] += a_val * (b_row[j] as f64);
                    }
                } else {
                    for j in 0..n {
                        acc[j] += a_val * (b[j * k + p] as f64);
                    }
                }
            }
            for j in 0..n {
                c_row[j] = acc[j] as f32;
            }
        });
    }
}

/// Precomputed `[16 x 1024]` unit-normalized FP32 codebook matrix
/// (`CB_UNIT_T[j * 1024 + k] = atom[k][j] * sqrt(inv_norm2[k])`) so `|W_blocks @ CB_UNIT_T|`
/// directly equals `sqrt(dot^2 * inv_norm2[k])` — eliminating per-element squares & multiplies
/// in the 10M-param `W(F4)` argmax pass!
fn wf4_codebook_unit_f32_t() -> &'static [f32] {
    static CB_U: OnceLock<Vec<f32>> = OnceLock::new();
    CB_U.get_or_init(|| {
        let cb = wf4_codebook();
        let n_cb = cb.atoms.len(); // 1024
        let mut mat = vec![0.0f32; 16 * n_cb];
        for k in 0..n_cb {
            let inv_n = cb.inv_norm2[k].sqrt();
            for j in 0..16 {
                mat[j * n_cb + k] = (cb.atoms[k][j] as f32) * inv_n;
            }
        }
        mat
    })
}

/// Fast batched-GEMM `W(F4)` (`0.6875 b/e`) quantization matching `quant::quantize_matrix`
/// bit-for-bit on codeword selection, signs, and per-row optimal scales!
pub fn quantize_wf4_gemm(w: &[f32], rows: usize, cols: usize) -> (QuantizedMatrix, Vec<f32>) {
    let cb = wf4_codebook();
    let cb_t = wf4_codebook_unit_f32_t();
    let n_cb = cb.atoms.len(); // 1024
    let blocks_per_row = (cols + 15) / 16;

    let mut codes = vec![0i8; rows * cols];
    let mut row_scales = vec![1.0f32; rows];
    let mut dequant = vec![0.0f32; rows * cols];
    let mut wf4_indices = vec![0u16; rows * blocks_per_row];

    if rows == 0 || cols == 0 {
        return (
            QuantizedMatrix {
                rows,
                cols,
                codes,
                row_scales,
                wf4_indices,
            },
            dequant,
        );
    }

    // Tile in L2/SLC-friendly row chunks (~4096 blocks => 16 MB dot buffer)
    let target_blocks = 4096usize;
    let rows_per_chunk = (target_blocks / blocks_per_row.max(1)).clamp(1, rows);
    let max_chunk_blocks = rows_per_chunk * blocks_per_row;
    let mut w_blocks = vec![0.0f32; max_chunk_blocks * 16];
    let mut dots = vec![0.0f32; max_chunk_blocks * n_cb];

    let mut r0 = 0usize;
    while r0 < rows {
        let r_cnt = (rows - r0).min(rows_per_chunk);
        let n_blk = r_cnt * blocks_per_row;
        let wb_slice = &mut w_blocks[..n_blk * 16];
        let dots_slice = &mut dots[..n_blk * n_cb];

        // Pack row chunk into [n_blk x 16] contiguous blocks (zero-padded if cols % 16 != 0)
        if cols % 16 == 0 {
            wb_slice.copy_from_slice(&w[r0 * cols..(r0 + r_cnt) * cols]);
        } else {
            wb_slice.fill(0.0);
            for dr in 0..r_cnt {
                let row = &w[(r0 + dr) * cols..(r0 + dr + 1) * cols];
                for b in 0..blocks_per_row {
                    let c0 = b * 16;
                    let len = (cols - c0).min(16);
                    let dst = (dr * blocks_per_row + b) * 16;
                    wb_slice[dst..dst + len].copy_from_slice(&row[c0..c0 + len]);
                }
            }
        }

        // ONE batched GEMM call computes ALL `n_blk x 1024` inner products simultaneously!
        accel_sgemm(
            n_blk,
            n_cb,
            16,
            false,
            false,
            1.0,
            wb_slice,
            cb_t,
            0.0,
            dots_slice,
        );

        // Parallel row-wise argmax + optimal row scale + dequantization
        let w_chunk = &w[r0 * cols..(r0 + r_cnt) * cols];
        let codes_chunk = &mut codes[r0 * cols..(r0 + r_cnt) * cols];
        let deq_chunk = &mut dequant[r0 * cols..(r0 + r_cnt) * cols];
        let scales_chunk = &mut row_scales[r0..r0 + r_cnt];
        let idx_chunk = &mut wf4_indices[r0 * blocks_per_row..(r0 + r_cnt) * blocks_per_row];

        codes_chunk
            .par_chunks_mut(cols)
            .zip(deq_chunk.par_chunks_mut(cols))
            .zip(scales_chunk.par_iter_mut())
            .zip(idx_chunk.par_chunks_mut(blocks_per_row))
            .enumerate()
            .for_each(|(dr, (((rc, rd), rscale), ridx))| {
                let row = &w_chunk[dr * cols..(dr + 1) * cols];
                let mut dot_wq = 0.0f32;
                let mut dot_qq = 0.0f32;
                for b in 0..blocks_per_row {
                    let blk_idx = dr * blocks_per_row + b;
                    let drow = &dots_slice[blk_idx * n_cb..(blk_idx + 1) * n_cb];
                    let mut best_k = 0usize;
                    let mut best_score = -1.0f32;
                    let mut best_sign = 1i8;
                    for k in 0..n_cb {
                        let s = drow[k];
                        let score = s.abs();
                        if score > best_score {
                            best_score = score;
                            best_k = k;
                            best_sign = if s >= 0.0 { 1 } else { -1 };
                        }
                    }
                    ridx[b] = (best_k as u16) | if best_sign < 0 { 1024 } else { 0 };
                    let atom = &cb.atoms[best_k];
                    let c0 = b * 16;
                    let len = (cols - c0).min(16);
                    for j in 0..len {
                        let q = atom[j] * best_sign;
                        rc[c0 + j] = q;
                        let qf = q as f32;
                        dot_wq += row[c0 + j] * qf;
                        dot_qq += qf * qf;
                    }
                }
                let scale = if dot_qq > 0.0 {
                    (dot_wq / dot_qq).max(1e-5)
                } else {
                    1e-5
                };
                *rscale = scale;
                for c in 0..cols {
                    rd[c] = (rc[c] as f32) * scale;
                }
            });

        r0 += r_cnt;
    }

    (
        QuantizedMatrix {
            rows,
            cols,
            codes,
            row_scales,
            wf4_indices,
        },
        dequant,
    )
}

/// Fast STE dequantization buffer fill (avoids allocating `QuantizedMatrix` metadata during training).
pub fn quantize_dequant_into(
    w: &[f32],
    rows: usize,
    cols: usize,
    mode: QuantMode,
    out_dequant: &mut [f32],
) {
    debug_assert_eq!(w.len(), rows * cols);
    debug_assert_eq!(out_dequant.len(), rows * cols);
    match mode {
        QuantMode::Fp32 => {
            out_dequant.copy_from_slice(w);
        }
        QuantMode::Ternary => {
            let inv_cols = 1.0 / (cols.max(1) as f32);
            out_dequant
                .par_chunks_mut(cols)
                .enumerate()
                .for_each(|(r, dst)| {
                    let row = &w[r * cols..(r + 1) * cols];
                    let mut sum_abs = 0.0f32;
                    for &v in row {
                        sum_abs += v.abs();
                    }
                    let scale = (sum_abs * inv_cols).max(1e-5);
                    let inv_s = 1.0 / scale;
                    for c in 0..cols {
                        let q = (row[c] * inv_s).round().clamp(-1.0, 1.0);
                        dst[c] = q * scale;
                    }
                });
        }
        QuantMode::WF4 => {
            let cb = wf4_codebook();
            let cb_t = wf4_codebook_unit_f32_t();
            let n_cb = cb.atoms.len();
            let blocks_per_row = (cols + 15) / 16;
            let target_blocks = 8192usize;
            let rows_per_chunk = (target_blocks / blocks_per_row.max(1)).clamp(1, rows);
            let max_chunk_blocks = rows_per_chunk * blocks_per_row;
            let mut w_blocks = vec![0.0f32; max_chunk_blocks * 16];
            let mut dots = vec![0.0f32; max_chunk_blocks * n_cb];

            let mut r0 = 0usize;
            while r0 < rows {
                let r_cnt = (rows - r0).min(rows_per_chunk);
                let n_blk = r_cnt * blocks_per_row;
                let wb_slice = &mut w_blocks[..n_blk * 16];
                let dots_slice = &mut dots[..n_blk * n_cb];

                if cols % 16 == 0 {
                    wb_slice.copy_from_slice(&w[r0 * cols..(r0 + r_cnt) * cols]);
                } else {
                    wb_slice.fill(0.0);
                    for dr in 0..r_cnt {
                        let row = &w[(r0 + dr) * cols..(r0 + dr + 1) * cols];
                        for b in 0..blocks_per_row {
                            let c0 = b * 16;
                            let len = (cols - c0).min(16);
                            let dst = (dr * blocks_per_row + b) * 16;
                            wb_slice[dst..dst + len].copy_from_slice(&row[c0..c0 + len]);
                        }
                    }
                }

                accel_sgemm(
                    n_blk,
                    n_cb,
                    16,
                    false,
                    false,
                    1.0,
                    wb_slice,
                    cb_t,
                    0.0,
                    dots_slice,
                );

                let w_chunk = &w[r0 * cols..(r0 + r_cnt) * cols];
                let deq_chunk = &mut out_dequant[r0 * cols..(r0 + r_cnt) * cols];
                deq_chunk
                    .par_chunks_mut(cols)
                    .enumerate()
                    .for_each(|(dr, rd)| {
                        let row = &w_chunk[dr * cols..(dr + 1) * cols];
                        let mut dot_wq = 0.0f32;
                        let mut dot_qq = 0.0f32;
                        for b in 0..blocks_per_row {
                            let blk_idx = dr * blocks_per_row + b;
                            let drow = &dots_slice[blk_idx * n_cb..(blk_idx + 1) * n_cb];
                            let mut best_k = 0usize;
                            let mut best_score = -1.0f32;
                            let mut best_sign = 1.0f32;
                            for k in 0..n_cb {
                                let s = drow[k];
                                let score = s.abs();
                                if score > best_score {
                                    best_score = score;
                                    best_k = k;
                                    best_sign = if s >= 0.0 { 1.0 } else { -1.0 };
                                }
                            }
                            let atom = &cb.atoms[best_k];
                            let c0 = b * 16;
                            let len = (cols - c0).min(16);
                            for j in 0..len {
                                let qf = (atom[j] as f32) * best_sign;
                                rd[c0 + j] = qf;
                                dot_wq += row[c0 + j] * qf;
                                dot_qq += qf * qf;
                            }
                        }
                        let scale = if dot_qq > 0.0 {
                            (dot_wq / dot_qq).max(1e-5)
                        } else {
                            1e-5
                        };
                        for v in rd.iter_mut() {
                            *v *= scale;
                        }
                    });

                r0 += r_cnt;
            }
        }
    }
}

#[derive(Debug, Clone)]
pub struct HardwareTelemetry {
    pub backend: String,
    pub sgemm_gflops: f64,
    pub wf4_10m_quant_ms: f64,
    pub ternary_10m_quant_ms: f64,
}

/// Measure sustained `sgemm` GFLOPS and 10,000,000-param `W(F4)` + Ternary quantization ms.
pub fn benchmark_m4_hardware() -> HardwareTelemetry {
    let backend = if cfg!(all(target_os = "macos", feature = "accelerate")) {
        "macOS Accelerate cblas_sgemm".to_string()
    } else {
        "Pure-Rust Rayon CPU GEMM".to_string()
    };

    // 1. Sustained FP32 SGEMM throughput (1024 x 1024 x 1024 x 6 runs)
    let n = 1024usize;
    let a: Vec<f32> = (0..n * n).map(|i| ((i % 97) as f32 - 48.0) * 0.01).collect();
    let b: Vec<f32> = (0..n * n).map(|i| ((i % 89) as f32 - 44.0) * 0.01).collect();
    let mut c = vec![0.0f32; n * n];
    // Warmup
    accel_sgemm(n, n, n, false, false, 1.0, &a, &b, 0.0, &mut c);
    let reps = 8usize;
    let t0 = Instant::now();
    for _ in 0..reps {
        accel_sgemm(n, n, n, false, false, 1.0, &a, &b, 0.0, &mut c);
    }
    let dt = t0.elapsed().as_secs_f64().max(1e-9);
    let flops = (reps as f64) * 2.0 * (n as f64).powi(3);
    let sgemm_gflops = flops / dt / 1e9;

    // 2. 10,000,000-parameter W(F4) (0.6875 b/e) & Ternary (1.58 b/e) quantization latency!
    let rows = 5000usize;
    let cols = 2000usize; // exact 10,000,000 params (multiple of 16: 2000 = 125 * 16)
    let w10m: Vec<f32> = (0..rows * cols)
        .map(|i| {
            let x = (i as u32).wrapping_mul(0x9e37_79b9);
            ((x >> 16) as f32 / 32768.0) - 1.0
        })
        .collect();
    let mut deq = vec![0.0f32; rows * cols];

    // Warmup codebook + GEMM backend
    quantize_dequant_into(&w10m[..2000 * 64], 64, 2000, QuantMode::WF4, &mut deq[..2000 * 64]);

    let tw = Instant::now();
    quantize_dequant_into(&w10m, rows, cols, QuantMode::WF4, &mut deq);
    let wf4_10m_quant_ms = tw.elapsed().as_secs_f64() * 1000.0;

    let tt = Instant::now();
    quantize_dequant_into(&w10m, rows, cols, QuantMode::Ternary, &mut deq);
    let ternary_10m_quant_ms = tt.elapsed().as_secs_f64() * 1000.0;

    HardwareTelemetry {
        backend,
        sgemm_gflops,
        wf4_10m_quant_ms,
        ternary_10m_quant_ms,
    }
}
