//! Run 66 Item 2 — Hidden-Width Scaling Curve (`H = 32 -> 64 -> 128 -> 256`)
//! + Multi-threaded `rayon` Training + Table-Driven WASM SIMD128 Frozen `.Wrela` Export.
//!
//! Directly tests the scientific hypothesis: does `W(F4) (0.6875 b/e)` close its accuracy gap
//! against `Ternary (1.585 b/e)` and `FP32 (32.0 b/e)` as hidden width `H` scales from `32`
//! (`2` blocks of 16 weights/row) up to `256` (`16` blocks of 16 weights/row)?

use std::collections::HashMap;
use std::time::Instant;

use serde::{Deserialize, Serialize};
use wrela_runtime::env3d::{
    CurtainMode, EpisodeConfig, InnerSimParams, InnerWrelaComputer, NoiseConfig,
    PerturbationConfig, World3DHost,
};
use wrela_runtime::WrelaEngine;
use wrelac::{compile_in_memory, CompileOptions, OptLevel};

use crate::benchmarks::{
    collect_passive_4frames, encode_ray_sequence, plan_shot_in_inner_sim,
    run_outer_irreversible_shot, train_supervised,
};
use crate::export_wrela::{
    eval_frozen_q16_reference, export_frozen_policy_simd128_wrela, f32_to_q16,
};
use crate::models::{ModelConfig, RecurrentModel, Rng};
use crate::quant::QuantMode;

fn sample_scaling_episode(rng: &mut Rng, ep_seed: i32) -> EpisodeConfig {
    let gx_m = rng.uniform(-1.55, 1.55);
    let gz_m = rng.uniform(3.8, 6.2);
    let grav_m = rng.uniform(-12.5, -5.5);
    let wind_m = rng.uniform(-2.2, 2.2);
    let rest = rng.uniform(0.50, 0.86);
    let drag = rng.uniform(0.986, 0.998);

    let bx0_m = rng.uniform(-0.35, 0.35);
    let by0_m = rng.uniform(1.85, 2.45);
    let bz0_m = rng.uniform(2.5, 3.3);
    let bvx_m = rng.uniform(-0.5, 0.5);
    let bvz_m = rng.uniform(-0.2, 0.4);

    EpisodeConfig {
        ball_pos: [
            (bx0_m * 65536.0) as i32,
            (by0_m * 65536.0) as i32,
            (bz0_m * 65536.0) as i32,
        ],
        ball_vel: [
            (bvx_m * 65536.0) as i32,
            0,
            (bvz_m * 65536.0) as i32,
        ],
        goal_x: (gx_m * 65536.0) as i32,
        goal_z: (gz_m * 65536.0) as i32,
        goal_radius: 45875,
        barrier_x0: 0,
        barrier_x1: 0,
        barrier_y1: 0,
        barrier_z0: 0,
        ramp_x0: 0,
        ramp_x1: 0,
        ramp_slope_q16: 0,
        gravity_y: (grav_m * 65536.0) as i32,
        wind_x: (wind_m * 65536.0) as i32,
        restitution_q16: (rest * 65536.0) as i32,
        drag_q16: (drag * 65536.0) as i32,
        noise: NoiseConfig {
            ep_seed,
            sensor_noise_q: 260,
            wind_gust_q: 32768,
            cam_jitter_bam: 130,
        },
        ..EpisodeConfig::default()
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ScalingRow {
    pub hidden_dim: usize,
    pub model_name: String,
    pub bits_per_elem: f32,
    pub params: usize,
    pub compressed_weight_bytes: usize,
    pub test_phys_rmse: f32,
    pub goal_hit_rate_pct: f32,
    pub mean_err_m: f32,
    pub train_ms: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SimdExportRow {
    pub hidden_dim: usize,
    pub quant_mode: String,
    pub wasm_code_bytes: usize,
    pub wasm_insns: usize,
    pub table_bytes: usize,
    pub compile_ms: f64,
    pub audit_ok: bool,
    pub samples_checked: usize,
    pub max_abs_lsb_diff: i32,
    pub tick_matches: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ScalingBenchReport {
    pub seeds: Vec<u64>,
    pub scaling_rows: Vec<ScalingRow>,
    pub simd_exports: Vec<SimdExportRow>,
}

/// Run the full `H in {32, 64, 128, 256}` scaling sweep + SIMD128 frozen `.Wrela` export verification.
pub fn run_width_scaling_benchmark(
    engine: &WrelaEngine,
    seeds: &[u64],
) -> Result<ScalingBenchReport, String> {
    let mut host = World3DHost::new(engine, CurtainMode::Off)?;
    let mut train_rng = Rng::new(61_001);
    let mut test_rng = Rng::new(96_001);

    let n_train = 220;
    let n_test = 30;
    let mut train_x = Vec::with_capacity(n_train);
    let mut train_y = Vec::with_capacity(n_train);
    let mut test_cases = Vec::with_capacity(n_test);

    for i in 0..n_train {
        let ep = sample_scaling_episode(&mut train_rng, 61_000 + i as i32);
        let (frames, _) = collect_passive_4frames(&mut host, ep, PerturbationConfig::default())?;
        train_x.push(encode_ray_sequence(&frames));
        train_y.push(vec![
            (ep.gravity_y as f32 / 65536.0 + 9.0) / 4.0,
            (ep.wind_x as f32 / 65536.0) / 2.5,
            (ep.restitution_q16 as f32 / 65536.0 - 0.68) / 0.25,
            (ep.goal_x as f32 / 65536.0) / 2.0,
            (ep.goal_z as f32 / 65536.0 - 5.0) / 2.0,
        ]);
    }
    for i in 0..n_test {
        let ep = sample_scaling_episode(&mut test_rng, 96_000 + i as i32);
        let (frames, _) = collect_passive_4frames(&mut host, ep, PerturbationConfig::default())?;
        let feat = encode_ray_sequence(&frames);
        let ty = vec![
            (ep.gravity_y as f32 / 65536.0 + 9.0) / 4.0,
            (ep.wind_x as f32 / 65536.0) / 2.5,
            (ep.restitution_q16 as f32 / 65536.0 - 0.68) / 0.25,
            (ep.goal_x as f32 / 65536.0) / 2.0,
            (ep.goal_z as f32 / 65536.0 - 5.0) / 2.0,
        ];
        test_cases.push((ep, feat, ty));
    }

    let widths = [32usize, 64, 128, 256];
    let archs: [(&str, QuantMode, bool); 3] = [
        ("FP32 (32.0 b/e)", QuantMode::Fp32, false),
        ("Ternary (1.585 b/e + VecSD)", QuantMode::Ternary, true),
        ("W(F4) (0.6875 b/e + VecSD)", QuantMode::WF4, true),
    ];

    let mut scaling_rows = Vec::new();
    let mut simd_exports = Vec::new();

    for &h in &widths {
        // Scale learning rate gently for wider layers so Adam stays well-conditioned across H=32..256
        let lr = match h {
            32 => 0.008,
            64 => 0.005,
            128 => 0.0035,
            _ => 0.0025,
        };
        let epochs = match h {
            32 | 64 => 65,
            128 => 55,
            _ => 45,
        };

        for (aname, qmode, use_vecsd) in archs {
            let mut mse_sum = 0.0f32;
            let mut mse_cnt = 0usize;
            let mut hits = 0usize;
            let mut err_sum = 0.0f32;
            let mut train_ms_sum = 0.0f64;
            let mut params = 0usize;
            let mut saved_for_export: Option<RecurrentModel> = None;

            for &seed in seeds {
                let cfg = ModelConfig {
                    in_dim: 32,
                    hidden_dim: h,
                    out_dim: 5,
                    max_ticks: 4,
                    min_ticks: if use_vecsd { 2 } else { 4 },
                    quant_mode: qmode,
                    use_vecsd,
                    adaptive_ticks: false,
                    stop_delta_thresh: 0.0,
                };
                let mut model = RecurrentModel::new(cfg, seed + (h as u64) * 13);
                params = model.param_count();
                let t0 = Instant::now();
                train_supervised(&mut model, &train_x, &train_y, epochs, 16, lr, seed + h as u64);
                train_ms_sum += t0.elapsed().as_secs_f64() * 1000.0;

                for (ep, feat, ty) in &test_cases {
                    let out = model.forward_with_budget(feat, None, None);
                    for k in 0..5 {
                        let d = out.y[k] - ty[k];
                        mse_sum += d * d;
                        mse_cnt += 1;
                    }
                    let sp = InnerSimParams {
                        gravity_y: (((out.y[0] * 4.0 - 9.0).clamp(-14.0, -4.0)) * 65536.0) as i32,
                        wind_x: (((out.y[1] * 2.5).clamp(-3.0, 3.0)) * 65536.0) as i32,
                        restitution_q16: (((out.y[2] * 0.25 + 0.68).clamp(0.4, 0.92)) * 65536.0)
                            as i32,
                        goal_x: ((out.y[3] * 2.0) * 65536.0) as i32,
                        goal_z: ((out.y[4] * 2.0 + 5.0) * 65536.0) as i32,
                        goal_radius: ep.goal_radius,
                        ..InnerSimParams::default()
                    };
                    let mut sim = InnerWrelaComputer::from_params(engine, sp, 5_000_000)?;
                    let (sy, spitch, sspd, _) = plan_shot_in_inner_sim(&mut sim)?;
                    let (d, hit) = run_outer_irreversible_shot(
                        &mut host,
                        *ep,
                        PerturbationConfig::default(),
                        sy,
                        spitch,
                        sspd,
                    )?;
                    err_sum += d;
                    if hit {
                        hits += 1;
                    }
                }

                if saved_for_export.is_none() && (h == 128 || h == 256) && qmode != QuantMode::Fp32 {
                    saved_for_export = Some(model);
                }
            }

            let tot = (seeds.len() * n_test) as f32;
            let mat_elems = h * 32 + h * h + 5 * h;
            let overhead_bytes = (h * 2 + 5 * 2 + if use_vecsd { h } else { 0 }) * 4;
            let compressed_weight_bytes =
                ((mat_elems as f32 * qmode.bits_per_elem()) / 8.0).ceil() as usize + overhead_bytes;

            scaling_rows.push(ScalingRow {
                hidden_dim: h,
                model_name: aname.to_string(),
                bits_per_elem: qmode.bits_per_elem(),
                params,
                compressed_weight_bytes,
                test_phys_rmse: (mse_sum / (mse_cnt.max(1) as f32)).sqrt(),
                goal_hit_rate_pct: 100.0 * (hits as f32) / tot,
                mean_err_m: err_sum / tot,
                train_ms: train_ms_sum / (seeds.len().max(1) as f64),
            });

            // Verify table-driven SIMD128 frozen `.Wrela` export at H=128 and H=256!
            if let Some(m) = saved_for_export {
                let frozen = m.freeze_quantized();
                let (src, tables) = export_frozen_policy_simd128_wrela(&frozen)?;
                let tc = Instant::now();
                let opts = CompileOptions {
                    opt_level: OptLevel::O2,
                    bounds_checked: false,
                    run_audit: true,
                    ..CompileOptions::default()
                };
                let compiled =
                    compile_in_memory("frozen_simd128.Wrela", &src, &HashMap::new(), &opts)?;
                let compile_ms = tc.elapsed().as_secs_f64() * 1000.0;
                let audit_ok = compiled
                    .audit
                    .as_ref()
                    .map(|a| a.is_compliant())
                    .unwrap_or(false);

                let mut cart = engine.load_compiled(&compiled, 50_000_000)?;
                tables.load_into_cartridge(&mut cart)?;

                let mut max_diff = 0i32;
                let mut tick_matches = 0usize;
                for (_, feat, _) in &test_cases {
                    let obs_q16: Vec<i32> = feat.iter().map(|&v| f32_to_q16(v)).collect();
                    let (ref_out, ref_ticks) =
                        eval_frozen_q16_reference(&frozen, &obs_q16, Some(4));
                    cart.set_fuel(50_000_000)?;
                    cart.write_i32_buffer("obs_in", &obs_q16)?;
                    let wasm_ticks = cart.call_i32("infer_policy", &[4])? as usize;
                    let wasm_out = cart.read_i32_buffer("act_out")?;
                    if wasm_ticks == ref_ticks {
                        tick_matches += 1;
                    }
                    for (a, b) in wasm_out.iter().zip(ref_out.iter()) {
                        max_diff = max_diff.max((a - b).abs());
                    }
                }
                simd_exports.push(SimdExportRow {
                    hidden_dim: h,
                    quant_mode: qmode.name().to_string(),
                    wasm_code_bytes: compiled.wasm_bytes.len(),
                    wasm_insns: compiled
                        .audit
                        .as_ref()
                        .map(|a| a.total_insns)
                        .unwrap_or(0),
                    table_bytes: tables.total_table_bytes(),
                    compile_ms,
                    audit_ok,
                    samples_checked: test_cases.len(),
                    max_abs_lsb_diff: max_diff,
                    tick_matches,
                });
            }
        }
    }

    Ok(ScalingBenchReport {
        seeds: seeds.to_vec(),
        scaling_rows,
        simd_exports,
    })
}
