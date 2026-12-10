use std::collections::HashMap;

use wrela_runtime::WrelaEngine;
use wrela_train::export_wrela::{
    eval_frozen_q16_reference, export_frozen_policy_to_wrela, f32_to_q16,
};
use wrela_train::models::{ModelConfig, RecurrentModel, Rng};
use wrela_train::quant::{quantize_matrix, QuantMode};
use wrelac::{compile_in_memory, CompileOptions, OptLevel};

#[test]
fn wf4_and_ternary_quantizers_produce_strict_ternary_codes_and_exact_bitrates() {
    assert!((QuantMode::WF4.bits_per_elem() - 0.6875).abs() < 1e-6);
    assert!((QuantMode::Ternary.bits_per_elem() - 1.585).abs() < 1e-3);

    let mut rng = Rng::new(42);
    let w: Vec<f32> = (0..16 * 32).map(|_| rng.uniform(-1.0, 1.0)).collect();

    let (q_wf4, dq_wf4) = quantize_matrix(&w, 16, 32, QuantMode::WF4);
    assert_eq!(q_wf4.codes.len(), 16 * 32);
    assert_eq!(q_wf4.wf4_indices.len(), 16 * 2); // 11 bits per 16 weights = 0.6875 b/e
    assert!(q_wf4.codes.iter().all(|&c| c == -1 || c == 0 || c == 1));
    assert!(q_wf4.wf4_indices.iter().all(|&idx| idx < 2048));
    // Verify dequantized values correlate positively with original weights
    let dot: f32 = w.iter().zip(dq_wf4.iter()).map(|(a, b)| a * b).sum();
    assert!(dot > 0.0);
}

#[test]
fn frozen_wf4_wrela_policy_export_matches_rust_q16_reference_bit_for_bit() {
    let cfg = ModelConfig {
        in_dim: 16,
        hidden_dim: 16,
        out_dim: 4,
        max_ticks: 6,
        min_ticks: 2,
        quant_mode: QuantMode::WF4,
        use_vecsd: true,
        adaptive_ticks: true,
        stop_delta_thresh: 0.03,
    };
    let mut model = RecurrentModel::new(cfg, 123);

    // Run a few training steps so weights & biases are non-trivial
    let mut rng = Rng::new(999);
    let xs: Vec<Vec<f32>> = (0..32)
        .map(|_| (0..16).map(|_| rng.uniform(-1.0, 1.0)).collect())
        .collect();
    let ys: Vec<Vec<f32>> = xs
        .iter()
        .map(|x| vec![x[0] + 0.5 * x[1], x[2] - x[3], x[4] * 0.5, -x[5]])
        .collect();
    let bx: Vec<&[f32]> = xs.iter().map(Vec::as_slice).collect();
    let by: Vec<&[f32]> = ys.iter().map(Vec::as_slice).collect();
    let loss0 = model.train_batch(&bx, &by, 0.01, 1e-4);
    let mut loss_end = loss0;
    for _ in 0..25 {
        loss_end = model.train_batch(&bx, &by, 0.01, 1e-4);
    }
    assert!(loss_end < loss0, "W(F4) STE training must reduce loss ({loss0} -> {loss_end})");

    // Export frozen integer-only `.Wrela` policy and compile in-process
    let frozen = model.freeze_quantized();
    let src = export_frozen_policy_to_wrela(&frozen).expect("export .Wrela");
    let opts = CompileOptions {
        opt_level: OptLevel::O2,
        bounds_checked: false,
        run_audit: true,
        ..CompileOptions::default()
    };
    let compiled = compile_in_memory("frozen_test.Wrela", &src, &HashMap::new(), &opts)
        .expect("compile exported .Wrela policy");
    let rep = compiled.audit.as_ref().expect("audit missing");
    assert!(rep.is_compliant(), "exported policy failed 0-FP/0-DIV/0-import audit");

    // Execute in Wasmtime and verify 0 LSB difference against Rust Q16 reference across 32 inputs!
    let engine = WrelaEngine::new().unwrap();
    let mut cart = engine.load_compiled(&compiled, 50_000_000).unwrap();
    for (i, x) in xs.iter().enumerate() {
        let obs_q16: Vec<i32> = x.iter().map(|&v| f32_to_q16(v)).collect();
        let budget = 2 + (i % 5);
        let (ref_out, ref_ticks) = eval_frozen_q16_reference(&frozen, &obs_q16, Some(budget));

        cart.set_fuel(50_000_000).unwrap();
        cart.write_i32_buffer("obs_in", &obs_q16).unwrap();
        let wasm_ticks = cart.call_i32("infer_policy", &[budget as i32]).unwrap() as usize;
        let wasm_out = cart.read_i32_buffer("act_out").unwrap();

        assert_eq!(wasm_ticks, ref_ticks, "tick count mismatch on sample {i}");
        assert_eq!(wasm_out, ref_out, "bit-exact Q16 output mismatch on sample {i}");
    }
}

#[test]
fn ray_jitter_features_separate_clean_vs_high_aleatoric_without_oracle() {
    use wrela_runtime::env3d::{
        AgentAction, CurtainMode, EpisodeConfig, NoiseConfig, PerturbationConfig, World3DHost,
    };
    use wrela_train::risk_bench::encode_ray_sequence_with_jitter;

    let engine = WrelaEngine::new().unwrap();
    let mut host = World3DHost::new(&engine, CurtainMode::Off).unwrap();

    let collect4 = |host: &mut World3DHost, ep: EpisodeConfig| {
        let mut fs = vec![host.reset(ep, PerturbationConfig::default()).unwrap()];
        for t in 1..=16 {
            let o = host.step(AgentAction::default()).unwrap();
            if t == 5 || t == 10 || t == 16 {
                fs.push(o);
            }
        }
        encode_ray_sequence_with_jitter(&fs)
    };

    let clean_f = collect4(&mut host, EpisodeConfig::default());
    let noisy_f = collect4(
        &mut host,
        EpisodeConfig {
            noise: NoiseConfig {
                ep_seed: 777,
                sensor_noise_q: 1600,
                wind_gust_q: 524288,
                cam_jitter_bam: 1100,
            },
            ..EpisodeConfig::default()
        },
    );

    assert_eq!(clean_f.len(), 36);
    assert_eq!(noisy_f.len(), 36);
    // Jitter statistics (dims 32..36) must be strictly higher under aleatoric noise purely from ray buffers
    let clean_jit: f32 = clean_f[32..36].iter().sum();
    let noisy_jit: f32 = noisy_f[32..36].iter().sum();
    assert!(
        noisy_jit > clean_jit + 0.5,
        "expected ray jitter features to separate noisy ({noisy_jit}) from clean ({clean_jit})"
    );
}

#[test]
fn all_four_structural_physics_laws_match_bit_exact_between_outer_and_inner_wrela_sim() {
    use wrela_runtime::env3d::{
        AgentAction, CurtainMode, EpisodeConfig, InnerSimParams, InnerWrelaComputer,
        PerturbationConfig, PhysicsLaw, World3DHost,
    };

    let engine = WrelaEngine::new().unwrap();
    let mut host = World3DHost::new(&engine, CurtainMode::Off).unwrap();

    let cases = [
        (PhysicsLaw::LinearDrag, 0, 0),
        (PhysicsLaw::QuadraticDrag, (0.30 * 65536.0) as i32, 0),
        (PhysicsLaw::CentralAttractor, (6.5 * 65536.0) as i32, (0.75 * 65536.0) as i32),
        (PhysicsLaw::WindShearWall, (6.0 * 65536.0) as i32, 0),
    ];

    for (law, p0, p1) in cases {
        let ep = EpisodeConfig {
            barrier_x0: 0,
            barrier_x1: 0,
            barrier_y1: 0,
            barrier_z0: 0,
            ramp_x0: 0,
            ramp_x1: 0,
            ramp_slope_q16: 0,
            law,
            law_param0: p0,
            law_param1: p1,
            ..EpisodeConfig::default()
        };
        let sp = InnerSimParams {
            gravity_y: ep.gravity_y,
            wind_x: ep.wind_x,
            restitution_q16: ep.restitution_q16,
            drag_q16: ep.drag_q16,
            goal_x: ep.goal_x,
            goal_z: ep.goal_z,
            goal_radius: ep.goal_radius,
            law,
            law_param0: p0,
            law_param1: p1,
            ..InnerSimParams::default()
        };

        let mut inner = InnerWrelaComputer::from_params(&engine, sp, 5_000_000)
            .unwrap_or_else(|e| panic!("failed to compile inner sim for {law:?}: {e}"));
        let ir = inner.simulate_shot(1400, 3800, 393216, 40).unwrap();

        host.reset(ep, PerturbationConfig::default()).unwrap();
        host.step(AgentAction {
            launch: true,
            yaw_bam: 1400,
            pitch_bam: 3800,
            speed_q16: 393216,
        })
        .unwrap();
        for _ in 1..40 {
            host.step(AgentAction::default()).unwrap();
        }
        let em = host.host_eval_metrics().unwrap();
        assert_eq!(em.ball_x, ir.end_x, "x mismatch on {law:?}");
        assert_eq!(em.ball_y, ir.end_y, "y mismatch on {law:?}");
        assert_eq!(em.ball_z, ir.end_z, "z mismatch on {law:?}");
    }
}

#[test]
fn simd128_frozen_wf4_policy_h128_matches_rust_q16_reference_bit_for_bit() {
    use wrela_train::export_wrela::export_frozen_policy_simd128_wrela;

    let cfg = ModelConfig {
        in_dim: 32,
        hidden_dim: 128,
        out_dim: 5,
        max_ticks: 6,
        min_ticks: 2,
        quant_mode: QuantMode::WF4,
        use_vecsd: true,
        adaptive_ticks: true,
        stop_delta_thresh: 0.04,
    };
    let model = RecurrentModel::new(cfg, 777);
    let frozen = model.freeze_quantized();
    let (src, tables) = export_frozen_policy_simd128_wrela(&frozen).expect("export simd128");
    let opts = CompileOptions {
        opt_level: OptLevel::O2,
        bounds_checked: false,
        run_audit: true,
        ..CompileOptions::default()
    };
    let compiled = compile_in_memory("frozen_simd_h128.Wrela", &src, &HashMap::new(), &opts)
        .expect("compile simd128 policy");
    let rep = compiled.audit.as_ref().expect("audit missing");
    assert!(rep.is_compliant(), "SIMD128 policy failed 0-FP/0-DIV/0-import audit");

    let engine = WrelaEngine::new().unwrap();
    let mut cart = engine.load_compiled(&compiled, 50_000_000).unwrap();
    tables.load_into_cartridge(&mut cart).unwrap();

    let mut rng = Rng::new(2026);
    for i in 0..16 {
        let obs_q16: Vec<i32> = (0..32).map(|_| f32_to_q16(rng.uniform(-1.0, 1.0))).collect();
        let budget = 2 + (i % 5);
        let (ref_out, ref_ticks) = eval_frozen_q16_reference(&frozen, &obs_q16, Some(budget));
        cart.set_fuel(50_000_000).unwrap();
        cart.write_i32_buffer("obs_in", &obs_q16).unwrap();
        let wasm_ticks = cart.call_i32("infer_policy", &[budget as i32]).unwrap() as usize;
        let wasm_out = cart.read_i32_buffer("act_out").unwrap();
        assert_eq!(wasm_ticks, ref_ticks, "SIMD128 tick mismatch on sample {i}");
        assert_eq!(wasm_out, ref_out, "SIMD128 bit-exact Q16 mismatch on sample {i}");
    }
}

#[test]
fn brier_and_ece_calibration_metrics_are_exact() {
    use wrela_train::risk_bench::compute_brier_and_ece;
    let perfect = vec![(1.0, 1.0), (0.0, 0.0), (1.0, 1.0), (0.0, 0.0)];
    let (b, e) = compute_brier_and_ece(&perfect);
    assert!(b.abs() < 1e-6 && e.abs() < 1e-6);
    let constant_half = vec![(0.5, 1.0), (0.5, 0.0)];
    let (b2, e2) = compute_brier_and_ece(&constant_half);
    assert!((b2 - 0.25).abs() < 1e-6 && e2.abs() < 1e-6);
}

#[test]
fn closed_loop_motor_encoder_and_action_decoder_are_strictly_local_and_bounded() {
    use wrela_runtime::env3d::{
        extract_drone_mirror_nub_features, CurtainMode, DronePerturbation, EpisodeConfig,
        ObjectPropsConfig, PerturbationConfig, World3DHost,
    };
    use wrela_train::closed_loop_bench::{
        decode_motor_action, encode_motor_obs, MotorSubgoal, MOTOR_IN_DIM,
    };

    let engine = WrelaEngine::new().unwrap();
    let mut host = World3DHost::new(&engine, CurtainMode::On).unwrap();
    let ep = EpisodeConfig {
        obj_props: ObjectPropsConfig {
            fire_x_q16: 0,
            fire_z_q16: 131072,
            fire_power_q16: 655_360,
            fire_radius_q16: 44_564,
            ..ObjectPropsConfig::default()
        },
        ..EpisodeConfig::default()
    };
    let (o0, dp0) = host
        .reset_drone(ep, PerturbationConfig::default(), DronePerturbation::default())
        .unwrap();
    let mf0 = extract_drone_mirror_nub_features(&o0);
    let f0 = encode_motor_obs(
        &o0,
        &dp0,
        MotorSubgoal::PressKey {
            target_kid: 12,
            retract: false,
        },
        &mf0,
    );
    assert_eq!(f0.len(), MOTOR_IN_DIM);
    assert!(f0.iter().all(|v| v.is_finite()), "motor obs must be finite");
    assert!(f0[10] > 0.0, "live thermal center must reflect nearby fire");

    let act = decode_motor_action(&[5.0, -5.0, 0.5, 3.0, 0.9]);
    assert_eq!(act.thrust_x_q16, (32.0 * 65536.0) as i32);
    assert_eq!(act.thrust_y_q16, (-32.0 * 65536.0) as i32);
    assert_eq!(act.d_yaw_bam, 4096);
    assert!(act.grab);
}

#[test]
fn simd128_frozen_patch_conv_matches_rust_q16_reference_bit_for_bit() {
    use wrela_train::conv_encoder::{
        eval_frozen_patch_conv_q16_reference, export_frozen_patch_conv_simd128_wrela,
        PatchConvConfig, PatchConvRecurrentModel,
    };

    let cfg = PatchConvConfig {
        grid_w: 32,
        grid_h: 4,
        in_c: 8,
        patch_w: 2,
        patch_h: 2,
        conv_c: 8,
        hidden_dim: 64,
        out_dim: 6,
        max_ticks: 3,
        min_ticks: 1,
        quant_mode: QuantMode::Ternary,
        use_vecsd: true,
        adaptive_ticks: true,
        stop_delta_thresh: 0.03,
    };
    let model = PatchConvRecurrentModel::new(cfg.clone(), 909);
    let frozen = model.freeze_quantized();
    let (src, tables) =
        export_frozen_patch_conv_simd128_wrela(&frozen).expect("export patch_conv simd128");
    let opts = CompileOptions {
        opt_level: OptLevel::O2,
        bounds_checked: false,
        run_audit: true,
        ..CompileOptions::default()
    };
    let compiled = compile_in_memory("patch_conv_simd128.Wrela", &src, &HashMap::new(), &opts)
        .expect("compile patch_conv simd128");
    let rep = compiled.audit.as_ref().expect("audit missing");
    assert!(
        rep.is_compliant(),
        "SIMD128 PatchConv failed 0-FP/0-DIV/0-import audit"
    );

    let engine = WrelaEngine::new().unwrap();
    let mut cart = engine.load_compiled(&compiled, 50_000_000).unwrap();
    tables.load_into_cartridge(&mut cart).unwrap();

    let total_in = cfg.num_patches() * cfg.patch_dim();
    let mut rng = Rng::new(2027);
    for i in 0..12 {
        let patch_q16: Vec<i32> = (0..total_in)
            .map(|_| f32_to_q16(rng.uniform(-1.0, 1.0)))
            .collect();
        let budget = 1 + (i % 3);
        let (ref_out, ref_ticks) =
            eval_frozen_patch_conv_q16_reference(&frozen, &patch_q16, Some(budget));
        cart.set_fuel(50_000_000).unwrap();
        cart.write_i32_buffer("patch_in", &patch_q16).unwrap();
        let wasm_ticks = cart.call_i32("infer_policy", &[budget as i32]).unwrap() as usize;
        let wasm_out = cart.read_i32_buffer("act_out").unwrap();
        assert_eq!(wasm_ticks, ref_ticks, "PatchConv SIMD128 tick mismatch on {i}");
        assert_eq!(wasm_out, ref_out, "PatchConv SIMD128 0-LSB mismatch on {i}");
    }
}

#[test]
fn milestone12_compositional_grammars_audit_and_strict_unseen_holdout_are_valid() {
    use wrela_train::wrela_synth::{
        build_logic_train_test_split, build_phys_train_test_split, eval_logic_rpn_host,
        lower_logic_rpn_to_wrela, lower_phys_tokens_to_wrela, WrelaSynthCache, LTOK_A, LTOK_AND,
        LTOK_B, LTOK_NOT, PTOK_GRAV_HIGH, PTOK_GRAV_LOW, PTOK_WIND_NEG, PTOK_WIND_POS,
    };

    let engine = WrelaEngine::new().unwrap();
    let mut cache = WrelaSynthCache::new();

    // 1. Physics compositional split has 32 train + 10 strictly unseen 3-force combos, all auditing clean
    let (tr_p, un_p) = build_phys_train_test_split();
    assert_eq!(tr_p.len(), 32);
    assert_eq!(un_p.len(), 10);
    for c in &un_p {
        let (s, f) = cache
            .eval_phys_probes(&engine, &c.tokens, true)
            .expect("unseen physics combo must compile & pass 0-FP/0-DIV/0-import audit");
        assert!(s[7][2] > 1.0 && f[7][2] > 2.0);
        let (vel, best_d) = cache
            .plan_phys_throw(&engine, &c.tokens, 32768, (4.8 * 65536.0) as i32)
            .expect("plan_phys_throw must succeed");
        let (hit, dist_m, _) =
            cache.exec_real_throw(&engine, &c.tokens, vel, 32768, (4.8 * 65536.0) as i32);
        assert!(
            hit,
            "exact .Wrela planner must hit goal for {}: vel={vel:?} best_d_q16={best_d} real_dist_m={dist_m:.3}",
            c.label
        );
    }
    // Contradictory or empty physics token sequences must be rejected!
    assert!(lower_phys_tokens_to_wrela(&[]).is_err());
    assert!(lower_phys_tokens_to_wrela(&[PTOK_GRAV_LOW, PTOK_GRAV_HIGH]).is_err());
    assert!(lower_phys_tokens_to_wrela(&[PTOK_WIND_POS, PTOK_WIND_NEG]).is_err());

    // 2. Boolean RPN compositional split has 26 train + 10 unseen formulas (0 truth-table overlap!)
    let (tr_l, un_l) = build_logic_train_test_split();
    assert_eq!(tr_l.len(), 26);
    assert_eq!(un_l.len(), 10);
    for f in &un_l {
        let tt_wasm = cache
            .eval_logic_truth_table(&engine, &f.rpn, true)
            .expect("unseen logic formula must compile & pass audit");
        assert_eq!(tt_wasm, f.truth_table, "WASM logic output must match host RPN");
        assert_eq!(eval_logic_rpn_host(&f.rpn).unwrap(), f.truth_table);
    }
    // Malformed RPN sequences (empty, stack underflow, leftover stack > 1) must be rejected!
    assert!(lower_logic_rpn_to_wrela(&[]).is_err());
    assert!(lower_logic_rpn_to_wrela(&[LTOK_A, LTOK_AND]).is_err());
    assert!(lower_logic_rpn_to_wrela(&[LTOK_NOT]).is_err());
    assert!(lower_logic_rpn_to_wrela(&[LTOK_A, LTOK_B]).is_err());
}

#[test]
fn policy_gradient_bptt_drives_chosen_action_probability_up_under_positive_advantage() {
    let cfg = ModelConfig {
        in_dim: 8,
        hidden_dim: 16,
        out_dim: 5,
        max_ticks: 3,
        min_ticks: 1,
        quant_mode: QuantMode::Ternary,
        use_vecsd: true,
        adaptive_ticks: false,
        stop_delta_thresh: 0.02,
    };
    let mut model = RecurrentModel::new(cfg, 1234);
    let x = [0.5f32, -0.4, 0.8, -0.2, 1.0, 0.0, -0.6, 0.3];
    let p_before = {
        let y = model.forward_with_budget(&x, None, None).y;
        let max_l = y.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let exps: Vec<f32> = y.iter().map(|&v| (v - max_l).exp()).collect();
        exps[3] / exps.iter().sum::<f32>()
    };
    for _ in 0..25 {
        let _ = model.train_policy_gradient_batch(&[&x[..]], &[3], &[1.5], 0.01, 0.02, 1e-4);
    }
    let p_after = {
        let y = model.forward_with_budget(&x, None, None).y;
        let max_l = y.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let exps: Vec<f32> = y.iter().map(|&v| (v - max_l).exp()).collect();
        exps[3] / exps.iter().sum::<f32>()
    };
    assert!(
        p_after > p_before + 0.35,
        "Ternary+VecSD policy gradient must raise positive-advantage action prob ({p_before:.3} -> {p_after:.3})"
    );
}

#[test]
fn accel_sgemm_and_batched_wf4_gemm_match_reference_exact() {
    use wrela_train::accel_gemm::{accel_sgemm, quantize_dequant_into, quantize_wf4_gemm};
    use wrela_train::quant::quantize_matrix;

    let mut rng = Rng::new(4242);
    // 1. Verify accel_sgemm across all 4 transpose modes on rectangular shapes
    let (m, n, k) = (19usize, 23usize, 31usize);
    for &(ta, tb) in &[(false, false), (false, true), (true, false), (true, true)] {
        let a: Vec<f32> = (0..m * k).map(|_| rng.uniform(-1.0, 1.0)).collect();
        let b: Vec<f32> = (0..k * n).map(|_| rng.uniform(-1.0, 1.0)).collect();
        let mut c_acc: Vec<f32> = (0..m * n).map(|_| rng.uniform(-0.5, 0.5)).collect();
        let mut c_ref = c_acc.clone();
        accel_sgemm(m, n, k, ta, tb, 1.25, &a, &b, 0.5, &mut c_acc);
        for i in 0..m {
            for j in 0..n {
                let mut sum = 0.0f32;
                for p in 0..k {
                    let av = if ta { a[p * m + i] } else { a[i * k + p] };
                    let bv = if tb { b[j * k + p] } else { b[p * n + j] };
                    sum += av * bv;
                }
                c_ref[i * n + j] = 1.25 * sum + 0.5 * c_ref[i * n + j];
            }
        }
        let max_err = c_acc
            .iter()
            .zip(c_ref.iter())
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_err < 1e-4,
            "accel_sgemm mismatch (ta={ta}, tb={tb}): max_err={max_err}"
        );
    }

    // 2. Verify batched GEMM W(F4) quantizer matches reference quantize_matrix bit-for-bit!
    for &(rows, cols) in &[(32usize, 64usize), (17usize, 50usize)] {
        let w: Vec<f32> = (0..rows * cols).map(|_| rng.uniform(-1.0, 1.0)).collect();
        let (q_ref, deq_ref) = quantize_matrix(&w, rows, cols, QuantMode::WF4);
        let (q_fast, deq_fast) = quantize_wf4_gemm(&w, rows, cols);
        assert_eq!(q_fast.wf4_indices, q_ref.wf4_indices, "W(F4) indices mismatch ({rows}x{cols})");
        assert_eq!(q_fast.codes, q_ref.codes, "W(F4) codes mismatch ({rows}x{cols})");
        for (&sr, &sf) in q_ref.row_scales.iter().zip(q_fast.row_scales.iter()) {
            assert!((sr - sf).abs() < 1e-6, "W(F4) scale mismatch: {sr} vs {sf}");
        }
        let mut deq_into = vec![0.0f32; rows * cols];
        quantize_dequant_into(&w, rows, cols, QuantMode::WF4, &mut deq_into);
        for (&a, &b) in deq_ref.iter().zip(deq_fast.iter()) {
            assert!((a - b).abs() < 1e-6);
        }
        for (&a, &b) in deq_ref.iter().zip(deq_into.iter()) {
            assert!((a - b).abs() < 1e-6);
        }
    }
}

#[test]
fn unified_wrela_net_analytical_gradients_match_finite_differences() {
    use wrela_train::unified_net::{ScaleTier, UnifiedNetConfig, UnifiedWrelaNet};

    let cfg = UnifiedNetConfig {
        tier: ScaleTier::Tiny,
        seq_len: 4,
        token_in_dim: 12,
        d_model: 32,
        n_layers: 2,
        n_heads: 4,
        d_ff: 48,
        out_dim: 5,
        quant_mode: QuantMode::Fp32,
        use_vecsd: true,
    };
    let mut net = UnifiedWrelaNet::new(cfg.clone(), 9876);
    let mut rng = Rng::new(5432);
    let b = 3usize;
    let tokens: Vec<f32> = (0..b * cfg.seq_len * cfg.token_in_dim)
        .map(|_| rng.uniform(-0.8, 0.8))
        .collect();
    let targets: Vec<f32> = (0..b * cfg.out_dim)
        .map(|_| rng.uniform(-1.0, 1.0))
        .collect();

    let max_rel = net.finite_diff_grad_check(&tokens, &targets, b);
    assert!(
        max_rel < 3e-3,
        "UnifiedWrelaNet analytical gradient check failed: max_rel={max_rel:.6}"
    );
}

#[test]
fn unified_wrela_net_policy_gradient_raises_positive_advantage_prob() {
    use wrela_train::unified_net::{ScaleTier, UnifiedNetConfig, UnifiedWrelaNet};

    for &qmode in &[QuantMode::Ternary, QuantMode::WF4] {
        let cfg = UnifiedNetConfig {
            tier: ScaleTier::Tiny,
            seq_len: 4,
            token_in_dim: 12,
            d_model: 32,
            n_layers: 2,
            n_heads: 4,
            d_ff: 48,
            out_dim: 6,
            quant_mode: qmode,
            use_vecsd: true,
        };
        let mut net = UnifiedWrelaNet::new(cfg.clone(), 1337 + qmode as u64);
        let mut rng = Rng::new(7331);
        let tokens: Vec<f32> = (0..cfg.seq_len * cfg.token_in_dim)
            .map(|_| rng.uniform(-0.8, 0.8))
            .collect();
        let softmax_p = |logits: &[f32], a: usize| -> f32 {
            let m = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let ex: Vec<f32> = logits.iter().map(|&v| (v - m).exp()).collect();
            ex[a] / ex.iter().sum::<f32>()
        };
        let p0 = softmax_p(&net.forward_batch(&tokens, 1), 4);
        for _ in 0..30 {
            let _ = net.train_step_policy_gradient(&tokens, &[4], &[1.5], 1, 0.01, 0.015, 1e-4);
        }
        let p1 = softmax_p(&net.forward_batch(&tokens, 1), 4);
        assert!(
            p1 > p0 + 0.35,
            "UnifiedWrelaNet ({qmode:?}+VecSD) policy gradient failed to raise target action prob: {p0:.3} -> {p1:.3}"
        );
    }
}

#[test]
fn phase2b_u3_four_force_grammar_audits_and_hits_all_12_unseen_worlds() {
    use wrela_train::phase2b_grpo_bench::{
        build_u3_phys_split, eval_u3_exact_throw_hit, lower_u3_phys_to_wrela, U3CompileCache,
        U3_GRAV_HIGH, U3_GRAV_LOW, U3_WIND_NEG, U3_WIND_POS,
    };

    let engine = WrelaEngine::new().expect("engine");
    let (train, unseen) = build_u3_phys_split();
    assert_eq!(train.len(), 36);
    assert_eq!(unseen.len(), 12);

    // Contradictory sequences must be cleanly rejected
    assert!(lower_u3_phys_to_wrela(&[]).is_err());
    assert!(lower_u3_phys_to_wrela(&[U3_GRAV_LOW, U3_GRAV_HIGH]).is_err());
    assert!(lower_u3_phys_to_wrela(&[U3_WIND_POS, U3_WIND_NEG]).is_err());

    let mut cache = U3CompileCache::new();
    let gx = (0.35 * 65536.0) as i32;
    let gz = (4.80 * 65536.0) as i32;
    for c in &unseen {
        let probes = cache
            .eval_3probes(&engine, &c.tokens, true)
            .unwrap_or_else(|e| panic!("unseen u3 combo {} failed live audit: {e}", c.label));
        assert!(probes.0[7][2] > 0.5 && probes.1[7][2] > 1.5);
        let vel = cache
            .plan_throw(&engine, &c.tokens, gx, gz)
            .unwrap_or_else(|e| panic!("unseen u3 combo {} plan_throw failed: {e}", c.label));
        assert!(
            eval_u3_exact_throw_hit(&c.tokens, vel, gx, gz),
            "unseen u3 combo {} exact .Wrela plan_throw missed goal (vel={:?})",
            c.label,
            vel
        );
    }
}

#[test]
fn unified_moe_net_analytical_gradients_match_finite_differences() {
    use wrela_train::moe_net::{UnifiedMoEConfig, UnifiedMoENet, MOE_NUM_EXPERTS};

    let cfg = UnifiedMoEConfig {
        seq_len: 8,
        grid_h: 2,
        grid_w: 3, // 6 visual patch tokens + 2 sensory/CLS tokens
        conv_mid: 6,
        token_in_dim: 16, // 4 sub-cells x 4 channels
        d_model: 24,
        n_layers: 2,
        n_heads: 4,
        d_ff_expert: 24,
        n_experts: MOE_NUM_EXPERTS,
        out_dim: 5,
        aux_loss_coef: 0.05,
        quant_mode: QuantMode::Fp32,
        use_vecsd: true,
    };
    let mut net = UnifiedMoENet::new(cfg.clone(), 31415);
    let mut rng = Rng::new(27182);
    let b = 3usize;
    let tokens: Vec<f32> = (0..b * cfg.seq_len * cfg.token_in_dim)
        .map(|_| rng.uniform(-0.8, 0.8))
        .collect();
    let targets: Vec<f32> = (0..b * cfg.out_dim)
        .map(|_| rng.uniform(-1.0, 1.0))
        .collect();

    let max_rel = net.finite_diff_grad_check(&tokens, &targets, b);
    assert!(
        max_rel < 5e-3,
        "UnifiedMoENet (PatchConv + top-2 of 8 MoE + L_aux + VecSD) grad check failed: max_rel={max_rel:.6}"
    );
}

#[test]
fn unified_moe_net_load_balancing_and_policy_gradient_work_across_all_quant_modes() {
    use wrela_train::moe_net::{UnifiedMoEConfig, UnifiedMoENet, MOE_NUM_EXPERTS};

    for &qmode in &[QuantMode::Fp32, QuantMode::Ternary, QuantMode::WF4] {
        let cfg = UnifiedMoEConfig {
            seq_len: 8,
            grid_h: 2,
            grid_w: 3,
            conv_mid: 6,
            token_in_dim: 16,
            d_model: 32,
            n_layers: 2,
            n_heads: 4,
            d_ff_expert: 32,
            n_experts: MOE_NUM_EXPERTS,
            out_dim: 6,
            aux_loss_coef: 0.05,
            quant_mode: qmode,
            use_vecsd: qmode != QuantMode::Fp32,
        };
        let mut net = UnifiedMoENet::new(cfg.clone(), 9001 + qmode as u64);
        let mut rng = Rng::new(4004);
        let b = 12usize;
        let tokens: Vec<f32> = (0..b * cfg.seq_len * cfg.token_in_dim)
            .map(|_| rng.uniform(-1.0, 1.0))
            .collect();
        let actions: Vec<usize> = (0..b).map(|i| i % 6).collect();
        let advs = vec![1.2f32; b];

        for _ in 0..20 {
            let _ = net.train_step_policy_gradient(&tokens, &actions, &advs, b, 0.02, 0.008, 1e-3);
        }
        let (_, counts) = net.forward_with_routing(&tokens, b);
        for (l, lc) in counts.iter().enumerate() {
            let active_experts = lc.iter().filter(|&&c| c > 0).count();
            assert!(
                active_experts >= 5,
                "UnifiedMoENet ({qmode:?}) layer {l} router collapsed: only {active_experts}/8 experts active ({lc:?})"
            );
        }
    }
}

#[test]
fn phase3b_pure_wasm_moe_router_matches_rust_q16_bit_exact() {
    use wrela_train::phase3b_coevolution_bench::export_and_verify_moe_wasm_router;

    let engine = WrelaEngine::new().expect("engine");
    let rep = export_and_verify_moe_wasm_router(&engine).expect("export moe wasm router");
    assert!(rep.audit_0fp_0div_0imp, "MoE WASM router failed 0 FP / 0 DIV / 0 imports audit!");
    assert_eq!(rep.max_abs_lsb_diff, 0, "MoE WASM router must match Rust Q16 bit-for-bit (0 LSB diff)!");
    assert_eq!(rep.top2_route_match_pct, 100.0);
}

#[test]
fn phase3b_local_3d_transit_blocks_locked_portals_and_crosses_open_portals() {
    use wrela_train::phase3b_coevolution_bench::verify_local_3d_transit_solvability;

    let engine = WrelaEngine::new().expect("engine");
    let (solvable, false_passes, failures) =
        verify_local_3d_transit_solvability(&engine).expect("verify local 3d transit");
    eprintln!("Unseen60 local 3D transit solvable: {solvable}/60 | locked false_passes: {false_passes}");
    for f in &failures {
        eprintln!("  FAIL: {f}");
    }
    assert_eq!(false_passes, 0, "Locked doors/ice/glass must NEVER allow false passes!");
    assert!(solvable >= 42, "Expected >=42/60 unseen worlds solvable via local 3D transit, got {solvable}/60");
}

#[test]
fn phase3c_atomic_actions_have_zero_omni_action_loophole() {
    use wrela_train::phase3c_colab_bridge::verify_phase3c_strict_atomicity;

    let engine = WrelaEngine::new().expect("engine");
    verify_phase3c_strict_atomicity(&engine).expect("Phase 3C strictly atomic actions must hold");
}

#[test]
fn section_r2_m12b_executes_synthesized_wrela_formula_physically() {
    use wrela_runtime::env3d::{CurtainMode, World3DHost};
    use wrela_train::milestone12_bench::execute_synthesized_logic_and_physical_door;
    use wrela_train::wrela_synth::{LTOK_A, LTOK_AND, LTOK_B, LTOK_NOT};

    let engine = WrelaEngine::new().expect("engine");
    let mut host = World3DHost::new(&engine, CurtainMode::Off).expect("host");

    // Ground-truth circuit: A & B (only opens when a=1, b=1)
    let gt_rpn = [LTOK_A, LTOK_B, LTOK_AND];

    // 1. Matching synthesized `.Wrela` formula -> picks (1,1,0) via compiled WASM -> door opens -> ball hits goal!
    let ok_match = execute_synthesized_logic_and_physical_door(&engine, &mut host, &gt_rpn, &gt_rpn)
        .expect("matching synthesized formula must execute cleanly");
    assert!(ok_match, "matching synthesized .Wrela formula must open physical door and hit goal");

    // 2. Wrong synthesized `.Wrela` formula (!A) -> picks minimal-cost (0,0,0) -> GT circuit returns 0 -> blocked!
    let wrong_rpn = [LTOK_A, LTOK_NOT];
    let ok_wrong =
        execute_synthesized_logic_and_physical_door(&engine, &mut host, &wrong_rpn, &gt_rpn)
            .expect("wrong synthesized formula must execute cleanly");
    assert!(
        !ok_wrong,
        "wrong synthesized .Wrela formula must fail physical door throw (no oracle truth-table bypass)"
    );

    // 3. Invalid RPN -> returns Ok(false) cleanly without panic
    let bad_rpn = [LTOK_AND];
    let ok_bad = execute_synthesized_logic_and_physical_door(&engine, &mut host, &bad_rpn, &gt_rpn)
        .expect("invalid RPN must return Ok(false)");
    assert!(!ok_bad);
}

#[test]
fn section_r3_bitpacking_roundtrip_stats_and_genuine_model_mismatch() {
    use wrela_train::quant::{
        measure_serialized_footprint, pack_ternary_base3, pack_wf4_11bit, quantize_matrix,
        unpack_ternary_base3, unpack_wf4_11bit,
    };
    use wrela_train::remediated_suite::verify_genuine_model_mismatch;
    use wrela_train::stats::{mcnemar_p_value, mean_ci95, paired_bootstrap_ci_p};

    // 1. Real 11-bit W(F4) bit-packing + base-3 Ternary bit-packing exact round-trip!
    let mut rng = Rng::new(7777);
    let rows = 37usize;
    let cols = 64usize;
    let w: Vec<f32> = (0..rows * cols).map(|_| rng.uniform(-1.0, 1.0)).collect();

    let (qm_wf4, _) = quantize_matrix(&w, rows, cols, QuantMode::WF4);
    let packed_wf4 = pack_wf4_11bit(&qm_wf4).expect("pack wf4");
    let unpacked_wf4 = unpack_wf4_11bit(&packed_wf4).expect("unpack wf4");
    assert_eq!(qm_wf4.wf4_indices, unpacked_wf4.wf4_indices);
    assert_eq!(qm_wf4.codes, unpacked_wf4.codes);
    assert_eq!(qm_wf4.row_scales, unpacked_wf4.row_scales);
    // Exact byte length: 8B header + 37*4B scales + ceil(37*4*11/8) = 8 + 148 + 204 = 360 B!
    assert_eq!(packed_wf4.len(), 8 + rows * 4 + (rows * 4 * 11 + 7) / 8);

    let (qm_tern, _) = quantize_matrix(&w, rows, cols, QuantMode::Ternary);
    let packed_tern = pack_ternary_base3(&qm_tern).expect("pack ternary");
    let unpacked_tern = unpack_ternary_base3(&packed_tern).expect("unpack ternary");
    assert_eq!(qm_tern.codes, unpacked_tern.codes);
    assert_eq!(qm_tern.row_scales, unpacked_tern.row_scales);
    assert_eq!(packed_tern.len(), 8 + rows * 4 + (rows * cols + 4) / 5);

    let (bytes_wf4, bpe_wf4) = measure_serialized_footprint(&[&qm_wf4], 0, QuantMode::WF4).unwrap();
    let (bytes_tern, bpe_tern) = measure_serialized_footprint(&[&qm_tern], 0, QuantMode::Ternary).unwrap();
    assert!(bytes_wf4 < bytes_tern && bpe_wf4 < bpe_tern && bpe_wf4 > 0.6875);

    // 2. Statistical harness sanity checks
    let (m, ci) = mean_ci95(&[10.0, 12.0, 14.0, 11.0, 13.0]);
    assert!((m - 12.0).abs() < 1e-9);
    assert!(ci > 1.5 && ci < 2.5, "unexpected CI95 half-width: {ci}");
    assert!((mcnemar_p_value(0, 0) - 1.0).abs() < 1e-9);
    assert!(mcnemar_p_value(20, 2) < 0.001, "expected significant McNemar p");
    assert!(mcnemar_p_value(5, 5) > 0.99, "expected symmetric null McNemar p");
    let (diff, lo, hi, p) = paired_bootstrap_ci_p(
        &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0],
        &[2.0, 3.1, 4.2, 5.1, 6.0, 7.2, 8.1, 9.0],
        2000,
        42,
    );
    assert!(diff > 1.0 && lo > 0.9 && hi < 1.3 && p < 0.01);

    // 3. Genuine model mismatch check (`MismatchedInnerSim` dt=1/16 vs `world3d.Wrela` dt=1/32)
    let engine = WrelaEngine::new().expect("engine");
    let mismatch_m = verify_genuine_model_mismatch(&engine).expect("verify mismatch");
    assert!(
        mismatch_m > 0.15,
        "coarse mismatched inner sim must genuinely diverge from world3d.Wrela at identical params (got {mismatch_m:.4} m)"
    );
}
