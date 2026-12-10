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
