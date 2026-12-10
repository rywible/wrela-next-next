use std::process;
use std::time::Instant;

use wrela_runtime::WrelaEngine;
use wrela_train::benchmarks::run_full_suite;
use wrela_train::risk_bench::run_asymmetric_risk_benchmark;

fn print_risk_report(rep: &wrela_train::risk_bench::RiskBenchReport) {
    println!("\n--- Asymmetric Risk-Averse Decision / Abstention Benchmark (+1 Hit / -2 Miss / -0.05 Sim / 0 Abstain, Continuous Sweep) ---");
    println!(
        "{:<46} | {:<26} | {:<25} | {:>7} | {:>7} | {:>7} | {:>6} | {:>6} | {:>6} | {:>6} | {:>5}",
        "Model", "Decision Mode", "Stratum", "NetUtil", "SelAcc%", "FComm%", "Abst%", "Sim%", "pHit%", "Brier", "ECE"
    );
    println!("{}", "-".repeat(178));
    for r in &rep.rows {
        println!(
            "{:<46} | {:<26} | {:<25} | {:>+7.3} | {:>6.1}% | {:>6.1}% | {:>5.1}% | {:>5.1}% | {:>5.1}% | {:>6.3} | {:>5.3}",
            r.model_name,
            r.policy_mode,
            r.regime,
            r.net_utility,
            r.selective_acc_pct,
            r.false_commit_rate_pct,
            r.abstain_rate_pct,
            r.inner_sim_use_pct,
            r.emp_sim_hit_pct,
            r.brier_score,
            r.ece
        );
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let risk_only = args.iter().any(|a| a == "--risk-only");
    let n_seeds: usize = args
        .iter()
        .skip(1)
        .find_map(|s| s.parse().ok())
        .unwrap_or(3);
    let seeds: Vec<u64> = (0..n_seeds).map(|i| 101 + (i as u64) * 37).collect();

    let t0 = Instant::now();
    if risk_only {
        let engine = WrelaEngine::new().unwrap_or_else(|e| {
            eprintln!("[wrela-bench ERROR] {e}");
            process::exit(1);
        });
        let rrep = run_asymmetric_risk_benchmark(&engine, &seeds).unwrap_or_else(|e| {
            eprintln!("[wrela-bench ERROR] {e}");
            process::exit(1);
        });
        print_risk_report(&rrep);
        println!("\nRisk benchmark wall time: {:.2} s", t0.elapsed().as_secs_f64());
        return;
    }
    let rep = run_full_suite(&seeds).unwrap_or_else(|e| {
        eprintln!("[wrela-bench ERROR] {e}");
        process::exit(1);
    });

    println!("=== WRELA-NEXT-NEXT FULL BENCHMARK & CAUSAL ABLATION SUITE (seeds={:?}) ===", rep.seeds);
    println!("\n--- Stage 1: Embodied 3D Landing Prediction (16x12 Raycast Eyes Only, Zero Oracle) ---");
    println!("{:<52} | {:>8} | {:>10} | {:>9} | {:>9}", "Model", "Bits/El", "RMSE (m)", "Avg Ticks", "Train ms");
    println!("{}", "-".repeat(100));
    for r in &rep.stage1 {
        println!(
            "{:<52} | {:>8.4} | {:>10.4} | {:>9.2} | {:>9.1}",
            r.model_name, r.bits_per_elem, r.test_rmse_m, r.avg_ticks, r.train_ms
        );
    }

    println!("\n--- Stage 2-3: 1-Shot Irreversible 3D Launch + Nested Inner `.Wrela` Sim Calibration ---");
    println!("{:<52} | {:>9} | {:>10} | {:>11} | {:>11}", "Regime", "Hit Rate%", "Mean Err m", "Inner ms", "Inner Fuel");
    println!("{}", "-".repeat(104));
    for r in &rep.stage23 {
        println!(
            "{:<52} | {:>8.1}% | {:>10.4} | {:>11.2} | {:>11}",
            r.regime, r.goal_hit_rate_pct, r.mean_err_m, r.avg_inner_compile_ms, r.avg_inner_fuel
        );
    }

    println!("\n--- Aleatoric Noise vs. Epistemic Model Error Diagnostic Slice ---");
    println!("{:<54} | {:>9} | {:>9} | {:>10} | {:>8} | {:>8}", "Condition", "WindEst", "EpistRMS", "EditSim %", "Hit %", "Err (m)");
    println!("{}", "-".repeat(114));
    for r in &rep.aleatoric_vs_epistemic {
        println!(
            "{:<54} | {:>9.3} | {:>9.3} | {:>9.1}% | {:>7.1}% | {:>8.4}",
            r.condition, r.mean_signed_bias_m, r.rms_residual_m, r.triggered_sim_edit_pct, r.post_decision_hit_pct, r.post_decision_err_m
        );
    }

    println!("\n--- Stage 4: Metacognition ('Pulling Back the Curtain') on Self-Perturbation Tasks ---");
    println!("{:<50} | {:<9} | {:>8} | {:>10} | {:>9} | {:>10}", "Model", "Curtain", "Hit %", "Mean Err m", "Avg Ticks", "Budget OK%");
    println!("{}", "-".repeat(110));
    for r in &rep.stage4 {
        println!(
            "{:<50} | {:<9} | {:>7.1}% | {:>10.4} | {:>9.2} | {:>9.1}%",
            r.model_name, r.curtain_mode, r.goal_hit_rate_pct, r.mean_err_m, r.avg_ticks, r.budget_compliance_pct
        );
    }

    let ep = &rep.export_parity;
    println!("\n--- Milestone 4B: Frozen Integer `.Wrela` Policy Export & Bit-Exact Parity ---");
    println!(
        "  mode={} | wasm={} bytes ({} insns) | audit_0FP_0DIV_0IMP={} | samples={} | max_abs_lsb_diff={} | tick_matches={}/{} | compile={:.2} ms",
        ep.quant_mode,
        ep.wasm_bytes,
        ep.wasm_insns,
        ep.audit_compliant,
        ep.samples_checked,
        ep.max_abs_lsb_diff,
        ep.tick_matches,
        ep.samples_checked,
        ep.compile_ms
    );

    let engine = WrelaEngine::new().unwrap_or_else(|e| {
        eprintln!("[wrela-bench ERROR] {e}");
        process::exit(1);
    });
    let rrep = run_asymmetric_risk_benchmark(&engine, &seeds).unwrap_or_else(|e| {
        eprintln!("[wrela-bench ERROR] {e}");
        process::exit(1);
    });
    print_risk_report(&rrep);

    println!("\nTotal suite wall time: {:.2} s", t0.elapsed().as_secs_f64());
    if args.iter().any(|a| a == "--json") {
        println!("\nJSON_REPORT:\n{}", serde_json::to_string_pretty(&rep).unwrap());
    }
}
