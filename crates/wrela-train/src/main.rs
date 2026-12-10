use std::process;
use std::time::Instant;

use wrela_runtime::WrelaEngine;
use wrela_train::benchmarks::run_full_suite;
use wrela_train::closed_loop_bench::run_milestone8_benchmark;
use wrela_train::embodied_bench::run_embodied_drone_benchmark;
use wrela_train::llvm_bench::run_llvm_head_to_head;
use wrela_train::milestone10_bench::run_milestone10_suite;
use wrela_train::milestone11_bench::run_milestone11_suite;
use wrela_train::milestone12_bench::run_milestone12_suite;
use wrela_train::milestone9_bench::run_milestone9_suite;
use wrela_train::phase2_scale_bench::run_phase2a_suite;
use wrela_train::phase2b_grpo_bench::run_phase2b_suite;
use wrela_train::phase3a_wrelaverse_bench::run_phase3a_suite;
use wrela_train::phase3b_coevolution_bench::run_phase3b_suite;
use wrela_train::phase3c_colab_bridge::{
    export_phase3c_c1_dataset, export_phase3c_codebook, run_wrelaverse_daemon,
    verify_and_render_phase3c,
};
use wrela_train::remediated_suite::{run_remediated_suite, RemediatedSuiteReport};
use wrela_train::risk_bench::run_asymmetric_risk_benchmark;
use wrela_train::scaling_bench::run_width_scaling_benchmark;
use wrela_train::sensory_a_bench::run_milestone6_benchmark;
use wrela_train::sensory_b_bench::run_milestone7_benchmark;
use wrela_train::storyboard::render_m8_storyboard_and_viewer;
use wrela_train::structural_bench::run_structural_equation_benchmark;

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

fn print_structural_report(rep: &wrela_train::structural_bench::StructuralBenchReport) {
    println!("\n--- Run 66 Item 1: Structural Inner-Sim Editing (Equation Discovery, Zero Oracle) ---");
    println!(
        "{:<54} | {:>7} | {:>6} | {:>6} | {:>6} | {:>6} | {:>6} | {:>6} | {:>8}",
        "Regime", "LawAcc%", "Hit %", "Err m", "Lin%", "Quad%", "Attr%", "Shr%", "Comp ms"
    );
    println!("{}", "-".repeat(134));
    for r in &rep.rows {
        println!(
            "{:<54} | {:>6.1}% | {:>5.1}% | {:>6.3} | {:>5.1}% | {:>5.1}% | {:>5.1}% | {:>5.1}% | {:>8.2}",
            r.regime,
            r.law_acc_pct,
            r.overall_hit_pct,
            r.mean_err_m,
            r.per_law_hit_pct[0],
            r.per_law_hit_pct[1],
            r.per_law_hit_pct[2],
            r.per_law_hit_pct[3],
            r.avg_compile_ms
        );
    }
}

fn print_scaling_report(rep: &wrela_train::scaling_bench::ScalingBenchReport) {
    println!("\n--- Run 66 Item 2: Hidden-Width Scaling Curve (H = 32 -> 64 -> 128 -> 256, rayon) ---");
    println!(
        "{:>4} | {:<30} | {:>7} | {:>8} | {:>9} | {:>9} | {:>7} | {:>7} | {:>8}",
        "H", "Model", "Bits/El", "Params", "Wt Bytes", "PhysRMSE", "Hit %", "Err m", "Train ms"
    );
    println!("{}", "-".repeat(112));
    for r in &rep.scaling_rows {
        println!(
            "{:>4} | {:<30} | {:>7.4} | {:>8} | {:>9} | {:>9.4} | {:>6.1}% | {:>7.3} | {:>8.1}",
            r.hidden_dim,
            r.model_name,
            r.bits_per_elem,
            r.params,
            r.compressed_weight_bytes,
            r.test_phys_rmse,
            r.goal_hit_rate_pct,
            r.mean_err_m,
            r.train_ms
        );
    }
    println!("\n--- Table-Driven WASM SIMD128 Frozen `.Wrela` Policy Export (0-Mul Bit-Packed) ---");
    println!(
        "{:>4} | {:<20} | {:>9} | {:>7} | {:>9} | {:>8} | {:>5} | {:>6} | {:>7}",
        "H", "Quant Mode", "Code B", "Insns", "Table B", "Comp ms", "Audit", "MaxLSB", "Ticks"
    );
    println!("{}", "-".repeat(96));
    for e in &rep.simd_exports {
        println!(
            "{:>4} | {:<20} | {:>9} | {:>7} | {:>9} | {:>8.2} | {:>5} | {:>6} | {:>3}/{:<3}",
            e.hidden_dim,
            e.quant_mode,
            e.wasm_code_bytes,
            e.wasm_insns,
            e.table_bytes,
            e.compile_ms,
            e.audit_ok,
            e.max_abs_lsb_diff,
            e.tick_matches,
            e.samples_checked
        );
    }
}

fn print_llvm_report(rep: &wrela_train::llvm_bench::LlvmBenchReport) {
    println!(
        "\n--- Run 66 Item 3: Head-to-Head `wrelac -O2` vs. `{}` (`-C opt-level=3 +simd128`) ---",
        rep.rustc_version
    );
    println!(
        "{:<44} | {:>5} | {:>9} | {:>9} | {:>8} | {:>8} | {:>10} | {:>10} | {:>7}",
        "Workload", "Exact", "Wrela ms", "LLVM ms", "Wrela B", "LLVM B", "Wrela us", "LLVM us", "W/LLVM"
    );
    println!("{}", "-".repeat(134));
    for r in &rep.rows {
        println!(
            "{:<44} | {:>5} | {:>9.2} | {:>9.2} | {:>8} | {:>8} | {:>10.2} | {:>10.2} | {:>6.2}x",
            r.workload,
            r.bit_exact,
            r.wrelac_compile_ms,
            r.llvm_compile_ms,
            r.wrelac_bytes,
            r.llvm_bytes,
            r.wrelac_us_per_call,
            r.llvm_us_per_call,
            r.wrelac_over_llvm_ratio
        );
    }
}

fn print_embodied_report(rep: &wrela_train::embodied_bench::EmbodiedBenchReport) {
    println!("\n--- Milestone 5: Genuine Physical Embodiment (Stylus-Drone + 3D Collision Keypad + Physical Throw) ---");
    println!(
        "{:<46} | {:<9} | {:>7} | {:>6} | {:>8} | {:>6} | {:>7} | {:>7} | {:>7}",
        "Model", "Curtain", "KeyAcc%", "BKSP/e", "CompOK%", "Grab%", "Hit %", "Err m", "Comp ms"
    );
    println!("{}", "-".repeat(126));
    for r in &rep.rows {
        println!(
            "{:<46} | {:<9} | {:>6.1}% | {:>6.2} | {:>7.1}% | {:>5.1}% | {:>6.1}% | {:>7.3} | {:>7.2}",
            r.model_name,
            r.curtain_mode,
            r.first_try_key_acc_pct,
            r.avg_bksp_repairs,
            r.compile_ok_pct,
            r.ball_grab_pct,
            r.physical_throw_hit_pct,
            r.mean_err_m,
            r.avg_compile_ms
        );
    }
}

fn print_milestone6_report(rep: &wrela_train::sensory_a_bench::Milestone6Report) {
    println!("\n--- Milestone 6A: Hidden Mass + Contact-Taste Identification under -2 Risk (Vision-Blind) ---");
    println!(
        "{:<46} | {:<9} | {:>8} | {:>8} | {:>8} | {:>8} | {:>8}",
        "Model", "Touch+Tst", "ChemAcc%", "MassMAE", "HazRej%", "SafeHit%", "NetUtil"
    );
    println!("{}", "-".repeat(110));
    for r in &rep.task6a {
        println!(
            "{:<46} | {:<9} | {:>7.1}% | {:>8.3} | {:>7.1}% | {:>7.1}% | {:>+8.3}",
            r.model_name,
            r.sense_mode,
            r.chem_acc_pct,
            r.mass_mae,
            r.haz_reject_pct,
            r.safe_hit_pct,
            r.net_utility
        );
    }

    println!("\n--- Milestone 6B: Occluded Fire Avoidance + Thermal Updraft Inner-Sim Modeling ---");
    println!(
        "{:<46} | {:<9} | {:>9} | {:>8} | {:>8} | {:>8}",
        "Model", "Thermal", "BurnFree%", "GoalHit%", "Err (m)", "NetUtil"
    );
    println!("{}", "-".repeat(102));
    for r in &rep.task6b {
        println!(
            "{:<46} | {:<9} | {:>8.1}% | {:>7.1}% | {:>8.3} | {:>+8.3}",
            r.model_name,
            r.sense_mode,
            r.burn_free_pct,
            r.goal_hit_pct,
            r.mean_err_m,
            r.net_utility
        );
    }
}

fn print_milestone7_report(rep: &wrela_train::sensory_b_bench::Milestone7Report) {
    println!("\n--- Milestone 7A: Occluded Bounce Acoustics + World Bit-Flux (Vision-Blind) ---");
    println!(
        "{:<46} | {:<9} | {:>9} | {:>9} | {:>9}",
        "Model", "Aud+Flux", "LocMAE m", "RestMAE", "MotAcc%"
    );
    println!("{}", "-".repeat(94));
    for r in &rep.task7a {
        println!(
            "{:<46} | {:<9} | {:>9.3} | {:>9.3} | {:>8.1}%",
            r.model_name, r.sense_mode, r.loc_mae_m, r.rest_mae, r.motion_acc_pct
        );
    }

    println!("\n--- Milestone 7B: Pitch-Dark / Smoke Room 360 Echo Ring + Stereo Smell Plume ---");
    println!(
        "{:<46} | {:<9} | {:>9} | {:>9} | {:>9}",
        "Model", "Echo+Sml", "NavClr%", "WindAcc%", "OdorMAE m"
    );
    println!("{}", "-".repeat(94));
    for r in &rep.task7b {
        println!(
            "{:<46} | {:<9} | {:>8.1}% | {:>8.1}% | {:>9.3}",
            r.model_name, r.sense_mode, r.nav_clear_pct, r.wind_dir_acc_pct, r.odor_mae_m
        );
    }

    println!("\n--- Milestone 7C: Active Local Vector-Field Mapping -> Structural `.Wrela` Synthesis ---");
    println!(
        "{:<46} | {:<9} | {:>9} | {:>9} | {:>9}",
        "Model", "Field", "LawAcc%", "GoalHit%", "Err (m)"
    );
    println!("{}", "-".repeat(94));
    for r in &rep.task7c {
        println!(
            "{:<46} | {:<9} | {:>8.1}% | {:>8.1}% | {:>9.3}",
            r.model_name, r.sense_mode, r.law_acc_pct, r.goal_hit_pct, r.mean_err_m
        );
    }

    println!("\n--- Milestone 7D: Compute / Fuel-Budget Metacognition under -2 Risk ---");
    println!(
        "{:<46} | {:<9} | {:>9} | {:>9} | {:>9} | {:>9}",
        "Model", "Compute", "DeadOK%", "GoalHit%", "Abst%", "NetUtil"
    );
    println!("{}", "-".repeat(106));
    for r in &rep.task7d {
        println!(
            "{:<46} | {:<9} | {:>8.1}% | {:>8.1}% | {:>8.1}% | {:>+9.3}",
            r.model_name, r.sense_mode, r.deadline_ok_pct, r.hit_pct, r.abstain_pct, r.net_utility
        );
    }

    let ex = &rep.frozen_export;
    println!("\n--- Milestone 7 Frozen Multi-Modal 1.58-bit Ternary `.Wrela` Policy Export ---");
    println!(
        "  wasm={} B | table={} B | compile={:.2} ms | audit_0FP_0DIV_0IMP={} | max_abs_lsb_diff={} | samples={}",
        ex.wasm_bytes, ex.table_bytes, ex.compile_ms, ex.audit_ok, ex.max_abs_lsb_diff, ex.samples_checked
    );
}

fn print_milestone8_report(rep: &wrela_train::closed_loop_bench::Milestone8Report) {
    println!("\n--- Milestone 8A: Live Mid-Flight Fire Avoidance (Zero PD / Zero Waypoints / Zero Global Pos) ---");
    println!(
        "{:<54} | {:>9} | {:>9} | {:>8} | {:>7} | {:>7} | {:>8}",
        "Controller", "BurnFree%", "TransBF%", "CompOK%", "Grab%", "Hit %", "Err (m)"
    );
    println!("{}", "-".repeat(120));
    for r in &rep.test8a {
        let tbf = match r.transit_burn_free_pct {
            Some(v) => format!("{:>8.1}%", v),
            None => format!("{:>9}", "N/A"),
        };
        println!(
            "{:<54} | {:>8.1}% | {} | {:>7.1}% | {:>6.1}% | {:>6.1}% | {:>8.3}",
            r.controller, r.burn_free_pct, tbf, r.compile_ok_pct, r.ball_grab_pct, r.goal_hit_pct, r.mean_err_m
        );
    }

    println!("\n--- Milestone 8B: Mid-Episode Sudden Stylus Bend Recovery (Injected Mid-Poke After Key 2) ---");
    println!(
        "{:<54} | {:>8} | {:>7} | {:>7} | {:>7} | {:>8}",
        "Controller", "CompOK%", "BKSP/e", "Grab%", "Hit %", "Err (m)"
    );
    println!("{}", "-".repeat(106));
    for r in &rep.test8b {
        println!(
            "{:<54} | {:>7.1}% | {:>7.2} | {:>6.1}% | {:>6.1}% | {:>8.3}",
            r.controller, r.compile_ok_pct, r.avg_bksp_repairs, r.ball_grab_pct, r.goal_hit_pct, r.mean_err_m
        );
    }

    let c = &rep.test8c;
    println!("\n--- Milestone 8C: Full Pure-WASM 3-Skill Closed-Loop Stack (world3d.wasm + skill_{{type,grab,throw}}.wasm + wrelac) ---");
    println!(
        "  skill wasm bytes={:?} (total {} B) | tables={:?} | compile={:.2} ms | all_audit_0FP_0DIV_0IMP={} | max_abs_lsb_diff={} (over {} live ticks)",
        c.skill_wasm_bytes,
        c.skill_wasm_bytes.iter().sum::<usize>(),
        c.skill_table_bytes,
        c.total_compile_ms,
        c.all_audit_0fp_0div_0imp,
        c.max_abs_lsb_diff,
        c.wasm_ticks_checked
    );
    println!(
        "  live episodes: compiled={}/{} | burn_free={}/{} | grabbed={}/{} | goal_hit={}/{} | full_loop={:.0} ticks/s | skill_wasm_only={:.0} ticks/s (1 core)",
        c.wasm_episodes_compiled,
        c.wasm_episodes_total,
        c.wasm_episodes_burn_free,
        c.wasm_episodes_total,
        c.wasm_episodes_grabbed,
        c.wasm_episodes_total,
        c.wasm_episodes_hit,
        c.wasm_episodes_total,
        c.full_loop_ticks_per_sec,
        c.skill_wasm_ticks_per_sec
    );
}

fn print_milestone9_report(rep: &wrela_train::milestone9_bench::Milestone9Report) {
    println!("\n=== MILESTONE 9: UNIFIED CAUSAL OPTICS + 360-DEG RANGE+DOPPLER LIDAR + LEARNED PATCH-CONV ({} SEEDS) ===", rep.seeds);

    println!("\n--- Task 9A: Unified Fire Light & Hard-Shadow Triangulation (Dark Room amb=0, 48x32 Raw PatchConv, 0 Ball Px) ---");
    println!(
        "{:<22} | {:<18} | {:>8} | {:>7} | {:>7} | {:>7} | {:>8} | {:>8}",
        "Model", "Condition", "PosMAE m", "X MAE", "Y MAE", "Z MAE", "<25cm %", "BallPx%"
    );
    println!("{}", "-".repeat(102));
    for r in &rep.task9a {
        println!(
            "{:<22} | {:<18} | {:>8.3} | {:>7.3} | {:>7.3} | {:>7.3} | {:>7.1}% | {:>7.2}%",
            r.model_name, r.condition, r.pos_mae_m, r.x_mae_m, r.y_mae_m, r.z_mae_m, r.within_25cm_pct, r.direct_ball_px_pct
        );
    }

    println!("\n--- Task 9B: Physical 1-Bounce Wall Mirror (Gallup Self-Bend + Corner Periscope, Curtain=OFF, 48x32 Raw PatchConv) ---");
    println!(
        "{:<22} | {:<18} | {:>10} | {:>12} | {:>9} | {:>8}",
        "Model", "Condition", "BendMAE cm", "BallMAE cm", "CompHit%", "DirBall%"
    );
    println!("{}", "-".repeat(94));
    for r in &rep.task9b {
        println!(
            "{:<22} | {:<18} | {:>10.2} | {:>12.2} | {:>8.1}% | {:>7.2}%",
            r.model_name, r.condition, r.bend_mae_cm, r.corner_ball_mae_cm, r.comp_hit_pct, r.direct_ball_px_pct
        );
    }

    println!("\n--- Task 9C: 128-ray 360-deg Range+Doppler Lidar vs Standard 16x12 Eye (1-Frame, Raw Learned PatchConv Only) ---");
    println!(
        "{:<22} | {:<20} | {:>10} | {:>10} | {:>11} | {:>9}",
        "Model", "Modality", "DirMAE deg", "VelMAE m/s", "Fut0.5s m", "Hit<60cm%"
    );
    println!("{}", "-".repeat(96));
    for r in &rep.task9c {
        println!(
            "{:<22} | {:<20} | {:>10.2} | {:>10.3} | {:>11.3} | {:>8.1}%",
            r.model_name, r.modality, r.dir_mae_deg, r.vel_mae_ms, r.fut_05s_mae_m, r.hit_60cm_pct
        );
    }

    let w = &rep.task9c_wasm;
    println!("\n--- Task 9C Pure SIMD128 `.Wrela` WASM Export (1.58-bit Ternary 32x4 Range+Doppler Lidar PatchConv + Recurrent) ---");
    println!(
        "  wasm={} B | tables={} B | compile={:.2} ms | audit_0FP_0DIV_0IMP={} | frames={} | max_abs_lsb_diff={}",
        w.wasm_bytes, w.table_bytes, w.compile_ms, w.audit_0fp_0div_0imp, w.verified_frames, w.max_abs_lsb_diff
    );
    println!(
        "  live WASM parity: DirMAE={:.2} deg | VelMAE={:.3} m/s | Fut0.5s={:.3} m | Hit<60cm={:.1}% | 1-core={:.0} frames/s",
        w.dir_mae_deg, w.vel_mae_ms, w.fut_05s_mae_m, w.hit_60cm_pct, w.infer_ticks_per_sec
    );
    println!("  visual verification stills saved to: renders/m9_optics/01_fire_hard_shadow.png, 02_physical_wall_mirror.png, 03_360-deg lidar_fmcw_360.png");
}

fn print_milestone10_report(rep: &wrela_train::milestone10_bench::Milestone10Report) {
    println!("\n=== MILESTONE 10: DUAL EXTERNAL WORKING MEMORY (READABLE 3D MONITOR + WALL WHITEBOARD, {} SEEDS) ===", rep.seeds);

    println!("\n--- Task 10A: Readable 5x7 3D Computer Monitor (Rule-Reversal + wrelac Diag, Raw 48x32 PatchConv, Jittered) ---");
    println!(
        "{:<22} | {:<18} | {:>8} | {:>8} | {:>9} | {:>9} | {:>8} | {:>10}",
        "Model", "Condition", "RuleAcc%", "DiagAcc%", "SafeThr%", "HazRej%", "NetUtil", "FlipObey%"
    );
    println!("{}", "-".repeat(110));
    for r in &rep.task10a {
        println!(
            "{:<22} | {:<18} | {:>7.1}% | {:>7.1}% | {:>8.1}% | {:>8.1}% | {:>+8.3} | {:>9.1}%",
            r.model_name, r.condition, r.rule_acc_pct, r.diag_acc_pct, r.safe_throw_pct, r.haz_reject_pct, r.net_utility, r.flip_follow_pct
        );
    }

    println!("\n--- Task 10B: Physical 16x16 Wall Whiteboard External Memory Under Hard Amnesia Wipe (h = 0, Raw 48x32 PatchConv) ---");
    println!(
        "{:<22} | {:<18} | {:>10} | {:>9} | {:>9} | {:>10}",
        "Model", "Condition", "TgtMAE cm", "TgtCell%", "CorrAcc%", "BoardObey%"
    );
    println!("{}", "-".repeat(92));
    for r in &rep.task10b {
        println!(
            "{:<22} | {:<18} | {:>10.1} | {:>8.1}% | {:>8.1}% | {:>9.1}%",
            r.model_name, r.condition, r.tgt_mae_cm, r.tgt_cell_pct, r.corr_acc_pct, r.board_obey_pct
        );
    }

    let w = &rep.task10_wasm;
    println!("\n--- Task 10A Pure SIMD128 `.Wrela` WASM Export (1.58-bit Ternary 48x32 PatchConv Monitor Reader) ---");
    println!(
        "  wasm={} B | tables={} B | compile={:.2} ms | audit_0FP_0DIV_0IMP={} | frames={} | max_abs_lsb_diff={}",
        w.wasm_bytes, w.table_bytes, w.compile_ms, w.audit_0fp_0div_0imp, w.verified_frames, w.max_abs_lsb_diff
    );
    println!(
        "  live WASM parity: RuleAcc={:.1}% | DiagAcc={:.1}% | 1-core={:.0} frames/s",
        w.rule_acc_pct, w.diag_acc_pct, w.infer_frames_per_sec
    );
    println!("  visual verification stills saved to: renders/m10_memory/01_readable_3d_monitor.png, 02_wall_whiteboard_wipe.png");
}

fn print_milestone11_report(rep: &wrela_train::milestone11_bench::Milestone11Report) {
    println!("\n=== MILESTONE 11: HIGHER-FIDELITY MULTI-OBJECT WORLD + 16X4X16 DIFFUSION + SCIENTIFIC ABSTRACTION ({} SEEDS) ===", rep.seeds);

    println!("\n--- Task 11A: Multi-Body Billiards + Magnus Spin + Fuel-Budgeted Scientific Abstraction (+1 Hit / -2 Miss or Blowout / 0 Abstain) ---");
    println!(
        "{:<32} | {:>8} | {:>7} | {:>8} | {:>7} | {:>8} | {:>9}",
        "Strategy", "TierAcc%", "Hit %", "Blowout%", "Abst%", "NetUtil", "AvgFuel k"
    );
    println!("{}", "-".repeat(98));
    for r in &rep.task11a {
        println!(
            "{:<32} | {:>7.1}% | {:>6.1}% | {:>7.1}% | {:>6.1}% | {:>+8.3} | {:>9.1}",
            r.strategy, r.tier_acc_pct, r.hit_pct, r.fuel_blowout_pct, r.abstain_pct, r.net_utility, r.avg_fuel_k
        );
    }
    let w = &rep.task11a_wasm;
    println!(
        "  Task 11A Pure SIMD128 WASM (1.58-bit Ternary Selector): wasm={} B | tables={} B | compile={:.2} ms | audit={} | samples={} | max_lsb={} | TierAcc={:.1}% | 1-core={:.0} ticks/s",
        w.wasm_bytes, w.table_bytes, w.compile_ms, w.audit_0fp_0div_0imp, w.samples_checked, w.max_abs_lsb_diff, w.tier_acc_pct, w.infer_ticks_per_sec
    );

    println!("\n--- Task 11B: Pitch-Dark 3D Diffusion Navigation Around Solid Wall (`smoke_blind=true`, 16x4x16 Integer Grid) ---");
    println!(
        "{:<24} | {:<18} | {:>8} | {:>9} | {:>9}",
        "Model", "Condition", "GapAcc%", "NavClr%", "BurnFree%"
    );
    println!("{}", "-".repeat(82));
    for r in &rep.task11b {
        println!(
            "{:<24} | {:<18} | {:>7.1}% | {:>8.1}% | {:>8.1}%",
            r.model_name, r.condition, r.gap_acc_pct, r.nav_clear_pct, r.burn_free_pct
        );
    }

    println!("\n--- Task 11C: Physical Switch-and-Door Causal Logic Puzzles (A, A AND B, A OR B, A AND NOT B) ---");
    println!(
        "{:<24} | {:<20} | {:>8} | {:>9} | {:>9}",
        "Model", "Condition", "GateAcc%", "DoorOpen%", "GoalHit%"
    );
    println!("{}", "-".repeat(84));
    for r in &rep.task11c {
        println!(
            "{:<24} | {:<20} | {:>7.1}% | {:>8.1}% | {:>8.1}%",
            r.model_name, r.condition, r.gate_acc_pct, r.door_open_pct, r.goal_hit_pct
        );
    }
    println!("  visual verification stills saved to: renders/m11_rich_world/01_multibody_magnus_billiards.png, 02_diffusion_around_wall.png, 03_switches_and_door.png");
}

fn print_milestone12_report(rep: &wrela_train::milestone12_bench::Milestone12Report, n_seeds: usize) {
    println!(
        "\n=== MILESTONE 12 (CAPSTONE): COMPOSITIONAL .WRELA SYNTHESIS + ZERO-LABEL ONLINE GRPO + GROUNDED LOGIC ({n_seeds} SEEDS) ==="
    );
    println!("\n--- Task 12A: Zero-Shot Compositional .Wrela Physics Synthesis on 10 UNSEEN 3-Force Combinations (+1 Hit / -2 Miss or Fail / 0 Abstain) ---");
    println!(
        "{:<44} | {:>9} | {:>8} | {:>8} | {:>7} | {:>8}",
        "Method", "CompOK %", "SurpMAE", "Exact %", "Hit %", "NetUtil"
    );
    println!("{}", "-".repeat(98));
    for r in &rep.task12a_rows {
        println!(
            "{:<44} | {:>8.1}% | {:>7.3}m | {:>7.1}% | {:>6.1}% | {:>+8.3}",
            r.method,
            r.compile_audit_ok_pct,
            r.surprise_mae_m,
            r.exact_multiforce_pct,
            r.goal_hit_pct,
            r.net_utility
        );
    }
    let w = &rep.self_host_wasm;
    println!(
        "  Self-Hosting Pure SIMD128 WASM (1.58-bit Ternary GRPO Synthesizer): wasm={} B | tables={} B | compile={:.2} ms | audit={} | steps={} | max_lsb={} | SeqMatch={:.1}% | SynthCompOK={:.1}% | UnseenHit={:.1}% | 1-core={:.0} tokens/s",
        w.wasm_bytes,
        w.table_bytes,
        w.compile_ms,
        w.audit_0fp_0div_0imp,
        w.decode_steps_checked,
        w.max_abs_lsb_diff,
        w.exact_seq_match_pct,
        w.synth_compile_audit_pct,
        w.unseen_goal_hit_pct,
        w.tokens_per_sec_1core
    );

    println!("\n--- Task 12B: Zero-Shot Grounded 3-Switch {{A,B,C}} Boolean Logic Synthesis on 10 UNSEEN Formulas (Zero-Label GRPO ONLY, 6-of-8 Probed) ---");
    println!(
        "{:<24} | {:<18} | {:>9} | {:>8} | {:>9} | {:>8} | {:>9}",
        "Model", "Decode Mode", "CompOK %", "Obs6 %", "Unprb2 %", "TT8/8 %", "DoorSlv%"
    );
    println!("{}", "-".repeat(100));
    for r in &rep.task12b_rows {
        println!(
            "{:<24} | {:<18} | {:>8.1}% | {:>7.1}% | {:>8.1}% | {:>7.1}% | {:>8.1}%",
            r.model_name,
            r.decode_mode,
            r.compile_audit_ok_pct,
            r.obs_probe_fit_pct,
            r.unprobed_row_acc_pct,
            r.full_tt_exact_pct,
            r.phys_door_solve_pct
        );
    }
    println!(
        "  visual verification stills saved to: {}",
        rep.visual_paths.join(", ")
    );
}

fn print_phase2a_report(rep: &wrela_train::phase2_scale_bench::Phase2AReport) {
    println!("\n=== PHASE 2A: APPLE M4 AMX SCALING LAWS (TINY ~120K -> MEDIUM ~1.85M -> LARGE ~10.56M) ===");
    println!(
        "  Hardware: {} | Sustained SGEMM: {:.2} TFLOPS ({:.0} GFLOPS) | 10M W(F4) Quant: {:.2} ms | 10M Ternary Quant: {:.2} ms",
        rep.hw.backend,
        rep.hw.sgemm_gflops / 1000.0,
        rep.hw.sgemm_gflops,
        rep.hw.wf4_10m_quant_ms,
        rep.hw.ternary_10m_quant_ms
    );

    println!("\n--- Task U1: Single Unified Multi-Modal Generalist Brain (Joint Across 6 Hard Modalities Simultaneously) ---");
    println!(
        "{:<8} | {:<20} | {:>10} | {:>7} | {:>6} | {:>7} | {:>7} | {:>7} | {:>7} | {:>7} | {:>7} | {:>7} | {:>7} | {:>6}",
        "Tier", "Model Type", "Params", "Tot MB", "BkbMB", "Shdw%", "Mirr%", "FMCW%", "Mon%", "WB%", "DifAb%", "UNIF%", "Lat ms", "Trn s"
    );
    println!("{}", "-".repeat(142));
    for r in &rep.task_u1 {
        println!(
            "{:<8} | {:<20} | {:>10} | {:>7.2} | {:>6.2} | {:>6.1}% | {:>6.1}% | {:>6.1}% | {:>6.1}% | {:>6.1}% | {:>6.1}% | {:>6.1}% | {:>7.2} | {:>6.1}",
            r.tier.short_name(),
            r.model_type,
            r.total_params,
            r.compressed_mb,
            r.backbone_mb,
            r.shadow_pct,
            r.mirror_pct,
            r.fmcw_pct,
            r.monitor_pct,
            r.wb_pct,
            r.diff_abs_pct,
            r.composite_score,
            r.infer_ms_per_frame,
            r.train_sec
        );
    }

    println!("\n--- Task U4: Monolithic (NON-Modular!) 32 Hz Closed-Loop Embodied Control Scaling (M8 Test 8A + Test 8B) ---");
    println!(
        "{:<8} | {:<20} | {:>10} | {:>7} | {:>7} | {:>8} | {:>7} | {:>7} | {:>9} | {:>6}",
        "Tier", "Model Type", "Params", "Tot MB", "CompOK%", "BurnFr%", "Grab %", "Hit %", "BendCmp%", "Trn s"
    );
    println!("{}", "-".repeat(108));
    for r in &rep.task_u4 {
        println!(
            "{:<8} | {:<20} | {:>10} | {:>7.2} | {:>6.1}% | {:>7.1}% | {:>6.1}% | {:>6.1}% | {:>8.1}% | {:>6.1}",
            r.tier.short_name(),
            r.model_type,
            r.total_params,
            r.compressed_mb,
            r.comp_ok_pct,
            r.burn_free_pct,
            r.grab_pct,
            r.goal_hit_pct,
            r.bend_comp_ok_pct,
            r.train_sec
        );
    }
    println!("  scaling law dashboard saved to: {}", rep.dashboard_png);
}

fn print_phase2b_report(rep: &wrela_train::phase2b_grpo_bench::Phase2BReport) {
    println!("\n=== PHASE 2B: SCALED ZERO-LABEL ONLINE GRPO (TINY ~120K -> MEDIUM ~1.85M -> LARGE ~10.5M) ===");

    println!("\n--- Task U2: Unseen 3-Switch {{A, B, C}} Boolean Logic (Zero-Label GRPO ONLY, 6-of-8 Probed, M12B H=64 Ref=18.3% TT8) ---");
    println!(
        "{:<8} | {:<20} | {:>10} | {:>7} | {:>7} | {:>7} | {:>7} | {:>7} | {:>7} | {:>7} | {:>8} | {:>6}",
        "Tier", "Model Type", "Params", "Tot MB", "GrdC%", "Grd8/8", "SV64C%", "Obs6%", "Unp2%", "SV8/8%", "DoorSlv%", "Trn s"
    );
    println!("{}", "-".repeat(126));
    for r in &rep.task_u2 {
        println!(
            "{:<8} | {:<20} | {:>10} | {:>7.2} | {:>6.1}% | {:>6.1}% | {:>6.1}% | {:>6.1}% | {:>6.1}% | {:>6.1}% | {:>7.1}% | {:>6.1}",
            r.tier.short_name(),
            r.model_type,
            r.total_params,
            r.compressed_mb,
            r.greedy_comp_ok_pct,
            r.greedy_tt8_pct,
            r.sv_comp_ok_pct,
            r.sv_obs6_pct,
            r.sv_unprb2_pct,
            r.sv_tt8_pct,
            r.sv_door_solve_pct,
            r.train_sec
        );
    }

    println!("\n--- Task U3: Harder Zero-Shot Compositional .Wrela Physics Synthesis on 12 UNSEEN 3- & 4-Force Worlds (Zero-Label GRPO) ---");
    let b = rep.task_u3_baseline;
    println!(
        "  Fixed Single-Law Template Baseline: CompOK={:.1}% | SurpMAE={:.3}m | Exact={:.1}% | Hit={:.1}% | NetUtil={:+.3}",
        b.0, b.1, b.2, b.3, b.4
    );
    println!(
        "{:<8} | {:<20} | {:>10} | {:>7} | {:>7} | {:>7} | {:>7} | {:>8} | {:>7} | {:>7} | {:>8} | {:>6}",
        "Tier", "Model Type", "Params", "Tot MB", "GrdEx%", "GrdHit%", "CompOK%", "SurpMAE", "SV16Ex%", "SVHit%", "NetUtil", "Trn s"
    );
    println!("{}", "-".repeat(126));
    for r in &rep.task_u3 {
        println!(
            "{:<8} | {:<20} | {:>10} | {:>7.2} | {:>6.1}% | {:>6.1}% | {:>6.1}% | {:>7.3}m | {:>6.1}% | {:>6.1}% | {:>+8.3} | {:>6.1}",
            r.tier.short_name(),
            r.model_type,
            r.total_params,
            r.compressed_mb,
            r.greedy_exact_pct,
            r.greedy_hit_pct,
            r.comp_ok_pct,
            r.surprise_mae_m,
            r.exact_pct,
            r.goal_hit_pct,
            r.net_utility,
            r.train_sec
        );
    }
    println!("  Phase 2B scaling & Pareto dashboard saved to: {}", rep.dashboard_png);
}

fn print_phase3a_report(rep: &wrela_train::phase3a_wrelaverse_bench::Phase3AReport) {
    println!("\n=== PHASE 3A: WRELAVERSE OPEN-ENDED COMPOSITIONAL PHYSICS COMPILER ({} UNIVERSES) ===", rep.num_universes);
    println!(
        "  Audit Pass (0 FP / 0 DIV / 0 imports): {:.1}% | Structurally Solvable: {:.1}%",
        rep.audit_pass_pct, rep.solvable_pct
    );
    println!(
        "  Compile Latency: median={:.2} ms | P95={:.2} ms | WASM Size: median={} B (max {} B, median {} insns)",
        rep.median_compile_ms, rep.p95_compile_ms, rep.median_wasm_bytes, rep.max_wasm_bytes, rep.median_wasm_insns
    );
    println!(
        "  Pure-WASM Physics Throughput (Unmetered Wasmtime): 1-core={:.0} ticks/s | {}-core={:.0} ticks/s",
        rep.ticks_per_sec_1core, rep.num_threads, rep.ticks_per_sec_multicore
    );
    let c = &rep.coverage;
    println!("  Causal-Feature Coverage across {} procedural universes:", rep.num_universes);
    println!(
        "    3-Room={:.1}% | Fire={:.1}% | Water/Ice={:.1}% | Glass={:.1}% | MagCharge={:.1}% | Mirror={:.1}% | Curtain={:.1}%",
        c.pct_3room, c.pct_fire, c.pct_water_ice, c.pct_glass_barrier, c.pct_charge_pair, c.pct_mirror, c.pct_curtain
    );
    println!(
        "    WiredDoor={:.1}% | Heater/Lamp={:.1}% | Mid-Ep Fault={:.1}% | Morphs(Quad={}, Cargo={}, Micro={}, Rover={})",
        c.pct_wired_door, c.pct_heater_or_lamp, c.pct_fault_active,
        c.morph_counts[0], c.morph_counts[1], c.morph_counts[2], c.morph_counts[3]
    );
    println!("  4-Panel WrelaVerse visual showcase saved to: {}", rep.showcase_png);
}

fn print_phase3b_report(rep: &wrela_train::phase3b_coevolution_bench::Phase3BReport) {
    println!("\n=== PHASE 3B: UNIFIED MOE (PATCHCONV + TOP-2 OF 8) & ARCHITECT-VS-SCIENTIST CO-EVOLUTION ===");

    println!("\n--- Task 3B-1: PatchConv + top-2 of 8 Sparse MoE on Phase 2A's 6-Modality Task U1 (vs Dense Flat-Token FMCW 3.3-11.7%) ---");
    println!(
        "{:<22} | {:>9} | {:>9} | {:>6} | {:>6} | {:>6} | {:>6} | {:>6} | {:>6} | {:>6} | {:>6} | {:>5} | {:>6}",
        "Model Type", "TotParam", "ActParam", "TotMB", "Shdw%", "Mirr%", "FMCW%", "Mon%", "WB%", "Dif%", "UNIF%", "Exp/8", "ms/f"
    );
    println!("{}", "-".repeat(124));
    for r in &rep.task3b1 {
        println!(
            "{:<22} | {:>9} | {:>9} | {:>6.2} | {:>5.1}% | {:>5.1}% | {:>5.1}% | {:>5.1}% | {:>5.1}% | {:>5.1}% | {:>5.1}% | {:>3}/8 | {:>6.2}",
            r.model_type, r.total_params, r.active_params, r.compressed_mb,
            r.shadow_pct, r.mirror_pct, r.fmcw_pct, r.monitor_pct, r.wb_pct, r.diff_abs_pct,
            r.composite_score, r.active_experts_count, r.infer_ms
        );
    }

    println!("\n--- Task 3B-2A: Generational Co-Evolution Curve on 60 Unseen WrelaVerse Worlds (Zero Labels, Zero Oracle) ---");
    println!(
        "{:>5} | {:>11} | {:>11} | {:>11} | {:>9} | {:>8} | {:>8} | {:>9}",
        "Gen", "CoEvo Act%", "CoEvo Pas%", "Rand Act%", "Arch pSlv", "Regret", "Rules/W", "ArchAud%"
    );
    println!("{}", "-".repeat(88));
    for g in &rep.gen_curve {
        println!(
            "{:>5} | {:>10.1}% | {:>10.1}% | {:>10.1}% | {:>9.2} | {:>8.2} | {:>8.2} | {:>8.1}%",
            g.gen_idx, g.coevo_active_pct, g.coevo_passive_pct, g.random_active_pct,
            g.arch_mean_psolve, g.arch_mean_regret, g.arch_causal_rules_avg, g.arch_audit_pass_pct
        );
    }

    println!("\n--- Task 3B-2B: Generational Distillation -> ONE Unified Quantized Mind (Scientist + Architect) ---");
    println!(
        "{:<22} | {:>9} | {:>6} | {:>9} | {:>9} | {:>10} | {:>8} | {:>7} | {:>7}",
        "Model Type", "TotParam", "TotMB", "UnseenAct", "UnseenPas", "Gen1Retain", "ArchAud", "ArchSlv", "Novel%"
    );
    println!("{}", "-".repeat(106));
    for m in &rep.merged_brains {
        println!(
            "{:<22} | {:>9} | {:>6.2} | {:>8.1}% | {:>8.1}% | {:>9.1}% | {:>7.1}% | {:>6.1}% | {:>6.1}%",
            m.model_type, m.total_params, m.compressed_mb, m.unseen_active_solve_pct,
            m.unseen_passive_solve_pct, m.gen1_anchor_retain_pct, m.arch_gen_audit_pct,
            m.arch_gen_solvable_pct, m.arch_gen_novelty_pct
        );
    }

    let w = &rep.wasm_export;
    println!("\n--- Pure Integer `.Wrela` WASM `top-2 of 8` Ternary MoE Policy Router Export ---");
    println!(
        "  wasm={} B ({} insns) | compile={:.2} ms | audit_0FP_0DIV_0IMP={} | samples={} | max_abs_lsb_diff={} | top2_route_parity={:.1}% | 1-core={:.0} ticks/s",
        w.wasm_bytes, w.wasm_insns, w.compile_ms, w.audit_0fp_0div_0imp, w.samples_checked,
        w.max_abs_lsb_diff, w.top2_route_match_pct, w.ticks_per_sec_1core
    );
    println!("  Phase 3B 4-panel visual dashboard saved to: {}", rep.dashboard_png);
    println!("  Phase 3B 3D room playback filmstrip saved to: {}", rep.filmstrip_png);
}

fn print_remediated_report(rep: &RemediatedSuiteReport) {
    println!("\n=== EXP R3-1: De-Confounded Quantization x VecSD x Activation Factorial + Deployed Q16 WASM (200 test eps x 5 seeds, pure RGB+Depth+IR) ===");
    println!(
        "{:<34} | {:>6} | {:>6} | {:>15} | {:>15} | {:>5} | {:>7} | {:>7} | {:>7}",
        "Arm", "ValLR", "ValWD", "Float RMSE (m)", "WASM RMSE (m)", "Audit", "Disk B", "Eff b/e", "p(vsF+)"
    );
    println!("{}", "-".repeat(126));
    for r in &rep.exp1 {
        let wasm_s = match (r.wasm_rmse_mean, r.wasm_rmse_ci95) {
            (Some(m), Some(c)) => format!("{m:.4} +/- {c:.4}"),
            _ => "N/A (FP32)".to_string(),
        };
        println!(
            "{:<34} | {:>6.4} | {:>6.4} | {:>6.4} +/- {:<6.4} | {:>15} | {:>5} | {:>7} | {:>7.3} | {:>7.4}",
            r.arm_name,
            r.val_lr,
            r.val_wd,
            r.float_rmse_mean,
            r.float_rmse_ci95,
            wasm_s,
            if r.wasm_audit_ok { "PASS" } else { "FAIL" },
            r.serialized_bytes,
            r.eff_bpe_incl_scales,
            r.p_vs_fp32_matched
        );
    }

    println!(
        "\n=== EXP R3-2: Unconfounded Mismatched Inner-Sim (dt=1/16, uncalibrated mismatch={:.3}m) + Curtain/Gate/CoW Ablations (200 test eps x 5 seeds) ===",
        rep.model_mismatch_m
    );
    println!(
        "{:<56} | {:>16} | {:>16} | {:>10}",
        "Condition", "1-Shot Hit %", "Mean Err (m)", "McNemar p"
    );
    println!("{}", "-".repeat(108));
    for r in &rep.exp2 {
        println!(
            "{:<56} | {:>6.2}% +/- {:<5.2}% | {:>6.4} +/- {:<6.4} | {:>10.4}",
            r.condition, r.hit_pct_mean, r.hit_pct_ci95, r.err_m_mean, r.err_m_ci95, r.p_mcnemar_vs_ref
        );
    }

    println!("\n=== EXP R3-3: Strictly Matched Dense vs top-2/8 Sparse MoE on Remediated Task U1 (204 test eps seed 80999, 320 steps, 5 seeds) ===");
    println!(
        "{:<28} | {:<20} | {:>8} | {:>8} | {:>7} | {:>16} | {:>9}",
        "Architecture", "Quant Mode", "TotParam", "ActParam", "Disk MB", "Unified Score %", "p(MoE/Dn)"
    );
    println!("{}", "-".repeat(112));
    for r in &rep.exp3 {
        println!(
            "{:<28} | {:<20} | {:>8} | {:>8} | {:>7.3} | {:>6.2}% +/- {:<5.2}% | {:>9.4}",
            r.arch,
            r.quant_name,
            r.total_params,
            r.active_params,
            r.serialized_mb_incl_scales,
            r.unif_mean_pct,
            r.unif_ci95_pct,
            r.p_moe_vs_dense
        );
    }

    let b = &rep.exp4.baselines;
    println!("\n=== EXP R3-4: Non-Strawman Baselines + Unconfounded Atomic WrelaVerse (200 unseen worlds x 5 seeds) ===");
    println!(
        "  U2 Brute-Force (<=5 RPN): Exact8={:.1}% | PhysDoor={:.1}% | {:.1} evals/ep | {:.2} ms/ep",
        b.u2_bf_tt8_pct, b.u2_bf_door_pct, b.u2_bf_evals_per_ep, b.u2_bf_ms_per_ep
    );
    println!(
        "  U2 Trivial Observed-Positive-Row Rule: PhysDoor={:.1}% (0 synthesis, 0 training)",
        b.u2_trivial_obs_door_pct
    );
    println!(
        "  U3 Brute-Force (1-4 Force Combos): Exact={:.1}% | {:.1} evals/ep | {:.2} ms/ep",
        b.u3_bf_exact_pct, b.u3_bf_evals_per_ep, b.u3_bf_ms_per_ep
    );
    println!(
        "\n{:<48} | {:>16} | {:>12}",
        "Atomic-Action WrelaVerse Method", "Unseen200 Solve%", "McNemar p"
    );
    println!("{}", "-".repeat(84));
    for r in &rep.exp4.wrelaverse_rows {
        println!(
            "{:<48} | {:>6.2}% +/- {:<5.2}% | {:>12.4}",
            r.method, r.unseen200_mean_pct, r.unseen200_ci95_pct, r.p_mcnemar_vs_active
        );
    }
    println!(
        "  Held-Out Anchor Retention (40 unseen worlds NEVER in distillation): Pre={:.1}% -> Post={:.1}% (McNemar p={:.4})",
        rep.exp4.heldout_anchor_pre_pct, rep.exp4.heldout_anchor_post_pct, rep.exp4.heldout_anchor_p
    );
    println!("  3D Playback Filmstrip: {}", rep.exp4.filmstrip_path);
}

fn main() {
    let args: Vec<String> = std::env::args().collect();

    if args.iter().any(|a| a == "--remediated") {
        let engine = WrelaEngine::new().unwrap_or_else(|e| {
            eprintln!("[wrela-bench ERROR] {e}");
            process::exit(1);
        });
        let t0 = Instant::now();
        let rep = run_remediated_suite(&engine).unwrap_or_else(|e| {
            eprintln!("[wrela-bench ERROR] {e}");
            process::exit(1);
        });
        print_remediated_report(&rep);
        println!("\nWave R3 remediated suite total wall time: {:.2} s", t0.elapsed().as_secs_f64());
        return;
    }

    // Phase 3C Colab GPU Bridge subcommands (fast direct dispatch!)
    if let Some(pos) = args.iter().position(|a| a == "--export-phase3c-codebook") {
        let dir = args.get(pos + 1).map(String::as_str).unwrap_or("colab");
        if let Err(e) = export_phase3c_codebook(std::path::Path::new(dir)) {
            eprintln!("[wrela-bench ERROR] {e}");
            process::exit(1);
        }
        return;
    }
    if let Some(pos) = args.iter().position(|a| a == "--export-phase3c-c1") {
        let dir = args.get(pos + 1).map(String::as_str).unwrap_or("colab_data");
        let n_train: usize = args.get(pos + 2).and_then(|s| s.parse().ok()).unwrap_or(12_000);
        let n_test: usize = args.get(pos + 3).and_then(|s| s.parse().ok()).unwrap_or(1_200);
        let engine = WrelaEngine::new().unwrap_or_else(|e| {
            eprintln!("[wrela-bench ERROR] {e}");
            process::exit(1);
        });
        let meta = export_phase3c_c1_dataset(&engine, std::path::Path::new(dir), n_train, n_test)
            .unwrap_or_else(|e| {
                eprintln!("[wrela-bench ERROR] {e}");
                process::exit(1);
            });
        println!("{}", serde_json::to_string_pretty(&meta).unwrap());
        return;
    }
    if args.iter().any(|a| a == "--wrelaverse-daemon") {
        let engine = WrelaEngine::new().unwrap_or_else(|e| {
            eprintln!("[wrela-bench ERROR] {e}");
            process::exit(1);
        });
        if let Err(e) = run_wrelaverse_daemon(&engine) {
            eprintln!("[wrela-bench ERROR] {e}");
            process::exit(1);
        }
        return;
    }
    if let Some(pos) = args.iter().position(|a| a == "--render-phase3c") {
        let dir = args
            .get(pos + 1)
            .map(String::as_str)
            .unwrap_or("colab_runs/phase3c_100m");
        let engine = WrelaEngine::new().unwrap_or_else(|e| {
            eprintln!("[wrela-bench ERROR] {e}");
            process::exit(1);
        });
        if let Err(e) = verify_and_render_phase3c(&engine, std::path::Path::new(dir)) {
            eprintln!("[wrela-bench ERROR] {e}");
            process::exit(1);
        }
        return;
    }

    let risk_only = args.iter().any(|a| a == "--risk-only");
    let structural_only = args.iter().any(|a| a == "--structural");
    let scaling_only = args.iter().any(|a| a == "--scaling");
    let llvm_only = args.iter().any(|a| a == "--llvm");
    let embodied_only = args.iter().any(|a| a == "--embodied");
    let milestone6_only = args.iter().any(|a| a == "--milestone6");
    let milestone7_only = args.iter().any(|a| a == "--milestone7");
    let milestone8_only = args.iter().any(|a| a == "--milestone8");
    let milestone9_only = args.iter().any(|a| a == "--milestone9");
    let milestone10_only = args.iter().any(|a| a == "--milestone10");
    let milestone11_only = args.iter().any(|a| a == "--milestone11");
    let milestone12_only = args.iter().any(|a| a == "--milestone12");
    let phase2a_only = args.iter().any(|a| a == "--phase2a");
    let phase2b_only = args.iter().any(|a| a == "--phase2b");
    let phase3a_only = args.iter().any(|a| a == "--phase3a");
    let phase3b_only = args.iter().any(|a| a == "--phase3b");
    let render_stills = args.iter().any(|a| a == "--render-stills");
    let run66_all = args.iter().any(|a| a == "--run66");
    let n_seeds: usize = args
        .iter()
        .skip(1)
        .find_map(|s| s.parse().ok())
        .unwrap_or(3);
    let seeds: Vec<u64> = (0..n_seeds).map(|i| 101 + (i as u64) * 37).collect();

    let t0 = Instant::now();
    if risk_only || structural_only || scaling_only || llvm_only || embodied_only || milestone6_only || milestone7_only || milestone8_only || milestone9_only || milestone10_only || milestone11_only || milestone12_only || phase2a_only || phase2b_only || phase3a_only || phase3b_only || render_stills || run66_all {
        let engine = WrelaEngine::new().unwrap_or_else(|e| {
            eprintln!("[wrela-bench ERROR] {e}");
            process::exit(1);
        });
        if risk_only {
            let rrep = run_asymmetric_risk_benchmark(&engine, &seeds).unwrap_or_else(|e| {
                eprintln!("[wrela-bench ERROR] {e}");
                process::exit(1);
            });
            print_risk_report(&rrep);
        }
        if structural_only || run66_all {
            let srep = run_structural_equation_benchmark(&engine, &seeds).unwrap_or_else(|e| {
                eprintln!("[wrela-bench ERROR] {e}");
                process::exit(1);
            });
            print_structural_report(&srep);
        }
        if scaling_only || run66_all {
            let wrep = run_width_scaling_benchmark(&engine, &seeds).unwrap_or_else(|e| {
                eprintln!("[wrela-bench ERROR] {e}");
                process::exit(1);
            });
            print_scaling_report(&wrep);
        }
        if llvm_only || run66_all {
            let lrep = run_llvm_head_to_head().unwrap_or_else(|e| {
                eprintln!("[wrela-bench ERROR] {e}");
                process::exit(1);
            });
            print_llvm_report(&lrep);
        }
        if embodied_only {
            let erep = run_embodied_drone_benchmark(&engine, &seeds).unwrap_or_else(|e| {
                eprintln!("[wrela-bench ERROR] {e}");
                process::exit(1);
            });
            print_embodied_report(&erep);
        }
        if milestone6_only {
            let m6 = run_milestone6_benchmark(&engine, &seeds).unwrap_or_else(|e| {
                eprintln!("[wrela-bench ERROR] {e}");
                process::exit(1);
            });
            print_milestone6_report(&m6);
        }
        if milestone7_only {
            let m7 = run_milestone7_benchmark(&engine, &seeds).unwrap_or_else(|e| {
                eprintln!("[wrela-bench ERROR] {e}");
                process::exit(1);
            });
            print_milestone7_report(&m7);
        }
        if milestone8_only {
            let m8 = run_milestone8_benchmark(&engine, &seeds).unwrap_or_else(|e| {
                eprintln!("[wrela-bench ERROR] {e}");
                process::exit(1);
            });
            print_milestone8_report(&m8);
        }
        if milestone9_only {
            let m9 = run_milestone9_suite(n_seeds).unwrap_or_else(|e| {
                eprintln!("[wrela-bench ERROR] {e}");
                process::exit(1);
            });
            print_milestone9_report(&m9);
        }
        if milestone10_only {
            let m10 = run_milestone10_suite(n_seeds).unwrap_or_else(|e| {
                eprintln!("[wrela-bench ERROR] {e}");
                process::exit(1);
            });
            print_milestone10_report(&m10);
        }
        if milestone11_only {
            let m11 = run_milestone11_suite(n_seeds).unwrap_or_else(|e| {
                eprintln!("[wrela-bench ERROR] {e}");
                process::exit(1);
            });
            print_milestone11_report(&m11);
        }
        if milestone12_only {
            let m12 = run_milestone12_suite(&engine, n_seeds);
            print_milestone12_report(&m12, n_seeds);
        }
        if phase2a_only {
            let p2a = run_phase2a_suite(&engine).unwrap_or_else(|e| {
                eprintln!("[wrela-bench ERROR] {e}");
                process::exit(1);
            });
            print_phase2a_report(&p2a);
        }
        if phase2b_only {
            let p2b = run_phase2b_suite(&engine).unwrap_or_else(|e| {
                eprintln!("[wrela-bench ERROR] {e}");
                process::exit(1);
            });
            print_phase2b_report(&p2b);
        }
        if phase3a_only {
            let p3a = run_phase3a_suite(&engine).unwrap_or_else(|e| {
                eprintln!("[wrela-bench ERROR] {e}");
                process::exit(1);
            });
            print_phase3a_report(&p3a);
        }
        if phase3b_only {
            let p3b = run_phase3b_suite(&engine).unwrap_or_else(|e| {
                eprintln!("[wrela-bench ERROR] {e}");
                process::exit(1);
            });
            print_phase3b_report(&p3b);
        }
        if render_stills {
            render_m8_storyboard_and_viewer(&engine).unwrap_or_else(|e| {
                eprintln!("[wrela-bench ERROR] {e}");
                process::exit(1);
            });
        }
        println!("\nSelected suite wall time: {:.2} s", t0.elapsed().as_secs_f64());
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
