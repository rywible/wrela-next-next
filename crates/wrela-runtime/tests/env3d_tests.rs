use wrela_runtime::env3d::{
    extract_ray_centroids, AgentAction, CurtainMode, EpisodeConfig, InnerSimParams,
    InnerWrelaComputer, NoiseConfig, PerturbationConfig, World3DHost,
};
use wrela_runtime::WrelaEngine;

#[test]
fn counter_based_aleatoric_noise_is_bit_exact_replayable_and_seed_sensitive() {
    let engine = WrelaEngine::new().expect("engine init");
    let mut host = World3DHost::new(&engine, CurtainMode::Off).expect("host init");

    let ep_a = EpisodeConfig {
        noise: NoiseConfig {
            ep_seed: 12345,
            sensor_noise_q: 350,
            wind_gust_q: 49152,
            cam_jitter_bam: 180,
        },
        ..EpisodeConfig::default()
    };
    let obs_a0 = host.reset(ep_a, PerturbationConfig::default()).unwrap();
    let snap = host.snapshot_state().unwrap();
    let mut obs_a1 = obs_a0.clone();
    for _ in 0..12 {
        obs_a1 = host.step(AgentAction::default()).unwrap();
    }
    let h_a = host.state_hash().unwrap();

    // Restore snapshot -> counter-based fmix32 noise replays BIT-IDENTICALLY!
    host.restore_state(&snap).unwrap();
    let mut obs_replay = obs_a0.clone();
    for _ in 0..12 {
        obs_replay = host.step(AgentAction::default()).unwrap();
    }
    assert_eq!(host.state_hash().unwrap(), h_a);
    assert_eq!(obs_replay.eye_depth, obs_a1.eye_depth);
    assert_eq!(obs_replay.eye_shade, obs_a1.eye_shade);

    // Different seed -> genuinely different aleatoric jitter trajectory
    let mut ep_b = ep_a;
    ep_b.noise.ep_seed = 99999;
    host.reset(ep_b, PerturbationConfig::default()).unwrap();
    let mut obs_b1 = obs_a0;
    for _ in 0..12 {
        obs_b1 = host.step(AgentAction::default()).unwrap();
    }
    assert_ne!(host.state_hash().unwrap(), h_a);
    assert_ne!(obs_b1.eye_depth, obs_a1.eye_depth);
}

#[test]
fn outer_world3d_renders_rays_physics_and_nested_inner_sim_matches_outer_room() {
    let engine = WrelaEngine::new().expect("engine init");
    let mut host = World3DHost::new(&engine, CurtainMode::Off).expect("world3d host init");

    let ep = EpisodeConfig {
        gravity_y: -524288, // -8.0 m/s^2
        wind_x: 98304,      // +1.5 m/s^2 crosswind
        restitution_q16: 52429,
        goal_x: 65536,      // +1.0 m
        goal_z: 327680,     // 5.0 m
        ..EpisodeConfig::default()
    };
    let obs0 = host.reset(ep, PerturbationConfig::default()).expect("reset");
    assert_eq!(obs0.eye_depth.len(), 192);
    assert!(obs0.curtain.is_none());
    // Both ball and goal should be visible in first-person raycast eyes!
    assert!(obs0.proprio[5] > 0, "ball should be visible in 16x12 raycast eyes");
    assert!(obs0.proprio[6] > 0, "goal cup should be visible in 16x12 raycast eyes");
    let (ball_c, goal_c) = extract_ray_centroids(&obs0);
    assert!(ball_c[3] > 0.0 && goal_c[3] > 0.0);

    // Compile a calibrated inner `.Wrela` simulator in-process and verify BIT-EXACT match with outer room!
    let inner_params = InnerSimParams {
        gravity_y: ep.gravity_y,
        wind_x: ep.wind_x,
        restitution_q16: ep.restitution_q16,
        drag_q16: ep.drag_q16,
        goal_x: ep.goal_x,
        goal_z: ep.goal_z,
        goal_radius: ep.goal_radius,
        barrier_x0: ep.barrier_x0,
        barrier_x1: ep.barrier_x1,
        barrier_y1: ep.barrier_y1,
        barrier_z0: ep.barrier_z0,
        motor_yaw_bias_bam: 0,
        motor_speed_scale_q16: 65536,
        ..InnerSimParams::default()
    };
    let mut inner = InnerWrelaComputer::from_params(&engine, inner_params, 5_000_000)
        .expect("in-process inner .Wrela compile");
    assert!(inner.compiled_bytes > 100);

    let yaw = 1200;
    let pitch = 4200;
    let speed = 393216; // 6.0 m/s
    let sim_res = inner.simulate_shot(yaw, pitch, speed, 48).expect("inner rollout");
    assert!(sim_res.fuel_used > 0);

    // Now fire the exact same irreversible shot in the outer 3D room for 48 ticks!
    host.step(AgentAction {
        launch: true,
        yaw_bam: yaw,
        pitch_bam: pitch,
        speed_q16: speed,
    })
    .unwrap();
    for _ in 1..48 {
        host.step(AgentAction::default()).unwrap();
    }
    let real_eval = host.host_eval_metrics().unwrap();

    // Calibrated inner `.Wrela` simulator matches the outer `.Wrela` physics room bit-identically!
    assert_eq!(sim_res.end_x, real_eval.ball_x);
    assert_eq!(sim_res.end_y, real_eval.ball_y);
    assert_eq!(sim_res.end_z, real_eval.ball_z);
    assert_eq!(sim_res.bounces, real_eval.bounces);
}

#[test]
fn curtain_modes_causally_reflect_or_hide_self_perturbations() {
    let engine = WrelaEngine::new().expect("engine init");
    let ep = EpisodeConfig::default();
    let pert = PerturbationConfig {
        motor_yaw_bias_bam: 3200,
        cam_yaw_offset_bam: -2400,
        motor_speed_scale_q16: 55706, // 0.85x
        tick_budget_override: 3,
    };

    // 1. Curtain OFF -> no curtain telemetry at all
    let mut h_off = World3DHost::new(&engine, CurtainMode::Off).unwrap();
    let o_off = h_off.reset(ep, pert).unwrap();
    assert!(o_off.curtain.is_none());

    // 2. Curtain ON -> exposes strictly indirect telemetry: third-person mirror rays +
    //    tick_budget_remaining + outer_tick + outer_state_hash (ZERO ground-truth physics/perturbation scalars!)
    let mut h_on = World3DHost::new(&engine, CurtainMode::On).unwrap();
    h_on.reset(ep, pert).unwrap();
    let o_on = h_on
        .step(AgentAction {
            launch: false,
            yaw_bam: 500,
            pitch_bam: 0,
            speed_q16: 0,
        })
        .unwrap();
    let curt = o_on.curtain.expect("curtain must be present when ON");
    assert_eq!(curt.mirror_depth.len(), 192);
    assert!(
        curt.mirror_mat.iter().any(|&m| m == 9),
        "third-person mirror must see agent body"
    );
    assert!(
        curt.mirror_mat.iter().any(|&m| m == 10),
        "third-person mirror must see aim turret beacon"
    );
    assert_eq!(curt.tick_budget_remaining, 3, "curtain must reflect tick budget crunch");
    assert_eq!(curt.outer_tick, 1, "curtain must reflect outer tick");

    // Verify motor yaw drift visibly changes the third-person mirror rays (no scalar shortcut!)
    let mut pert_flip = pert;
    pert_flip.motor_yaw_bias_bam = -3200;
    h_on.reset(ep, pert_flip).unwrap();
    let o_flip = h_on
        .step(AgentAction {
            launch: false,
            yaw_bam: 500,
            pitch_bam: 0,
            speed_q16: 0,
        })
        .unwrap();
    let curt_flip = o_flip.curtain.unwrap();
    assert_ne!(
        curt_flip.mirror_mat, curt.mirror_mat,
        "changing motor yaw bias must visibly shift the 3D aim beacon in mirror rays"
    );

    // 3. Curtain SCRAMBLED -> present, same shape, but decorrelated from true telemetry
    let mut h_scr = World3DHost::new(&engine, CurtainMode::Scrambled).unwrap();
    let o_scr = h_scr.reset(ep, pert).unwrap();
    let scr = o_scr.curtain.expect("scrambled curtain must be present");
    assert_eq!(scr.mirror_depth.len(), 192);
    assert_ne!(scr.mirror_mat, curt.mirror_mat);
    assert_ne!(scr.outer_state_hash, curt.outer_state_hash);
}
