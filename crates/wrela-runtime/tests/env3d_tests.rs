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

#[test]
fn embodied_drone_physical_keypad_collisions_and_ball_throw_enforce_zero_shortcuts() {
    use wrela_runtime::env3d::{
        extract_drone_mirror_nub_features, DroneAction, DronePerturbation,
    };

    let engine = WrelaEngine::new().unwrap();
    let mut host = World3DHost::new(&engine, CurtainMode::On).unwrap();

    let ep = EpisodeConfig {
        ball_pos: [65536, 65536, 98304], // (1.0m, 1.0m, 1.5m)
        ball_vel: [0, 0, 0],
        gravity_y: -642253, // -9.8 m/s^2
        wind_x: 0,
        goal_x: 0,
        goal_z: 360448, // 5.5 m
        ..EpisodeConfig::default()
    };

    // Helper: simple PD flight controller to drive the drone chassis to target (tx, ty, tz) in meters
    let fly_to = |host: &mut World3DHost, tx: f32, ty: f32, tz: f32, ticks: usize, grab: bool| {
        let mut last_run = None;
        for _ in 0..ticks {
            let dp = host.drone_proprio().unwrap();
            let px = dp.pos[0] as f32 / 65536.0;
            let py = dp.pos[1] as f32 / 65536.0;
            let pz = dp.pos[2] as f32 / 65536.0;
            let vx = dp.vel[0] as f32 / 65536.0;
            let vy = dp.vel[1] as f32 / 65536.0;
            let vz = dp.vel[2] as f32 / 65536.0;
            let ax = ((tx - px) * 28.0 - vx * 7.5).clamp(-22.0, 22.0);
            let ay = ((ty - py) * 28.0 - vy * 7.5).clamp(-22.0, 22.0);
            let az = ((tz - pz) * 28.0 - vz * 7.5).clamp(-22.0, 22.0);
            let (_, _, run_ev) = host
                .step_drone(
                    &engine,
                    DroneAction {
                        thrust_x_q16: (ax * 65536.0) as i32,
                        thrust_y_q16: (ay * 65536.0) as i32,
                        thrust_z_q16: (az * 65536.0) as i32,
                        d_yaw_bam: 0,
                        d_pitch_bam: 0,
                        grab,
                    },
                )
                .unwrap();
            if run_ev.is_some() {
                last_run = run_ev;
            }
        }
        last_run
    };

    let (_, _) = host
        .reset_drone(ep, PerturbationConfig::default(), DronePerturbation::default())
        .unwrap();
    assert!(host.read_physical_code_buf().unwrap().is_empty());

    // Keycap (row=2, col=2) = kid 12 ('G'): center x = -2.75 + 2*0.40 + 0.16 = -1.79m, y = 0.64 + 2*0.38 + 0.15 = 1.55m
    // Stylus protrudes +0.45m in +Z, so pressing past KP_PRESS_Z=1.91m requires chassis z >= 1.48m!
    // 1. Hover in front of keycap 12 without touching -> code_buf stays EMPTY!
    fly_to(&mut host, -1.79, 1.55, 1.25, 30, false);
    assert!(
        host.read_physical_code_buf().unwrap().is_empty(),
        "hovering without physical collision must NOT register any keystroke"
    );

    // 2. Push physically into keycap 12 ('G') -> registers [12]!
    fly_to(&mut host, -1.79, 1.55, 1.54, 18, false);
    assert_eq!(host.read_physical_code_buf().unwrap(), vec![12]);

    // 3. Retract and push into the 8cm DEAD BEZEL GAP between col 2 & col 3 (x = -1.59m) -> NO keystroke!
    fly_to(&mut host, -1.59, 1.55, 1.20, 22, false);
    fly_to(&mut host, -1.59, 1.55, 1.54, 18, false);
    assert_eq!(
        host.read_physical_code_buf().unwrap(),
        vec![12],
        "poking the dead bezel gap between keys must register NO keystroke"
    );

    // 4. Retract and shift +0.40m right to neighbor keycap 13 ('W', x = -1.39m) -> registers [12, 13]!
    fly_to(&mut host, -1.39, 1.55, 1.20, 22, false);
    fly_to(&mut host, -1.39, 1.55, 1.54, 18, false);
    assert_eq!(host.read_physical_code_buf().unwrap(), vec![12, 13]);

    // 5. Physically press BKSP (kid 17: row=3, col=2 -> x=-1.79, y=1.93) -> deletes 13, leaving [12]!
    fly_to(&mut host, -1.79, 1.93, 1.20, 24, false);
    fly_to(&mut host, -1.79, 1.93, 1.54, 18, false);
    assert_eq!(host.read_physical_code_buf().unwrap(), vec![12]);

    // 6. Physically press RUN (kid 19: row=3, col=4 -> x=-0.99, y=1.93) on invalid incomplete buffer [12]
    //    -> MUST trigger real parse/compile error (monitor_status = 2)!
    fly_to(&mut host, -0.99, 1.93, 1.20, 24, false);
    let run_err = fly_to(&mut host, -0.99, 1.93, 1.54, 18, false);
    assert!(
        matches!(run_err, Some(Err(_))),
        "pressing RUN on incomplete code_buf [12] must yield a real syntax error"
    );
    assert_eq!(host.monitor_status, 2);

    // 7. Verify hidden nub_offset physically hits WRONG neighbor keycap AND visibly shifts mirror rays!
    let (obs_clean, _) = host
        .reset_drone(ep, PerturbationConfig::default(), DronePerturbation::default())
        .unwrap();
    let f_clean = extract_drone_mirror_nub_features(&obs_clean);

    let (obs_pert, _) = host
        .reset_drone(
            ep,
            PerturbationConfig::default(),
            DronePerturbation {
                nub_offset_x_q16: 26214, // +0.40m bent stylus -> aiming at key 12 physically hits key 13!
                nub_offset_y_q16: 0,
                thruster_bias_x_q16: 0,
            },
        )
        .unwrap();
    let f_pert = extract_drone_mirror_nub_features(&obs_pert);
    assert!(
        f_pert[3] > 0.5 && (f_pert[0] - f_clean[0]).abs() > 0.25,
        "third-person mirror must visually reveal hidden stylus nub offset: clean={f_clean:?} vs pert={f_pert:?}"
    );
    fly_to(&mut host, -1.79, 1.55, 1.20, 25, false);
    fly_to(&mut host, -1.79, 1.55, 1.54, 18, false);
    assert_eq!(
        host.read_physical_code_buf().unwrap(),
        vec![13],
        "aiming chassis at key 12 with +0.40m bent stylus must physically hit neighbor key 13!"
    );

    // 8. Verify physical grab-accelerate-release ball throwing (no teleport!)
    host.reset_drone(ep, PerturbationConfig::default(), DronePerturbation::default())
        .unwrap();
    // Fly stylus tip to ball at (1.0, 1.0, 1.5) -> chassis at (1.0, 1.0, 1.05) and grab
    fly_to(&mut host, 1.0, 1.0, 1.05, 35, true);
    assert!(
        host.drone_proprio().unwrap().holding_ball,
        "drone must physically grab the ball when stylus tip reaches it"
    );
    // Accelerate forward (+Z) and upward (+Y) while holding, then release!
    for _ in 0..8 {
        host.step_drone(
            &engine,
            DroneAction {
                thrust_x_q16: 0,
                thrust_y_q16: 1_200_000,
                thrust_z_q16: 1_572_864,
                d_yaw_bam: 0,
                d_pitch_bam: 0,
                grab: true,
            },
        )
        .unwrap();
    }
    let (_, dp_rel, _) = host
        .step_drone(
            &engine,
            DroneAction {
                grab: false,
                ..DroneAction::default()
            },
        )
        .unwrap();
    assert!(!dp_rel.holding_ball);
    let em_before = host.host_eval_metrics().unwrap();
    for _ in 0..20 {
        host.step_drone(&engine, DroneAction::default()).unwrap();
    }
    let em_after = host.host_eval_metrics().unwrap();
    assert!(
        em_after.ball_z > em_before.ball_z + 131072,
        "physically thrown ball must fly forward > 2m after release (before={}, after={})",
        em_before.ball_z,
        em_after.ball_z
    );
}
