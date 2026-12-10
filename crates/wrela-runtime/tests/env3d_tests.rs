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
    // A3 audit fix: mat=10 speed-scale beacon MUST be completely absent!
    assert!(
        curt.mirror_mat.iter().all(|&m| m != 10),
        "mat=10 motor_speed_scale beacon must not exist in world3d.Wrela"
    );
    assert_eq!(curt.outer_tick, 1, "curtain must reflect outer tick");

    // Verify camera visor yaw offset visibly shifts the 3D visor (mat=11) in third-person mirror rays
    let mut pert_flip = pert;
    pert_flip.cam_yaw_offset_bam = 2400;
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
        "changing camera yaw offset must visibly shift the 3D visor in mirror rays"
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

#[test]
fn phase_a_touch_taste_and_thermal_senses_enforce_strict_locality_and_vision_blindness() {
    use wrela_runtime::env3d::{
        ChemClass, DroneAction, DronePerturbation, ObjectPropsConfig, SenseSwitch,
    };

    let engine = WrelaEngine::new().unwrap();
    let mut host = World3DHost::new(&engine, CurtainMode::Off).unwrap();

    // 1. Two visually IDENTICAL balls (same pos, color, radius) with hidden mass & chemical class
    let ep_safe = EpisodeConfig {
        ball_pos: [0, 98304, 131072], // (0, 1.5m, 2.0m)
        ball_vel: [0, 0, 0],
        gravity_y: 0,
        wind_x: 0,
        obj_props: ObjectPropsConfig {
            ball_mass_q16: 32768, // 0.5x light
            ball_chem: ChemClass::SweetSafe,
            ..ObjectPropsConfig::default()
        },
        ..EpisodeConfig::default()
    };
    let ep_haz = EpisodeConfig {
        obj_props: ObjectPropsConfig {
            ball_mass_q16: 131072, // 2.0x heavy
            ball_chem: ChemClass::SourHazard,
            ..ObjectPropsConfig::default()
        },
        ..ep_safe
    };

    let (o_safe_air, _) = host
        .reset_drone(ep_safe, PerturbationConfig::default(), DronePerturbation::default())
        .unwrap();
    let (o_haz_air, _) = host
        .reset_drone(ep_haz, PerturbationConfig::default(), DronePerturbation::default())
        .unwrap();

    // Vision MUST be 100% bit-identical (impossible to distinguish with vision alone!)
    assert_eq!(o_safe_air.eye_mat, o_haz_air.eye_mat);
    assert_eq!(o_safe_air.eye_depth, o_haz_air.eye_depth);
    assert_eq!(o_safe_air.eye_shade, o_haz_air.eye_shade);
    // Contact-taste and grab-mass MUST be strictly zero in open air!
    assert_eq!(o_safe_air.taste, [0, 0, 0, 0]);
    assert_eq!(o_haz_air.taste, [0, 0, 0, 0]);
    assert_eq!(o_safe_air.touch[3], 0);

    // 2. Fly stylus physically into contact with ball & grab -> taste & felt mass turn nonzero!
    let probe_ball = |host: &mut World3DHost, ep: EpisodeConfig| {
        host.reset_drone(ep, PerturbationConfig::default(), DronePerturbation::default())
            .unwrap();
        let mut last_obs = None;
        for _ in 0..30 {
            let dp = host.drone_proprio().unwrap();
            let az = (((1.55 - dp.pos[2] as f32 / 65536.0) * 32.0 - (dp.vel[2] as f32 / 65536.0) * 7.5)
                .clamp(-30.0, 30.0) * 65536.0) as i32;
            let (obs, _, _) = host
                .step_drone(
                    &engine,
                    DroneAction {
                        thrust_z_q16: az,
                        grab: true,
                        ..DroneAction::default()
                    },
                )
                .unwrap();
            last_obs = Some(obs);
        }
        last_obs.unwrap()
    };

    let o_safe_touch = probe_ball(&mut host, ep_safe);
    let o_haz_touch = probe_ball(&mut host, ep_haz);
    assert_eq!(o_safe_touch.touch[0], 1, "must detect physical nub contact");
    assert!(o_safe_touch.taste[1] > 2000 && o_safe_touch.taste[0] < 500, "safe ball must taste Sweet");
    assert!(o_haz_touch.taste[0] > 2000 && o_haz_touch.taste[1] < 500, "hazard ball must taste Sour");
    assert!(
        o_haz_touch.touch[3] > o_safe_touch.touch[3] * 2,
        "heavy ball felt mass ({}) must exceed 2x light ball felt mass ({})",
        o_haz_touch.touch[3],
        o_safe_touch.touch[3]
    );

    // 3. Mute switch OFF zeroes taste & touch cleanly
    host.sensory_cfg.taste = SenseSwitch::Off;
    host.sensory_cfg.touch = SenseSwitch::Off;
    let o_muted = probe_ball(&mut host, ep_haz);
    assert_eq!(o_muted.taste, [0, 0, 0, 0]);
    assert_eq!(o_muted.touch, [0; 8]);
    host.sensory_cfg.taste = SenseSwitch::On;
    host.sensory_cfg.touch = SenseSwitch::On;

    // 4. 6-face hull thermal skin senses fire gradient on +X and fire updraft lifts balls bit-exact with InnerSim!
    let ep_fire = EpisodeConfig {
        ball_pos: [65536, 98304, 196608], // (1.0m, 1.5m, 3.0m) right over fire
        ball_vel: [0, 0, 0],
        gravity_y: -642908,
        wind_x: 0,
        obj_props: ObjectPropsConfig {
            fire_x_q16: 98304,      // +1.5 m (+X side of drone at x=0)
            fire_z_q16: 196608,     // +3.0 m (+Z ahead of drone at z=0.6m)
            fire_power_q16: 1310720, // 20.0 Q16 radiant power
            fire_radius_q16: 55706, // 0.85 m burn radius
            fire_updraft_q16: 917504, // +14.0 m/s^2 vertical convection updraft!
            sense_noise_q: 0,
            ..ObjectPropsConfig::default()
        },
        ..EpisodeConfig::default()
    };
    let (o_fire, _) = host
        .reset_drone(ep_fire, PerturbationConfig::default(), DronePerturbation::default())
        .unwrap();
    assert!(
        o_fire.thermal[0] > o_fire.thermal[1],
        "6-face thermal skin +X ({}) must be warmer than -X ({}) when fire is on +X",
        o_fire.thermal[0],
        o_fire.thermal[1]
    );
    assert!(
        o_fire.thermal[4] > o_fire.thermal[5],
        "6-face thermal skin +Z ({}) must be warmer than -Z ({}) when fire is ahead",
        o_fire.thermal[4],
        o_fire.thermal[5]
    );

    // Verify inner `.Wrela` simulator models the fire convection updraft BIT-EXACTLY!
    let sp = InnerSimParams {
        gravity_y: ep_fire.gravity_y,
        wind_x: 0,
        restitution_q16: ep_fire.restitution_q16,
        drag_q16: ep_fire.drag_q16,
        goal_x: 98304,
        goal_z: 360448,
        goal_radius: ep_fire.goal_radius,
        fire_x_q16: ep_fire.obj_props.fire_x_q16,
        fire_z_q16: ep_fire.obj_props.fire_z_q16,
        fire_radius_q16: ep_fire.obj_props.fire_radius_q16,
        fire_updraft_q16: ep_fire.obj_props.fire_updraft_q16,
        ..InnerSimParams::default()
    };
    let mut inner = InnerWrelaComputer::from_params(&engine, sp, 5_000_000).unwrap();
    let ir = inner
        .simulate_passive_throw([98304, 65536, 131072], [0, 65536, 196608], 30)
        .unwrap();

    let ep_fire_throw = EpisodeConfig {
        ball_pos: [98304, 65536, 131072],
        ball_vel: [0, 65536, 196608],
        barrier_x0: 0,
        barrier_x1: 0,
        barrier_y1: 0,
        barrier_z0: 0,
        ramp_x0: 0,
        ramp_x1: 0,
        ramp_slope_q16: 0,
        ..ep_fire
    };
    host.reset(ep_fire_throw, PerturbationConfig::default()).unwrap();
    for _ in 0..30 {
        host.step(AgentAction::default()).unwrap();
    }
    let em = host.host_eval_metrics().unwrap();
    assert_eq!(em.ball_x, ir.end_x);
    assert_eq!(em.ball_y, ir.end_y, "fire convection updraft Y must match bit-exact between outer & inner sim!");
    assert_eq!(em.ball_z, ir.end_z);
}

#[test]
fn phase_b_audio_smell_field_echo_ir_and_bitflux_enforce_strict_locality() {
    use wrela_runtime::env3d::{
        DroneAction, DronePerturbation, ObjectPropsConfig, PhysicsLaw, SenseSwitch,
    };

    let engine = WrelaEngine::new().unwrap();
    let mut host = World3DHost::new(&engine, CurtainMode::Off).unwrap();

    // 1. Stereo Sound + Bit-Flux behind an opaque barrier (vision completely occluded!)
    let make_bounce_ep = |bx_m: f32, rest: f32| EpisodeConfig {
        ball_pos: [(bx_m * 65536.0) as i32, 65536, 229376], // behind barrier at z = 3.5m
        ball_vel: [0, -196608, 0],                          // fast drop so it bounces on floor quickly
        barrier_x0: -229376,
        barrier_x1: 229376,
        barrier_y1: 196608, // 3.0 m tall opaque wall occluding the ball!
        barrier_z0: 131072, // z = 2.0 m
        restitution_q16: (rest * 65536.0) as i32,
        ..EpisodeConfig::default()
    };

    let mut hear_bounce = |ep: EpisodeConfig| {
        host.reset(ep, PerturbationConfig::default()).unwrap();
        let mut best_audio = [0i32; 8];
        for _ in 0..20 {
            let o = host.step(AgentAction::default()).unwrap();
            assert!(!o.eye_mat.contains(&4), "ball must be visually occluded behind barrier");
            if o.audio[7] != 0 && best_audio[7] == 0 {
                best_audio = o.audio;
            }
        }
        best_audio
    };

    let aud_right_hard = hear_bounce(make_bounce_ep(1.6, 0.88));
    let aud_left_soft = hear_bounce(make_bounce_ep(-1.6, 0.42));
    assert_eq!(aud_right_hard[7], 1);
    assert_eq!(aud_left_soft[7], 1);
    assert!(
        aud_right_hard[6] > 0 && aud_left_soft[6] < 0,
        "stereo audio (amp_R - amp_L) must localize right ({}) vs left ({}) occluded bounce",
        aud_right_hard[6],
        aud_left_soft[6]
    );
    assert!(
        aud_right_hard[4] > aud_left_soft[4] + 1000,
        "acoustic hardness pitch must separate hard ({}) vs soft ({}) bounce",
        aud_right_hard[4],
        aud_left_soft[4]
    );

    // 2. Optical Smoke Blindness + 360-deg Echo Ring + Wind-Advected Stereo Smell + IR Vision
    let ep_smoke = EpisodeConfig {
        barrier_x0: -131072,
        barrier_x1: 131072,
        barrier_y1: 163840,
        barrier_z0: 131072, // z = 2.0 m right ahead of drone at z = 0.6 m (1.4 m away)
        wind_x: 163840,     // +2.5 m/s^2 wind blowing odor plume toward +X
        obj_props: ObjectPropsConfig {
            fire_x_q16: 0,
            fire_z_q16: 131072,
            fire_power_q16: 1310720,
            odor_x_q16: -65536, // source upwind at x = -1.0m, z = 0.6m
            odor_z_q16: 39322,
            odor_strength_q16: 1310720,
            odor_kind: 0,
            smoke_blind: true,
            ..ObjectPropsConfig::default()
        },
        ..EpisodeConfig::default()
    };
    let (o_smoke, _) = host
        .reset_drone(ep_smoke, PerturbationConfig::default(), DronePerturbation::default())
        .unwrap();
    // Passive optical vision MUST be 100% blinded!
    assert!(o_smoke.eye_mat.iter().all(|&m| m == 0));
    assert!(o_smoke.eye_shade.iter().all(|&s| s == 0));
    assert!(o_smoke.eye_depth.iter().all(|&d| d == 0));
    // Active 360-deg echo ring MUST still detect barrier ~1.4m ahead (sector 0) vs wall ~0.6m behind (sector 8)
    assert!(
        o_smoke.echo_ring[0] > 4000 && o_smoke.echo_ring[0] < 7000,
        "echo_ring[0] must measure barrier ~1.4m ahead (got {})",
        o_smoke.echo_ring[0]
    );
    // Stereo smell MUST detect upwind odor source on left nostril > right nostril
    assert!(
        o_smoke.smell[0] > o_smoke.smell[1] && o_smoke.smell[0] > 500,
        "left nostril ({}) must be stronger than right ({}) for source at -X",
        o_smoke.smell[0],
        o_smoke.smell[1]
    );
    // IR vision channel MUST still see heat even under optical smoke!
    assert!(o_smoke.eye_ir.iter().any(|&v| v > 1000));

    // 3. A7 audit fix: Local hull IMU / uncommanded drift sensor NEVER leaks raw global wind/law constants!
    let ep_shear = EpisodeConfig {
        barrier_x0: 0,
        barrier_x1: 0,
        barrier_y1: 0,
        barrier_z0: 0,
        wind_x: 0,
        law: PhysicsLaw::WindShearWall,
        law_param0: 393216, // +6.0 m/s^2 hidden global law param
        ..EpisodeConfig::default()
    };
    let (o_near, _) = host
        .reset_drone(ep_shear, PerturbationConfig::default(), DronePerturbation::default())
        .unwrap();
    assert!(
        o_near.field[0].abs() < 40_000,
        "A7: stationary drone field[0] must NOT leak raw global law_param0 (got {})",
        o_near.field[0]
    );
    // Accelerate drone forward -> vestibular IMU field[8] measures actual local hull Z acceleration!
    let (o_accel, _, _) = host
        .step_drone(
            &engine,
            DroneAction {
                thrust_z_q16: 1_500_000,
                ..DroneAction::default()
            },
        )
        .unwrap();
    assert!(
        o_accel.field[8] > 500_000,
        "local vestibular IMU field[8] must measure real forward hull acceleration (got {})",
        o_accel.field[8]
    );

    // Verify independent mute switch zeroes echo & audio cleanly
    host.sensory_cfg.echo = SenseSwitch::Off;
    host.sensory_cfg.audio = SenseSwitch::Off;
    let o_off = host.observe().unwrap();
    assert_eq!(o_off.echo_ring, [0; 16]);
    assert_eq!(o_off.audio, [0; 8]);
}

#[test]
fn inject_drone_perturbation_mutates_live_mirror_rays_without_reset() {
    use wrela_runtime::env3d::{
        extract_drone_mirror_nub_features, DroneAction, DronePerturbation,
    };

    let engine = WrelaEngine::new().unwrap();
    let mut host = World3DHost::new(&engine, CurtainMode::On).unwrap();
    let (o0, dp0) = host
        .reset_drone(
            EpisodeConfig::default(),
            PerturbationConfig::default(),
            DronePerturbation::default(),
        )
        .unwrap();
    let m0 = extract_drone_mirror_nub_features(&o0);
    assert_eq!(m0[3], 1.0, "mirror must see drone chassis and stylus tip");

    // Suddenly bend the stylus +0.26m X, +0.20m Y mid-episode without resetting!
    host.inject_drone_perturbation(DronePerturbation {
        nub_offset_x_q16: 17039, // +0.26 m
        nub_offset_y_q16: 13107, // +0.20 m
        thruster_bias_x_q16: 0,
    })
    .unwrap();
    let (o1, dp1, _) = host.step_drone(&engine, DroneAction::default()).unwrap();
    let m1 = extract_drone_mirror_nub_features(&o1);
    assert_eq!(m1[3], 1.0);
    assert!(
        (m1[0] - m0[0]).abs() > 0.10 || (m1[1] - m0[1]).abs() > 0.10,
        "live mirror nub ray offset must immediately shift after mid-episode stylus bend: m0={m0:?}, m1={m1:?}"
    );
    assert_eq!(dp1.code_len, dp0.code_len, "mid-episode bend must not reset state");
}

#[test]
fn echo_ring_detects_solid_console_housing_aabb() {
    use wrela_runtime::env3d::{DroneAction, DronePerturbation};

    let engine = WrelaEngine::new().unwrap();
    let mut host = World3DHost::new(&engine, CurtainMode::Off).unwrap();
    let ep = EpisodeConfig {
        barrier_x0: 0,
        barrier_x1: 0,
        barrier_y1: 0,
        barrier_z0: 0,
        ..EpisodeConfig::default()
    };
    host.reset_drone(ep, PerturbationConfig::default(), DronePerturbation::default())
        .unwrap();

    // Fly drone directly in front of the computer console (x = -1.75m, y = 1.40m, z = 1.00m)
    let mut last_o = None;
    for _ in 0..35 {
        let dp = host.drone_proprio().unwrap();
        let ax = (((-1.75 - dp.pos[0] as f32 / 65536.0) * 32.0 - dp.vel[0] as f32 / 65536.0 * 7.5)
            .clamp(-30.0, 30.0) * 65536.0) as i32;
        let ay = (((1.40 - dp.pos[1] as f32 / 65536.0) * 32.0 - dp.vel[1] as f32 / 65536.0 * 7.5)
            .clamp(-30.0, 30.0) * 65536.0) as i32;
        let az = (((1.00 - dp.pos[2] as f32 / 65536.0) * 32.0 - dp.vel[2] as f32 / 65536.0 * 7.5)
            .clamp(-30.0, 30.0) * 65536.0) as i32;
        let (o, _, _) = host
            .step_drone(
                &engine,
                DroneAction {
                    thrust_x_q16: ax,
                    thrust_y_q16: ay,
                    thrust_z_q16: az,
                    ..DroneAction::default()
                },
            )
            .unwrap();
        last_o = Some(o);
    }
    let o = last_o.unwrap();
    let front_m = o.echo_ring[0] as f32 / 4096.0;
    assert!(
        (front_m - 1.0).abs() < 0.20,
        "forward echo sector[0] must hit console housing at z=2.0m (~1.0m ahead), not far wall (7.0m); got {front_m:.3} m"
    );
}

#[test]
fn milestone9_unified_fire_shadows_wall_mirror_fmcw_and_events() {
    use wrela_runtime::env3d::{
        DroneAction, DronePerturbation, FmcwFrame, ObjectPropsConfig, OpticsConfig, FMCW_RAYS,
        FOVEA_RAYS,
    };

    let engine = WrelaEngine::new().unwrap();
    let mut host = World3DHost::new(&engine, CurtainMode::Off).unwrap();

    // 1. Unified Fire Emitter: visible flame (mat=7) + hard shadows in pitch-dark room + downwind smoke smell[2..4]
    // Fire at (+1.1m, 0.75m, 2.8m), ball at (+0.1m, 0.55m, 3.2m) -> casts dramatic hard shadow onto floor/left wall!
    let ep_shadow = EpisodeConfig {
        ball_pos: [6554, 36045, 209715], // (+0.1m, 0.55m, 3.2m)
        ball_vel: [0, 0, 0],
        barrier_x0: 0,
        barrier_x1: 0,
        barrier_y1: 0,
        barrier_z0: 0,
        ramp_x0: 0,
        ramp_x1: 0,
        ramp_slope_q16: 0,
        wind_x: 163840, // +2.5 m/s^2 wind
        obj_props: ObjectPropsConfig {
            fire_x_q16: 72090, // +1.1m (clear of left console!)
            fire_z_q16: 183501, // 2.8m (inside drone eye FOV)
            fire_power_q16: 2_621_440, // 40.0 Q16 radiant power
            fire_radius_q16: 55706,
            fire_updraft_q16: 655360,
            ..ObjectPropsConfig::default()
        },
        optics: OpticsConfig {
            ambient_mode: 1,
            ambient_q8: 0, // pitch dark room lit ONLY by unified fire!
            shadows_enabled: 1,
            fovea_yaw_off_bam: -3200, // look toward the ball's hard shadow on floor/left-center
            fovea_pitch_off_bam: -3800,
            ..OpticsConfig::default()
        },
        ..EpisodeConfig::default()
    };
    let (o_lit, _) = host
        .reset_drone(ep_shadow, PerturbationConfig::default(), DronePerturbation::default())
        .unwrap();
    // Unified fire drives visible flame (mat=7), fire-lit surfaces, thermal skin, AND downwind smoke smell[2..4]!
    assert!(
        o_lit.eye_mat.iter().any(|&m| m == 7),
        "unified fire emitter must be visible as mat=7 flame when unoccluded"
    );
    assert!(
        o_lit.smell[2] > 200 || o_lit.smell[3] > 200,
        "unified fire emitter must couple downwind fire smoke into smell_out[2..4] (got {:?})",
        o_lit.smell
    );

    // Compare Shadows ON vs Shadows OFF on fovea looking toward the wall behind the ball
    let fov_shadow_on = host.render_fovea().unwrap();
    assert_eq!(fov_shadow_on.shade.len(), FOVEA_RAYS);
    let dark_with_shadow = fov_shadow_on.shade.iter().filter(|&&s| s == 0).count();

    let mut opt_no_shad = ep_shadow.optics;
    opt_no_shad.shadows_enabled = 0;
    host.set_optics_cfg(opt_no_shad).unwrap();
    let fov_shadow_off = host.render_fovea().unwrap();
    let dark_without_shadow = fov_shadow_off.shade.iter().filter(|&&s| s == 0).count();
    assert!(
        dark_with_shadow > dark_without_shadow + 15,
        "real hard shadow rays must cast dark shadow pixels behind ball (on={dark_with_shadow}, off={dark_without_shadow})"
    );

    // Pitch-dark room with Fire OFF -> 100% black passive optical eyes!
    let mut ep_dark = ep_shadow;
    ep_dark.obj_props.fire_power_q16 = 0;
    let (o_dark, _) = host
        .reset_drone(ep_dark, PerturbationConfig::default(), DronePerturbation::default())
        .unwrap();
    assert!(
        o_dark.eye_shade.iter().all(|&s| s == 0) && o_dark.eye_mat.iter().all(|&m| m == 0),
        "pitch-dark room with fire OFF must produce 0 photons in passive eyes"
    );

    // Task 6B safety check: 1.10m solid barrier at z=2.0m MUST completely occlude fire flame behind it!
    let ep_6b_occ = EpisodeConfig {
        barrier_x0: -144179,
        barrier_x1: 144179,
        barrier_y1: 72090, // 1.10m tall
        barrier_z0: 131072, // z=2.0m
        ramp_x0: 0,
        ramp_x1: 0,
        ramp_slope_q16: 0,
        obj_props: ObjectPropsConfig {
            fire_x_q16: 65536,
            fire_z_q16: 183501, // 2.8m behind barrier
            fire_power_q16: 1_310_720,
            ..ObjectPropsConfig::default()
        },
        ..EpisodeConfig::default()
    };
    let (o_occ, _) = host
        .reset_drone(ep_6b_occ, PerturbationConfig::default(), DronePerturbation::default())
        .unwrap();
    assert!(
        !o_occ.eye_mat.iter().any(|&m| m == 7),
        "Task 6B 1.10m barrier MUST completely hide the visible fire flame behind it!"
    );

    // 2. Physical 1-Bounce Specular Wall Mirror (CurtainMode::Off! ZERO third-person camera!)
    // Mirror mounted on Z=2.6m facing -Z; drone at (0, 1.5m, 0.6m) looking +Z sees its own chassis (mat=9),
    // its bent yellow stylus (mat=10), AND a red ball (mat=4) behind the drone at z=0.4m!
    let ep_mirror = EpisodeConfig {
        ball_pos: [52429, 98304, 32768], // ball at (+0.8m, 1.5m, 0.5m) right beside/behind drone (outside direct forward FOV!)
        ball_vel: [0, 0, 0],
        barrier_x0: 0,
        barrier_x1: 0,
        barrier_y1: 0,
        barrier_z0: 0,
        ramp_x0: 0,
        ramp_x1: 0,
        ramp_slope_q16: 0,
        optics: OpticsConfig {
            mirror_mode: 1, // 1-bounce specular mirror
            mirror_axis: 0, // Z-plane
            mirror_plane_q16: 170394, // z = 2.6 m
            mirror_u0_q16: -117965, // x in [-1.8m, +1.8m]
            mirror_u1_q16: 117965,
            mirror_y0_q16: 39322, // y in [0.6m, 2.6m]
            mirror_y1_q16: 170394,
            ..OpticsConfig::default()
        },
        ..EpisodeConfig::default()
    };
    let bend = DronePerturbation {
        nub_offset_x_q16: 16384, // +0.25m visible bend in mirror!
        nub_offset_y_q16: -9830,
        thruster_bias_x_q16: 0,
    };
    let (o_mir, _) = host
        .reset_drone(ep_mirror, PerturbationConfig::default(), bend)
        .unwrap();
    assert!(o_mir.curtain.is_none(), "physical wall mirror must work with CurtainMode::Off!");
    let fov_mir = host.render_fovea().unwrap();
    assert!(
        fov_mir.mat.iter().any(|&m| m == 9),
        "1-bounce physical wall mirror must reflect drone's own chassis (mat=9) into first-person fovea"
    );
    assert!(
        fov_mir.mat.iter().any(|&m| m == 10),
        "1-bounce physical wall mirror must reflect drone's own bent stylus tip (mat=10) into first-person fovea"
    );
    assert!(
        fov_mir.mat.iter().any(|&m| m == 4),
        "1-bounce physical wall mirror must reflect behind-agent red ball (mat=4) into first-person fovea"
    );

    // Ablation: MATTE wall mirror (mirror_mode = 2, 0-bounce) sees ZERO body/stylus/ball reflection!
    let mut opt_matte = ep_mirror.optics;
    opt_matte.mirror_mode = 2;
    host.set_optics_cfg(opt_matte).unwrap();
    let fov_matte = host.render_fovea().unwrap();
    assert!(
        !fov_matte.mat.iter().any(|&m| m == 9 || m == 10 || m == 4),
        "matte 0-bounce panel must hide body/stylus/ball reflection"
    );

    // 3. 128-ray 360-deg Range+Doppler Lidar: detect fast ball directly BEHIND drone with exact Doppler sign!
    // Drone sits at (0, 1.5m, 3.0m) after moving, or simpler: ball at (0, 1.5m, 0.35m) behind drone at (0, 1.5m, 0.6m) -> wait:
    // put ball behind drone at z = 0.25m? Better: fly drone to z = 3.0m or test ball at x = -2.2m (90 deg left, outside 16x12 FOV!)
    let ep_fmcw = EpisodeConfig {
        ball_pos: [-131072, 98304, 39322], // x = -2.0m, y = 1.5m, z = 0.6m (pure 90 deg left: invisible to forward eyes!)
        ball_vel: [-262144, 0, 0], // -4.0 m/s moving AWAY along -X -> positive radial Doppler!
        barrier_x0: 0,
        barrier_x1: 0,
        barrier_y1: 0,
        barrier_z0: 0,
        ramp_x0: 0,
        ramp_x1: 0,
        ramp_slope_q16: 0,
        ..EpisodeConfig::default()
    };
    let (o_fmcw, _) = host
        .reset_drone(ep_fmcw, PerturbationConfig::default(), DronePerturbation::default())
        .unwrap();
    assert_eq!(o_fmcw.proprio[5], 0, "ball at 90 deg left must be invisible to standard forward 16x12 eyes");
    let fmcw_on = host.render_fmcw_360(true).unwrap();
    assert_eq!(fmcw_on.depth.len(), FMCW_RAYS);
    let ball_fmcw_rays: Vec<usize> = (0..FMCW_RAYS)
        .filter(|&i| FmcwFrame::unpack_mat(fmcw_on.mat_norm[i]) == 4)
        .collect();
    assert!(
        !ball_fmcw_rays.is_empty(),
        "360-deg FMCW ring must detect ball at 90 deg left in 1 frame"
    );
    let dop_receding = fmcw_on.doppler[ball_fmcw_rays[0]];
    assert!(
        dop_receding > 10_000,
        "receding ball at -4 m/s along -X must produce strong positive radial Doppler (> +2.5 m/s Q12, got {dop_receding})"
    );

    // 4. Event-Change Stream (`eye_event`): 0 on initial/static frame, non-zero on moving ball!
    let ep_ev = EpisodeConfig {
        ball_pos: [0, 98304, 163840], // right in front of drone at z = 2.5m
        ball_vel: [393216, 0, 0],     // moving +6 m/s laterally across FOV
        barrier_x0: 0,
        barrier_x1: 0,
        barrier_y1: 0,
        barrier_z0: 0,
        ramp_x0: 0,
        ramp_x1: 0,
        ramp_slope_q16: 0,
        ..EpisodeConfig::default()
    };
    let (o_ev0, _) = host
        .reset_drone(ep_ev, PerturbationConfig::default(), DronePerturbation::default())
        .unwrap();
    assert!(
        o_ev0.eye_event.iter().all(|&e| e == 0),
        "initial frame eye_event must be all 0"
    );
    let (o_ev1, _, _) = host.step_drone(&engine, DroneAction::default()).unwrap();
    let active_events = o_ev1.eye_event.iter().filter(|&&e| e != 0).count();
    assert!(
        active_events >= 2,
        "moving ball across eye FOV must trigger non-zero eye_event spikes (got {active_events})"
    );
}

#[test]
fn milestone10_readable_3d_monitor_and_physical_wall_whiteboard() {
    use wrela_runtime::env3d::{
        DroneAction, DronePerturbation, ObjectPropsConfig,
    };

    let engine = WrelaEngine::new().unwrap();
    let mut host = World3DHost::new(&engine, CurtainMode::Off).unwrap();

    // 1. Readable 3D Computer Monitor (5x7 bitmap pixels rendered into 48x32 fovea)
    let ep_mon = EpisodeConfig {
        barrier_x0: 0,
        barrier_x1: 0,
        barrier_y1: 0,
        barrier_z0: 0,
        ramp_x0: 0,
        ramp_x1: 0,
        ramp_slope_q16: 0,
        obj_props: ObjectPropsConfig {
            drone_start_x_q16: (-1.75 * 65536.0) as i32,
            drone_start_y_q16: (2.75 * 65536.0) as i32,
            drone_start_z_q16: (0.45 * 65536.0) as i32,
            monitor_bitmap_en: true,
            ..ObjectPropsConfig::default()
        },
        ..EpisodeConfig::default()
    };
    host.reset_drone(ep_mon, PerturbationConfig::default(), DronePerturbation::default())
        .unwrap();

    // Blank monitor initially -> 0 lit glyph pixels (mat=14 or 15)
    let fov_blank = host.render_fovea().unwrap();
    assert_eq!(
        fov_blank.mat.iter().filter(|&&m| m == 14 || m == 15).count(),
        0,
        "blank monitor_fb=0 must emit 0 lit glyph pixels"
    );

    // Render 2-line 5x7 ASCII text onto the 3D monitor -> crisp green glyph pixels appear!
    host.set_monitor_text("GO:SOUR", "ERR:W", false).unwrap();
    let fov_txt = host.render_fovea().unwrap();
    let lit_green = fov_txt.mat.iter().filter(|&&m| m == 14).count();
    assert!(
        lit_green >= 80,
        "readable 3D monitor text must light >=80 fovea glyph pixels (got {lit_green})"
    );
    // Different text produces visibly distinct fovea pixel pattern
    host.set_monitor_text("GO:SWET", "OK:SIM", false).unwrap();
    let fov_txt2 = host.render_fovea().unwrap();
    assert_ne!(fov_txt.mat, fov_txt2.mat, "different 5x7 monitor text must change rendered fovea pixels");

    // 2. Separate Physical 16x16 Wall Whiteboard (ZERO open-air marking; ONLY stylus plane contact!)
    let ep_wb = EpisodeConfig {
        barrier_x0: 0,
        barrier_x1: 0,
        barrier_y1: 0,
        barrier_z0: 0,
        ramp_x0: 0,
        ramp_x1: 0,
        ramp_slope_q16: 0,
        obj_props: ObjectPropsConfig {
            drone_start_x_q16: (1.50 * 65536.0) as i32,
            drone_start_y_q16: (1.50 * 65536.0) as i32,
            drone_start_z_q16: (0.60 * 65536.0) as i32,
            whiteboard_en: true,
            ..ObjectPropsConfig::default()
        },
        ..EpisodeConfig::default()
    };
    host.reset_drone(ep_wb, PerturbationConfig::default(), DronePerturbation::default())
        .unwrap();
    // Enable red ink while sitting in open air (z=0.60m, far from whiteboard at z=3.00m) -> ZERO marks!
    host.set_stylus_ink(2).unwrap();
    for _ in 0..5 {
        let _ = host.step_drone(&engine, DroneAction::default()).unwrap();
    }
    let wb_air = host.read_whiteboard().unwrap();
    assert!(
        wb_air.iter().all(|&c| c == 0),
        "whiteboard MUST NOT be marked from open air without physical stylus contact!"
    );

    // Physically fly the drone forward into the Wall Whiteboard at (1.50m, 1.50m, 3.00m) with red ink!
    for _ in 0..55 {
        let dp = host.drone_proprio().unwrap();
        let ax = (((1.50 - dp.pos[0] as f32 / 65536.0) * 32.0 - dp.vel[0] as f32 / 65536.0 * 7.5)
            .clamp(-30.0, 30.0) * 65536.0) as i32;
        let ay = (((1.50 - dp.pos[1] as f32 / 65536.0) * 32.0 - dp.vel[1] as f32 / 65536.0 * 7.5)
            .clamp(-30.0, 30.0) * 65536.0) as i32;
        let az = (((2.58 - dp.pos[2] as f32 / 65536.0) * 32.0 - dp.vel[2] as f32 / 65536.0 * 7.5)
            .clamp(-30.0, 30.0) * 65536.0) as i32;
        let _ = host
            .step_drone(
                &engine,
                DroneAction {
                    thrust_x_q16: ax,
                    thrust_y_q16: ay,
                    thrust_z_q16: az,
                    ..DroneAction::default()
                },
            )
            .unwrap();
    }
    let wb_marked = host.read_whiteboard().unwrap();
    let red_cells = wb_marked.iter().filter(|&&c| c == 2).count();
    assert!(
        red_cells >= 1,
        "physical stylus contact with whiteboard must write red ink (2) into state whiteboard[256]"
    );

    // Back off to z=0.60m and inspect via 48x32 fovea -> both white board (mat=16) and red ink (mat=18) visible!
    host.set_stylus_ink(0).unwrap();
    for _ in 0..45 {
        let dp = host.drone_proprio().unwrap();
        let ax = (((1.50 - dp.pos[0] as f32 / 65536.0) * 32.0 - dp.vel[0] as f32 / 65536.0 * 7.5)
            .clamp(-30.0, 30.0) * 65536.0) as i32;
        let ay = (((1.50 - dp.pos[1] as f32 / 65536.0) * 32.0 - dp.vel[1] as f32 / 65536.0 * 7.5)
            .clamp(-30.0, 30.0) * 65536.0) as i32;
        let az = (((0.60 - dp.pos[2] as f32 / 65536.0) * 32.0 - dp.vel[2] as f32 / 65536.0 * 7.5)
            .clamp(-30.0, 30.0) * 65536.0) as i32;
        let _ = host
            .step_drone(
                &engine,
                DroneAction {
                    thrust_x_q16: ax,
                    thrust_y_q16: ay,
                    thrust_z_q16: az,
                    ..DroneAction::default()
                },
            )
            .unwrap();
    }
    let fov_wb = host.render_fovea().unwrap();
    let white_px = fov_wb.mat.iter().filter(|&&m| m == 16).count();
    let red_px = fov_wb.mat.iter().filter(|&&m| m == 18).count();
    assert!(
        white_px > 200 && red_px >= 2,
        "48x32 fovea must clearly see whiteboard (white_px={white_px}, red_px={red_px})"
    );

    // Wipe whiteboard -> 0 red pixels!
    host.clear_whiteboard().unwrap();
    let fov_wiped = host.render_fovea().unwrap();
    assert_eq!(fov_wiped.mat.iter().filter(|&&m| m == 18).count(), 0);
}

#[test]
fn milestone11_multibody_magnus_switches_door_and_diffusion_grid() {
    use wrela_runtime::env3d::{
        DroneAction, DronePerturbation, M11Block, M11Config, M11ExtraBall, ObjectPropsConfig,
    };

    let engine = WrelaEngine::new().unwrap();
    let mut host = World3DHost::new(&engine, CurtainMode::Off).unwrap();

    // 1. Elastic Ball-Ball Momentum Conservation & Billiard Deflection
    let mut m11_bil = M11Config {
        enable: true,
        num_extra_balls: 1,
        ..M11Config::default()
    };
    m11_bil.extra_balls[0] = M11ExtraBall {
        pos: [0, 16384, (3.20 * 65536.0) as i32], // resting target ball at (0, 0.25m, 3.2m)
        vel: [0, 0, 0],
        mass_q16: 65536,
        spin_y_q16: 0,
    };
    let ep_bil = EpisodeConfig {
        ball_pos: [0, 16384, (1.50 * 65536.0) as i32],
        ball_vel: [0, 0, (6.0 * 65536.0) as i32], // cue ball rolling straight +Z into target ball!
        goal_x: 0,
        goal_z: (5.20 * 65536.0) as i32,
        goal_radius: 49152,
        barrier_x0: 0,
        barrier_x1: 0,
        barrier_y1: 0,
        barrier_z0: 0,
        ramp_x0: 0,
        ramp_x1: 0,
        ramp_slope_q16: 0,
        restitution_q16: 62259, // ~0.95 elastic
        m11: m11_bil,
        ..EpisodeConfig::default()
    };
    host.reset_drone(ep_bil, PerturbationConfig::default(), DronePerturbation::default())
        .unwrap();
    let mut hit_seen = false;
    for _ in 0..40 {
        let _ = host.step_drone(&engine, DroneAction::default()).unwrap();
        if host.host_eval_metrics().unwrap().hit_goal {
            hit_seen = true;
        }
    }
    let st_bil = host.m11_status().unwrap();
    assert!(st_bil[5] >= 1, "ball-ball elastic collision must occur (hits={})", st_bil[5]);
    let (eb, _) = host.host_read_m11_bodies().unwrap();
    assert!(
        eb[2] > (4.5 * 65536.0) as i32,
        "struck target ball 1 must accelerate forward into goal (z={:.2}m)",
        eb[2] as f32 / 65536.0
    );
    assert!(hit_seen, "billiard deflection of ball 1 must trigger hit_goal");

    // 2. Real Spin / Magnus Lateral Curve (spin_y > 0 curves +X vs spin_y == 0 straight!)
    let mut run_magnus = |spin_y: i32| -> f32 {
        let ep_mag = EpisodeConfig {
            ball_pos: [0, 65536, (1.0 * 65536.0) as i32],
            ball_vel: [0, (2.5 * 65536.0) as i32, (6.5 * 65536.0) as i32],
            barrier_x0: 0,
            barrier_x1: 0,
            barrier_y1: 0,
            barrier_z0: 0,
            ramp_x0: 0,
            ramp_x1: 0,
            ramp_slope_q16: 0,
            m11: M11Config {
                enable: true,
                ball0_spin_y_q16: spin_y,
                magnus_k_q16: 26214, // 0.40 Magnus coeff
                ..M11Config::default()
            },
            ..EpisodeConfig::default()
        };
        host.reset_drone(ep_mag, PerturbationConfig::default(), DronePerturbation::default())
            .unwrap();
        for _ in 0..24 {
            let _ = host.step_drone(&engine, DroneAction::default()).unwrap();
        }
        host.host_eval_metrics().unwrap().ball_x as f32 / 65536.0
    };
    let x_nospin = run_magnus(0);
    let x_posspin = run_magnus((3.0 * 65536.0) as i32);
    let x_negspin = run_magnus((-3.0 * 65536.0) as i32);
    assert!(x_nospin.abs() < 0.05, "zero-spin ball must fly straight (got {x_nospin:.3}m)");
    assert!(
        x_posspin > 0.65 && x_negspin < -0.65,
        "Magnus spin must curve ball laterally (+spin={x_posspin:.3}m, -spin={x_negspin:.3}m)"
    );

    // 3. Physical Switch `A AND B` + `A AND NOT B` Sliding Door Actuation
    let mut m11_door = M11Config {
        enable: true,
        num_blocks: 2,
        door_enable: true,
        door_logic_mode: 1, // A AND B
        door_gap_x0: (-0.75 * 65536.0) as i32,
        door_gap_x1: (0.75 * 65536.0) as i32,
        door_wall_z: (3.50 * 65536.0) as i32,
        door_wall_h: (2.80 * 65536.0) as i32,
        sw_a_x: (-1.60 * 65536.0) as i32,
        sw_a_z: (2.00 * 65536.0) as i32,
        sw_b_x: (1.60 * 65536.0) as i32,
        sw_b_z: (2.00 * 65536.0) as i32,
        ..M11Config::default()
    };
    // Only Block 0 sits on Switch A; Block 1 is off Switch B -> A=1, B=0 -> A AND B = CLOSED!
    m11_door.blocks[0] = M11Block {
        x: m11_door.sw_a_x,
        z: m11_door.sw_a_z,
        half_w: 22938,
        height: 32768,
        ..M11Block::default()
    };
    m11_door.blocks[1] = M11Block {
        x: (2.80 * 65536.0) as i32,
        z: (1.40 * 65536.0) as i32,
        half_w: 22938,
        height: 32768,
        ..M11Block::default()
    };
    let ep_closed = EpisodeConfig {
        ball_pos: [0, 16384, (1.20 * 65536.0) as i32],
        ball_vel: [0, 0, (6.0 * 65536.0) as i32],
        barrier_x0: 0,
        barrier_x1: 0,
        barrier_y1: 0,
        barrier_z0: 0,
        ramp_x0: 0,
        ramp_x1: 0,
        ramp_slope_q16: 0,
        m11: m11_door,
        ..EpisodeConfig::default()
    };
    host.reset_drone(ep_closed, PerturbationConfig::default(), DronePerturbation::default())
        .unwrap();
    for _ in 0..25 {
        let _ = host.step_drone(&engine, DroneAction::default()).unwrap();
    }
    let st_c = host.m11_status().unwrap();
    assert_eq!((st_c[1], st_c[2], st_c[3]), (1, 0, 0), "A=1,B=0 under A AND B must stay CLOSED");
    assert!(
        host.host_eval_metrics().unwrap().ball_z < (3.50 * 65536.0) as i32,
        "closed solid door must physically block ball from crossing z=3.5m"
    );

    // Now switch logic to `A AND NOT B` (mode=3) with same A=1, B=0 -> door OPENS and ball passes through!
    let mut ep_open = ep_closed;
    ep_open.m11.door_logic_mode = 3; // A AND NOT B -> TRUE when A=1, B=0!
    host.reset_drone(ep_open, PerturbationConfig::default(), DronePerturbation::default())
        .unwrap();
    // Wait 10 ticks for sliding door to open, then roll ball through doorway!
    let mut ep_open_ready = ep_open;
    ep_open_ready.ball_pos = [0, 16384, (0.60 * 65536.0) as i32];
    ep_open_ready.ball_vel = [0, 0, (5.5 * 65536.0) as i32];
    host.reset_drone(ep_open_ready, PerturbationConfig::default(), DronePerturbation::default())
        .unwrap();
    for _ in 0..36 {
        let _ = host.step_drone(&engine, DroneAction::default()).unwrap();
    }
    let st_o = host.m11_status().unwrap();
    assert_eq!((st_o[1], st_o[2], st_o[3]), (1, 0, 1), "A=1,B=0 under A AND NOT B must OPEN door");
    assert!(
        host.host_eval_metrics().unwrap().ball_z > (4.20 * 65536.0) as i32,
        "opened sliding door must allow ball to pass cleanly beyond z=3.5m (got {:.2}m)",
        host.host_eval_metrics().unwrap().ball_z as f32 / 65536.0
    );

    // 4. 16x4x16 Integer 3D Diffusion Grid: blocked by solid wall, flows around through open LEFT doorway gap!
    let ep_diff = EpisodeConfig {
        barrier_x0: 0,
        barrier_x1: 0,
        barrier_y1: 0,
        barrier_z0: 0,
        ramp_x0: 0,
        ramp_x1: 0,
        ramp_slope_q16: 0,
        obj_props: ObjectPropsConfig {
            fire_x_q16: 0,
            fire_z_q16: (4.80 * 65536.0) as i32, // fire behind wall at z=4.8m
            fire_power_q16: (40.0 * 65536.0) as i32,
            odor_x_q16: 0,
            odor_z_q16: (4.80 * 65536.0) as i32,
            odor_strength_q16: (40.0 * 65536.0) as i32,
            drone_start_x_q16: 0,
            drone_start_y_q16: (0.75 * 65536.0) as i32,
            drone_start_z_q16: (2.20 * 65536.0) as i32,
            smoke_blind: true,
            ..ObjectPropsConfig::default()
        },
        m11: M11Config {
            enable: true,
            num_blocks: 1,
            door_enable: true,
            door_logic_mode: 0, // A -> block sits on A so doorway is OPEN!
            door_gap_x0: (-2.80 * 65536.0) as i32, // OPEN GAP ON LEFT SIDE [-2.8, -1.2]m!
            door_gap_x1: (-1.20 * 65536.0) as i32,
            door_wall_z: (3.20 * 65536.0) as i32,
            door_wall_h: (3.80 * 65536.0) as i32,
            sw_a_x: (3.20 * 65536.0) as i32,
            sw_a_z: (1.00 * 65536.0) as i32,
            blocks: [
                M11Block {
                    x: (3.20 * 65536.0) as i32,
                    z: (1.00 * 65536.0) as i32,
                    half_w: 22938,
                    height: 32768,
                    ..M11Block::default()
                },
                M11Block::default(),
            ],
            diffusion_enable: true,
            ..M11Config::default()
        },
        ..EpisodeConfig::default()
    };
    host.reset_drone(ep_diff, PerturbationConfig::default(), DronePerturbation::default())
        .unwrap();
    // Advance 10 physics ticks to slide door open, then settle 50 diffusion steps!
    for _ in 0..10 {
        let _ = host.step_drone(&engine, DroneAction::default()).unwrap();
    }
    host.step_diffusion(50).unwrap();
    let (dh, ds) = host.host_read_diffusion_grids().unwrap();
    // Wall sits at z=3.2m (vz=6). Right side at (vx=12, vz=6) is SOLID -> heat MUST be 0!
    assert_eq!(dh[6 * 16 + 12], 0, "solid wall voxel must have 0 diffused heat");
    // In front of wall (vz=4, z=2.25m): LEFT gap side (vx=4, x=-1.75m) MUST be much hotter/smellier than RIGHT solid side (vx=12, x=+2.25m)!
    let left_h = dh[4 * 16 + 4];
    let right_h = dh[4 * 16 + 12];
    let left_s = ds[4 * 16 + 4];
    let right_s = ds[4 * 16 + 12];
    assert!(
        left_h > right_h * 2 + 50 && left_s > right_s * 2 + 50,
        "16x4x16 diffusion must wrap around wall through open LEFT gap (heat L={left_h} vs R={right_h}, smell L={left_s} vs R={right_s})"
    );
    // And drone's strictly local thermal skin at x=0 MUST feel warmer on -X (left face [1]) than +X (right face [0])!
    let obs_d = host.observe().unwrap();
    assert!(
        obs_d.thermal[1] > obs_d.thermal[0],
        "local hull thermal skin -X ({}) must be warmer than +X ({}) pointing toward open left gap!",
        obs_d.thermal[1],
        obs_d.thermal[0]
    );
}

#[test]
fn section_j_observe_is_state_pure_and_snapshot_restores_host_and_run_triggers() {
    use wrela_runtime::env3d::{DroneAction, DronePerturbation};

    let engine = WrelaEngine::new().unwrap();
    let mut host = World3DHost::new(&engine, CurtainMode::On).unwrap();
    let ep = EpisodeConfig::default();

    // J1: Calling observe() 0x vs 5x must NOT mutate physical `state_hash`!
    let _ = host
        .reset_drone(ep, PerturbationConfig::default(), DronePerturbation::default())
        .unwrap();
    let h_before = host.state_hash().unwrap();
    for _ in 0..5 {
        let _ = host.observe().unwrap();
    }
    let h_after = host.state_hash().unwrap();
    assert_eq!(
        h_before, h_after,
        "observe() MUST be pure with respect to physical state_hash (0x vs 5x observe)"
    );

    // J2: Full snapshot/restore must restore state + input buffers + host `last_run_trigger` & `scramble_seed`,
    //     replay bit-identically, and still fire physical `RUN` triggers after rollback!
    let fly_to = |host: &mut World3DHost, tx: f32, ty: f32, tz: f32, ticks: usize| {
        let mut fired = false;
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
                        grab: false,
                    },
                )
                .unwrap();
            if run_ev.is_some() {
                fired = true;
            }
        }
        fired
    };

    // Position drone right in front of RUN key (kid 19: x=-0.99, y=1.93) and snapshot BEFORE pressing RUN
    fly_to(&mut host, -0.99, 1.93, 1.20, 28);
    let snap_pre_run = host.snapshot_state().unwrap();
    let h_pre_run = host.state_hash().unwrap();

    // Press RUN -> triggers event #1 and advances state
    let fired_1 = fly_to(&mut host, -0.99, 1.93, 1.54, 18);
    assert!(fired_1, "first physical RUN press must trigger compile/parse event");
    let h_post_run_1 = host.state_hash().unwrap();

    // Roll back to `snap_pre_run` -> state hash matches AND pressing RUN again MUST STILL FIRE!
    host.restore_state(&snap_pre_run).unwrap();
    assert_eq!(host.state_hash().unwrap(), h_pre_run);
    let fired_2 = fly_to(&mut host, -0.99, 1.93, 1.54, 18);
    assert!(
        fired_2,
        "physical RUN press MUST still fire after snapshot rollback (last_run_trigger restored)"
    );
    assert_eq!(
        host.state_hash().unwrap(),
        h_post_run_1,
        "forward replay after snapshot rollback must be bit-identical"
    );

    // Scramble seed determinism across resets: identical episode seed yields identical scrambled curtain
    let mut h_scr = World3DHost::new(&engine, CurtainMode::Scrambled).unwrap();
    let o1 = h_scr.reset(ep, PerturbationConfig::default()).unwrap();
    let _ = h_scr.observe().unwrap();
    let o2 = h_scr.reset(ep, PerturbationConfig::default()).unwrap();
    assert_eq!(
        o1.curtain.unwrap().outer_state_hash,
        o2.curtain.unwrap().outer_state_hash,
        "reset() must reset scramble_seed deterministically per episode"
    );
}

#[test]
fn section_r2_oracle_barrier_no_mat10_no_budget_leak_and_live_telemetry() {
    use wrela_runtime::env3d::{AgentObs, EvalOnly, ObjectPropsConfig, PhysicsLaw};

    let engine = WrelaEngine::new().unwrap();
    let mut host = World3DHost::new(&engine, CurtainMode::On).unwrap();

    // A3: Changing motor_speed_scale produces ZERO mat=10 beacon pixels in mirror or eye rays!
    for &scale in &[45_875i32, 65_536, 85_197] {
        let pert = PerturbationConfig {
            motor_yaw_bias_bam: 1500,
            cam_yaw_offset_bam: 0,
            motor_speed_scale_q16: scale,
            tick_budget_override: 3,
        };
        let obs: AgentObs = host.reset(EpisodeConfig::default(), pert).unwrap();
        assert!(
            obs.eye_mat.iter().all(|&m| m != 10),
            "eye_mat must never contain removed mat=10 beacon"
        );
        let curt = obs.curtain.as_ref().expect("curtain ON");
        assert!(
            curt.mirror_mat.iter().all(|&m| m != 10),
            "mirror_mat must never contain removed mat=10 speed-scale beacon"
        );
    }

    // A2 & A5: Hidden tick_budget_override and compute_rollout_budget MUST NOT leak into compute[*] or curtain!
    let ep_low = EpisodeConfig {
        obj_props: ObjectPropsConfig {
            compute_rollout_budget: 4,
            ..ObjectPropsConfig::default()
        },
        ..EpisodeConfig::default()
    };
    let ep_high = EpisodeConfig {
        obj_props: ObjectPropsConfig {
            compute_rollout_budget: 72,
            ..ObjectPropsConfig::default()
        },
        ..EpisodeConfig::default()
    };
    let p_low = PerturbationConfig {
        tick_budget_override: 2,
        ..PerturbationConfig::default()
    };
    let p_high = PerturbationConfig {
        tick_budget_override: 8,
        ..PerturbationConfig::default()
    };
    let o_low = host.reset(ep_low, p_low).unwrap();
    let o_high = host.reset(ep_high, p_high).unwrap();
    assert_eq!(o_low.compute[1], o_high.compute[1], "tick_budget_override must not leak into compute[1]");
    assert_eq!(o_low.compute[3], 0, "compute_rollout_budget must not leak into compute[3]");
    assert_eq!(o_high.compute[3], 0, "compute_rollout_budget must not leak into compute[3]");

    // A7: Hidden global wind / attractor constants MUST NOT leak into stationary field[0..6]!
    let ep_wind = EpisodeConfig {
        wind_x: 327_680, // +5.0 m/s^2 global wind
        law: PhysicsLaw::WindShearWall,
        law_param0: 262_144,
        law_param1: 131_072,
        ..EpisodeConfig::default()
    };
    let o_wind = host.reset(ep_wind, PerturbationConfig::default()).unwrap();
    assert!(
        o_wind.field[0].abs() < 40_000 && o_wind.field[3] == 0 && o_wind.field[5] == 0,
        "stationary field sense must not leak global wind/attractor constants: {:?}",
        o_wind.field
    );

    // A9: Pure RGB+Depth+IR tensor exists with exact shape (5 * 192 = 960) and finite normalized values
    let rgb_d_ir = o_wind.eye_rgb_depth_ir_f32();
    assert_eq!(rgb_d_ir.len(), 192 * 5);
    assert!(rgb_d_ir.iter().all(|v| v.is_finite()));

    // Dead telemetry remediation: recording measured compile_us and sim_residual_q16 surfaces live > 0 values!
    host.record_inner_compile_us(1_850);
    host.record_sim_residual_q16(16_384);
    let o_tel = host.observe().unwrap();
    assert!(o_tel.compute[2] > 0, "last_inner_compile_us must be live > 0, got {}", o_tel.compute[2]);
    assert!(
        o_tel.meta_sense[0] > 0 && o_tel.curtain.as_ref().unwrap().last_sim_residual_q16 > 0,
        "last_sim_residual_q16 must be live > 0"
    );

    // Type-level EvalOnly accessor returns ground truth strictly via explicit eval_only()
    let eval_bundle: EvalOnly = host.eval_only().unwrap();
    assert_eq!(eval_bundle.episode.wind_x, 327_680);
}
