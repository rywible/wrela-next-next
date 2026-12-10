//! Phase 3A `WrelaVerse` Unit Tests:
//! Verifies all 8 emergent local integer physics rules, wired causal circuit DAGs,
//! body morphologies, mid-episode faults, and 100% `wrelac --audit` compliance
//! (`0 FP, 0 DIV/REM, 0 external imports`).

use wrela_runtime::wrelaverse::{
    compile_and_verify_wrelaverse, m_to_q16, q16_to_m, FaultKind, Phase, WrelaVerseAction,
    WrelaVerseHost, WrelaVerseProbe, WrelaVerseSpec, ARCHITECT_GENOME_LEN,
};
use wrela_runtime::WrelaEngine;

#[test]
fn emergent_ice_melts_to_water_and_extinguishes_fire_killing_light_heat_and_active_flag() {
    let engine = WrelaEngine::new().expect("engine");
    let spec = WrelaVerseSpec::showcase_ice_water_fire();
    let mut host = WrelaVerseHost::from_spec(&engine, spec).expect("load ice-water-fire");

    // Step 1 tick: Fire is active (phase=2 Gas, temp=480C), Ice is solid (phase=0, -10C),
    // Photocell sensor[0] sees fire light, forward hull thermal sensor feels fire heat!
    host.step_physics_only(WrelaVerseAction::default()).unwrap();
    let obs_before = host.observe().unwrap();
    let ents_before = host.read_entities_for_eval().unwrap();
    assert_eq!(ents_before[0][9], Phase::Solid as i32, "Entity 0 must start as SOLID Ice");
    assert_eq!(ents_before[1][9], Phase::Gas as i32, "Entity 1 must start as active Fire");
    let fire_temp_before = ents_before[1][8];
    let hull_heat_before = obs_before.therm_6face[4];
    let photocell_before = obs_before.local_led_vis[0];
    assert!(fire_temp_before > m_to_q16(400.0));
    assert!(hull_heat_before > m_to_q16(22.0), "Forward thermal skin must sense active fire");
    assert_eq!(photocell_before, 1, "Photocell must detect active fire light before extinguish");

    // Activate wired Heater via sensor[1] pressure pad probe -> Ice heats up and melts to LIQUID Water!
    host.apply_probe(WrelaVerseProbe::ToggleManualSensor {
        sensor_idx: 1,
        state: true,
    })
    .unwrap();
    for _ in 0..24 {
        host.step_physics_only(WrelaVerseAction::default()).unwrap();
    }
    let ents_melted = host.read_entities_for_eval().unwrap();
    let ev_melted = host.eval_metrics().unwrap();
    assert_eq!(ents_melted[0][9], Phase::Liquid as i32, "Heated Ice must melt into LIQUID Water");
    assert!(ev_melted.melt_count >= 1);

    // Push the melted Water into the active Fire -> Water flashes to Steam AND extinguishes Fire!
    host.apply_probe(WrelaVerseProbe::PushEntity {
        ent_idx: 0,
        ivx_q16: m_to_q16(1.3),
        ivy_q16: m_to_q16(1.2),
        ivz_q16: m_to_q16(4.8),
    })
    .unwrap();
    for _ in 0..28 {
        host.step_physics_only(WrelaVerseAction::default()).unwrap();
    }
    let obs_after = host.observe().unwrap();
    let ents_after = host.read_entities_for_eval().unwrap();
    let ev_after = host.eval_metrics().unwrap();
    assert!(ev_after.extinguish_count >= 1, "Liquid water colliding with fire must extinguish it");
    assert_eq!(ents_after[0][9], Phase::Gas as i32, "Water must flash into GAS steam");
    assert_eq!(ents_after[1][9], Phase::Shattered as i32, "Fire must transition to extinguished");
    assert!(
        ents_after[1][8] <= m_to_q16(25.0),
        "Fire temperature must drop back to ambient ({:.1} C)",
        q16_to_m(ents_after[1][8])
    );
    assert!(
        obs_after.therm_6face[4] < hull_heat_before - m_to_q16(1.0),
        "Hull thermal sensor must drop after fire is extinguished"
    );
    assert_eq!(
        obs_after.local_led_vis[0], 0,
        "Photocell light reading must drop to 0 once fire is extinguished"
    );

    // Bonus: test Water + Cryo -> Ice re-freezing!
    host.reset().unwrap();
    host.apply_probe(WrelaVerseProbe::PulseThermal {
        ent_idx: 0,
        delta_temp_q16: m_to_q16(45.0),
    })
    .unwrap();
    host.step_physics_only(WrelaVerseAction::default()).unwrap();
    assert_eq!(host.read_entities_for_eval().unwrap()[0][9], Phase::Liquid as i32);
    // Push liquid water onto Cryo pad at x=-2.4 -> cools below 0C and freezes back to SOLID Ice!
    host.apply_probe(WrelaVerseProbe::PushEntity {
        ent_idx: 0,
        ivx_q16: m_to_q16(-4.2),
        ivy_q16: 0,
        ivz_q16: 0,
    })
    .unwrap();
    for _ in 0..55 {
        host.step_physics_only(WrelaVerseAction::default()).unwrap();
    }
    assert_eq!(
        host.read_entities_for_eval().unwrap()[0][9],
        Phase::Solid as i32,
        "Liquid water cooled by Cryo pad must freeze back to SOLID Ice"
    );
}

#[test]
fn emergent_glass_shatter_emits_acoustic_spike_and_latches_circuit_door_open() {
    let engine = WrelaEngine::new().expect("engine");
    let spec = WrelaVerseSpec::showcase_glass_acoustic_door();
    let mut host = WrelaVerseHost::from_spec(&engine, spec).expect("load glass-acoustic");

    host.step_physics_only(WrelaVerseAction::default()).unwrap();
    let ev0 = host.eval_metrics().unwrap();
    assert!(!ev0.door_open[0], "Wired door must start CLOSED before glass shatters");
    assert_eq!(ev0.shatter_count, 0);

    // Launch heavy iron striker (entity 0) straight into transparent Glass pane (entity 1)!
    host.apply_probe(WrelaVerseProbe::PushEntity {
        ent_idx: 0,
        ivx_q16: 0,
        ivy_q16: m_to_q16(1.6),
        ivz_q16: m_to_q16(4.5),
    })
    .unwrap();

    let mut max_audio = 0i32;
    for _ in 0..24 {
        host.step_physics_only(WrelaVerseAction::default()).unwrap();
        let obs = host.observe().unwrap();
        max_audio = max_audio.max(obs.audio_stereo[0]).max(obs.audio_stereo[1]);
    }

    let ev1 = host.eval_metrics().unwrap();
    let ents1 = host.read_entities_for_eval().unwrap();
    assert!(ev1.shatter_count >= 1, "High-impulse iron striker must shatter Glass pane");
    assert_eq!(ents1[1][9], Phase::Shattered as i32, "Glass must transition to SHATTERED/passable");
    assert!(max_audio > 1024, "Shattering glass must emit a loud local stereo acoustic spike ({max_audio})");
    assert!(
        ev1.door_open[0],
        "AcousticMic -> RS Latch must latch SlidingDoor OPEN after glass shatter!"
    );
}

#[test]
fn magnetic_charge_curves_opposite_vs_like_charges_and_drives_photocell_circuit() {
    let engine = WrelaEngine::new().expect("engine");

    // 1. Opposite charges (+2.2 orb vs -3.0 fixed pillar at x=+1.4): orb must curve +X (ATTRACT)!
    let spec_attract = WrelaVerseSpec::showcase_magnetic_photocell();
    let mut host_att = WrelaVerseHost::from_spec(&engine, spec_attract.clone()).expect("load attract");
    let mut lamp_lit = false;
    let mut door_opened = false;
    for _ in 0..32 {
        host_att.step_physics_only(WrelaVerseAction::default()).unwrap();
        let ev = host_att.eval_metrics().unwrap();
        if ev.lamp_on {
            lamp_lit = true;
        }
        if ev.door_open[0] {
            door_opened = true;
        }
    }
    let x_attract = q16_to_m(host_att.read_entities_for_eval().unwrap()[0][1]);
    assert!(
        x_attract > 0.35,
        "Opposite charges must attract orb toward +X pillar (got x={x_attract:.3}m)"
    );
    assert!(lamp_lit, "Curved charged orb must trigger ChargeCoil -> LightLamp");
    assert!(door_opened, "Active LightLamp must trigger Photocell -> SlidingDoor");

    // 2. Flip fixed pillar to LIKE charge (+3.0): orb must curve -X (REPEL)!
    let mut spec_repel = spec_attract;
    spec_repel.entities[1].charge_q16 = m_to_q16(3.0);
    let mut host_rep = WrelaVerseHost::from_spec(&engine, spec_repel).expect("load repel");
    for _ in 0..32 {
        host_rep.step_physics_only(WrelaVerseAction::default()).unwrap();
    }
    let x_repel = q16_to_m(host_rep.read_entities_for_eval().unwrap()[0][1]);
    assert!(
        x_repel < -0.25,
        "Like charges must repel orb away toward -X (got x={x_repel:.3}m)"
    );
}

#[test]
fn morphology_ground_rover_and_mid_episode_faults_behave_physically() {
    let engine = WrelaEngine::new().expect("engine");
    let spec = WrelaVerseSpec::showcase_ground_rover_multiroom();
    let mut host = WrelaVerseHost::from_spec(&engine, spec).expect("load rover");

    // 1. Before fault_tick (24): command strong +Y lift AND +Z forward drive.
    // GroundRover must stay strictly grounded (y ~ 0.32m) while moving forward in +Z!
    for _ in 0..16 {
        host.step_physics_only(WrelaVerseAction {
            ax_q16: 0,
            ay_q16: m_to_q16(12.0),
            az_q16: m_to_q16(8.0),
            d_yaw_bam: 0,
            grab: false,
        })
        .unwrap();
    }
    let ev_pre = host.eval_metrics().unwrap();
    assert!(
        q16_to_m(ev_pre.drone_pos[1]) < 0.36,
        "GroundRover must remain grounded despite +Y thrust (y={:.3}m)",
        q16_to_m(ev_pre.drone_pos[1])
    );
    assert!(
        q16_to_m(ev_pre.drone_pos[2]) > 1.6,
        "GroundRover must drive forward along +Z before fault"
    );
    let x_pre = q16_to_m(ev_pre.drone_pos[0]);

    // 2. Advance past fault_tick=24 (SwappedXYAxes): commanding +Z thrust now accelerates along +X!
    for _ in 0..32 {
        host.step_physics_only(WrelaVerseAction {
            ax_q16: 0,
            ay_q16: 0,
            az_q16: m_to_q16(9.0),
            d_yaw_bam: 0,
            grab: false,
        })
        .unwrap();
    }
    let x_post = q16_to_m(host.eval_metrics().unwrap().drone_pos[0]);
    assert!(
        x_post > x_pre + 0.5,
        "SwappedXYAxes fault must redirect +Z thrust onto +X ({x_pre:.3} -> {x_post:.3})"
    );

    // 3. BlindedRGB fault zeroes eye_rgb after fault_tick while keeping eye_depth/eye_ir alive!
    let mut spec_blind = WrelaVerseSpec::from_seed(777);
    spec_blind.fault = FaultKind::BlindedRGB;
    spec_blind.fault_tick = 4;
    let mut hb = WrelaVerseHost::from_spec(&engine, spec_blind).expect("load blind");
    hb.step_physics_only(WrelaVerseAction::default()).unwrap();
    let rgb_ok = hb.observe().unwrap().eye_rgb.iter().any(|&v| v > 0);
    assert!(rgb_ok, "RGB eye must be active before BlindedRGB fault_tick");
    for _ in 0..5 {
        hb.step_physics_only(WrelaVerseAction::default()).unwrap();
    }
    let obs_blind = hb.observe().unwrap();
    assert!(
        obs_blind.eye_rgb.iter().all(|&v| v == 0),
        "BlindedRGB fault must zero RGB eye after fault_tick"
    );
    assert!(
        obs_blind.eye_depth.iter().any(|&d| d > 0) && obs_blind.eye_ir.iter().any(|&ir| ir > 0),
        "Depth and thermal IR must remain live during BlindedRGB fault"
    );
}

#[test]
fn procedural_seeds_and_architect_genomes_pass_audit_and_solvability_100pct() {
    let engine = WrelaEngine::new().expect("engine");
    for seed in 0..24u64 {
        let spec = WrelaVerseSpec::from_seed(10_000 + seed * 97);
        let (_, rep) = compile_and_verify_wrelaverse(&spec)
            .unwrap_or_else(|e| panic!("seed {seed} compile failed: {e}"));
        assert!(rep.audit_compliant, "seed {seed} failed 0 FP / 0 DIV / 0 imports audit!");
        assert!(rep.solvable, "seed {seed} failed solvability check: {}", rep.reason);

        // Verify Architect Genome round-trip produces an identical auditable spec!
        let g = spec.to_genome();
        assert_eq!(g.len(), ARCHITECT_GENOME_LEN);
        let spec2 = WrelaVerseSpec::from_genome(&g);
        let (_, rep2) = compile_and_verify_wrelaverse(&spec2).unwrap();
        assert!(rep2.audit_compliant && rep2.solvable);
    }

    // Verify O(1) snapshot_state / restore_state bit-exact determinism!
    let mut host = WrelaVerseHost::from_spec(&engine, WrelaVerseSpec::from_seed(4242)).unwrap();
    host.step_physics_only(WrelaVerseAction::default()).unwrap();
    let snap = host.snapshot_state().unwrap();
    let h0 = host.state_hash().unwrap();
    for _ in 0..10 {
        host.step_physics_only(WrelaVerseAction {
            ax_q16: m_to_q16(4.0),
            ay_q16: m_to_q16(-2.0),
            az_q16: m_to_q16(5.0),
            d_yaw_bam: 256,
            grab: false,
        })
        .unwrap();
    }
    let h1 = host.state_hash().unwrap();
    assert_ne!(h0, h1);
    host.restore_state(&snap).unwrap();
    assert_eq!(host.state_hash().unwrap(), h0, "WrelaVerse state rollback must be bit-exact!");
    // Forward replay after rollback must reproduce `h1` bit-identically!
    for _ in 0..10 {
        host.step_physics_only(WrelaVerseAction {
            ax_q16: m_to_q16(4.0),
            ay_q16: m_to_q16(-2.0),
            az_q16: m_to_q16(5.0),
            d_yaw_bam: 256,
            grab: false,
        })
        .unwrap();
    }
    assert_eq!(
        host.state_hash().unwrap(),
        h1,
        "WrelaVerse forward replay after snapshot restore must be bit-exact!"
    );
}
