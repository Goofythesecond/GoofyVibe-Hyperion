//! Minecraft 26.3 physics simulator, 36 survival arenas, procedural stress generator & batch runner.

pub mod adversarial;
pub mod arenas;
pub mod physics;
pub mod presets;
pub mod real_world;
pub mod runner;

#[cfg(test)]
mod tests {
    use std::path::Path;

    use hyperion_core::config::HyperionConfig;
    use hyperion_core::exec::executor::{ExecState, HyperionExecutor, PlayerSnapshot};
    use hyperion_core::math::{BlockPos3i, wrap_degrees_f32};
    use hyperion_core::voxel::{
        FLAG_LOADED, FLAG_PENALTY_LOW, FLAG_SAMPLED, SlabWorld, VoxelWorld, cell_block_height,
        cell_fence, cell_solid,
    };

    use crate::adversarial::{
        AdversarialId, build_adversarial, run_adversarial_suite,
    };
    use crate::arenas::{ArenaId, build_arena};
    use crate::physics::{SimConfig, run_simulation};
    use crate::presets::MovementPreset;
    use crate::real_world::run_real_world_wander_batch;

    #[test]
    fn headhitter_tunnel_achieves_boosted_speed() {
        let (w, sim) = build_arena(ArenaId::HeadhitterTunnelSprint);
        let m = run_simulation(&w, &sim, &HyperionConfig::default(), None);
        println!("[TEST headhitter] arrived={} speed={:.2} b/s hh_hops={} ticks={}", m.arrived, m.avg_speed_bps, m.head_hitter_hops, m.ticks);
        assert!(m.arrived, "Head-hitter tunnel failed: {:?}", m.anomalies);
        assert!(m.head_hitter_hops >= 3, "Expected head-hitter hops >= 3, got {}", m.head_hitter_hops);
        assert!(m.avg_speed_bps >= 6.8, "Expected boosted head-hitter speed >= 6.8 b/s, got {:.2}", m.avg_speed_bps);
    }

    #[test]
    fn sprint_swim_river_uses_swimming_pose_not_space_bobbing() {
        let (w, sim) = build_arena(ArenaId::SprintSwimRiverLong);
        let m = run_simulation(&w, &sim, &HyperionConfig::default(), None);
        println!("[TEST sprint_swim] arrived={} speed={:.2} b/s swim_pose_ticks={}/{} min_air={}", m.arrived, m.avg_speed_bps, m.sprint_swim_ticks, m.ticks, m.min_air);
        assert!(m.arrived, "Sprint swim river failed: {:?}", m.anomalies);
        assert!(m.sprint_swim_ticks >= 30, "Expected true sprint-swim pose ticks >= 30, got {}", m.sprint_swim_ticks);
        assert!(m.avg_speed_bps >= 4.2, "Expected fast sprint-swim speed >= 4.2 b/s (not 2.2 b/s bobbing!), got {:.2}", m.avg_speed_bps);
    }

    #[test]
    fn one_block_parkour_zero_sneak_continuous_sprint() {
        let (w, sim) = build_arena(ArenaId::OneBlockParkourNoSneak);
        let m = run_simulation(&w, &sim, &HyperionConfig::default(), None);
        println!("[TEST 1blk_parkour] arrived={} ground_sneak={} sprint={:.1}% ticks={}", m.arrived, m.ground_sneak_ticks, m.sprint_pct, m.ticks);
        assert!(m.arrived, "1-block parkour failed: {:?}", m.anomalies);
        assert_eq!(m.ground_sneak_ticks, 0, "NEVER sneak on 1-block parkour!");
    }

    #[test]
    fn talisman_step_mountain_zero_jumps() {
        let (w, sim) = build_arena(ArenaId::TalismanStepMountain);
        let m = run_simulation(&w, &sim, &HyperionConfig::default(), None);
        println!("[TEST talisman_mtn] arrived={} jumps={} speed={:.2} b/s", m.arrived, m.jump_count, m.avg_speed_bps);
        assert!(m.arrived, "Talisman mountain failed: {:?}", m.anomalies);
        assert_eq!(m.jump_count, 0, "1-block step talisman should climb with zero jumps!");
    }

    #[test]
    fn top_slab_corridor_and_snow_layers_pass_clean() {
        let (w1, s1) = build_arena(ArenaId::TopSlabLowCorridor);
        let m1 = run_simulation(&w1, &s1, &HyperionConfig::default(), None);
        assert!(m1.arrived, "Top-slab low corridor failed: {:?}", m1.anomalies);

        let (w2, s2) = build_arena(ArenaId::SnowLayersSlope);
        let m2 = run_simulation(&w2, &s2, &HyperionConfig::default(), None);
        assert!(m2.arrived, "Snow layers slope failed: {:?}", m2.anomalies);
        assert!(m2.damage_taken <= 0.01, "Took powder snow damage: {}", m2.damage_taken);
    }

    #[test]
    fn oblique_rolling_terrain_sprint_jumps() {
        let mut w = SlabWorld::new(0, 255, true);
        w.fill_box(-4, 62, -34, 44, 64, 6, cell_solid());
        w.fill_box(12, 65, -34, 23, 65, 6, cell_solid());
        let sim = SimConfig {
            name: "oblique_rolling_terrain".to_string(),
            preset: MovementPreset::Vanilla,
            start: BlockPos3i::new(0, 65, 0),
            goal: BlockPos3i::new(36, 65, -28),
            initial_yaw: -140.0,
            max_ticks: 300,
            cam_frames_per_tick: 3,
            sensitivity: 0.5,
            seed: 4242,
            expect_water: false,
            forbid_damage: true,
            dynamic_wall_tick: None,
            dynamic_wall_pos: None,
            record_telemetry: true,
            forced_solver: None,
            perturbations: Vec::new(),
        };
        let m = run_simulation(&w, &sim, &HyperionConfig::default(), None);
        println!(
            "[TEST oblique_rolling] arrived={} jumps={} speed={:.2} b/s ticks={} dmg={} sneak={}",
            m.arrived, m.jump_count, m.avg_speed_bps, m.ticks, m.damage_taken, m.ground_sneak_ticks
        );
        assert!(m.arrived, "Oblique rolling terrain failed: {:?}", m.anomalies);
        assert!(m.jump_count >= 5, "Expected continuous sprint-jumping (>= 5 jumps), got {}", m.jump_count);
        assert!(m.avg_speed_bps >= 6.2, "Expected sprint-jump speed >= 6.2 b/s, got {:.2}", m.avg_speed_bps);
        assert!(m.damage_taken <= 0.01, "Expected zero damage, got {}", m.damage_taken);
        assert_eq!(m.ground_sneak_ticks, 0, "Expected zero ground sneak ticks");
    }

    #[test]
    fn partial_plan_unreachable_terminates_without_replan_storm() {
        let mut w = SlabWorld::new(0, 255, true);
        w.fill_box(-2, 63, -2, 20, 63, 2, cell_solid());
        // Unreachable floating pillar 6 blocks up
        w.set_cell(12, 69, 0, cell_solid());

        let mut exec = HyperionExecutor::new(HyperionConfig::default(), 99);
        let mut snap = PlayerSnapshot {
            x: 0.5,
            y: 64.0,
            z: 0.5,
            on_ground: true,
            ..Default::default()
        };
        let started = exec.start_to(&snap, BlockPos3i::new(12, 70, 0), &w, None);
        assert!(started, "Expected partial plan start to succeed");

        let mut ticks_taken = 0;
        let mut max_tick_ns = 0u64;
        for _ in 0..120 {
            let inp = exec.tick(&snap, &w);
            let dbg = exec.debug_snapshot();
            max_tick_ns = max_tick_ns.max(dbg.last_tick_nanos);
            ticks_taken += 1;
            if exec.state != ExecState::Executing {
                break;
            }
            if inp.forward {
                let rad = (snap.yaw as f64).to_radians();
                snap.x = (snap.x + -rad.sin() * 0.21).min(12.5);
                snap.z += rad.cos() * 0.21;
                snap.vx = -rad.sin() * 0.14;
                snap.vz = rad.cos() * 0.14;
            }
            let aim = exec.step_camera(&snap, snap.x, snap.y, snap.z, 0.05, 0.5, false, &w);
            snap.yaw = aim.yaw;
            snap.pitch = aim.pitch;
        }
        assert_ne!(exec.state, ExecState::Executing, "Unreachable Partial route must terminate cleanly");
        assert!(ticks_taken < 120, "Took too long to terminate Partial route: {ticks_taken}");
        assert!(max_tick_ns < 15_000_000, "Partial tick stalled: {max_tick_ns} ns");
    }

    #[test]
    fn dirt_path_step_1_0_recovers_cleanly() {
        let mut w = SlabWorld::new(0, 255, true);
        let dirt_path = cell_block_height(0.9375);
        // Village dirt_path street stepping onto +1 full block grass curb (1.0625 delta > exact 1.0 step)
        w.fill_box(-2, 64, -3, 10, 64, 3, dirt_path);
        w.fill_box(11, 64, -3, 24, 65, 3, cell_solid());
        w.fill_box(25, 64, -3, 30, 65, 3, cell_solid());
        w.fill_box(16, 65, -2, 22, 65, 2, dirt_path);
        w.fill_box(23, 66, -2, 30, 66, 2, cell_solid());

        let sim = SimConfig {
            name: "dirt_path_step_1_0".to_string(),
            preset: MovementPreset::StepTalismanExact,
            start: BlockPos3i::new(0, 65, 0),
            goal: BlockPos3i::new(28, 67, 0),
            initial_yaw: -90.0,
            max_ticks: 260,
            cam_frames_per_tick: 3,
            sensitivity: 0.5,
            seed: 919,
            expect_water: false,
            forbid_damage: true,
            dynamic_wall_tick: None,
            dynamic_wall_pos: None,
            record_telemetry: false,
            forced_solver: None,
            perturbations: Vec::new(),
        };
        let m = run_simulation(&w, &sim, &HyperionConfig::default(), None);
        assert!(m.arrived, "Dirt path step 1.0 failed: {} {:?}", m.reason, m.anomalies);
    }

    #[test]
    fn narrow_fence_and_soul_sand_physics() {
        let mut w = SlabWorld::new(0, 255, true);
        w.fill_box(-2, 64, -6, 30, 64, 6, cell_solid());
        // Soul sand slowdown strip down middle z = -1..=1
        let soul_sand = FLAG_SAMPLED | FLAG_LOADED | FLAG_PENALTY_LOW | 112;
        w.fill_box(8, 64, -1, 14, 64, 1, soul_sand);
        // Connected fence barrier with narrow side gap at z = 4..=5
        for z in -5..=3 {
            w.set_cell(18, 65, z, cell_fence());
        }
        let sim = SimConfig {
            name: "fence_and_soul_sand".to_string(),
            preset: MovementPreset::Vanilla,
            start: BlockPos3i::new(0, 65, 0),
            goal: BlockPos3i::new(27, 65, 0),
            initial_yaw: -90.0,
            max_ticks: 300,
            cam_frames_per_tick: 3,
            sensitivity: 0.5,
            seed: 515,
            expect_water: false,
            forbid_damage: true,
            dynamic_wall_tick: None,
            dynamic_wall_pos: None,
            record_telemetry: false,
            forced_solver: None,
            perturbations: Vec::new(),
        };
        let m = run_simulation(&w, &sim, &HyperionConfig::default(), None);
        assert!(m.arrived, "Fence/soul sand route failed: {} {:?}", m.reason, m.anomalies);
    }

    #[test]
    fn real_world_hsw_smoke_if_present() {
        let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../build/real_overworld.hsw");
        if !path.exists() {
            return;
        }
        let w = SlabWorld::load_hsw(&path).expect("load real_overworld.hsw");
        assert!(w.is_solid_support(0, 68, 0), "Expected solid block at (0, 68, 0)");
        assert!(w.is_passable(0, 69, 0), "Expected air at (0, 69, 0)");
        let summary = run_real_world_wander_batch(
            &w,
            12345,
            8,
            &MovementPreset::REAL_WORLD_MIX,
            &HyperionConfig::default(),
            None,
            false,
        );
        assert_eq!(summary.total_runs, 8);
        assert!(
            summary.arrived_runs >= 6,
            "Expected >= 6/8 real-world smoke legs arrived, got {}/{}",
            summary.arrived_runs,
            summary.total_runs
        );
    }

    #[test]
    fn adversarial_knockback_skips_without_backtracking() {
        let cfg = HyperionConfig::default();
        for id in [
            AdversarialId::AdvForwardKnockbackPlains,
            AdversarialId::AdvSCurveShortcutHijack,
            AdversarialId::AdvOvershootHillJump,
            AdversarialId::AdvDoubleChaosCanyonHills,
        ] {
            let (w, sim) = build_adversarial(id);
            let m = run_simulation(&w, &sim, &cfg, None);
            assert!(m.arrived, "{} failed: {} {:?}", id.name(), m.reason, m.anomalies);
            assert!(
                m.cursor_skips_count >= 1,
                "{} expected cursor_skips >= 1, got {}",
                id.name(),
                m.cursor_skips_count
            );
            assert!(
                m.backtrack_ticks <= 4,
                "{} excessive backtrack_ticks={}",
                id.name(),
                m.backtrack_ticks
            );
            assert_eq!(
                m.yaw_reversal_snaps, 0,
                "{} unexpected yaw_reversal_snaps={}",
                id.name(),
                m.yaw_reversal_snaps
            );
        }
        for id in [
            AdversarialId::AdvParkourPillarOvershoot,
            AdversarialId::AdvWaterCurrentDrift,
        ] {
            let (w, sim) = build_adversarial(id);
            let m = run_simulation(&w, &sim, &cfg, None);
            assert!(m.arrived, "{} failed: {} {:?}", id.name(), m.reason, m.anomalies);
            assert!(
                m.backtrack_ticks <= 4,
                "{} excessive backtrack_ticks={}",
                id.name(),
                m.backtrack_ticks
            );
            assert_eq!(
                m.yaw_reversal_snaps, 0,
                "{} unexpected yaw_reversal_snaps={}",
                id.name(),
                m.yaw_reversal_snaps
            );
        }
    }

    #[test]
    fn adversarial_suite_high_reliability() {
        let s = run_adversarial_suite(&HyperionConfig::default(), None);
        assert_eq!(s.total_runs, 12);
        assert!(
            s.arrived_runs >= 11,
            "Expected >= 11/12 adversarial courses arrived, got {}/{}",
            s.arrived_runs,
            s.total_runs
        );
        assert_eq!(s.total_ground_sneak_ticks, 0, "Zero ground sneak allowed");
    }

    #[test]
    fn turnaround_180_rotates_camera_before_walking() {
        let mut w = SlabWorld::new(0, 128, true);
        w.fill_box(-6, 60, -10, 40, 64, 10, cell_solid());
        let cfg = HyperionConfig::default();

        for (init_yaw, preset) in [
            (90.0_f32, MovementPreset::Vanilla),
            (120.0, MovementPreset::Vanilla),
            (65.0, MovementPreset::Vanilla),
            (90.0, MovementPreset::Speed2),
            (90.0, MovementPreset::GalateaMaxStep),
        ] {
            let sim = SimConfig {
                name: format!("turnaround_{}_{}", init_yaw as i32, preset.id()),
                preset,
                start: BlockPos3i::new(0, 65, 0),
                goal: BlockPos3i::new(30, 65, 0),
                initial_yaw: init_yaw,
                max_ticks: 240,
                cam_frames_per_tick: 3,
                sensitivity: 0.5,
                seed: 7,
                expect_water: false,
                forbid_damage: true,
                dynamic_wall_tick: None,
                dynamic_wall_pos: None,
                record_telemetry: true,
                forced_solver: None,
                perturbations: Vec::new(),
            };
            let m = run_simulation(&w, &sim, &cfg, None);
            assert!(m.arrived, "{} failed: {} {:?}", sim.name, m.reason, m.anomalies);
            assert_eq!(
                m.turnaround_backpedal_ticks, 0,
                "{} had turnaround_backpedal_ticks={}",
                sim.name, m.turnaround_backpedal_ticks
            );
            assert_eq!(
                m.turnaround_pre_rotate_move_ticks, 0,
                "{} had turnaround_pre_rotate_move_ticks={}",
                sim.name, m.turnaround_pre_rotate_move_ticks
            );

            let ticks = &m.telemetry.as_ref().expect("telemetry").ticks;
            let first_idx = ticks
                .iter()
                .position(|tk| (tk.keys_mask & 0b0000_1111) != 0)
                .expect("expected first moving tick");
            let first_tk = &ticks[first_idx];
            assert!(
                first_tk.tick <= 12,
                "{} took too long to start walking forward: first move at tick {}",
                sim.name,
                first_tk.tick
            );
            assert_eq!(
                first_tk.keys_mask & 0b0000_0010,
                0,
                "{} pressed S on first move tick {} (mask={:#x})",
                sim.name,
                first_tk.tick,
                first_tk.keys_mask
            );
            assert_ne!(
                first_tk.keys_mask & 0b0000_0001,
                0,
                "{} did not press W on first move tick {} (mask={:#x})",
                sim.name,
                first_tk.tick,
                first_tk.keys_mask
            );
            let yaw_before_move = if first_idx == 0 {
                init_yaw
            } else {
                ticks[first_idx - 1].yaw
            };
            let rel_before = wrap_degrees_f32(-90.0 - yaw_before_move).abs();
            assert!(
                rel_before < 85.0,
                "{} started moving at tick {} before rotating camera: yaw_before={:.1} rel={:.1}",
                sim.name,
                first_tk.tick,
                yaw_before_move,
                rel_before
            );
        }
    }

    #[test]
    fn goal_radius_arrives_cleanly_at_mach5_hill() {
        let mut w = SlabWorld::new(0, 128, true);
        w.fill_box(-4, 60, -10, 36, 64, 10, cell_solid());
        w.fill_box(8, 65, -8, 12, 65, 8, cell_solid());
        w.fill_box(13, 65, -8, 17, 66, 8, cell_solid());
        w.fill_box(18, 65, -8, 22, 67, 8, cell_solid());
        w.fill_box(23, 65, -8, 32, 69, 8, cell_solid());
        // Surround goal (26, 70, 0) with 1-block higher rim like mountain crest (301, 70, -179)
        w.fill_box(24, 70, -4, 30, 70, 4, cell_solid());
        w.set_cell(26, 70, 0, hyperion_core::voxel::cell_air());

        let mut cfg = HyperionConfig::default();
        cfg.goal_radius = 2.0;

        let sim = SimConfig {
            name: "goal_radius_mach5_hill".to_string(),
            preset: MovementPreset::GalateaMaxStep,
            start: BlockPos3i::new(0, 65, 0),
            goal: BlockPos3i::new(26, 70, 0),
            initial_yaw: -90.0,
            max_ticks: 160,
            cam_frames_per_tick: 3,
            sensitivity: 0.5,
            seed: 99,
            expect_water: false,
            forbid_damage: false,
            dynamic_wall_tick: None,
            dynamic_wall_pos: None,
            record_telemetry: false,
            forced_solver: None,
            perturbations: Vec::new(),
        };
        let m = run_simulation(&w, &sim, &cfg, None);
        assert!(m.arrived, "goal_radius_mach5_hill failed: {} {:?}", m.reason, m.anomalies);
        assert!(m.ticks <= 140, "Took too long ({} ticks) — expected fast radius arrival", m.ticks);
        assert!(m.replans <= 1, "Too many replans: {}", m.replans);
    }

    #[test]
    fn consecutive_routes_no_stale_teleport_or_freeze() {
        let mut w = SlabWorld::new(0, 128, true);
        w.fill_box(-20, 60, -20, 85, 64, 85, cell_solid());
        // Small obstacle ridge between (45,45) and (70,38)
        w.fill_box(55, 65, 36, 56, 67, 44, cell_solid());

        let mut cfg = HyperionConfig::default();
        cfg.goal_radius = 2.0;
        let mut exec = HyperionExecutor::new(cfg, 123);

        // Route 1 near (0, 65, 0) -> (20, 65, 0)
        let mut snap1 = PlayerSnapshot::default();
        snap1.x = 0.5;
        snap1.y = 65.0;
        snap1.z = 0.5;
        assert!(exec.start_to(&snap1, BlockPos3i::new(20, 65, 0), &w, None));
        for _ in 0..5 {
            let _ = exec.tick(&snap1, &w);
            snap1.x += 0.25;
        }

        // Simulate user stopping & moving 45+ blocks away before starting a new route facing 160° away
        let mut snap2 = PlayerSnapshot::default();
        snap2.x = 45.5;
        snap2.y = 65.0;
        snap2.z = 45.5;
        snap2.move_speed_scale = 5.0;
        snap2.max_jump_height = 5.2;
        snap2.native_step_height = 1.0625;
        // Target (70,65,38) from (45.5,45.5) is (-24.5, +7.5) -> desired_yaw ~ -73°, face +87° (160° off)
        snap2.yaw = 87.0;
        snap2.on_ground = true;

        assert!(exec.start_to(&snap2, BlockPos3i::new(70, 65, 38), &w, None));

        let mut zero_streak = 0u32;
        let mut max_zero_streak_after_10 = 0u32;
        for t in 1..=45 {
            let inp = exec.tick(&snap2, &w);
            if t <= 15 {
                assert_ne!(
                    exec.state,
                    ExecState::Stuck,
                    "Stale rubberband triggered Stuck at tick {}: {}",
                    t,
                    exec.last_collision().reason
                );
            }
            if t == 1 {
                assert_eq!(exec.replans, 0, "Stale prev_tick_pos fired rubberband replan on tick 1");
            }
            if exec.state == ExecState::Arrived {
                break;
            }
            // Step camera 3 subframes + simple ground kinematics
            for _ in 0..3 {
                let aim = exec.step_camera(&snap2, snap2.x, snap2.y, snap2.z, 0.05 / 3.0, 0.5, false, &w);
                snap2.yaw = aim.yaw;
                snap2.pitch = aim.pitch;
            }
            let fwd: f64 = (if inp.forward { 1.0 } else { 0.0 }) - (if inp.backward { 1.0 } else { 0.0 });
            let strf: f64 = (if inp.left { 1.0 } else { 0.0 }) - (if inp.right { 1.0 } else { 0.0 });
            let yrad = (snap2.yaw as f64).to_radians();
            let spd = if fwd.abs() > 0.0 || strf.abs() > 0.0 { 0.65 } else { 0.0 };
            let n = (fwd * fwd + strf * strf).sqrt().max(1.0);
            snap2.vx = ((-yrad.sin()) * fwd + yrad.cos() * strf) / n * spd;
            snap2.vz = (yrad.cos() * fwd + yrad.sin() * strf) / n * spd;
            snap2.x += snap2.vx;
            snap2.z += snap2.vz;

            if t > 10 && inp.key_mask() & 0x0F == 0 {
                zero_streak += 1;
                max_zero_streak_after_10 = max_zero_streak_after_10.max(zero_streak);
            } else {
                zero_streak = 0;
            }
        }
        assert!(
            max_zero_streak_after_10 < 10,
            "Zero-key stall streak {} ticks after tick 10",
            max_zero_streak_after_10
        );
    }

    #[test]
    fn galatea_forest_flow_no_stutter_and_low_bonks() {
        let mut w = SlabWorld::new(0, 128, true);
        // Rolling forest corridor with scattered oak trees & 1-block hills
        w.fill_box(-5, 60, -14, 52, 64, 14, cell_solid());
        w.fill_box(12, 65, -14, 24, 65, 14, cell_solid());
        w.fill_box(32, 65, -14, 42, 65, 14, cell_solid());
        let trees = [
            (8, 0),
            (15, 3),
            (19, -2),
            (25, 1),
            (30, -3),
            (36, 2),
            (40, -1),
        ];
        for (tx, tz) in trees {
            let gy = if (12..=24).contains(&tx) || (32..=42).contains(&tx) { 66 } else { 65 };
            for y in gy..=(gy + 4) {
                w.set_cell(tx, y, tz, cell_solid());
            }
            for dx in -1..=1 {
                for dz in -1..=1 {
                    if dx != 0 || dz != 0 {
                        w.set_cell(tx + dx, gy + 3, tz + dz, cell_solid());
                    }
                }
            }
        }

        let mut cfg = HyperionConfig::default();
        cfg.goal_radius = 2.0;

        let sim = SimConfig {
            name: "galatea_forest_flow".to_string(),
            preset: MovementPreset::GalateaMaxStep,
            start: BlockPos3i::new(0, 65, 0),
            goal: BlockPos3i::new(46, 65, 0),
            initial_yaw: -90.0,
            max_ticks: 160,
            cam_frames_per_tick: 3,
            sensitivity: 0.5,
            seed: 313,
            expect_water: false,
            forbid_damage: true,
            dynamic_wall_tick: None,
            dynamic_wall_pos: None,
            record_telemetry: true,
            forced_solver: None,
            perturbations: Vec::new(),
        };
        let m = run_simulation(&w, &sim, &cfg, None);
        let ticks = &m.telemetry.as_ref().expect("telemetry").ticks;
        let end_excl = ticks.len().saturating_sub(3);
        let mut cur_zero = 0u32;
        let mut max_zero_streak = 0u32;
        for tk in ticks.iter().take(end_excl) {
            if tk.tick > 12 && (tk.keys_mask & 0x0F) == 0 {
                cur_zero += 1;
                max_zero_streak = max_zero_streak.max(cur_zero);
            } else {
                cur_zero = 0;
            }
        }
        println!(
            "[TEST galatea_forest] arrived={} speed={:.2} b/s bonks={} max_zero_streak={} ticks={}",
            m.arrived, m.avg_speed_bps, m.wall_bonk_ticks, max_zero_streak, m.ticks
        );
        assert!(m.arrived, "galatea_forest_flow failed: {} {:?}", m.reason, m.anomalies);
        assert!(m.wall_bonk_ticks <= 5, "Too many wall bonks: {}", m.wall_bonk_ticks);
        assert!(m.avg_speed_bps >= 13.0, "Too slow at 500% forest flow: {:.2}", m.avg_speed_bps);
        assert!(
            max_zero_streak <= 3,
            "Mid-run keys=0 stutter streak too long: {} ticks",
            max_zero_streak
        );
    }

    #[test]
    fn vanilla_jump_boost1_still_sprint_jumps() {
        let mut w = SlabWorld::new(0, 128, true);
        w.fill_box(-4, 60, -8, 44, 64, 8, cell_solid());
        w.fill_box(14, 65, -8, 22, 65, 8, cell_solid());

        let sim = SimConfig {
            name: "vanilla_jump_boost1".to_string(),
            preset: MovementPreset::VanillaJump1,
            start: BlockPos3i::new(0, 65, 0),
            goal: BlockPos3i::new(38, 65, 0),
            initial_yaw: -90.0,
            max_ticks: 260,
            cam_frames_per_tick: 3,
            sensitivity: 0.5,
            seed: 777,
            expect_water: false,
            forbid_damage: true,
            dynamic_wall_tick: None,
            dynamic_wall_pos: None,
            record_telemetry: false,
            forced_solver: None,
            perturbations: Vec::new(),
        };
        let m = run_simulation(&w, &sim, &HyperionConfig::default(), None);
        println!(
            "[TEST vanilla_jb1] arrived={} jumps={} speed={:.2} b/s ticks={}",
            m.arrived, m.jump_count, m.avg_speed_bps, m.ticks
        );
        assert!(m.arrived, "vanilla_jump_boost1 failed: {:?}", m.anomalies);
        assert!(m.jump_count >= 3, "Expected sprint-jumps >= 3 with Jump Boost I, got {}", m.jump_count);
        assert!(m.avg_speed_bps >= 5.6, "Expected >= 5.6 b/s with Jump Boost I, got {:.2}", m.avg_speed_bps);
    }
}
