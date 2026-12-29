//! Adversarial node-skipping perturbation gauntlet (`AdversarialId::ALL`) + real-world chaos runner.
//!
//! Intentionally injects forward shoves, sideways tree shoves, S-curve manual input hijacks,
//! hill/parkour overshoots, server TPS lag-spike glides, and water cross-currents so a naive
//! cursor-following executor either backtracks/snaps or proves smooth forward node skipping!

use hyperion_core::config::HyperionConfig;
use hyperion_core::math::{BlockPos3i, SplitMix64, mc_yaw_deg, wrap_degrees_f32};
use hyperion_core::voxel::{SlabWorld, cell_air, cell_ice, cell_solid, cell_water};

use crate::physics::{SimConfig, SimMetrics, SimPerturbation, run_simulation};
use crate::presets::MovementPreset;
use crate::real_world::collect_real_world_anchors;
use crate::runner::{BatchSummary, summarize};

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum AdversarialId {
    AdvForwardKnockbackPlains,
    AdvSidewaysShoveForest,
    AdvSCurveShortcutHijack,
    AdvOvershootHillJump,
    AdvOvershootDownhillDrop,
    AdvLagSpikeIceSkid,
    AdvKnockbackPastGapJump,
    AdvGalateaMach5Shove,
    AdvTalismanRidgeSidestep,
    AdvWaterCurrentDrift,
    AdvParkourPillarOvershoot,
    AdvDoubleChaosCanyonHills,
}

impl AdversarialId {
    pub const ALL: [Self; 12] = [
        Self::AdvForwardKnockbackPlains,
        Self::AdvSidewaysShoveForest,
        Self::AdvSCurveShortcutHijack,
        Self::AdvOvershootHillJump,
        Self::AdvOvershootDownhillDrop,
        Self::AdvLagSpikeIceSkid,
        Self::AdvKnockbackPastGapJump,
        Self::AdvGalateaMach5Shove,
        Self::AdvTalismanRidgeSidestep,
        Self::AdvWaterCurrentDrift,
        Self::AdvParkourPillarOvershoot,
        Self::AdvDoubleChaosCanyonHills,
    ];

    pub const fn name(self) -> &'static str {
        match self {
            Self::AdvForwardKnockbackPlains => "adv_fwd_kb_plains",
            Self::AdvSidewaysShoveForest => "adv_side_shove_forest",
            Self::AdvSCurveShortcutHijack => "adv_scurve_hijack",
            Self::AdvOvershootHillJump => "adv_overshoot_hill",
            Self::AdvOvershootDownhillDrop => "adv_overshoot_drop",
            Self::AdvLagSpikeIceSkid => "adv_lag_ice_skid",
            Self::AdvKnockbackPastGapJump => "adv_kb_past_gap",
            Self::AdvGalateaMach5Shove => "adv_galatea_mach5_shove",
            Self::AdvTalismanRidgeSidestep => "adv_talisman_sidestep",
            Self::AdvWaterCurrentDrift => "adv_water_current",
            Self::AdvParkourPillarOvershoot => "adv_parkour_overshoot",
            Self::AdvDoubleChaosCanyonHills => "adv_double_chaos_hills",
        }
    }
}

fn place_adv_tree(w: &mut SlabWorld, x: i32, base_y: i32, z: i32) {
    for y in base_y..=(base_y + 4) {
        w.set_cell(x, y, z, cell_solid());
    }
    for dx in -1..=1 {
        for dz in -1..=1 {
            if dx == 0 && dz == 0 {
                continue;
            }
            w.set_cell(x + dx, base_y + 3, z + dz, cell_solid());
        }
    }
}

pub fn build_adversarial(id: AdversarialId) -> (SlabWorld, SimConfig) {
    let mut w = SlabWorld::new(0, 255, true);
    let base_y = 64;
    let mut cfg = SimConfig {
        name: id.name().to_string(),
        preset: MovementPreset::Vanilla,
        start: BlockPos3i::new(0, base_y + 1, 0),
        goal: BlockPos3i::new(36, base_y + 1, 0),
        initial_yaw: -90.0,
        max_ticks: 420,
        cam_frames_per_tick: 3,
        sensitivity: 0.5,
        seed: (id as u64 + 1) * 7919 + 11,
        expect_water: false,
        forbid_damage: false,
        dynamic_wall_tick: None,
        dynamic_wall_pos: None,
        record_telemetry: false,
        forced_solver: None,
        perturbations: Vec::new(),
    };

    match id {
        AdversarialId::AdvForwardKnockbackPlains => {
            w.fill_box(-3, base_y, -7, 46, base_y, 7, cell_solid());
            cfg.goal = BlockPos3i::new(42, base_y + 1, 0);
            cfg.perturbations.push(SimPerturbation::ForwardShove {
                tick: 24,
                along_blocks: 4.2,
                lateral_blocks: 2.0,
                dvy: 0.15,
            });
            cfg.perturbations.push(SimPerturbation::Knockback {
                tick: 25,
                dvx: 0.25,
                dvy: 0.0,
                dvz: 0.12,
            });
        }
        AdversarialId::AdvSidewaysShoveForest => {
            w.fill_box(-3, base_y, -8, 42, base_y, 8, cell_solid());
            for &(tx, tz) in &[(10, 0), (18, 2), (25, -2), (31, 1)] {
                place_adv_tree(&mut w, tx, base_y + 1, tz);
            }
            cfg.goal = BlockPos3i::new(38, base_y + 1, 0);
            cfg.perturbations.push(SimPerturbation::ForwardShove {
                tick: 20,
                along_blocks: 1.8,
                lateral_blocks: 3.2,
                dvy: 0.0,
            });
            cfg.perturbations.push(SimPerturbation::Knockback {
                tick: 21,
                dvx: 0.15,
                dvy: 0.0,
                dvz: 0.20,
            });
        }
        AdversarialId::AdvSCurveShortcutHijack => {
            cfg.preset = MovementPreset::Speed2;
            w.fill_box(-2, base_y, -8, 44, base_y, 8, cell_solid());
            // Wide S-curve obstacle pillars that can also be skirted around on the inside after a shove
            w.fill_box(12, base_y + 1, -2, 13, base_y + 3, 4, cell_solid());
            w.fill_box(26, base_y + 1, -4, 27, base_y + 3, 2, cell_solid());
            cfg.goal = BlockPos3i::new(40, base_y + 1, 0);
            cfg.perturbations.push(SimPerturbation::ManualInputHijack {
                start_tick: 12,
                duration_ticks: 6,
                force_left: false,
                force_right: true,
                force_jump: false,
                yaw_kick_deg: 22.0,
            });
            cfg.perturbations.push(SimPerturbation::ForwardShove {
                tick: 18,
                along_blocks: 3.5,
                lateral_blocks: -3.5,
                dvy: 0.0,
            });
        }
        AdversarialId::AdvOvershootHillJump => {
            w.fill_box(-3, base_y, -5, 11, base_y, 5, cell_solid());
            w.fill_box(12, base_y, -5, 40, base_y + 1, 5, cell_solid());
            cfg.goal = BlockPos3i::new(36, base_y + 2, 0);
            cfg.perturbations.push(SimPerturbation::ForwardShove {
                tick: 20,
                along_blocks: 3.5,
                lateral_blocks: 0.0,
                dvy: 0.35,
            });
        }
        AdversarialId::AdvOvershootDownhillDrop => {
            cfg.preset = MovementPreset::Speed2;
            w.fill_box(-3, base_y + 4, -5, 10, base_y + 4, 5, cell_solid());
            for step in 0..4 {
                let x0 = 11 + step * 3;
                w.fill_box(x0, base_y + 3 - step, -5, x0 + 2, base_y + 3 - step, 5, cell_solid());
            }
            w.fill_box(23, base_y, -5, 38, base_y, 5, cell_solid());
            cfg.start = BlockPos3i::new(0, base_y + 5, 0);
            cfg.goal = BlockPos3i::new(34, base_y + 1, 0);
            cfg.perturbations.push(SimPerturbation::Knockback {
                tick: 16,
                dvx: 0.95,
                dvy: 0.32,
                dvz: 0.12,
            });
        }
        AdversarialId::AdvLagSpikeIceSkid => {
            w.fill_box(-3, base_y, -8, 40, base_y, 8, cell_ice());
            w.fill_box(-3, base_y, -8, 3, base_y, 8, cell_solid());
            w.fill_box(34, base_y, -8, 40, base_y, 8, cell_solid());
            for &(wx, z0, z1) in &[(12, -8, 1), (22, -1, 8)] {
                w.fill_box(wx, base_y + 1, z0, wx, base_y + 3, z1, cell_solid());
            }
            cfg.goal = BlockPos3i::new(37, base_y + 1, 0);
            cfg.perturbations.push(SimPerturbation::LagSpikeGlide {
                start_tick: 22,
                duration_ticks: 7,
                drift_vx: 0.14,
                drift_vz: 0.08,
            });
            cfg.perturbations.push(SimPerturbation::Knockback {
                tick: 26,
                dvx: 0.20,
                dvy: 0.0,
                dvz: 0.22,
            });
        }
        AdversarialId::AdvKnockbackPastGapJump => {
            w.fill_box(-3, base_y, -5, 10, base_y, 5, cell_solid());
            // 2-block gap at x=11..12, wide landing deck x=13..34
            w.fill_box(13, base_y, -5, 34, base_y, 5, cell_solid());
            cfg.goal = BlockPos3i::new(31, base_y + 1, 0);
            cfg.perturbations.push(SimPerturbation::ForwardShove {
                tick: 24,
                along_blocks: 4.5,
                lateral_blocks: 1.0,
                dvy: 0.28,
            });
        }
        AdversarialId::AdvGalateaMach5Shove => {
            cfg.preset = MovementPreset::GalateaMax;
            w.fill_box(-3, base_y, -9, 54, base_y, 9, cell_solid());
            for &(px, pz) in &[(14, 0), (24, 3), (33, -3), (42, 0)] {
                w.fill_box(px, base_y + 1, pz, px, base_y + 3, pz, cell_solid());
            }
            cfg.goal = BlockPos3i::new(50, base_y + 1, 0);
            cfg.perturbations.push(SimPerturbation::ForwardShove {
                tick: 12,
                along_blocks: 2.5,
                lateral_blocks: 4.0,
                dvy: 0.0,
            });
            cfg.perturbations.push(SimPerturbation::ManualInputHijack {
                start_tick: 13,
                duration_ticks: 4,
                force_left: false,
                force_right: false,
                force_jump: false,
                yaw_kick_deg: -18.0,
            });
        }
        AdversarialId::AdvTalismanRidgeSidestep => {
            cfg.preset = MovementPreset::StepTalismanExact;
            w.fill_box(-3, base_y, -7, 38, base_y, 7, cell_solid());
            // Parallel +1 step ridge at z=2..=5 from x=10..28
            w.fill_box(10, base_y + 1, 2, 28, base_y + 1, 5, cell_solid());
            cfg.goal = BlockPos3i::new(35, base_y + 1, 0);
            cfg.perturbations.push(SimPerturbation::ForwardShove {
                tick: 22,
                along_blocks: 2.8,
                lateral_blocks: 3.0,
                dvy: 0.20,
            });
        }
        AdversarialId::AdvWaterCurrentDrift => {
            cfg.expect_water = true;
            cfg.max_ticks = 480;
            w.fill_box(-3, base_y, -10, 4, base_y, 10, cell_solid());
            w.fill_box(5, base_y - 4, -10, 32, base_y - 4, 10, cell_solid());
            w.fill_box(5, base_y - 3, -10, 32, base_y, 10, cell_water());
            w.fill_box(33, base_y, -10, 40, base_y, 10, cell_solid());
            // Realistic river banks along z = -11 and z = 11
            w.fill_box(-3, base_y - 4, -11, 40, base_y + 1, -11, cell_solid());
            w.fill_box(-3, base_y - 4, 11, 40, base_y + 1, 11, cell_solid());
            cfg.goal = BlockPos3i::new(37, base_y + 1, 0);
            cfg.perturbations.push(SimPerturbation::LagSpikeGlide {
                start_tick: 42,
                duration_ticks: 8,
                drift_vx: 0.06,
                drift_vz: 0.055,
            });
        }
        AdversarialId::AdvParkourPillarOvershoot => {
            w.fill_box(-3, base_y, -4, 6, base_y, 4, cell_solid());
            for i in 1..=5 {
                let px = 6 + i * 2;
                w.set_cell(px, base_y, 0, cell_solid());
            }
            w.fill_box(18, base_y, -4, 28, base_y, 4, cell_solid());
            cfg.goal = BlockPos3i::new(25, base_y + 1, 0);
            // Mid-chain shove from pillar #1 directly onto pillar #3 (exact 4-block jump skip)!
            cfg.perturbations.push(SimPerturbation::Knockback {
                tick: 19,
                dvx: 0.62,
                dvy: 0.24,
                dvz: 0.0,
            });
        }
        AdversarialId::AdvDoubleChaosCanyonHills => {
            cfg.preset = MovementPreset::Speed200StepExact;
            for x in -3..=54i32 {
                let h = base_y + if (x / 7) % 2 == 1 { 1 } else { 0 };
                w.fill_box(x, base_y - 2, -9, x, h, 9, cell_solid());
            }
            place_adv_tree(&mut w, 18, base_y + 1, 1);
            place_adv_tree(&mut w, 33, base_y + 2, -2);
            w.fill_box(48, base_y, -4, 54, base_y, 4, cell_solid());
            w.fill_box(48, base_y + 1, -4, 54, base_y + 4, 4, cell_air());
            cfg.goal = BlockPos3i::new(51, base_y + 1, 0);
            cfg.perturbations.push(SimPerturbation::ManualInputHijack {
                start_tick: 16,
                duration_ticks: 6,
                force_left: true,
                force_right: false,
                force_jump: false,
                yaw_kick_deg: -24.0,
            });
            cfg.perturbations.push(SimPerturbation::ForwardShove {
                tick: 38,
                along_blocks: 3.4,
                lateral_blocks: -2.2,
                dvy: 0.12,
            });
        }
    }

    (w, cfg)
}

pub fn run_adversarial_suite(cfg: &HyperionConfig, neural_weights: Option<&[u8]>) -> BatchSummary {
    let ids = AdversarialId::ALL;
    let threads = std::thread::available_parallelism().map_or(4, |n| n.get()).min(ids.len());
    let chunk_size = ids.len().div_ceil(threads);
    let mut results = Vec::with_capacity(ids.len());

    std::thread::scope(|scope| {
        let mut handles = Vec::new();
        for chunk in ids.chunks(chunk_size) {
            handles.push(scope.spawn(move || {
                let mut local = Vec::with_capacity(chunk.len());
                for &id in chunk {
                    let (w, sim_cfg) = build_adversarial(id);
                    local.push(run_simulation(&w, &sim_cfg, cfg, neural_weights));
                }
                local
            }));
        }
        for h in handles {
            results.extend(h.join().unwrap());
        }
    });

    summarize(results)
}

pub fn run_real_world_chaos_batch(
    world: &SlabWorld,
    seed_start: u64,
    total_legs: usize,
    cfg: &HyperionConfig,
    neural_weights: Option<&[u8]>,
) -> BatchSummary {
    let anchors = collect_real_world_anchors(world);
    if anchors.len() < 2 || total_legs == 0 {
        return BatchSummary::default();
    }
    let presets = [
        MovementPreset::Vanilla,
        MovementPreset::Speed2,
        MovementPreset::StepTalismanExact,
        MovementPreset::Speed200StepExact,
    ];
    let mut rng = SplitMix64::new(seed_start ^ 0xCA05_9111_BEEF_1234);
    let mut specs = Vec::with_capacity(total_legs);

    for i in 0..total_legs {
        let preset = presets[i % presets.len()];
        let start = anchors[rng.next_u32_bounded(anchors.len() as u32) as usize];
        let mut goal: Option<BlockPos3i> = None;
        for _attempt in 0..48 {
            let cand = anchors[rng.next_u32_bounded(anchors.len() as u32) as usize];
            let d = start.dist_xz(cand);
            if (24.0..=52.0).contains(&d) && (cand.y - start.y).abs() <= 10 {
                goal = Some(cand);
                break;
            }
        }
        if goal.is_none() {
            for &cand in &anchors {
                let d = start.dist_xz(cand);
                if (24.0..=52.0).contains(&d) && (cand.y - start.y).abs() <= 12 {
                    goal = Some(cand);
                    break;
                }
            }
        }
        let Some(goal) = goal else {
            continue;
        };
        let target_yaw = mc_yaw_deg((goal.x - start.x) as f64, (goal.z - start.z) as f64);
        let lat = if rng.next_bool() { 2.4 } else { -2.4 };
        let perts = vec![
            SimPerturbation::ForwardShove {
                tick: 32,
                along_blocks: 3.0,
                lateral_blocks: lat,
                dvy: 0.15,
            },
            SimPerturbation::LagSpikeGlide {
                start_tick: 72,
                duration_ticks: 6,
                drift_vx: if (i & 1) == 0 { 0.12 } else { -0.12 },
                drift_vz: if (i & 2) == 0 { 0.10 } else { -0.10 },
            },
        ];
        specs.push(SimConfig {
            name: format!("real_chaos_{}", i),
            preset,
            start,
            goal,
            initial_yaw: wrap_degrees_f32(target_yaw + (rng.next_f32() - 0.5) * 30.0),
            max_ticks: 640,
            cam_frames_per_tick: 3,
            sensitivity: 0.5,
            seed: seed_start + i as u64 + 1,
            expect_water: false,
            forbid_damage: false,
            dynamic_wall_tick: None,
            dynamic_wall_pos: None,
            record_telemetry: false,
            forced_solver: None,
            perturbations: perts,
        });
    }

    let threads = std::thread::available_parallelism()
        .map_or(4, |n| n.get())
        .min(specs.len().max(1));
    let chunk_size = specs.len().div_ceil(threads);
    let mut results = Vec::with_capacity(specs.len());
    std::thread::scope(|scope| {
        let mut handles = Vec::new();
        for chunk in specs.chunks(chunk_size) {
            handles.push(scope.spawn(move || {
                let mut local = Vec::with_capacity(chunk.len());
                for sim in chunk {
                    local.push(run_simulation(world, sim, cfg, neural_weights));
                }
                local
            }));
        }
        for h in handles {
            results.extend(h.join().unwrap());
        }
    });

    summarize(results)
}

pub fn print_adversarial_report(tag: &str, results: &[SimMetrics]) {
    let n = results.len().max(1);
    let arr = results.iter().filter(|r| r.arrived).count();
    let bk: u32 = results.iter().map(|r| r.backtrack_ticks).sum();
    let yrev: u32 = results.iter().map(|r| r.yaw_reversal_snaps).sum();
    let cskp: u32 = results.iter().map(|r| r.cursor_skips_count).sum();
    let mskp: u32 = results.iter().map(|r| r.max_single_skip).max().unwrap_or(0);
    let rep: u32 = results.iter().map(|r| r.replans).sum();
    let bonk: u32 = results.iter().map(|r| r.wall_bonk_ticks).sum();
    let spd: f64 = results.iter().map(|r| r.avg_speed_bps).sum::<f64>() / n as f64;
    println!(
        "\n=== {} ({}/{} ARRIVED) ===\nAvgSpd={:.2} b/s | BacktrackTicks={} | YawReversals={} | CursorSkips={} (maxJump={}) | Replans={} | Bonks={}",
        tag, arr, results.len(), spd, bk, yrev, cskp, mskp, rep, bonk
    );
    if results.len() <= 20 {
        println!("{:-<112}", "");
        for r in results {
            println!(
                "{:<26} {:<16} {:<8} {:>3}t {:>5.2}b/s bktk={:>2} yrev={} skip={:>2}(max={:>2}) rep={} bonk={:>2} | {}",
                r.name,
                r.preset,
                r.outcome,
                r.ticks,
                r.avg_speed_bps,
                r.backtrack_ticks,
                r.yaw_reversal_snaps,
                r.cursor_skips_count,
                r.max_single_skip,
                r.replans,
                r.wall_bonk_ticks,
                r.reason
            );
        }
    }
}
