//! Real Minecraft overworld multi-leg chained wander benchmark runner (`build/real_overworld.hsw`).

use hyperion_core::config::HyperionConfig;
use hyperion_core::math::{BlockPos3i, SplitMix64, mc_yaw_deg, wrap_degrees_f32};
use hyperion_core::voxel::{SlabWorld, VoxelWorld};

use crate::physics::{SimConfig, run_simulation};
use crate::presets::MovementPreset;
use crate::runner::{BatchSummary, summarize};

/// Scans `world` for valid outdoor surface anchors (excluding treetops, water, hazards, and edges).
pub fn collect_real_world_anchors(world: &SlabWorld) -> Vec<BlockPos3i> {
    let coords = world.section_coords();
    if coords.is_empty() {
        return Vec::new();
    }
    let mut min_cx = i32::MAX;
    let mut max_cx = i32::MIN;
    let mut min_cz = i32::MAX;
    let mut max_cz = i32::MIN;
    for &(cx, _, cz) in &coords {
        min_cx = min_cx.min(cx);
        max_cx = max_cx.max(cx);
        min_cz = min_cz.min(cz);
        max_cz = max_cz.max(cz);
    }
    let min_x = min_cx * 16 + 18;
    let max_x = max_cx * 16 + 15 - 18;
    let min_z = min_cz * 16 + 18;
    let max_z = max_cz * 16 + 15 - 18;
    if min_x >= max_x || min_z >= max_z {
        return Vec::new();
    }

    let mut anchors = Vec::new();
    let mut x = min_x;
    while x <= max_x {
        let mut z = min_z;
        while z <= max_z {
            if let Some(y) = find_top_ground_anchor(world, x, z) {
                // Reject treetops & isolated 1-block pillars: require >= 6 of 8 neighbors within +-2 Y
                let mut ok_nbrs = 0u32;
                for ox in -1..=1 {
                    for oz in -1..=1 {
                        if ox == 0 && oz == 0 {
                            continue;
                        }
                        if find_ground_near_y(world, x + ox, y, z + oz).is_some() {
                            ok_nbrs += 1;
                        }
                    }
                }
                if ok_nbrs >= 6 {
                    anchors.push(BlockPos3i::new(x, y, z));
                }
            }
            z += 3;
        }
        x += 3;
    }
    anchors
}

#[inline]
fn find_top_ground_anchor(world: &SlabWorld, x: i32, z: i32) -> Option<i32> {
    for y in (58..=115).rev() {
        let solid_below = (2..=5).all(|d| !world.is_passable(x, y - d, z));
        if !solid_below {
            continue;
        }
        if world.is_standable(x, y, z)
            && !world.is_water(x, y, z)
            && !world.is_water(x, y - 1, z)
            && !world.is_hazard(x, y, z)
            && !world.is_hazard(x, y - 1, z)
            && world.is_passable(x, y + 1, z)
            && world.is_passable(x, y + 2, z)
        {
            return Some(y);
        }
    }
    None
}

#[inline]
fn find_ground_near_y(world: &SlabWorld, x: i32, y_ref: i32, z: i32) -> Option<i32> {
    for dy in -2..=2 {
        let y = y_ref + dy;
        let solid_below = (2..=4).all(|d| !world.is_passable(x, y - d, z));
        if !solid_below {
            continue;
        }
        if world.is_standable(x, y, z)
            && !world.is_water(x, y, z)
            && !world.is_hazard(x, y, z)
            && world.is_passable(x, y + 1, z)
        {
            return Some(y);
        }
    }
    None
}

/// Evaluates `total_legs` grouped as 4-leg chained wander sequences across a real MC overworld.
pub fn run_real_world_wander_batch(
    world: &SlabWorld,
    seed_start: u64,
    total_legs: usize,
    presets: &[MovementPreset],
    cfg: &HyperionConfig,
    neural_weights: Option<&[u8]>,
    record_telemetry: bool,
) -> BatchSummary {
    let anchors = collect_real_world_anchors(world);
    if anchors.len() < 2 || total_legs == 0 || presets.is_empty() {
        return BatchSummary::default();
    }

    let legs_per_chain = 4usize;
    let num_chains = total_legs.div_ceil(legs_per_chain);
    let mut specs: Vec<SimConfig> = Vec::with_capacity(total_legs);
    let mut rng = SplitMix64::new(seed_start ^ 0xAE41_0E22_B901_55C3);

    for chain_idx in 0..num_chains {
        let preset = presets[chain_idx % presets.len()];
        let mut cur = anchors[rng.next_u32_bounded(anchors.len() as u32) as usize];
        let mut heading_yaw = (rng.next_f32() * 360.0) - 180.0;

        for step_in_chain in 0..legs_per_chain {
            if specs.len() >= total_legs {
                break;
            }
            let mut chosen: Option<BlockPos3i> = None;
            let mut best_fallback: Option<(f64, BlockPos3i)> = None;
            for _attempt in 0..40 {
                let cand = anchors[rng.next_u32_bounded(anchors.len() as u32) as usize];
                let d = cur.dist_xz(cand);
                if (20.0..=56.0).contains(&d) && (cand.y - cur.y).abs() <= 14 {
                    chosen = Some(cand);
                    break;
                }
            }
            if chosen.is_none() {
                for &cand in &anchors {
                    let d = cur.dist_xz(cand);
                    if (20.0..=56.0).contains(&d) && (cand.y - cur.y).abs() <= 14 {
                        chosen = Some(cand);
                        break;
                    }
                    if d >= 16.0 && (best_fallback.is_none() || d < best_fallback.unwrap().0) {
                        best_fallback = Some((d, cand));
                    }
                }
            }
            let goal = chosen.unwrap_or_else(|| best_fallback.map_or(anchors[0], |v| v.1));

            // Mix aligned starts and 120-180 deg turnaround starts!
            let init_yaw = if step_in_chain == 0 && (chain_idx % 3 == 1) {
                let target_yaw = mc_yaw_deg((goal.x - cur.x) as f64, (goal.z - cur.z) as f64);
                let turn = if rng.next_bool() { 145.0 } else { -145.0 };
                wrap_degrees_f32(target_yaw + turn + (rng.next_f32() - 0.5) * 35.0)
            } else {
                heading_yaw
            };

            let expect_water = corridor_has_water(world, cur, goal);
            let leg_id = specs.len();
            specs.push(SimConfig {
                name: format!("real_c{}_l{}", chain_idx, step_in_chain),
                preset,
                start: cur,
                goal,
                initial_yaw: init_yaw,
                max_ticks: 640,
                cam_frames_per_tick: 3,
                sensitivity: 0.5,
                seed: seed_start + leg_id as u64 + 1,
                expect_water,
                forbid_damage: false,
                dynamic_wall_tick: None,
                dynamic_wall_pos: None,
                record_telemetry,
                forced_solver: None,
                perturbations: Vec::new(),
            });

            heading_yaw = mc_yaw_deg((goal.x - cur.x) as f64, (goal.z - cur.z) as f64);
            cur = goal;
        }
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

#[inline]
fn corridor_has_water(world: &SlabWorld, a: BlockPos3i, b: BlockPos3i) -> bool {
    let y_lo = a.y.min(b.y) - 3;
    let y_hi = a.y.max(b.y) + 1;
    for s in 1..12 {
        let t = s as f64 / 12.0;
        let x = (a.x as f64 + (b.x - a.x) as f64 * t).round() as i32;
        let z = (a.z as f64 + (b.z - a.z) as f64 * t).round() as i32;
        for y in y_lo..=y_hi {
            if world.is_water(x, y, z) {
                return true;
            }
        }
    }
    false
}
