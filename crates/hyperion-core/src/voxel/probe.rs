//! Fast straight-line terrain classifier (`TerrainProbe`) used by `PathSolverRouter` to rank solvers.
//! Step-height-aware (`query.max_step_height`) and detects head-hitter ceilings, snow, bamboo, water & ladders.

use crate::math::BlockPos3i;
use crate::search::types::RouteQuery;
use crate::voxel::VoxelWorld;

#[derive(Clone, Debug)]
pub struct TerrainProbe {
    pub dist_3d: f64,
    pub dist_xz: f64,
    pub delta_y: i32,
    pub start_in_water: bool,
    pub goal_in_water: bool,
    pub water_along_line: bool,
    pub direct_line_clear: bool,
    pub player_flying: bool,
    pub can_fly: bool,
    pub obstacle_hits: i32,
    pub stair_slab_hits: i32,
    pub climbable_hits: i32,
    pub bamboo_hits: i32,
    pub head_hitter_hits: i32,
    pub min_ceiling_clearance: f64,
    pub first_block_pos: Option<BlockPos3i>,
}

impl TerrainProbe {
    pub fn analyze(query: &RouteQuery, world: &dyn VoxelWorld) -> Self {
        let s = query.start;
        let g = query.goal;
        let dx = g.x - s.x;
        let dy = g.y - s.y;
        let dz = g.z - s.z;
        let dist_xz = ((dx as f64) * (dx as f64) + (dz as f64) * (dz as f64)).sqrt();
        let dist_3d = ((dx as f64) * (dx as f64) + (dy as f64) * (dy as f64) + (dz as f64) * (dz as f64)).sqrt();

        let start_in_water = query.in_water || world.is_water(s.x, s.y, s.z);
        let goal_in_water = world.is_water(g.x, g.y, g.z);

        let max_step = query.max_step_height as f64;
        let mut water_hits = 0;
        let mut direct_clear = dy.abs() <= if max_step >= 1.0 { 4 } else { 1 }
            && dist_xz <= 18.0
            && !start_in_water
            && !goal_in_water;
        let mut obstacle_hits = 0;
        let mut stair_slab_hits = 0;
        let mut climbable_hits = 0;
        let mut bamboo_hits = 0;
        let mut head_hitter_hits = 0;
        let mut min_ceiling = 3.0_f64;
        let mut first_block_pos: Option<BlockPos3i> = None;

        let steps = ((dist_3d * 1.5).ceil() as i32).clamp(1, 256);
        let mut last_x = i32::MIN;
        let mut last_y = i32::MIN;
        let mut last_z = i32::MIN;
        let mut prev_px = s.x;
        let mut prev_pz = s.z;
        let mut best_prev_y = s.y;
        let mut prev_surf = world.standing_surface_y(s.x, s.y, s.z);
        if prev_surf.is_nan() {
            direct_clear = false;
        }

        for i in 0..=steps {
            let t = i as f64 / steps as f64;
            let px = (s.x as f64 + 0.5 + dx as f64 * t).floor() as i32;
            let py = (s.y as f64 + dy as f64 * t).round() as i32;
            let pz = (s.z as f64 + 0.5 + dz as f64 * t).floor() as i32;
            if px == last_x && py == last_y && pz == last_z {
                if direct_clear && i == steps && best_prev_y != g.y && world.is_standable(g.x, g.y, g.z) {
                    direct_clear = false;
                }
                continue;
            }
            last_x = px;
            last_y = py;
            last_z = pz;

            if !world.is_loaded(px, py, pz) {
                direct_clear = false;
                if first_block_pos.is_none() {
                    first_block_pos = Some(BlockPos3i::new(px, py, pz));
                }
                prev_px = px;
                prev_pz = pz;
                best_prev_y = py;
                continue;
            }

            let surf_at = if i == 0 { prev_surf } else { world.standing_surface_y(px, py, pz) };
            let mut best_y = i32::MIN;
            let mut best_surf = f64::NAN;
            let mut surf_down = f64::NAN;
            let mut surf_up = f64::NAN;
            if !surf_at.is_nan() && (prev_surf.is_nan() || (surf_at - prev_surf).abs() <= max_step) {
                best_y = py;
                best_surf = surf_at;
            } else {
                surf_down = world.standing_surface_y(px, py - 1, pz);
                if !surf_down.is_nan() && (prev_surf.is_nan() || (surf_down - prev_surf).abs() <= max_step) {
                    best_y = py - 1;
                    best_surf = surf_down;
                } else {
                    surf_up = world.standing_surface_y(px, py + 1, pz);
                    if !surf_up.is_nan() && (prev_surf.is_nan() || (surf_up - prev_surf).abs() <= max_step) {
                        best_y = py + 1;
                        best_surf = surf_up;
                    }
                }
            }
            let check_y = if best_y != i32::MIN { best_y } else { py };

            if direct_clear && (px != prev_px || pz != prev_pz) && !best_surf.is_nan() && !prev_surf.is_nan() {
                if !world.has_vertical_clearance(prev_px, prev_pz, prev_surf, px, pz, best_surf) {
                    direct_clear = false;
                } else if px != prev_px && pz != prev_pz {
                    let diag_y = best_prev_y.max(check_y);
                    if !world.can_move_diag(
                        prev_px,
                        diag_y,
                        prev_pz,
                        (px - prev_px).signum(),
                        (pz - prev_pz).signum(),
                        query.max_step_height,
                    ) {
                        direct_clear = false;
                    }
                }
            } else if direct_clear && px != prev_px && pz != prev_pz {
                if !world.can_move_diag(
                    prev_px,
                    best_prev_y.max(check_y),
                    prev_pz,
                    (px - prev_px).signum(),
                    (pz - prev_pz).signum(),
                    query.max_step_height,
                ) {
                    direct_clear = false;
                }
            }

            if world.is_stair_or_slab(px, check_y, pz) || world.is_stair_or_slab(px, check_y - 1, pz) {
                stair_slab_hits += 1;
            }
            if is_stacked_climbable(world, px, check_y, pz) {
                climbable_hits += 1;
            }
            if world.is_bamboo(px, check_y, pz) || world.is_bamboo(px, check_y + 1, pz) {
                bamboo_hits += 2;
            } else if (i & 1) == 0
                && (world.is_bamboo(px + 1, check_y, pz)
                    || world.is_bamboo(px - 1, check_y, pz)
                    || world.is_bamboo(px, check_y, pz + 1)
                    || world.is_bamboo(px, check_y, pz - 1)
                    || world.is_bamboo(px + 1, check_y + 1, pz)
                    || world.is_bamboo(px - 1, check_y + 1, pz)
                    || world.is_bamboo(px, check_y + 1, pz + 1)
                    || world.is_bamboo(px, check_y + 1, pz - 1))
            {
                bamboo_hits += 1;
            }

            let has_surf = !best_surf.is_nan();
            if has_surf && world.has_head_hitter_ceiling(px, check_y, pz, best_surf) {
                head_hitter_hits += 1;
                min_ceiling = min_ceiling.min(2.0);
            }

            let mut hit_water = world.is_water(px, check_y, pz)
                || (!has_surf && world.is_water(px, py - 1, pz));
            if !hit_water && !has_surf && world.is_passable(px, py, pz) && world.is_passable(px, py - 1, pz) {
                for d in 2..=4 {
                    let wy = py - d;
                    if world.is_water(px, wy, pz) {
                        hit_water = true;
                        break;
                    }
                    if !world.is_passable(px, wy, pz) {
                        break;
                    }
                }
            }
            if hit_water {
                if !has_surf || world.is_water(px, check_y, pz) {
                    water_hits += 1;
                }
                direct_clear = false;
                if has_surf {
                    prev_surf = best_surf;
                }
            } else if !has_surf {
                direct_clear = false;
                obstacle_hits += 1;
                if first_block_pos.is_none() {
                    first_block_pos = Some(BlockPos3i::new(px, py, pz));
                }
                if !surf_at.is_nan() {
                    prev_surf = surf_at;
                } else if !surf_up.is_nan() {
                    prev_surf = surf_up;
                } else if !surf_down.is_nan() {
                    prev_surf = surf_down;
                }
            } else {
                if direct_clear && world.traversal_penalty(px, best_y, pz) > 0.0 {
                    direct_clear = false;
                }
                prev_surf = best_surf;
            }

            if direct_clear && i == steps && best_y != g.y && !surf_at.is_nan() {
                direct_clear = false;
            }
            prev_px = px;
            prev_pz = pz;
            best_prev_y = check_y;
        }

        if climbable_hits == 0 {
            climbable_hits += count_adjacent_climbables(world, s.x, s.y, s.z);
            climbable_hits += count_adjacent_climbables(world, g.x, g.y, g.z);
        }
        if bamboo_hits == 0 {
            bamboo_hits += count_adjacent_bamboo(world, s.x, s.y, s.z);
            bamboo_hits += count_adjacent_bamboo(world, g.x, g.y, g.z);
        }

        let water_line = water_hits >= 2 || (water_hits >= 1 && dist_xz <= 24.0);

        Self {
            dist_3d,
            dist_xz,
            delta_y: dy,
            start_in_water,
            goal_in_water,
            water_along_line: water_line,
            direct_line_clear: direct_clear,
            player_flying: query.flying,
            can_fly: query.can_fly,
            obstacle_hits,
            stair_slab_hits,
            climbable_hits,
            bamboo_hits,
            head_hitter_hits,
            min_ceiling_clearance: min_ceiling,
            first_block_pos,
        }
    }
}

fn is_stacked_climbable(world: &dyn VoxelWorld, x: i32, y: i32, z: i32) -> bool {
    if world.is_climbable(x, y, z) {
        return world.is_climbable(x, y + 1, z) || world.is_climbable(x, y - 1, z);
    }
    if world.is_climbable(x, y + 1, z) {
        return world.is_climbable(x, y + 2, z);
    }
    world.is_climbable(x, y - 1, z) && world.is_climbable(x, y - 2, z)
}

fn count_adjacent_climbables(world: &dyn VoxelWorld, x: i32, y: i32, z: i32) -> i32 {
    let mut count = 0;
    for (dx, dz) in [(0, 0), (1, 0), (-1, 0), (0, 1), (0, -1)] {
        let mut hits = 0;
        for oy in -1..=2 {
            if world.is_climbable(x + dx, y + oy, z + dz) {
                hits += 1;
            }
        }
        if hits >= 2 {
            count += hits;
        }
    }
    count
}

fn count_adjacent_bamboo(world: &dyn VoxelWorld, x: i32, y: i32, z: i32) -> i32 {
    let mut count = 0;
    for dx in -1..=1 {
        for dz in -1..=1 {
            if world.is_bamboo(x + dx, y, z + dz) || world.is_bamboo(x + dx, y + 1, z + dz) {
                count += 1;
            }
        }
    }
    count
}
