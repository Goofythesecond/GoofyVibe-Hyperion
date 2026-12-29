//! Hierarchical 8x8 Chunk-Surface Coarse Comfort Macro-Graph (HPA*-style overland planner).
//!
//! Solves a natural sweeping macro corridor across 32–1000+ block overland routes in `< 0.15 ms`:
//! - Samples open clearings, gentle ridges, head-hitter tunnels, and water-free lines on an 8-block grid.
//! - Guides `HumanFlowSolver` along a multi-anchor macro spine so long routes look genuinely human
//!   (never threading ugly 1-wide shortest-voxel slots) while pruning fine A* expansions by 5–15×!

use crate::config::SpeedRegime;
use crate::math::{DX_8, DZ_8, clamp_f32, octile_xz, tie_jitter};
use crate::search::types::RouteQuery;
use crate::voxel::VoxelWorld;

pub const COARSE_SHIFT: i32 = 3; // 8-block cells
pub const COARSE_STEP: i32 = 1 << COARSE_SHIFT;
const MAX_COARSE_CELLS: usize = 2048;

#[derive(Clone, Debug)]
pub struct MacroSpine {
    /// Ordered world-space macro waypoints from start toward goal.
    pub points: Vec<(f64, f64, f64)>,
    pub saw_water: bool,
    pub clean_direct: bool,
}

impl MacroSpine {
    /// Minimum squared XZ distance from `(px, pz)` to the polyline `points`.
    #[inline]
    pub fn dist_sq_xz(&self, px: f64, pz: f64) -> f64 {
        if self.points.len() < 2 {
            return 0.0;
        }
        let mut best = f64::INFINITY;
        for w in self.points.windows(2) {
            let (ax, _, az) = w[0];
            let (bx, _, bz) = w[1];
            let dx = bx - ax;
            let dz = bz - az;
            let len_sq = dx * dx + dz * dz;
            let d_sq = if len_sq <= 1e-6 {
                let ex = px - ax;
                let ez = pz - az;
                ex * ex + ez * ez
            } else {
                let t = (((px - ax) * dx + (pz - az) * dz) / len_sq).clamp(0.0, 1.0);
                let ex = px - (ax + dx * t);
                let ez = pz - (az + dz * t);
                ex * ex + ez * ez
            };
            if d_sq < best {
                best = d_sq;
            }
        }
        best
    }
}

/// Builds a hierarchical 8×8 macro comfort spine from `start` to `goal`.
/// Returns `None` for short routes (`< 20` blocks) where fine A* is already instantaneous.
pub fn build_macro_spine(query: &RouteQuery, world: &dyn VoxelWorld) -> Option<MacroSpine> {
    let s = query.start;
    let g = query.goal;
    let dist_xz = s.dist_xz(g);
    if dist_xz < 20.0 {
        return None;
    }

    let heat = clamp_f32(if query.heatness.is_nan() { 0.5 } else { query.heatness }, 0.0, 1.0);
    let chill = 1.0 - heat;
    let regime = query.speed_regime();

    let scx = s.x >> COARSE_SHIFT;
    let scz = s.z >> COARSE_SHIFT;
    let gcx = g.x >> COARSE_SHIFT;
    let gcz = g.z >> COARSE_SHIFT;

    let pad_cells = ((dist_xz / COARSE_STEP as f64) * (0.28 + 0.14 * chill as f64))
        .ceil()
        .clamp(3.0, 12.0) as i32;
    let min_cx = scx.min(gcx) - pad_cells;
    let max_cx = scx.max(gcx) + pad_cells;
    let min_cz = scz.min(gcz) - pad_cells;
    let max_cz = scz.max(gcz) + pad_cells;

    let size_x = (max_cx - min_cx + 1).max(1) as usize;
    let size_z = (max_cz - min_cz + 1).max(1) as usize;
    let total = size_x.saturating_mul(size_z);
    if total > MAX_COARSE_CELLS {
        return None;
    }

    // Lazily sampled cell comfort & snapped Y
    let mut sampled = vec![false; total];
    let mut cell_y = vec![0i32; total];
    let mut cell_comfort = vec![0.0_f32; total];
    let mut cell_passable = vec![false; total];
    let mut any_water = false;

    let max_snap_dy = ((g.y - s.y).abs() + 8).clamp(8, 24);
    let start_idx = ((scx - min_cx) as usize) * size_z + ((scz - min_cz) as usize);
    let goal_idx = ((gcx - min_cx) as usize) * size_z + ((gcz - min_cz) as usize);

    sampled[start_idx] = true;
    cell_y[start_idx] = s.y;
    cell_comfort[start_idx] = 0.0;
    cell_passable[start_idx] = true;

    sampled[goal_idx] = true;
    cell_y[goal_idx] = g.y;
    cell_comfort[goal_idx] = 0.0;
    cell_passable[goal_idx] = true;

    // Fast coarse binary-heap A* on the 2D macro grid
    let mut g_score = vec![f32::INFINITY; total];
    let mut parent = vec![usize::MAX; total];
    let mut closed = vec![false; total];
    let mut heap: Vec<(f32, usize)> = Vec::with_capacity(128);

    g_score[start_idx] = 0.0;
    let h0 = octile_xz(gcx - scx, gcz - scz);
    heap_push(&mut heap, h0 * 1.15, start_idx);

    let mut reached = false;
    let mut best_idx = start_idx;
    let mut best_h = h0;

    while let Some((_, cur)) = heap_pop(&mut heap) {
        if closed[cur] {
            continue;
        }
        closed[cur] = true;
        if cur == goal_idx {
            reached = true;
            break;
        }
        let cx = min_cx + (cur / size_z) as i32;
        let cz = min_cz + (cur % size_z) as i32;
        let ch = octile_xz(gcx - cx, gcz - cz);
        if ch < best_h {
            best_h = ch;
            best_idx = cur;
        }
        let cur_y = cell_y[cur];
        let cur_g = g_score[cur];

        for d in 0..8 {
            let ncx = cx + DX_8[d];
            let ncz = cz + DZ_8[d];
            if ncx < min_cx || ncx > max_cx || ncz < min_cz || ncz > max_cz {
                continue;
            }
            let nidx = ((ncx - min_cx) as usize) * size_z + ((ncz - min_cz) as usize);
            if closed[nidx] {
                continue;
            }

            if !sampled[nidx] {
                sampled[nidx] = true;
                let wx = (ncx << COARSE_SHIFT) + (COARSE_STEP / 2);
                let wz = (ncz << COARSE_SHIFT) + (COARSE_STEP / 2);
                let (pass, sy, comf, saw_w) =
                    sample_coarse_cell(world, query, wx, cur_y, wz, max_snap_dy, chill, regime);
                cell_passable[nidx] = pass;
                cell_y[nidx] = sy;
                cell_comfort[nidx] = comf;
                if saw_w {
                    any_water = true;
                }
            }
            if !cell_passable[nidx] {
                continue;
            }

            let base_step = if DX_8[d] != 0 && DZ_8[d] != 0 {
                1.414_213_5_f32
            } else {
                1.0
            };
            let elev_diff = (cell_y[nidx] - cur_y).abs() as f32;
            let slope_cost = if query.max_step_height >= 1.0 {
                elev_diff * (0.04 + 0.08 * chill)
            } else {
                elev_diff * (0.08 + 0.16 * chill)
            };
            let jit = tie_jitter(query.variation_seed, ncx, 0, ncz, query.variation_strength) * 6.0;
            let step = base_step + cell_comfort[nidx] + slope_cost + jit;
            let ng = cur_g + step;
            if ng < g_score[nidx] {
                g_score[nidx] = ng;
                parent[nidx] = cur;
                let nh = octile_xz(gcx - ncx, gcz - ncz);
                heap_push(&mut heap, ng + nh * 1.15, nidx);
            }
        }
    }

    let end_idx = if reached { goal_idx } else { best_idx };
    if end_idx == start_idx {
        return None;
    }

    let mut raw_pts = Vec::with_capacity(32);
    let mut cur = end_idx;
    while cur != usize::MAX {
        if cur == start_idx {
            raw_pts.push((s.x as f64 + 0.5, s.y as f64, s.z as f64 + 0.5));
            break;
        } else if cur == goal_idx {
            raw_pts.push((g.x as f64 + 0.5, g.y as f64, g.z as f64 + 0.5));
        } else {
            let cx = min_cx + (cur / size_z) as i32;
            let cz = min_cz + (cur % size_z) as i32;
            raw_pts.push((
                ((cx << COARSE_SHIFT) + COARSE_STEP / 2) as f64 + 0.5,
                cell_y[cur] as f64,
                ((cz << COARSE_SHIFT) + COARSE_STEP / 2) as f64 + 0.5,
            ));
        }
        cur = parent[cur];
    }
    raw_pts.reverse();

    // Check if the coarse spine stays clean & straight
    let clean_direct = !any_water
        && raw_pts.len() >= 2
        && (g.y - s.y).abs() <= 2
        && raw_pts.iter().all(|&(px, _, pz)| {
            let dx = (g.x - s.x) as f64;
            let dz = (g.z - s.z) as f64;
            let len = (dx * dx + dz * dz).sqrt().max(1.0);
            (((px - (s.x as f64 + 0.5)) * dz - (pz - (s.z as f64 + 0.5)) * dx).abs() / len) < 4.5
        });

    Some(MacroSpine {
        points: raw_pts,
        saw_water: any_water,
        clean_direct,
    })
}

/// Evaluates an 8×8 coarse cell using a 5-point cross probe (center + ±2 XZ) for comfort & openness.
#[allow(clippy::too_many_arguments)]
fn sample_coarse_cell(
    world: &dyn VoxelWorld,
    query: &RouteQuery,
    wx: i32,
    ref_y: i32,
    wz: i32,
    max_snap_dy: i32,
    chill: f32,
    regime: SpeedRegime,
) -> (bool, i32, f32, bool) {
    let mut standable_hits = 0;
    let mut water_hits = 0;
    let mut hazard_hits = 0;
    let mut penalty_sum = 0.0_f32;
    let mut wall_sum = 0;
    let mut canopy_sum = 0;
    let mut hh_hits = 0;
    let mut y_sum = 0i32;

    for (ox, oz) in [(0, 0), (2, 0), (-2, 0), (0, 2), (0, -2)] {
        let px = wx + ox;
        let pz = wz + oz;
        if let Some((sy, surf)) = snap_surface(world, px, ref_y, pz, max_snap_dy) {
            standable_hits += 1;
            y_sum += sy;
            wall_sum += world.tall_wall_count(px, sy, pz);
            penalty_sum += world.cell_move_penalty(px, sy, pz);
            if world.has_head_hitter_ceiling(px, sy, pz, surf) {
                hh_hits += 1;
            } else if !world.is_passable(px, sy + 2, pz) {
                canopy_sum += 1;
            }
        } else if world.is_water(px, ref_y, pz)
            || world.is_water(px, ref_y - 1, pz)
            || world.is_water(px, ref_y - 2, pz)
        {
            water_hits += 1;
        } else if world.is_hazard(px, ref_y, pz) || world.is_hazard(px, ref_y - 1, pz) {
            hazard_hits += 1;
        }
    }

    if standable_hits == 0 && water_hits == 0 {
        return (false, ref_y, 999.0, false);
    }

    let avg_y = if standable_hits > 0 {
        y_sum / standable_hits
    } else {
        ref_y
    };

    let mut comfort = 0.0_f32;
    let obstacle_misses = 5 - standable_hits - water_hits;
    comfort += obstacle_misses as f32 * (0.45 + 0.55 * chill);
    comfort += hazard_hits as f32 * 2.8;
    // Water is cheap if sprint-swimming is enabled & we aren't at 400-500% ground speed!
    let water_w = if query.enable_sprint_swim && regime == SpeedRegime::Vanilla {
        0.55 + 0.85 * chill
    } else {
        1.40 + 1.80 * chill
    };
    comfort += water_hits as f32 * water_w;
    comfort += (wall_sum as f32 / 5.0) * (0.20 + 0.45 * chill);
    comfort += (penalty_sum / 5.0).min(4.0) * 0.65;
    comfort += (canopy_sum as f32 / 5.0) * (0.15 + 0.40 * chill);

    // Reward head-hitter tunnels in Vanilla/Speed2 regimes!
    if query.enable_head_hitter_boost && regime != SpeedRegime::HighSpeed && hh_hits >= 2 {
        comfort = (comfort - query.calibrated.head_hitter_bonus * 1.4).max(-0.35);
    }

    (true, avg_y, comfort, water_hits > 0)
}

#[inline]
fn snap_surface(world: &dyn VoxelWorld, x: i32, ref_y: i32, z: i32, max_dy: i32) -> Option<(i32, f64)> {
    let s0 = world.standing_surface_y(x, ref_y, z);
    if !s0.is_nan() {
        return Some((ref_y, s0));
    }
    if !world.is_loaded(x, ref_y, z) {
        return None;
    }
    for dy in 1..=max_dy {
        let up = ref_y + dy;
        let su = world.standing_surface_y(x, up, z);
        if !su.is_nan() {
            return Some((up, su));
        }
        let dn = ref_y - dy;
        let sd = world.standing_surface_y(x, dn, z);
        if !sd.is_nan() {
            return Some((dn, sd));
        }
    }
    None
}

// Tiny inline binary min-heap helpers for the 2D coarse grid (zero allocations beyond Vec capacity).
#[inline]
fn heap_push(heap: &mut Vec<(f32, usize)>, f: f32, idx: usize) {
    let mut i = heap.len();
    heap.push((f, idx));
    while i > 0 {
        let p = (i - 1) >> 1;
        if heap[p].0 <= f {
            break;
        }
        heap.swap(i, p);
        i = p;
    }
}

#[inline]
fn heap_pop(heap: &mut Vec<(f32, usize)>) -> Option<(f32, usize)> {
    if heap.is_empty() {
        return None;
    }
    let top = heap[0];
    let last = heap.pop().unwrap();
    if !heap.is_empty() {
        heap[0] = last;
        let sz = heap.len();
        let mut i = 0;
        loop {
            let l = (i << 1) + 1;
            if l >= sz {
                break;
            }
            let r = l + 1;
            let best = if r < sz && heap[r].0 < heap[l].0 { r } else { l };
            if heap[i].0 <= heap[best].0 {
                break;
            }
            heap.swap(i, best);
            i = best;
        }
    }
    Some(top)
}
