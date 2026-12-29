//! All 10 specialized Hyperion path solvers:
//! 1. `DirectLineSolver` (O(dist) step-talisman-aware fast path)
//! 2. `ShortRangeSolver` (sub-ms local A*)
//! 3. `StairSlabSolver` (smooth STEP-preferring slab/stair/top-slab specialist)
//! 4. `VerticalClimbSolver` (ladders, vines, high Jump Boost climbs, controlled drops)
//! 5. `ObstacleSolver` (tight walls, fences, low ceilings, slaloms)
//! 6. `BambooSolver` (exact shifted bamboo XZ AABB gap width + clearing preference)
//! 7. `WaterSolver` (true MC 1.13+ 1-block-submerged sprint-swim specialist + bubble/shoreline exit)
//! 8. `FlightSolver` (3D creative flight with 26-connected octile)
//! 9. `HumanFlowSolver` (Hierarchical 8x8 Coarse Comfort Spine + Head-Hitter + Heatness overland)
//! 10. `LongRangeSolver` (universal weighted A* + corridor-guided fallback)

use std::sync::atomic::AtomicBool;
use std::time::{Duration, Instant};

use crate::config::SpeedRegime;
use crate::math::{
    BlockPos3i, DX_8, DZ_8, clamp_f32, dir_offset, mc_yaw_forward, octile_3d, octile_xz, tie_jitter,
};
use crate::search::astar::astar_search;
use crate::search::coarse_graph::build_macro_spine;
use crate::search::transitions::{
    ExpandBounds, ExpandOpts, expand_ground, ground_goal_pred, reset_transition_cache,
    resolve_surface_y,
};
use crate::search::types::{
    FailureCode, MoveKind, RouteNode, RoutePlan, RouteQuery, duration_nanos,
};
use crate::voxel::VoxelWorld;
use crate::voxel::probe::TerrainProbe;

pub trait PathSolver: Send + Sync {
    fn id(&self) -> &'static str;
    fn score(&self, query: &RouteQuery, probe: &TerrainProbe) -> f64;
    fn solve(
        &self,
        query: &RouteQuery,
        world: &dyn VoxelWorld,
        probe: &TerrainProbe,
        cancelled: Option<&AtomicBool>,
    ) -> RoutePlan;
}

// ---------------------------------------------------------------------------
// 1. DirectLineSolver — O(dist) fast path (supports 1-block step talisman!)
// ---------------------------------------------------------------------------
pub struct DirectLineSolver;

impl PathSolver for DirectLineSolver {
    fn id(&self) -> &'static str {
        "direct-line"
    }

    fn score(&self, query: &RouteQuery, probe: &TerrainProbe) -> f64 {
        let max_dy = if query.max_step_height >= 1.0 { 4 } else { 1 };
        if !probe.direct_line_clear
            || query.has_avoided_nodes()
            || probe.bamboo_hits > 0
            || probe.start_in_water
            || probe.goal_in_water
            || probe.water_along_line
            || probe.player_flying
            || probe.dist_xz > 18.0
            || probe.delta_y.abs() > max_dy
        {
            return -1.0;
        }
        100.0
    }

    fn solve(
        &self,
        query: &RouteQuery,
        world: &dyn VoxelWorld,
        probe: &TerrainProbe,
        _cancelled: Option<&AtomicBool>,
    ) -> RoutePlan {
        let t0 = Instant::now();
        let s = query.start;
        let g = query.goal;
        let start_surf = world.standing_surface_y(s.x, s.y, s.z);
        if start_surf.is_nan() {
            return RoutePlan::no_path(
                self.id(),
                0,
                duration_nanos(t0.elapsed()),
                FailureCode::StartUnstandable,
                "Start not standable",
                Some(s),
            );
        }

        let steps = ((probe.dist_3d * 1.5).ceil() as usize).max(1);
        let mut nodes = Vec::with_capacity(steps + 2);
        nodes.push(RouteNode::grid(s.x, s.y, s.z, start_surf, MoveKind::Walk));
        let mut prev_x = s.x;
        let mut prev_y = s.y;
        let mut prev_z = s.z;
        let mut prev_surf = start_surf;
        let mut total_cost = 0.0;
        let max_step = query.max_step_height as f64;

        for i in 1..=steps {
            let t = i as f64 / steps as f64;
            let nx = (s.x as f64 + 0.5 + (g.x - s.x) as f64 * t).floor() as i32;
            let nz = (s.z as f64 + 0.5 + (g.z - s.z) as f64 * t).floor() as i32;
            let base_y = (s.y as f64 + (g.y - s.y) as f64 * t).round() as i32;
            if nx == prev_x && nz == prev_z && base_y == prev_y {
                continue;
            }
            let mut chosen = None;
            for oy in [0, -1, 1] {
                let cy = base_y + oy;
                let surf = world.standing_surface_y(nx, cy, nz);
                if surf.is_nan() || world.traversal_penalty(nx, cy, nz) > 0.0 {
                    continue;
                }
                if let Some(kind) = try_direct_step(
                    world,
                    prev_x,
                    prev_y,
                    prev_z,
                    prev_surf,
                    nx,
                    cy,
                    nz,
                    surf,
                    max_step,
                ) {
                    chosen = Some((cy, surf, kind));
                    break;
                }
            }
            let Some((cy, surf, kind)) = chosen else {
                return RoutePlan::no_path(
                    self.id(),
                    i,
                    duration_nanos(t0.elapsed()),
                    FailureCode::DirectLineBlocked,
                    "Direct walk surface interrupted",
                    Some(BlockPos3i::new(nx, base_y, nz)),
                );
            };
            total_cost += (((nx - prev_x).pow(2) + (nz - prev_z).pow(2)) as f64).sqrt();
            nodes.push(RouteNode::grid(nx, cy, nz, surf, kind));
            prev_x = nx;
            prev_y = cy;
            prev_z = nz;
            prev_surf = surf;
        }

        if prev_x != g.x || prev_z != g.z {
            let mut final_step = None;
            for oy in [0, -1, 1] {
                let cy = g.y + oy;
                let surf = world.standing_surface_y(g.x, cy, g.z);
                if !surf.is_nan() && world.traversal_penalty(g.x, cy, g.z) <= 0.0 {
                    if let Some(kind) = try_direct_step(
                        world, prev_x, prev_y, prev_z, prev_surf, g.x, cy, g.z, surf, max_step,
                    ) {
                        final_step = Some((cy, surf, kind));
                        break;
                    }
                }
            }
            let Some((cy, surf, kind)) = final_step else {
                return RoutePlan::no_path(
                    self.id(),
                    steps,
                    duration_nanos(t0.elapsed()),
                    FailureCode::GoalUnreachable,
                    "Goal unreachable on direct line",
                    Some(g),
                );
            };
            total_cost += (((g.x - prev_x).pow(2) + (g.z - prev_z).pow(2)) as f64).sqrt();
            nodes.push(RouteNode::grid(g.x, cy, g.z, surf, kind));
        }

        RoutePlan::success(
            self.id(),
            nodes,
            total_cost,
            steps,
            duration_nanos(t0.elapsed()),
            "Direct line clear",
        )
    }
}

#[allow(clippy::too_many_arguments)]
fn try_direct_step(
    world: &dyn VoxelWorld,
    fx: i32,
    fy: i32,
    fz: i32,
    from_surf: f64,
    tx: i32,
    ty: i32,
    tz: i32,
    to_surf: f64,
    max_step: f64,
) -> Option<MoveKind> {
    let dx = tx - fx;
    let dz = tz - fz;
    if dx.abs() > 1 || dz.abs() > 1 {
        return None;
    }
    let is_diag = dx != 0 && dz != 0;
    if is_diag
        && (!world.can_move_diag(fx, fy.max(ty), fz, dx, dz, max_step as f32)
            || (ty < fy && !world.can_move_diag(fx, ty, fz, dx, dz, max_step as f32)))
    {
        return None;
    }
    let dy = to_surf - from_surf;
    if dy.abs() <= max_step {
        if !world.has_vertical_clearance(fx, fz, from_surf, tx, tz, to_surf) {
            return None;
        }
        return Some(if dy.abs() > 0.05 { MoveKind::Step } else { MoveKind::Walk });
    }
    if !is_diag
        && ty == fy + 1
        && dy > max_step
        && dy <= 1.05
        && (world.can_step_up_stair(fx, fz, tx, fy, tz)
            || world.can_step_up_stair(fx, fz, tx, ty, tz))
        && !world.is_fence_or_tall_barrier(tx, ty - 1, tz)
        && world.has_vertical_clearance(fx, fz, from_surf, tx, tz, to_surf)
    {
        return Some(MoveKind::Step);
    }
    None
}

// ---------------------------------------------------------------------------
// 2. ShortRangeSolver — sub-ms local A* (<= 16 blocks)
// ---------------------------------------------------------------------------
pub struct ShortRangeSolver;

impl PathSolver for ShortRangeSolver {
    fn id(&self) -> &'static str {
        "short-range"
    }

    fn score(&self, _query: &RouteQuery, probe: &TerrainProbe) -> f64 {
        if probe.player_flying || probe.start_in_water || probe.goal_in_water || probe.dist_xz > 18.0
        {
            return -1.0;
        }
        if probe.dist_xz <= 14.0 { 92.0 } else { 80.0 }
    }

    fn solve(
        &self,
        query: &RouteQuery,
        world: &dyn VoxelWorld,
        _probe: &TerrainProbe,
        cancelled: Option<&AtomicBool>,
    ) -> RoutePlan {
        reset_transition_cache();
        let s = query.start;
        let g = query.goal;
        let bounds = ExpandBounds {
            min_x: s.x.min(g.x) - 14,
            max_x: s.x.max(g.x) + 14,
            min_z: s.z.min(g.z) - 14,
            max_z: s.z.max(g.z) + 14,
            min_y: s.y.min(g.y) - 10,
            max_y: s.y.max(g.y) + 10,
        };
        let opts = ExpandOpts {
            max_drop: 3,
            step_cost: 0.22,
            allow_climb: true,
            allow_water_wade: true,
            dir_offset: dir_offset(query.variation_seed),
            include_wall_cost: true,
            max_parkour_dist: if query.has_avoided_nodes() { 2 } else { 4 },
        };
        let deadline = Instant::now() + Duration::from_millis(query.timeout_ms.max(10));
        astar_search(
            self.id(),
            s,
            g,
            query.max_iterations.min(8_000),
            deadline,
            1.25,
            cancelled,
            ground_goal_pred(world, g),
            |x, y, z| octile_xz(g.x - x, g.z - z) + (g.y - y).abs() as f32 * 0.75,
            |x, y, z, kind, v| expand_ground(world, query, x, y, z, bounds, opts, kind, v),
            |x, y, z, kind| resolve_surface_y(world, x, y, z, kind),
            MoveKind::Walk,
            900,
            true,
        )
    }
}

// ---------------------------------------------------------------------------
// 3. StairSlabSolver — smooth STEP-preferring slab/stair/top-slab specialist
// ---------------------------------------------------------------------------
pub struct StairSlabSolver;

impl PathSolver for StairSlabSolver {
    fn id(&self) -> &'static str {
        "stairs-slabs"
    }

    fn score(&self, _query: &RouteQuery, probe: &TerrainProbe) -> f64 {
        if probe.player_flying
            || probe.water_along_line
            || probe.start_in_water
            || probe.goal_in_water
            || probe.dist_xz > 48.0
        {
            return -1.0;
        }
        if probe.stair_slab_hits >= 2 && probe.dist_xz <= 32.0 {
            94.5
        } else if probe.stair_slab_hits >= 2 {
            88.0
        } else if probe.stair_slab_hits == 1 {
            75.0
        } else {
            -1.0
        }
    }

    fn solve(
        &self,
        query: &RouteQuery,
        world: &dyn VoxelWorld,
        _probe: &TerrainProbe,
        cancelled: Option<&AtomicBool>,
    ) -> RoutePlan {
        reset_transition_cache();
        let s = query.start;
        let g = query.goal;
        let bounds = ExpandBounds {
            min_x: s.x.min(g.x) - 18,
            max_x: s.x.max(g.x) + 18,
            min_z: s.z.min(g.z) - 18,
            max_z: s.z.max(g.z) + 18,
            min_y: s.y.min(g.y) - 12,
            max_y: s.y.max(g.y) + 12,
        };
        let opts = ExpandOpts {
            max_drop: 3,
            step_cost: 0.12,
            allow_climb: false,
            allow_water_wade: false,
            dir_offset: dir_offset(query.variation_seed),
            include_wall_cost: true,
            max_parkour_dist: if query.has_avoided_nodes() { 0 } else { 4 },
        };
        let deadline = Instant::now() + Duration::from_millis(query.timeout_ms.max(10));
        astar_search(
            self.id(),
            s,
            g,
            query.max_iterations.min(12_000),
            deadline,
            1.25,
            cancelled,
            ground_goal_pred(world, g),
            |x, y, z| octile_xz(g.x - x, g.z - z) + (g.y - y).abs() as f32 * 0.75,
            |x, y, z, kind, v| expand_ground(world, query, x, y, z, bounds, opts, kind, v),
            |x, y, z, kind| resolve_surface_y(world, x, y, z, kind),
            MoveKind::Walk,
            1500,
            true,
        )
    }
}

// ---------------------------------------------------------------------------
// 4. VerticalClimbSolver — ladders, vines, Jump Boost cliffs & controlled drops
// ---------------------------------------------------------------------------
pub struct VerticalClimbSolver;

impl PathSolver for VerticalClimbSolver {
    fn id(&self) -> &'static str {
        "vertical-climb"
    }

    fn score(&self, _query: &RouteQuery, probe: &TerrainProbe) -> f64 {
        if probe.player_flying {
            return -1.0;
        }
        let ady = probe.delta_y.abs() as f64;
        if probe.climbable_hits >= 1
            && probe.delta_y.abs() >= 2
            && probe.dist_xz <= 48.0
            && (probe.dist_xz <= 20.0 || ady >= probe.dist_xz * 0.25)
        {
            return 95.5;
        }
        if probe.delta_y.abs() >= 8
            && probe.dist_xz <= 64.0
            && (probe.dist_xz <= 24.0 || ady >= probe.dist_xz * 0.45)
        {
            return 94.0;
        }
        if probe.delta_y.abs() >= 4 && probe.dist_xz <= 48.0 {
            82.0
        } else if probe.delta_y.abs() >= 3 && probe.dist_xz <= 32.0 {
            72.0
        } else {
            -1.0
        }
    }

    fn solve(
        &self,
        query: &RouteQuery,
        world: &dyn VoxelWorld,
        probe: &TerrainProbe,
        cancelled: Option<&AtomicBool>,
    ) -> RoutePlan {
        reset_transition_cache();
        let s = query.start;
        let g = query.goal;
        let xz_pad = (probe.delta_y.abs() + 12).max(18);
        let bounds = ExpandBounds {
            min_x: s.x.min(g.x) - xz_pad,
            max_x: s.x.max(g.x) + xz_pad,
            min_z: s.z.min(g.z) - xz_pad,
            max_z: s.z.max(g.z) + xz_pad,
            min_y: s.y.min(g.y) - 16,
            max_y: s.y.max(g.y) + 24,
        };
        let opts = ExpandOpts {
            max_drop: 4,
            step_cost: 0.20,
            allow_climb: true,
            allow_water_wade: true,
            dir_offset: dir_offset(query.variation_seed),
            include_wall_cost: true,
            max_parkour_dist: if query.has_avoided_nodes() { 2 } else { 4 },
        };
        let deadline = Instant::now() + Duration::from_millis(query.timeout_ms.max(10));
        astar_search(
            self.id(),
            s,
            g,
            query.max_iterations.min(14_000),
            deadline,
            1.32,
            cancelled,
            ground_goal_pred(world, g),
            |x, y, z| octile_xz(g.x - x, g.z - z) + (g.y - y).abs() as f32 * 0.75,
            |x, y, z, kind, v| expand_ground(world, query, x, y, z, bounds, opts, kind, v),
            |x, y, z, kind| resolve_surface_y(world, x, y, z, kind),
            MoveKind::Walk,
            1500,
            true,
        )
    }
}

// ---------------------------------------------------------------------------
// 5. ObstacleSolver — dense walls, fences, low ceilings & tight slaloms
// ---------------------------------------------------------------------------
pub struct ObstacleSolver;

impl PathSolver for ObstacleSolver {
    fn id(&self) -> &'static str {
        "obstacle"
    }

    fn score(&self, _query: &RouteQuery, probe: &TerrainProbe) -> f64 {
        if probe.player_flying || probe.start_in_water || probe.goal_in_water || probe.dist_xz > 48.0
        {
            return -1.0;
        }
        if probe.obstacle_hits >= 3 {
            86.0
        } else if probe.obstacle_hits >= 1 {
            76.0
        } else {
            -1.0
        }
    }

    fn solve(
        &self,
        query: &RouteQuery,
        world: &dyn VoxelWorld,
        _probe: &TerrainProbe,
        cancelled: Option<&AtomicBool>,
    ) -> RoutePlan {
        reset_transition_cache();
        let s = query.start;
        let g = query.goal;
        let bounds = ExpandBounds {
            min_x: s.x.min(g.x) - 24,
            max_x: s.x.max(g.x) + 24,
            min_z: s.z.min(g.z) - 24,
            max_z: s.z.max(g.z) + 24,
            min_y: s.y.min(g.y) - 14,
            max_y: s.y.max(g.y) + 14,
        };
        let opts = ExpandOpts {
            max_drop: 3,
            step_cost: 0.25,
            allow_climb: true,
            allow_water_wade: true,
            dir_offset: dir_offset(query.variation_seed),
            include_wall_cost: true,
            max_parkour_dist: if query.has_avoided_nodes() { 2 } else { 4 },
        };
        let deadline = Instant::now() + Duration::from_millis(query.timeout_ms.max(10));
        astar_search(
            self.id(),
            s,
            g,
            query.max_iterations.min(18_000),
            deadline,
            1.35,
            cancelled,
            ground_goal_pred(world, g),
            |x, y, z| octile_xz(g.x - x, g.z - z) + (g.y - y).abs() as f32 * 0.75,
            |x, y, z, kind, v| expand_ground(world, query, x, y, z, bounds, opts, kind, v),
            |x, y, z, kind| resolve_surface_y(world, x, y, z, kind),
            MoveKind::Walk,
            1800,
            true,
        )
    }
}

// ---------------------------------------------------------------------------
// 6. BambooSolver — exact shifted bamboo AABB gap checking + clearing routing
// ---------------------------------------------------------------------------
pub struct BambooSolver;

impl PathSolver for BambooSolver {
    fn id(&self) -> &'static str {
        "bamboo"
    }

    fn score(&self, _query: &RouteQuery, probe: &TerrainProbe) -> f64 {
        if probe.player_flying || probe.start_in_water || probe.goal_in_water {
            return -1.0;
        }
        if probe.bamboo_hits >= 2 || (probe.bamboo_hits >= 1 && probe.dist_xz <= 48.0) {
            97.5
        } else {
            -1.0
        }
    }

    fn solve(
        &self,
        query: &RouteQuery,
        world: &dyn VoxelWorld,
        probe: &TerrainProbe,
        cancelled: Option<&AtomicBool>,
    ) -> RoutePlan {
        reset_transition_cache();
        let s = query.start;
        let g = query.goal;
        let dist = probe.dist_xz;
        let xz_pad = ((dist * 0.20) as i32).clamp(24, 40);
        let y_pad = ((dist * 0.22) as i32).clamp(20, 36);
        let bounds = ExpandBounds {
            min_x: s.x.min(g.x) - xz_pad,
            max_x: s.x.max(g.x) + xz_pad,
            min_z: s.z.min(g.z) - xz_pad,
            max_z: s.z.max(g.z) + xz_pad,
            min_y: s.y.min(g.y) - y_pad,
            max_y: s.y.max(g.y) + y_pad,
        };
        let opts = ExpandOpts {
            max_drop: 3,
            step_cost: 0.25,
            allow_climb: probe.delta_y.abs() >= 6 || probe.climbable_hits >= 1,
            allow_water_wade: true,
            dir_offset: dir_offset(query.variation_seed),
            include_wall_cost: false,
            max_parkour_dist: if query.has_avoided_nodes() { 0 } else { 2 },
        };
        let reject_vines = probe.delta_y.abs() < 6;
        let weight = (1.45 + ((dist - 32.0).max(0.0) * 0.0065).min(0.65) as f32).min(2.45);
        let deadline = Instant::now() + Duration::from_millis(query.timeout_ms.max(10));

        astar_search(
            self.id(),
            s,
            g,
            query.max_iterations.min(if dist > 48.0 { 24_000 } else { 14_000 }),
            deadline,
            weight,
            cancelled,
            ground_goal_pred(world, g),
            |x, y, z| octile_xz(g.x - x, g.z - z) + (g.y - y).abs() as f32 * 0.75,
            |cx, cy, cz, in_kind, visit| {
                expand_ground(world, query, cx, cy, cz, bounds, opts, in_kind, &mut |nx, ny, nz, mut cost, kind| {
                    let dx = nx - cx;
                    let dz = nz - cz;
                    if kind == MoveKind::Jump && dx != 0 && dz != 0 {
                        return;
                    }
                    if kind == MoveKind::Climb && reject_vines && (world.is_vine(nx, ny, nz) || world.is_vine(cx, cy, cz)) {
                        return;
                    }
                    // Reject physically impassable pinched bamboo gaps using exact XZ stalk offsets!
                    if !world.bamboo_corridor_width_ok(nx, ny, nz) {
                        return;
                    }
                    let mut adj_b = 0;
                    for (ox, oz) in [(1, 0), (-1, 0), (0, 1), (0, -1)] {
                        if world.is_bamboo(nx + ox, ny, nz + oz) || world.is_bamboo(nx + ox, ny + 1, nz + oz) {
                            adj_b += 1;
                        }
                    }
                    if kind == MoveKind::Jump && dx * dx + dz * dz >= 4 && adj_b >= 2 {
                        return;
                    }
                    cost += (adj_b as f32 * 0.85 + world.tall_wall_count(nx, ny, nz) as f32 * 0.25).min(4.5);
                    visit(nx, ny, nz, cost, kind);
                });
            },
            |x, y, z, kind| resolve_surface_y(world, x, y, z, kind),
            MoveKind::Walk,
            1400,
            true,
        )
    }
}

// ---------------------------------------------------------------------------
// 7. WaterSolver — True 1.13+ Sprint-Swimming (5.61 b/s submerged) + Shoreline Exit
// ---------------------------------------------------------------------------
pub struct WaterSolver;

impl PathSolver for WaterSolver {
    fn id(&self) -> &'static str {
        "water"
    }

    fn score(&self, _query: &RouteQuery, probe: &TerrainProbe) -> f64 {
        if probe.player_flying {
            return -1.0;
        }
        if probe.start_in_water || probe.goal_in_water {
            if (probe.start_in_water && probe.goal_in_water)
                || probe.dist_xz <= 28.0
                || probe.water_along_line
            {
                96.5
            } else {
                88.5
            }
        } else if probe.water_along_line {
            91.5
        } else {
            -1.0
        }
    }

    fn solve(
        &self,
        query: &RouteQuery,
        world: &dyn VoxelWorld,
        probe: &TerrainProbe,
        cancelled: Option<&AtomicBool>,
    ) -> RoutePlan {
        reset_transition_cache();
        let s = query.start;
        let g = query.goal;
        let xz_pad = ((probe.dist_xz * 0.55).ceil() as i32).clamp(12, 24);
        let goal_sub = world.is_submerged_water(g.x, g.y, g.z);
        let y_pad = if goal_sub { 14 } else { 8 };
        let bounds = ExpandBounds {
            min_x: s.x.min(g.x) - xz_pad,
            max_x: s.x.max(g.x) + xz_pad,
            min_z: s.z.min(g.z) - xz_pad,
            max_z: s.z.max(g.z) + xz_pad,
            min_y: s.y.min(g.y) - y_pad,
            max_y: s.y.max(g.y) + y_pad,
        };
        let dir_off = dir_offset(query.variation_seed);
        let goal_exact = world.is_swimmable(g.x, g.y, g.z)
            || world.is_sprint_swimmable(g.x, g.y, g.z)
            || world.is_standable(g.x, g.y, g.z);
        let water_end = probe.start_in_water || probe.goal_in_water;
        let weight = (1.50 + ((probe.dist_xz - 32.0).max(0.0) * 0.0065).min(0.85) as f32)
            .max(if water_end { 1.60 } else { 1.95 })
            .min(2.45);
        let deadline = Instant::now() + Duration::from_millis(query.timeout_ms.max(10));

        astar_search(
            self.id(),
            s,
            g,
            query.max_iterations.min(if probe.dist_xz > 64.0 { 14_000 } else { 8_000 }),
            deadline,
            weight,
            cancelled,
            |x, y, z| x == g.x && z == g.z && if goal_exact { y == g.y } else { (y - g.y).abs() <= 1 },
            |x, y, z| octile_xz(g.x - x, g.z - z) + (g.y - y).abs() as f32 * 0.75,
            |x, y, z, in_kind, visit| {
                expand_water_or_shore(
                    world, query, g, goal_sub, water_end, x, y, z, bounds, dir_off, in_kind, visit,
                );
            },
            |x, y, z, kind| resolve_surface_y(world, x, y, z, kind),
            if probe.start_in_water { MoveKind::Swim } else { MoveKind::Walk },
            if probe.dist_xz > 64.0 { 1100 } else { 750 },
            true,
        )
    }
}

#[allow(clippy::too_many_arguments)]
fn expand_water_or_shore(
    world: &dyn VoxelWorld,
    query: &RouteQuery,
    g: BlockPos3i,
    goal_submerged: bool,
    water_end: bool,
    x: i32,
    y: i32,
    z: i32,
    bounds: ExpandBounds,
    dir_off: usize,
    incoming_kind: MoveKind,
    visit: &mut dyn FnMut(i32, i32, i32, f32, MoveKind),
) {
    let in_water = world.is_swimmable(x, y, z)
        || (query.enable_sprint_swim && world.is_sprint_swimmable(x, y, z));

    if in_water {
        let submerged = world.is_water(x, y + 1, z);
        let can_breathe = query.can_breathe_underwater;
        let swim_div = query.water_speed_scale.max(1.0);

        // Ascend in water (bubble column, surfacing near shore, or waterfall climb)
        if y + 1 <= bounds.max_y && world.is_swimmable(x, y + 1, z) {
            let up_cost = if world.is_upward_bubble_column(x, y, z) {
                0.25
            } else if !world.is_water(x, y + 2, z) || !world.is_water(x, y + 3, z) {
                0.60
            } else if !world.is_water(x, y + 5, z) {
                2.45
            } else {
                let ratio = (query.move_speed_scale / swim_div * 0.65).clamp(1.0, 2.2);
                4.20 * ratio
            };
            visit(x, y + 1, z, up_cost + query.avoid_penalty_for(x, y + 1, z), MoveKind::Swim);
        }

        // Dive 1 block down into the fast sprint-swim lane (or deeper toward submerged goal)
        if y - 1 >= bounds.min_y
            && !world.is_upward_bubble_column(x, y - 1, z)
            && world.is_sprint_swimmable(x, y - 1, z)
            && !world.is_hazard(x, y - 2, z)
        {
            let dist_xz = (g.x - x).abs() + (g.z - z).abs();
            let sprint_swim_dive = query.enable_sprint_swim && !submerged && dist_xz >= 4;
            let dive_cost = if sprint_swim_dive || (goal_submerged && dist_xz <= 16) {
                0.95
            } else if can_breathe {
                1.85
            } else {
                5.5
            };
            visit(x, y - 1, z, dive_cost + query.avoid_penalty_for(x, y - 1, z), MoveKind::Swim);
        }

        for i in 0..8 {
            let d = (i + dir_off) & 7;
            let dx = DX_8[d];
            let dz = DZ_8[d];
            let nx = x + dx;
            let nz = z + dz;
            if nx < bounds.min_x || nx > bounds.max_x || nz < bounds.min_z || nz > bounds.max_z {
                continue;
            }
            let is_diag = dx != 0 && dz != 0;
            let base_h = if is_diag { 1.414_213_5_f32 } else { 1.0 };

            if !is_diag && !world.is_hazard(nx, y, nz) {
                if world.is_climbable(nx, y, nz) && world.is_passable_or_climbable(nx, y + 1, nz) {
                    visit(nx, y, nz, base_h + 0.6 + query.avoid_penalty_for(nx, y, nz), MoveKind::Climb);
                } else if y + 1 <= bounds.max_y
                    && world.is_climbable(nx, y + 1, nz)
                    && world.is_passable_or_climbable(nx, y + 2, nz)
                {
                    visit(nx, y + 1, nz, base_h + 0.8 + query.avoid_penalty_for(nx, y + 1, nz), MoveKind::Climb);
                }
            }

            let y_hi = (y + 1).min(bounds.max_y);
            let y_lo = (y - 1).max(bounds.min_y);
            for ny in (y_lo..=y_hi).rev() {
                if is_diag
                    && (!world.can_swim_diag_corner(x + dx, z, y.min(ny), y.max(ny))
                        || !world.can_swim_diag_corner(x, z + dz, y.min(ny), y.max(ny)))
                {
                    continue;
                }
                let swim_ok = world.is_swimmable(nx, ny, nz)
                    || (query.enable_sprint_swim && world.is_sprint_swimmable(nx, ny, nz));
                if swim_ok && !world.is_hazard(nx, ny - 1, nz) {
                    if ny < y && world.is_upward_bubble_column(nx, ny, nz) {
                        continue;
                    }
                    let target_sub = world.is_water(nx, ny + 1, nz);
                    // Golden Sprint-Swim Lane: 1 block below surface (water at ny+1, air at ny+2)
                    // moves at 5.61 b/s (2.5x faster than surface space-bobbing!) with easy breath-pops!
                    let ideal_sprint_lane =
                        query.enable_sprint_swim && target_sub && !world.is_water(nx, ny + 2, nz);
                    let dist_cell = (g.x - nx).abs() + (g.z - nz).abs();
                    let near_sub_goal = goal_submerged && dist_cell <= 5;

                    let step_bias = if ideal_sprint_lane {
                        query.calibrated.sprint_swim_cost_mult / swim_div
                    } else if target_sub && query.enable_sprint_swim && can_breathe {
                        (query.calibrated.sprint_swim_cost_mult + 0.08) / swim_div
                    } else {
                        // Surface bobbing is much slower — make submerged sprint-swim win clearly!
                        (if water_end { 1.75 } else { 2.25 }) / swim_div
                    };
                    let drown_pen = if !target_sub || ideal_sprint_lane || can_breathe || near_sub_goal {
                        0.0
                    } else if ny > y && submerged {
                        0.5
                    } else if world.is_water(nx, ny + 2, nz) {
                        3.5
                    } else {
                        1.5
                    };
                    let wf_up = if ny > y
                        && target_sub
                        && world.is_water(nx, ny + 2, nz)
                        && world.is_water(nx, ny + 3, nz)
                        && !world.is_upward_bubble_column(nx, ny, nz)
                    {
                        3.20 * (query.move_speed_scale / swim_div * 0.65).clamp(1.0, 2.2)
                    } else {
                        0.0
                    };
                    let bubble = if ny > y && world.is_upward_bubble_column(nx, ny, nz) {
                        -0.35
                    } else {
                        0.0
                    };
                    let jit = tie_jitter(query.variation_seed, nx, ny, nz, query.variation_strength);
                    visit(
                        nx,
                        ny,
                        nz,
                        (base_h * step_bias + drown_pen + wf_up + bubble + jit + query.avoid_penalty_for(nx, ny, nz))
                            .max(0.25),
                        MoveKind::Swim,
                    );
                } else if !world.is_water(nx, ny, nz) {
                    // Clean shoreline climb-out onto dry land
                    let to_surf = world.standing_surface_y(nx, ny, nz);
                    if to_surf.is_nan() {
                        continue;
                    }
                    let avoid = query.avoid_penalty_for(nx, ny, nz);
                    let pen = world.traversal_penalty(nx, ny, nz);
                    let jit = tie_jitter(query.variation_seed, nx, ny, nz, query.variation_strength);
                    if ny > y {
                        if !is_diag
                            && to_surf - y as f64 <= 1.20
                            && world.is_passable(x, y + 2, z)
                            && !world.is_fence_or_tall_barrier(nx, ny - 1, nz)
                            && world.has_vertical_clearance(x, z, y as f64, nx, nz, to_surf)
                        {
                            visit(nx, ny, nz, base_h + 0.90 + pen + avoid + jit, MoveKind::Jump);
                        }
                    } else if world.has_vertical_clearance(x, z, y as f64, nx, nz, to_surf) {
                        visit(nx, ny, nz, base_h + 0.30 + pen + avoid + jit, MoveKind::Step);
                    }
                }
            }
        }
        return;
    }

    // Dry-land approach to/from water
    let opts = ExpandOpts {
        max_drop: 3,
        step_cost: 0.25,
        allow_climb: true,
        allow_water_wade: true,
        dir_offset: dir_off,
        include_wall_cost: true,
        max_parkour_dist: 2,
    };
    expand_ground(world, query, x, y, z, bounds, opts, incoming_kind, visit);
}

// ---------------------------------------------------------------------------
// 8. FlightSolver — 3D creative flight specialist
// ---------------------------------------------------------------------------
pub struct FlightSolver;

impl PathSolver for FlightSolver {
    fn id(&self) -> &'static str {
        "flight"
    }

    fn score(&self, _query: &RouteQuery, probe: &TerrainProbe) -> f64 {
        if probe.player_flying {
            100.0
        } else if probe.can_fly && (probe.delta_y.abs() >= 6 || probe.dist_xz > 36.0) {
            95.0
        } else {
            -1.0
        }
    }

    fn solve(
        &self,
        query: &RouteQuery,
        world: &dyn VoxelWorld,
        _probe: &TerrainProbe,
        cancelled: Option<&AtomicBool>,
    ) -> RoutePlan {
        let s = query.start;
        let g = query.goal;
        let pad = 16;
        let min_x = s.x.min(g.x) - pad;
        let max_x = s.x.max(g.x) + pad;
        let min_z = s.z.min(g.z) - pad;
        let max_z = s.z.max(g.z) + pad;
        let min_y = s.y.min(g.y) - pad;
        let max_y = s.y.max(g.y) + pad;
        let deadline = Instant::now() + Duration::from_millis(query.timeout_ms.max(10));

        astar_search(
            self.id(),
            s,
            g,
            query.max_iterations.min(24_000),
            deadline,
            1.35,
            cancelled,
            |x, y, z| (x - g.x).abs() <= 1 && (z - g.z).abs() <= 1 && (y - g.y).abs() <= 1,
            |x, y, z| octile_3d(g.x - x, g.y - y, g.z - z),
            |x, y, z, _, visit| {
                for dx in -1..=1 {
                    let nx = x + dx;
                    if nx < min_x || nx > max_x {
                        continue;
                    }
                    for dy in -1..=1 {
                        let ny = y + dy;
                        if ny < min_y || ny > max_y {
                            continue;
                        }
                        for dz in -1..=1 {
                            if dx == 0 && dy == 0 && dz == 0 {
                                continue;
                            }
                            let nz = z + dz;
                            if nz < min_z || nz > max_z {
                                continue;
                            }
                            if !world.is_flyable(nx, ny, nz) {
                                continue;
                            }
                            if dx != 0 && dz != 0 && (!world.is_flyable(x + dx, y, z) || !world.is_flyable(x, y, z + dz)) {
                                continue;
                            }
                            let steps = dx.abs() + dy.abs() + dz.abs();
                            let base = match steps {
                                1 => 1.0,
                                2 => 1.414_213_5,
                                _ => 1.732_050_8,
                            };
                            let wall = world.tall_wall_count(nx, ny, nz) as f32 * 0.15;
                            let jit = tie_jitter(query.variation_seed, nx, ny, nz, query.variation_strength);
                            visit(nx, ny, nz, base + wall + jit + query.avoid_penalty_for(nx, ny, nz), MoveKind::Fly);
                        }
                    }
                }
            },
            |_x, y, _z, _| y as f64,
            MoveKind::Fly,
            2000,
            true,
        )
    }
}

// ---------------------------------------------------------------------------
// 9. HumanFlowSolver — Hierarchical 8x8 Macro Comfort Spine + Heatness + Head-Hitter
// ---------------------------------------------------------------------------
pub struct HumanFlowSolver;

impl PathSolver for HumanFlowSolver {
    fn id(&self) -> &'static str {
        "human-flow"
    }

    fn score(&self, query: &RouteQuery, probe: &TerrainProbe) -> f64 {
        if probe.player_flying
            || probe.start_in_water
            || probe.goal_in_water
            || query.heatness.is_nan()
            || probe.dist_xz <= 14.0
        {
            return -1.0;
        }
        if probe.climbable_hits >= 1
            && probe.delta_y.abs() >= 3
            && (probe.dist_xz <= 24.0 || probe.delta_y.abs() as f64 >= probe.dist_xz * 0.25)
        {
            return -1.0;
        }
        93.5
    }

    fn solve(
        &self,
        query: &RouteQuery,
        world: &dyn VoxelWorld,
        probe: &TerrainProbe,
        cancelled: Option<&AtomicBool>,
    ) -> RoutePlan {
        reset_transition_cache();
        let s = query.start;
        let g = query.goal;
        if !world.is_loaded(s.x, s.y, s.z) {
            return RoutePlan::no_path(self.id(), 0, 0, FailureCode::StartUnloaded, "Start unloaded", Some(s));
        }

        let heat = clamp_f32(if query.heatness.is_nan() { 0.5 } else { query.heatness }, 0.0, 1.0);
        let chill = 1.0 - heat;
        let dist = probe.dist_xz;

        // Stage 1: Hierarchical 8×8 Macro Comfort Spine (<0.15ms!)
        let macro_spine = if query.enable_coarse_macro_graph && dist >= 20.0 {
            build_macro_spine(query, world)
        } else {
            None
        };

        let pad = (24.0 + 10.0 * chill as f64 + (dist - 60.0).max(0.0) * 0.12)
            .round()
            .min(48.0) as i32;
        let y_pad = ((dist * 0.22) as i32).clamp(24, 48);
        let bounds = ExpandBounds {
            min_x: s.x.min(g.x) - pad,
            max_x: s.x.max(g.x) + pad,
            min_z: s.z.min(g.z) - pad,
            max_z: s.z.max(g.z) + pad,
            min_y: s.y.min(g.y) - y_pad,
            max_y: s.y.max(g.y) + y_pad,
        };

        let dist_boost = if dist <= 26.0 {
            0.0
        } else {
            ((dist - 26.0) * 0.008).min(1.0) as f32
        };
        let base_w = (1.55 + 0.45 * chill)
            .max(query.goal_weight * (0.92 - 0.04 * chill))
            .max(1.65);
        let weight = (base_w + dist_boost).min(2.70);
        let stagnation = if dist > 48.0 { 1200 } else if dist > 24.0 { 900 } else { 600 };
        let iter_budget = query.max_iterations.min(if dist > 48.0 {
            ((dist * 42.0) as usize).max(6_000)
        } else if dist > 24.0 {
            14_000
        } else {
            9_000
        });
        let max_parkour = if query.has_avoided_nodes() {
            2
        } else if heat < 0.30 {
            2
        } else if heat < 0.70 {
            3
        } else {
            4
        };
        let opts = ExpandOpts {
            max_drop: 3,
            step_cost: (0.22 + 0.25 * chill).max(0.15),
            allow_climb: true,
            allow_water_wade: true,
            dir_offset: dir_offset(query.variation_seed),
            include_wall_cost: false,
            max_parkour_dist: max_parkour,
        };

        let reject_vines = (g.y - s.y).abs() < 6 || dist > 24.0;
        let check_water_edge = probe.water_along_line
            || probe.start_in_water
            || probe.goal_in_water
            || macro_spine.as_ref().is_some_and(|m| m.saw_water);
        let regime = query.speed_regime();
        let canopy_pen = query.calibrated.canopy_penalty * (0.35 + 1.15 * chill);
        let wall_mult = query.calibrated.wall_comfort_mult * (0.45 + 1.10 * chill);
        let max_comfort = 1.15 + 0.55 * chill;
        let flow_scale = (0.05 + 0.09 * chill) * if dist <= 48.0 { 1.0 } else { (48.0 / dist as f32).max(0.18) };
        let max_spine_pen = (0.55 + 0.30 * chill) * if dist <= 48.0 { 1.0 } else { (48.0 / dist as f32).max(0.20) };
        let pref_h = query.preferred_yaw_deg.map(mc_yaw_forward);

        let line_dx = (g.x - s.x) as f64;
        let line_dz = (g.z - s.z) as f64;
        let inv_line_denom = 1e-3 / (line_dx * line_dx + line_dz * line_dz + 1.0);
        let sgx = (s.x - g.x) as i64;
        let sgz = (s.z - g.z) as i64;
        let use_spine = macro_spine.as_ref().is_some_and(|m| !m.clean_direct);

        let deadline = Instant::now() + Duration::from_millis(query.timeout_ms.max(10));

        astar_search(
            self.id(),
            s,
            g,
            iter_budget,
            deadline,
            weight,
            cancelled,
            ground_goal_pred(world, g),
            |x, y, z| {
                let base_h = octile_xz(g.x - x, g.z - z) + (g.y - y).abs() as f32 * 0.75;
                if use_spine {
                    return base_h;
                }
                let cross = ((x - g.x) as i64 * sgz - sgx * (z - g.z) as i64).abs() as f64;
                base_h * (1.0 + cross * inv_line_denom) as f32
            },
            |cx, cy, cz, in_kind, visit| {
                let heading_fade = if pref_h.is_some() {
                    let dsx = cx - s.x;
                    let dsz = cz - s.z;
                    let d_sq = dsx * dsx + dsz * dsz;
                    if d_sq < 64 {
                        1.0 - (d_sq as f32).sqrt() * 0.125
                    } else {
                        0.0
                    }
                } else {
                    0.0
                };

                expand_ground(world, query, cx, cy, cz, bounds, opts, in_kind, &mut |nx, ny, nz, mut cost, kind| {
                    let dx = nx - cx;
                    let dz = nz - cz;
                    let dist_sq = dx * dx + dz * dz;
                    if kind == MoveKind::Jump {
                        if dist_sq >= 9 && heat < 0.30 {
                            return;
                        }
                        if dist_sq >= 16 && heat < 0.60 {
                            return;
                        }
                        cost += if dist_sq >= 16 {
                            0.55 + 2.40 * chill
                        } else if dist_sq >= 9 {
                            0.45 + 1.45 * chill
                        } else if dist_sq >= 4 {
                            0.25 + 0.55 * chill
                        } else {
                            0.30 + 1.10 * chill
                        };
                    } else if kind == MoveKind::Drop {
                        cost += 0.20 + 0.75 * chill;
                    } else if kind == MoveKind::Climb && reject_vines && (world.is_vine(nx, ny, nz) || world.is_vine(cx, cy, cz)) {
                        return;
                    } else if kind == MoveKind::Swim && chill > 0.0 && !query.enable_sprint_swim {
                        cost += 0.75 * chill;
                    }

                    // Comfort score (does NOT penalize head-hitter ceilings when beneficial!)
                    let mut comfort = 0.0_f32;
                    let surf_n = world.standing_surface_y(nx, ny, nz);
                    let is_hh = query.enable_head_hitter_boost
                        && regime != SpeedRegime::HighSpeed
                        && !surf_n.is_nan()
                        && world.is_head_hitter_corridor(cx, cy, cz, nx, ny, nz, surf_n);
                    if !is_hh && !world.is_passable(nx, ny + 2, nz) {
                        comfort += canopy_pen;
                    }
                    let walls = world.tall_wall_count(nx, ny, nz);
                    if walls > 0 {
                        comfort += walls as f32 * wall_mult;
                    }
                    if check_water_edge
                        && !world.is_water(nx, ny, nz)
                        && (world.is_water(nx + 1, ny - 1, nz)
                            || world.is_water(nx - 1, ny - 1, nz)
                            || world.is_water(nx, ny - 1, nz + 1)
                            || world.is_water(nx, ny - 1, nz - 1))
                    {
                        comfort += 0.25 + 0.45 * chill;
                    }
                    cost += comfort.min(max_comfort);

                    // Soft attraction to Stage-1 Hierarchical Macro Comfort Spine (with 2.5m free deadband)
                    if use_spine {
                        if let Some(ref spine) = macro_spine {
                            let d_sq = spine.dist_sq_xz(nx as f64 + 0.5, nz as f64 + 0.5);
                            if d_sq > 6.25 {
                                let pen = ((d_sq.sqrt() as f32 - 2.5) * flow_scale).min(max_spine_pen);
                                cost += pen;
                            }
                        }
                    }

                    // Smooth heading continuity out of current momentum on replans
                    if heading_fade > 0.0 {
                        if let Some((phx, phz)) = pref_h {
                            if dist_sq > 0 {
                                let inv = 1.0 / (dist_sq as f64).sqrt();
                                let dot = (dx as f64 * phx + dz as f64 * phz) * inv;
                                cost += (1.0 - dot as f32) * 0.45 * heading_fade;
                            }
                        }
                    }

                    visit(nx, ny, nz, cost.max(0.20), kind);
                });
            },
            |x, y, z, kind| resolve_surface_y(world, x, y, z, kind),
            MoveKind::Walk,
            stagnation,
            true,
        )
    }
}

// ---------------------------------------------------------------------------
// 10. LongRangeSolver — Universal Weighted A* & Guaranteed Fallback
// ---------------------------------------------------------------------------
pub struct LongRangeSolver;

impl PathSolver for LongRangeSolver {
    fn id(&self) -> &'static str {
        "long-range"
    }

    fn score(&self, _query: &RouteQuery, probe: &TerrainProbe) -> f64 {
        if probe.player_flying {
            return -1.0;
        }
        if probe.dist_xz > 32.0 {
            (84.0 + (probe.dist_xz - 32.0) * 0.08).min(92.0)
        } else if probe.dist_xz > 16.0 {
            72.0
        } else {
            25.0
        }
    }

    fn solve(
        &self,
        query: &RouteQuery,
        world: &dyn VoxelWorld,
        probe: &TerrainProbe,
        cancelled: Option<&AtomicBool>,
    ) -> RoutePlan {
        reset_transition_cache();
        let s = query.start;
        let g = query.goal;
        if !world.is_loaded(s.x, s.y, s.z) {
            return RoutePlan::no_path(self.id(), 0, 0, FailureCode::StartUnloaded, "Start unloaded", Some(s));
        }

        let dist = probe.dist_xz;
        let xz_pad = ((dist * 0.20) as i32).clamp(32, 48);
        let y_pad = ((dist * 0.22) as i32).clamp(24, 48);
        let bounds = ExpandBounds {
            min_x: s.x.min(g.x) - xz_pad,
            max_x: s.x.max(g.x) + xz_pad,
            min_z: s.z.min(g.z) - xz_pad,
            max_z: s.z.max(g.z) + xz_pad,
            min_y: s.y.min(g.y) - y_pad,
            max_y: s.y.max(g.y) + y_pad,
        };
        let dist_boost = if dist <= 60.0 {
            0.0
        } else {
            ((dist - 60.0) * 0.0040).min(0.65) as f32
        };
        let base_w = if dist > 48.0 {
            query.goal_weight.max(1.50)
        } else {
            query.goal_weight.max(1.25)
        };
        let weight = (base_w + dist_boost).min(2.55);
        let opts = ExpandOpts {
            max_drop: 3,
            step_cost: 0.25,
            allow_climb: true,
            allow_water_wade: true,
            dir_offset: dir_offset(query.variation_seed),
            include_wall_cost: true,
            max_parkour_dist: if query.has_avoided_nodes() { 2 } else { 4 },
        };
        let deadline = Instant::now() + Duration::from_millis(query.timeout_ms.max(10));

        astar_search(
            self.id(),
            s,
            g,
            query.max_iterations.min(if dist > 48.0 { 45_000 } else { 16_000 }),
            deadline,
            weight,
            cancelled,
            ground_goal_pred(world, g),
            |x, y, z| octile_xz(g.x - x, g.z - z) + (g.y - y).abs() as f32 * 0.75,
            |x, y, z, kind, v| expand_ground(world, query, x, y, z, bounds, opts, kind, v),
            |x, y, z, kind| resolve_surface_y(world, x, y, z, kind),
            if probe.start_in_water { MoveKind::Swim } else { MoveKind::Walk },
            if dist > 48.0 { 2400 } else { 1800 },
            true,
        )
    }
}
