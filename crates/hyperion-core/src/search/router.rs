//! Multi-solver PathSolverRouter with solver hysteresis, fallback chaining,
//! voxel-verified Any-Angle String-Pulling, Anytime Prefix streaming, and Local Rejoin.

use std::sync::atomic::AtomicBool;
use std::time::{Duration, Instant};

use crate::math::{BlockPos3i, dir_offset, octile_xz};
use crate::search::astar::astar_search;
use crate::search::smoother::smooth_any_angle;
use crate::search::solvers::{
    BambooSolver, DirectLineSolver, FlightSolver, HumanFlowSolver, LongRangeSolver, ObstacleSolver,
    PathSolver, ShortRangeSolver, StairSlabSolver, VerticalClimbSolver, WaterSolver,
};
use crate::search::transitions::{
    ExpandBounds, ExpandOpts, expand_ground, ground_goal_pred, reset_transition_cache,
    resolve_surface_y,
};
use crate::search::types::{
    FailureCode, MoveKind, RoutePlan, RouteQuery, RouteStatus, SolverAttempt, duration_nanos,
};
use crate::voxel::VoxelWorld;
use crate::voxel::probe::TerrainProbe;

pub struct PathSolverRouter {
    solvers: Vec<Box<dyn PathSolver>>,
    last_solver_id: Option<&'static str>,
    last_switch_time: Option<Instant>,
}

impl Default for PathSolverRouter {
    fn default() -> Self {
        Self::new()
    }
}

impl PathSolverRouter {
    pub fn new() -> Self {
        let solvers: Vec<Box<dyn PathSolver>> = vec![
            Box::new(DirectLineSolver),
            Box::new(ShortRangeSolver),
            Box::new(StairSlabSolver),
            Box::new(VerticalClimbSolver),
            Box::new(ObstacleSolver),
            Box::new(BambooSolver),
            Box::new(WaterSolver),
            Box::new(FlightSolver),
            Box::new(HumanFlowSolver),
            Box::new(LongRangeSolver),
        ];
        Self {
            solvers,
            last_solver_id: None,
            last_switch_time: None,
        }
    }

    pub fn solver_ids(&self) -> Vec<&'static str> {
        self.solvers.iter().map(|s| s.id()).collect()
    }

    /// Synchronous route solve with automatic start/goal normalization, solver ranking,
    /// fallback chaining, and optional Any-Angle String-Pulling smoothing.
    pub fn route(
        &mut self,
        query: &RouteQuery,
        world: &dyn VoxelWorld,
        cancelled: Option<&AtomicBool>,
        forced_solver_id: Option<&str>,
        allow_fallback: bool,
    ) -> RoutePlan {
        let t0 = Instant::now();
        let norm_query = normalize_query(query, world);
        let probe = TerrainProbe::analyze(&norm_query, world);
        let mut attempts: Vec<SolverAttempt> = Vec::with_capacity(4);

        if let Some(fid) = forced_solver_id.filter(|s| !s.is_empty()) {
            let Some(solver) = self.solvers.iter().find(|s| s.id() == fid) else {
                return RoutePlan::no_path(
                    "router",
                    0,
                    duration_nanos(t0.elapsed()),
                    FailureCode::UnknownSolver,
                    format!("Unknown solver: {fid}"),
                    Some(norm_query.start),
                );
            };
            let mut plan = solver.solve(&norm_query, world, &probe, cancelled);
            attempts.push(SolverAttempt {
                solver_id: solver.id(),
                score: 100.0,
                status: plan.status,
                node_count: plan.nodes.len(),
                nodes_expanded: plan.nodes_expanded,
                solve_nanos: plan.solve_nanos,
                failure_code: plan.failure_code,
            });
            plan = post_process(plan, &norm_query, world);
            plan.attempts = attempts;
            return plan;
        }

        // Score eligible solvers with mild hysteresis bonus for stability on replans
        let hyst_id = match (self.last_solver_id, self.last_switch_time) {
            (Some(id), Some(ts)) if ts.elapsed() < Duration::from_millis(1500) => Some(id),
            _ => None,
        };
        let mut ranked: Vec<(usize, f64)> = Vec::with_capacity(self.solvers.len());
        for (idx, s) in self.solvers.iter().enumerate() {
            let mut sc = s.score(&norm_query, &probe);
            if sc > 0.0 {
                if hyst_id == Some(s.id()) {
                    sc += 2.0;
                }
                ranked.push((idx, sc));
            }
        }
        ranked.sort_by(|a, b| b.1.total_cmp(&a.1));

        if ranked.is_empty() {
            return RoutePlan::no_path(
                "router",
                0,
                duration_nanos(t0.elapsed()),
                FailureCode::NoEligibleSolver,
                "No eligible solver",
                Some(norm_query.start),
            );
        }

        let mut best_partial: Option<RoutePlan> = None;
        let max_tries = if allow_fallback { ranked.len().min(4) } else { 1 };

        for &(idx, score) in ranked.iter().take(max_tries) {
            let solver = &self.solvers[idx];
            let mut plan = solver.solve(&norm_query, world, &probe, cancelled);
            attempts.push(SolverAttempt {
                solver_id: solver.id(),
                score,
                status: plan.status,
                node_count: plan.nodes.len(),
                nodes_expanded: plan.nodes_expanded,
                solve_nanos: plan.solve_nanos,
                failure_code: plan.failure_code,
            });

            if plan.status == RouteStatus::Success && !plan.nodes.is_empty() {
                self.last_solver_id = Some(solver.id());
                self.last_switch_time = Some(Instant::now());
                plan = post_process(plan, &norm_query, world);
                plan.solve_nanos = duration_nanos(t0.elapsed());
                plan.attempts = attempts;
                return plan;
            }
            if plan.status == RouteStatus::Partial && !plan.nodes.is_empty() {
                let replace = best_partial.as_ref().is_none_or(|prev| {
                    let prev_d = prev.nodes.last().unwrap().pos().dist_3d(norm_query.goal);
                    let cur_d = plan.nodes.last().unwrap().pos().dist_3d(norm_query.goal);
                    cur_d + 1.5 < prev_d
                });
                if replace {
                    best_partial = Some(plan);
                }
            }
            if !allow_fallback {
                break;
            }
        }

        if let Some(mut p) = best_partial {
            p = post_process(p, &norm_query, world);
            p.solve_nanos = duration_nanos(t0.elapsed());
            p.attempts = attempts;
            return p;
        }

        let mut fail = RoutePlan::no_path(
            "router",
            attempts.iter().map(|a| a.nodes_expanded).sum(),
            duration_nanos(t0.elapsed()),
            FailureCode::GoalUnreachable,
            "All eligible solvers failed",
            Some(norm_query.goal),
        );
        fail.attempts = attempts;
        fail
    }

    /// Anytime `< 0.5 ms` fast prefix router: immediately returns a walkable ~35-block prefix
    /// toward a distant goal so the player begins moving with zero startup latency!
    pub fn route_anytime_prefix(
        &mut self,
        query: &RouteQuery,
        world: &dyn VoxelWorld,
        prefix_dist: f64,
    ) -> RoutePlan {
        let dist = query.start.dist_xz(query.goal);
        if dist <= prefix_dist + 8.0 {
            return self.route(query, world, None, None, true);
        }
        let frac = (prefix_dist / dist).clamp(0.1, 0.9);
        let px = (query.start.x as f64 + (query.goal.x - query.start.x) as f64 * frac).round() as i32;
        let pz = (query.start.z as f64 + (query.goal.z - query.start.z) as f64 * frac).round() as i32;
        let py_est = (query.start.y as f64 + (query.goal.y - query.start.y) as f64 * frac).round() as i32;
        let mut snapped_y = py_est;
        for dy in 0..=16 {
            if world.is_standable(px, py_est + dy, pz) {
                snapped_y = py_est + dy;
                break;
            }
            if dy > 0 && world.is_standable(px, py_est - dy, pz) {
                snapped_y = py_est - dy;
                break;
            }
        }
        let mut pq = query.clone();
        pq.goal = BlockPos3i::new(px, snapped_y, pz);
        pq.max_iterations = 4_000;
        pq.timeout_ms = 25;
        let mut plan = self.route(&pq, world, None, None, true);
        if plan.status == RouteStatus::Success {
            plan.status = RouteStatus::Partial;
            plan.note = "Anytime fast prefix".to_string();
        }
        plan
    }

    /// Ultra-fast (`< 0.2 ms`, `<= 1200` expansions) local rejoin search used by `ElasticCorridorTracker`
    /// to smoothly recover back onto the existing route spine without discarding the plan!
    pub fn route_local_rejoin(
        query: &RouteQuery,
        rejoin_target: BlockPos3i,
        world: &dyn VoxelWorld,
    ) -> RoutePlan {
        reset_transition_cache();
        let s = query.start;
        let g = rejoin_target;
        let bounds = ExpandBounds {
            min_x: s.x.min(g.x) - 10,
            max_x: s.x.max(g.x) + 10,
            min_z: s.z.min(g.z) - 10,
            max_z: s.z.max(g.z) + 10,
            min_y: s.y.min(g.y) - 8,
            max_y: s.y.max(g.y) + 8,
        };
        let opts = ExpandOpts {
            max_drop: 3,
            step_cost: 0.22,
            allow_climb: true,
            allow_water_wade: true,
            dir_offset: dir_offset(query.variation_seed),
            include_wall_cost: true,
            max_parkour_dist: 3,
        };
        let deadline = Instant::now() + Duration::from_millis(20);
        let plan = astar_search(
            "elastic-rejoin",
            s,
            g,
            1_200,
            deadline,
            1.40,
            None,
            ground_goal_pred(world, g),
            |x, y, z| octile_xz(g.x - x, g.z - z) + (g.y - y).abs() as f32 * 0.75,
            |x, y, z, kind, v| expand_ground(world, query, x, y, z, bounds, opts, kind, v),
            |x, y, z, kind| resolve_surface_y(world, x, y, z, kind),
            if query.in_water { MoveKind::Swim } else { MoveKind::Walk },
            450,
            false,
        );
        post_process(plan, query, world)
    }
}

fn post_process(mut plan: RoutePlan, query: &RouteQuery, world: &dyn VoxelWorld) -> RoutePlan {
    if query.enable_any_angle_smoothing && plan.nodes.len() > 3 {
        plan.nodes = smooth_any_angle(&plan.nodes, world, query.max_step_height);
    }
    plan
}

fn normalize_query(query: &RouteQuery, world: &dyn VoxelWorld) -> RouteQuery {
    let mut q = query.clone();
    if !q.flying && !world.is_standable(q.start.x, q.start.y, q.start.z) && !world.is_swimmable(q.start.x, q.start.y, q.start.z) && !world.is_climbable(q.start.x, q.start.y, q.start.z) {
        for dy in [1, -1, 2, -2] {
            let cy = q.start.y + dy;
            if world.is_standable(q.start.x, cy, q.start.z) || world.is_swimmable(q.start.x, cy, q.start.z) {
                q.start.y = cy;
                break;
            }
        }
    }
    if !q.flying && !world.is_standable(q.goal.x, q.goal.y, q.goal.z) && !world.is_swimmable(q.goal.x, q.goal.y, q.goal.z) && !world.is_climbable(q.goal.x, q.goal.y, q.goal.z) {
        for dy in [1, -1, 2, -2] {
            let cy = q.goal.y + dy;
            if world.is_standable(q.goal.x, cy, q.goal.z) || world.is_swimmable(q.goal.x, cy, q.goal.z) {
                q.goal.y = cy;
                break;
            }
        }
    }
    q
}
