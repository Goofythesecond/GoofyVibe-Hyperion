//! Portable, host-independent Hyperion Path Executor (`HyperionExecutor`).
//!
//! Connects `PathSolverRouter` -> `NodeSkipper` -> `CollisionAwareness` -> `ElasticCorridorTracker`
//! -> `KeyHoldPlanner` -> `HumanLookSteerer` (NeuralGazePolicy + C2 Neuromotor + Vanilla GCD).
//! Drives Rust clients (Horizon/Azalea), Java 25 Panama FFM, and `hyperion-sim` identically!

use std::time::Instant;

use crate::config::{HyperionConfig, SpeedRegime};
use crate::exec::MovementInputState;
use crate::exec::collision::{CollisionAssessment, CollisionAwareness};
use crate::exec::elastic::ElasticCorridorTracker;
use crate::exec::key_planner::{KeyHoldPlanner, PlanContext};
use crate::exec::mpc_flow::{MpcContext, MpcFlowController, MpcFlowDecision};
use crate::exec::skipper::{SkipResult, evaluate_skip};
use crate::math::{BlockPos3i, mc_yaw_deg, wrap_degrees_f32};
use crate::rotation::steerer::{AimStepResult, HumanLookSteerer, LookContext};
use crate::search::router::PathSolverRouter;
use crate::search::types::{MoveKind, RoutePlan, RouteQuery, RouteStatus};
use crate::voxel::VoxelWorld;

#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum ExecState {
    Idle = 0,
    Executing = 1,
    Arrived = 2,
    Stuck = 3,
    Stopped = 4,
}

/// Snapshot of player state fed into `HyperionExecutor::tick()` at 20 Hz.
#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct PlayerSnapshot {
    pub x: f64,
    pub y: f64,
    pub z: f64,
    pub vx: f64,
    pub vy: f64,
    pub vz: f64,
    pub yaw: f32,
    pub pitch: f32,
    pub on_ground: bool,
    pub horizontal_collision: bool,
    pub in_water: bool,
    pub under_water: bool,
    pub is_swimming_pose: bool,
    pub flying: bool,
    pub may_fly: bool,
    pub sprinting: bool,
    pub using_item: bool,
    pub on_climbable: bool,
    pub food_level: i32,
    pub air_supply: i32,
    pub max_jump_height: f32,
    pub move_speed_scale: f32,
    pub native_step_height: f32,
    pub can_breathe_underwater: bool,
    pub water_speed_scale: f32,
    pub safe_fall_distance: f32,
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Default)]
pub struct ExecDebugSnapshot {
    pub state: u32,
    pub cursor_index: u32,
    pub target_index: u32,
    pub route_len: u32,
    pub active_kind: u32,
    pub speed_regime: u32,
    pub ticks_executing: u32,
    pub replans: u32,
    pub elastic_rejoins: u32,
    pub key_mask: u32,
    pub sj_block_mask: u32,
    pub flags: u32,
    pub target_x: f32,
    pub target_y: f32,
    pub target_z: f32,
    pub dist_goal_xz: f32,
    pub runway_dist: f32,
    pub min_sj_runway: f32,
    pub near_turn_deg: f32,
    pub upcoming_turn_deg: f32,
    pub rel_yaw_deg: f32,
    pub lateral_avoid_bias: f32,
    pub move_speed_scale: f32,
    pub max_step_height: f32,
    pub last_solve_nanos: u64,
    pub last_tick_nanos: u64,
}

impl Default for PlayerSnapshot {
    fn default() -> Self {
        Self {
            x: 0.5,
            y: 64.0,
            z: 0.5,
            vx: 0.0,
            vy: 0.0,
            vz: 0.0,
            yaw: 0.0,
            pitch: 2.5,
            on_ground: true,
            horizontal_collision: false,
            in_water: false,
            under_water: false,
            is_swimming_pose: false,
            flying: false,
            may_fly: false,
            sprinting: false,
            using_item: false,
            on_climbable: false,
            food_level: 20,
            air_supply: 300,
            max_jump_height: 1.25,
            move_speed_scale: 1.0,
            native_step_height: 0.605,
            can_breathe_underwater: false,
            water_speed_scale: 1.0,
            safe_fall_distance: 3.0,
        }
    }
}

pub struct HyperionExecutor {
    pub config: HyperionConfig,
    pub router: PathSolverRouter,
    pub state: ExecState,
    pub active_plan: Option<RoutePlan>,
    pub active_goal: Option<BlockPos3i>,
    pub cursor_index: usize,
    pub target_index: usize,
    pub ticks_executing: u32,
    pub replans: u32,
    pub elastic_rejoins: u32,

    collision: CollisionAwareness,
    key_planner: KeyHoldPlanner,
    mpc_flow: MpcFlowController,
    look_steerer: HumanLookSteerer,
    elastic: ElasticCorridorTracker,

    last_skip: Option<SkipResult>,
    last_col: CollisionAssessment,
    last_mpc: MpcFlowDecision,
    last_input: MovementInputState,
    last_tick_nanos: u64,
    last_dist_goal_xz: f32,
    last_move_speed_scale: f32,
    last_step_height: f32,
    last_player_flags: u32,
    prev_tick_pos: Option<(f64, f64, f64)>,
    avoided_failed: Vec<u64>,
    repath_cooldown: u32,
    healthy_ticks: u32,
    partial_replan_cooldown: u32,
    partial_stall_attempts: u8,
    seed: u64,
}

impl HyperionExecutor {
    pub fn new(config: HyperionConfig, seed: u64) -> Self {
        let mut look_steerer = HumanLookSteerer::new(seed);
        if config.enable_neural_gaze {
            look_steerer.enable_embedded_neural_weights();
        }
        Self {
            config,
            router: PathSolverRouter::new(),
            state: ExecState::Idle,
            active_plan: None,
            active_goal: None,
            cursor_index: 0,
            target_index: 0,
            ticks_executing: 0,
            replans: 0,
            elastic_rejoins: 0,
            collision: CollisionAwareness::new(),
            key_planner: KeyHoldPlanner::new(seed),
            mpc_flow: MpcFlowController::new(),
            look_steerer,
            elastic: ElasticCorridorTracker::new(seed),
            last_skip: None,
            last_col: CollisionAssessment::default(),
            last_mpc: MpcFlowDecision::default(),
            last_input: MovementInputState::NONE,
            last_tick_nanos: 0,
            last_dist_goal_xz: 0.0,
            last_move_speed_scale: 1.0,
            last_step_height: 0.605,
            last_player_flags: 0,
            prev_tick_pos: None,
            avoided_failed: Vec::new(),
            repath_cooldown: 0,
            healthy_ticks: 0,
            partial_replan_cooldown: 0,
            partial_stall_attempts: 0,
            seed,
        }
    }

    pub fn load_neural_gaze_weights(&mut self, bytes: &[u8]) -> Result<(), &'static str> {
        self.look_steerer.load_neural_weights(bytes)
    }

    pub fn start_to(
        &mut self,
        player: &PlayerSnapshot,
        goal: BlockPos3i,
        world: &dyn VoxelWorld,
        forced_solver: Option<&str>,
    ) -> bool {
        let query = self.build_query(player, goal, world, self.seed, false);
        let plan = self.router.route(
            &query,
            world,
            None,
            forced_solver,
            forced_solver.is_none() && self.config.enable_fallback_solvers,
        );
        if !plan.is_usable() {
            self.prev_tick_pos = None;
            self.state = ExecState::Stopped;
            self.active_plan = Some(plan);
            return false;
        }
        self.install_plan(plan, goal, false);
        true
    }

    pub fn install_plan(&mut self, plan: RoutePlan, goal: BlockPos3i, is_repath: bool) {
        self.cursor_index = 0;
        self.target_index = 0;
        self.active_goal = Some(goal);
        self.collision.reset();
        if is_repath {
            self.key_planner.soft_reset_for_repath();
            self.mpc_flow.soft_reset_for_repath();
            self.look_steerer.repath_soft(&plan.nodes);
            self.repath_cooldown = 15;
        } else {
            self.ticks_executing = 0;
            self.replans = 0;
            self.elastic_rejoins = 0;
            self.prev_tick_pos = None;
            self.avoided_failed.clear();
            self.key_planner.reset(self.seed);
            self.mpc_flow.reset();
            self.last_mpc = MpcFlowDecision::default();
            self.look_steerer.reset(self.seed);
            self.look_steerer.set_path(&plan.nodes);
            self.elastic.reset(self.seed);
            self.repath_cooldown = 0;
            self.partial_replan_cooldown = 0;
            self.partial_stall_attempts = 0;
        }
        self.active_plan = Some(plan);
        self.healthy_ticks = 0;
        self.state = ExecState::Executing;
    }

    #[inline]
    fn finish_tick(&mut self, t0: Instant, out: MovementInputState) -> MovementInputState {
        self.last_tick_nanos = t0.elapsed().as_nanos().min(u64::MAX as u128) as u64;
        out
    }

    /// Notifies Hyperion of a sudden unexpected world change (e.g., block placed on path).
    /// Enqueues a realistic `~210–325 ms` human surprise reaction delay instead of 0-tick bot snapping!
    pub fn notify_block_changed(&mut self, pos: BlockPos3i, became_solid: bool) {
        if !became_solid || self.state != ExecState::Executing || self.repath_cooldown > 0 {
            return;
        }
        let Some(ref plan) = self.active_plan else {
            return;
        };
        let hi = (self.cursor_index + 8).min(plan.nodes.len().saturating_sub(1));
        for n in &plan.nodes[self.cursor_index..=hi] {
            if n.x == pos.x && n.z == pos.z && pos.y >= n.y && pos.y <= n.y + 2 {
                self.elastic.notify_unexpected_event(
                    "Upcoming path blocked",
                    Some(pos),
                    self.config.surprise_reaction_median_ms,
                    self.config.surprise_reaction_min_ms,
                    self.config.surprise_reaction_max_ms,
                );
                break;
            }
        }
    }

    /// Runs one 20 Hz survival tick and returns the resulting keyboard/movement inputs.
    pub fn tick(&mut self, player: &PlayerSnapshot, world: &dyn VoxelWorld) -> MovementInputState {
        let tick_start = Instant::now();
        if self.state != ExecState::Executing {
            return self.finish_tick(tick_start, MovementInputState::NONE);
        }
        let Some(goal) = self.active_goal else {
            self.state = ExecState::Stopped;
            return self.finish_tick(tick_start, MovementInputState::NONE);
        };
        self.ticks_executing += 1;
        self.repath_cooldown = self.repath_cooldown.saturating_sub(1);
        self.partial_replan_cooldown = self.partial_replan_cooldown.saturating_sub(1);

        // Process delayed human surprise perception event (210–325 ms after sudden obstacle!)
        if let Some(surprise) = self.elastic.poll_surprise() {
            if self.config.enable_auto_repath {
                if let Some(bp) = surprise.blocked_pos {
                    self.avoided_failed.push(bp.pack());
                }
                if !self.attempt_recovery(player, goal, world, true) {
                    self.state = ExecState::Stuck;
                    return self.finish_tick(tick_start, MovementInputState::NONE);
                }
            }
        }

        // Teleport / rubberband check (> 6 blocks single-tick jump)
        if let Some((px0, py0, pz0)) = self.prev_tick_pos {
            let d_sq = (player.x - px0).powi(2) + (player.y - py0).powi(2) + (player.z - pz0).powi(2);
            if d_sq > 36.0 && self.config.enable_auto_repath {
                self.elastic.notify_unexpected_event(
                    "Rubberband/teleport",
                    None,
                    self.config.surprise_reaction_median_ms,
                    self.config.surprise_reaction_min_ms,
                    self.config.surprise_reaction_max_ms,
                );
            }
        }

        let max_step = self.config.resolve_step_height(player.native_step_height);
        self.last_move_speed_scale = player.move_speed_scale;
        self.last_step_height = max_step;
        let mut pflags = 0u32;
        if player.horizontal_collision { pflags |= 1 << 11; }
        if player.on_ground { pflags |= 1 << 12; }
        if player.sprinting { pflags |= 1 << 13; }
        self.last_player_flags = pflags;

        let plan_ref = self.active_plan.as_ref().unwrap();
        let nodes = &plan_ref.nodes;
        if nodes.is_empty() {
            self.state = ExecState::Stopped;
            return self.finish_tick(tick_start, MovementInputState::NONE);
        }

        let skip = evaluate_skip(
            player.x,
            player.y,
            player.z,
            player.vx,
            player.vz,
            player.on_ground,
            nodes,
            self.cursor_index,
            world,
            player.max_jump_height,
            max_step,
        );
        self.cursor_index = skip.cursor_index;
        self.target_index = skip.target_index;

        // Arrival check (swept-segment + human stop-at-mark settle)
        let last_node = nodes.last().unwrap();
        let last_is_swim = last_node.move_kind == MoveKind::Swim;
        let last_is_fly = last_node.move_kind == MoveKind::Fly;
        let mut dist_goal_xz = ((goal.x as f64 + 0.5 - player.x).powi(2)
            + (goal.z as f64 + 0.5 - player.z).powi(2))
        .sqrt();
        let mut dist_end_xz = ((last_node.wx - player.x).powi(2) + (last_node.wz - player.z).powi(2)).sqrt();
        if let Some((px0, _, pz0)) = self.prev_tick_pos {
            if self.cursor_index + 2 >= nodes.len() {
                let sx = player.x - px0;
                let sz = player.z - pz0;
                let slen_sq = sx * sx + sz * sz;
                if slen_sq > 1e-6 {
                    let gx = goal.x as f64 + 0.5;
                    let gz = goal.z as f64 + 0.5;
                    let tg = (((gx - px0) * sx + (gz - pz0) * sz) / slen_sq).clamp(0.0, 1.0);
                    dist_goal_xz = dist_goal_xz.min(((gx - (px0 + sx * tg)).powi(2) + (gz - (pz0 + sz * tg)).powi(2)).sqrt());
                    let te = (((last_node.wx - px0) * sx + (last_node.wz - pz0) * sz) / slen_sq).clamp(0.0, 1.0);
                    dist_end_xz = dist_end_xz.min(((last_node.wx - (px0 + sx * te)).powi(2) + (last_node.wz - (pz0 + sz * te)).powi(2)).sqrt());
                }
            }
        }
        self.prev_tick_pos = Some((player.x, player.y, player.z));
        self.last_dist_goal_xz = dist_goal_xz as f32;

        let eff_end_xz = dist_goal_xz.min(dist_end_xz);
        let speed_xz = (player.vx * player.vx + player.vz * player.vz).sqrt();
        let goal_r = self.config.goal_radius.max(0.0) as f64;
        let has_radius = goal_r > 0.05;
        let arrive_tol_xz = if last_is_fly {
            0.90_f64.max(goal_r)
        } else if last_is_swim {
            0.85_f64.max(goal_r)
        } else {
            (0.72 + (speed_xz - 0.28).max(0.0) * 0.65).min(0.95).max(goal_r)
        };
        let arrive_tol_y = if last_is_swim {
            1.25_f64.max(1.25 + goal_r * 0.35)
        } else if last_is_fly {
            0.95_f64.max(0.95 + goal_r * 0.40)
        } else if has_radius {
            (1.35 + goal_r * 0.35).min(2.60)
        } else {
            0.78
        };
        let support_ok = last_is_swim
            || last_is_fly
            || player.in_water
            || player.on_ground
            || (last_node.surface_y - player.y).abs() <= 0.18;
        let rest_at_mark = !last_is_swim && player.on_ground && speed_xz < 0.12 && eff_end_xz <= 1.05_f64.max(goal_r + 0.25);

        let cursor_near_end = self.cursor_index + 2 >= nodes.len();
        let inside_goal_radius = has_radius
            && dist_goal_xz <= goal_r
            && (goal.y as f64 - player.y).abs() <= arrive_tol_y
            && support_ok;

        if (plan_ref.status != RouteStatus::Partial || dist_goal_xz <= arrive_tol_xz)
            && (inside_goal_radius
                || (cursor_near_end
                    && (eff_end_xz <= arrive_tol_xz || rest_at_mark)
                    && (last_node.surface_y - player.y).abs() <= arrive_tol_y
                    && support_ok))
        {
            self.state = ExecState::Arrived;
            self.last_input = MovementInputState::NONE;
            self.last_skip = Some(skip);
            return self.finish_tick(tick_start, MovementInputState::NONE);
        }

        // Terminate dead-end Partial routes cleanly instead of orbiting the partial frontier
        if plan_ref.status == RouteStatus::Partial
            && self.cursor_index + 2 >= nodes.len()
            && eff_end_xz <= 1.25
            && (last_node.surface_y - player.y).abs() <= 1.1
            && (self.partial_stall_attempts >= 1 || nodes.len() <= 2)
        {
            self.state = ExecState::Stuck;
            self.last_input = MovementInputState::NONE;
            self.last_skip = Some(skip);
            return self.finish_tick(tick_start, MovementInputState::NONE);
        }

        // Partial plan seamless continuation (cooldown + monotonic progress guard)
        if plan_ref.status == RouteStatus::Partial
            && self.partial_replan_cooldown == 0
            && nodes.len().saturating_sub(1).saturating_sub(self.cursor_index) <= 6
        {
            self.partial_replan_cooldown = 20;
            let cur_end_dist = nodes.last().unwrap().pos().dist_3d(goal);
            let query = self.build_query(player, goal, world, self.seed, true);
            let next_plan = self.router.route(&query, world, None, None, self.config.enable_fallback_solvers);
            let makes_progress = next_plan.is_usable()
                && (next_plan.status == RouteStatus::Success
                    || next_plan.nodes.last().unwrap().pos().dist_3d(goal) + 1.0 < cur_end_dist);
            if makes_progress {
                self.partial_stall_attempts = 0;
                self.install_plan(next_plan, goal, true);
            } else {
                self.partial_stall_attempts = self.partial_stall_attempts.saturating_add(1);
            }
        }

        let plan_ref = self.active_plan.as_ref().unwrap();
        let nodes = &plan_ref.nodes;
        let cursor_node = &nodes[self.cursor_index.min(nodes.len() - 1)];
        let next_node = nodes.get(self.cursor_index + 1);
        let special_soon = cursor_node.move_kind.is_special()
            || next_node.is_some_and(|n| n.move_kind.is_special())
            || skip.upcoming_jump_soon
            || skip.gap_jump;

        let col = self.collision.assess(
            player.x,
            player.y,
            player.z,
            player.vx,
            player.vz,
            player.on_ground,
            player.horizontal_collision,
            player.in_water,
            skip.active_kind,
            cursor_node.wx,
            cursor_node.surface_y,
            cursor_node.wz,
            self.cursor_index,
            skip.target_x,
            skip.target_y,
            skip.target_z,
            dist_goal_xz,
            special_soon,
            player.on_climbable,
            player.max_jump_height,
            max_step,
            world,
        );

        if col.stuck {
            self.healthy_ticks = 0;
            if self.config.enable_auto_repath
                && self.replans < 6
                && (self.repath_cooldown == 0 || (col.off_route && self.repath_cooldown <= 12))
            {
                let mut push_avoid = |p: BlockPos3i| {
                    if p != goal && (p.x - goal.x).abs().max((p.z - goal.z).abs()) > 1 {
                        self.avoided_failed.push(p.pack());
                    }
                };
                push_avoid(cursor_node.pos());
                if let Some(nxt) = next_node {
                    push_avoid(nxt.pos());
                }
                if self.avoided_failed.len() > 6 {
                    let excess = self.avoided_failed.len() - 6;
                    self.avoided_failed.drain(..excess);
                }
                if self.attempt_recovery(player, goal, world, !col.off_route) {
                    self.last_skip = Some(skip);
                    self.last_col = col;
                    return self.finish_tick(tick_start, self.last_input);
                }
            }
            self.state = ExecState::Stuck;
            self.last_skip = Some(skip);
            self.last_col = col;
            self.last_input = MovementInputState::NONE;
            return self.finish_tick(tick_start, MovementInputState::NONE);
        } else {
            self.healthy_ticks += 1;
            if self.healthy_ticks >= 60 {
                self.avoided_failed.clear();
                self.elastic.clear_rejoin_counter();
            }
        }

        let px_cell = player.x.floor() as i32;
        let py_cell = (player.y + 0.1).floor() as i32;
        let pz_cell = player.z.floor() as i32;
        let on_scaffolding = world.is_scaffolding(px_cell, py_cell, pz_cell)
            || world.is_scaffolding(px_cell, (player.y - 0.35).floor() as i32, pz_cell);
        let (mut ldx, mut ldz) = (0, 0);
        if skip.active_kind == MoveKind::Climb {
            let (d0, d1) = world.ladder_wall_dir(px_cell, py_cell, pz_cell);
            if d0 != 0 || d1 != 0 {
                ldx = d0;
                ldz = d1;
            } else {
                let (c0, c1) = world.ladder_wall_dir(cursor_node.x, cursor_node.y, cursor_node.z);
                ldx = c0;
                ldz = c1;
            }
        }

        let mpc = self.mpc_flow.evaluate(
            &MpcContext {
                px: player.x,
                py: player.y,
                pz: player.z,
                vx: player.vx,
                vy: player.vy,
                vz: player.vz,
                yaw: player.yaw,
                on_ground: player.on_ground,
                horizontal_collision: player.horizontal_collision,
                in_water: player.in_water,
                flying: player.flying,
                sprinting: player.sprinting,
                food_level: player.food_level,
                may_fly: player.may_fly,
                using_item: player.using_item,
                max_jump_height: player.max_jump_height,
                move_speed_scale: player.move_speed_scale,
                max_step_height: max_step,
                safe_fall_distance: player.safe_fall_distance,
                dist_goal_xz,
                goal_radius: self.config.goal_radius,
                sprint_enabled: self.config.enable_sprint,
                sprint_jump_enabled: self.config.enable_sprint_jump,
                cursor_index: self.cursor_index,
                skip: &skip,
                col: &col,
            },
            nodes,
            world,
        );

        let input = self.key_planner.tick(&PlanContext {
            px: player.x,
            py: player.y,
            pz: player.z,
            vx: player.vx,
            vy: player.vy,
            vz: player.vz,
            player_yaw: player.yaw,
            on_ground: player.on_ground,
            horizontal_collision: player.horizontal_collision,
            in_water: player.in_water,
            under_water: player.under_water,
            is_swimming_pose: player.is_swimming_pose,
            air_supply: player.air_supply,
            can_breathe_underwater: player.can_breathe_underwater,
            flying: player.flying,
            may_fly: player.may_fly,
            food_level: player.food_level,
            sprinting: player.sprinting,
            using_item: player.using_item,
            on_scaffolding,
            on_climbable: player.on_climbable,
            ladder_wall_dx: ldx,
            ladder_wall_dz: ldz,
            max_jump_height: player.max_jump_height,
            move_speed_scale: player.move_speed_scale,
            max_step_height: max_step,
            dist_to_goal_xz: dist_goal_xz,
            goal_radius: self.config.goal_radius,
            sprint_enabled: self.config.enable_sprint,
            sprint_jump_enabled: self.config.enable_sprint_jump,
            head_hitter_enabled: self.config.enable_head_hitter_boost,
            sprint_swim_enabled: self.config.enable_sprint_swim,
            early_jumps_enabled: self.config.enable_early_jumps,
            no_sneak_parkour: self.config.enable_no_sneak_parkour,
            calibrated: self.config.calibrated,
            skip: &skip,
            col: &col,
            mpc: &mpc,
        });

        self.last_skip = Some(skip);
        self.last_col = col;
        self.last_mpc = mpc;
        self.last_input = input;
        self.finish_tick(tick_start, input)
    }

    pub fn debug_snapshot(&self) -> ExecDebugSnapshot {
        let route_len = self.active_plan.as_ref().map_or(0, |p| p.nodes.len() as u32);
        let solve_nanos = self.active_plan.as_ref().map_or(0, |p| p.solve_nanos);
        let (active_kind, target_x, target_y, target_z, runway_dist, near_turn_deg, upcoming_turn_deg, skip_flags) =
            if let Some(ref s) = self.last_skip {
                let mut f = 0u32;
                if s.gap_jump { f |= 1 << 2; }
                if s.head_hitter_runway { f |= 1 << 3; }
                if s.low_ceiling_ahead { f |= 1 << 6; }
                (
                    s.active_kind as u32,
                    s.target_x as f32,
                    s.target_y as f32,
                    s.target_z as f32,
                    s.sprint_jump_runway_dist as f32,
                    s.near_turn_deg as f32,
                    s.upcoming_turn_deg as f32,
                    f,
                )
            } else {
                (0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0)
            };

        let mut flags = skip_flags | self.last_player_flags;
        if self.key_planner.last_do_open_sj() { flags |= 1 << 0; }
        if self.key_planner.last_do_head_hitter() { flags |= 1 << 1; }
        if self.last_col.unplanned_drop_guard { flags |= 1 << 4; }
        if self.last_col.canopy_blocked_above { flags |= 1 << 5; }
        if self.last_col.imminent_obstacle_on_velocity { flags |= 1 << 7; }
        if self.last_col.jump_landing_blocked { flags |= 1 << 8; }
        if self.last_col.stuck { flags |= 1 << 9; }
        if self.last_col.off_route { flags |= 1 << 10; }
        if self.active_plan.as_ref().is_some_and(|p| p.status == RouteStatus::Partial) {
            flags |= 1 << 14;
        }

        ExecDebugSnapshot {
            state: self.state as u32,
            cursor_index: self.cursor_index as u32,
            target_index: self.target_index as u32,
            route_len,
            active_kind,
            speed_regime: SpeedRegime::classify(self.last_move_speed_scale) as u32,
            ticks_executing: self.ticks_executing,
            replans: self.replans,
            elastic_rejoins: self.elastic_rejoins,
            key_mask: self.last_input.key_mask() as u32,
            sj_block_mask: self.key_planner.last_sj_block_mask(),
            flags,
            target_x,
            target_y,
            target_z,
            dist_goal_xz: self.last_dist_goal_xz,
            runway_dist,
            min_sj_runway: 2.6,
            near_turn_deg,
            upcoming_turn_deg,
            rel_yaw_deg: self.key_planner.last_rel_yaw_deg(),
            lateral_avoid_bias: self.last_col.lateral_avoid_bias,
            move_speed_scale: self.last_move_speed_scale,
            max_step_height: self.last_step_height,
            last_solve_nanos: solve_nanos,
            last_tick_nanos: self.last_tick_nanos,
        }
    }

    /// Runs one render-rate camera frame (60–240+ Hz) producing bit-exact vanilla GCD mouse steps.
    pub fn step_camera(
        &mut self,
        player: &PlayerSnapshot,
        rx: f64,
        ry: f64,
        rz: f64,
        dt_sec: f64,
        sensitivity: f64,
        scoping: bool,
        world: &dyn VoxelWorld,
    ) -> AimStepResult {
        let Some(ref skip) = self.last_skip else {
            return AimStepResult {
                yaw: player.yaw,
                pitch: player.pitch,
                target_yaw: player.yaw,
                target_pitch: player.pitch,
                ..Default::default()
            };
        };
        let (goal_x, goal_z) = self.active_goal.map_or((rx, rz), |g| (g.x as f64 + 0.5, g.z as f64 + 0.5));
        let dist_goal_xz = ((goal_x - rx).powi(2) + (goal_z - rz).powi(2)).sqrt();
        let (ldx, ldz) = if skip.active_kind == MoveKind::Climb {
            world.ladder_wall_dir(rx.floor() as i32, (ry + 0.1).floor() as i32, rz.floor() as i32)
        } else {
            (0, 0)
        };
        let blend = if self.config.enable_neural_gaze {
            self.config.calibrated.neural_gaze_blend
        } else {
            0.0
        };

        self.look_steerer.update_look_target(&LookContext {
            rx,
            ry,
            rz,
            vx: player.vx,
            vy: player.vy,
            vz: player.vz,
            on_ground: player.on_ground,
            in_water: player.in_water,
            under_water: player.under_water,
            is_sprint_swimming: self.config.enable_sprint_swim && skip.sprint_swim_depth_ok,
            head_hitter_active: self.config.enable_head_hitter_boost && skip.head_hitter_runway,
            cursor_index: self.cursor_index,
            active_kind: skip.active_kind,
            gap_jump: skip.gap_jump,
            gap_target_x: skip.target_x,
            gap_landing_y: skip.landing_y,
            gap_target_z: skip.target_z,
            active_target_x: skip.target_x,
            active_target_y: skip.target_y,
            active_target_z: skip.target_z,
            lateral_avoid_bias: self.last_col.lateral_avoid_bias,
            current_yaw: player.yaw,
            current_pitch: player.pitch,
            ladder_wall_dx: ldx,
            ladder_wall_dz: ldz,
            dist_to_goal_xz: dist_goal_xz,
            neural_gaze_blend: blend,
            look_dist_scale: self.config.calibrated.gaze_look_dist_scale,
            pitch_slope_gain: self.config.calibrated.pitch_slope_gain,
            dt_sec,
            mpc_active: self.last_mpc.active,
            mpc_steer_yaw: self.last_mpc.steer_yaw_deg,
            mpc_urgency: self.last_mpc.turn_urgency,
            goal_x,
            goal_z,
        });

        let mut urgency = self.look_steerer.recommended_urgency();
        let yaw_err = wrap_degrees_f32(self.look_steerer.target_yaw - player.yaw).abs();
        if self.last_col.unplanned_drop_guard && yaw_err > 28.0 {
            urgency = urgency.max(2.15);
        } else if self.last_mpc.active {
            urgency = urgency.max(self.last_mpc.turn_urgency);
        }

        self.look_steerer.step_frame(
            player.yaw,
            player.pitch,
            dt_sec,
            sensitivity,
            urgency,
            self.config.enable_human_look,
            scoping,
        )
    }

    pub fn last_skip(&self) -> Option<&SkipResult> {
        self.last_skip.as_ref()
    }

    pub fn last_collision(&self) -> &CollisionAssessment {
        &self.last_col
    }

    pub fn last_yaw_velocity(&self) -> f32 {
        self.look_steerer.yaw_velocity()
    }

    fn attempt_recovery(
        &mut self,
        player: &PlayerSnapshot,
        goal: BlockPos3i,
        world: &dyn VoxelWorld,
        force_full: bool,
    ) -> bool {
        let query = self.build_query(player, goal, world, self.seed ^ ((self.replans as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15)), true);
        // 1. Try Elastic Local Corridor Rejoin first (never throw away a good route over a small mistake!)
        if !force_full {
            if let Some(ref cur_plan) = self.active_plan {
                if let Some(stitched) = self
                    .elastic
                    .try_elastic_rejoin(&query, &cur_plan.nodes, self.cursor_index, world)
                {
                    self.elastic_rejoins += 1;
                    self.install_plan(stitched, goal, true);
                    return true;
                }
            }
        }
        // 2. Full replan fallback
        self.replans += 1;
        let new_plan = self.router.route(&query, world, None, None, self.config.enable_fallback_solvers);
        if new_plan.is_usable() {
            self.install_plan(new_plan, goal, true);
            true
        } else {
            false
        }
    }

    fn build_query(
        &self,
        player: &PlayerSnapshot,
        goal: BlockPos3i,
        world: &dyn VoxelWorld,
        seed: u64,
        include_avoids: bool,
    ) -> RouteQuery {
        let sx = player.x.floor() as i32;
        let sy_raw = (player.y + 0.1).floor() as i32;
        let sz = player.z.floor() as i32;
        let sy = if !player.on_ground && !player.in_water && !player.flying {
            let mut snapped = sy_raw;
            for dy in 0..=4 {
                if world.is_standable(sx, sy_raw - dy, sz) {
                    snapped = sy_raw - dy;
                    break;
                }
            }
            snapped
        } else {
            sy_raw
        };
        let mut q = RouteQuery::from_config(
            BlockPos3i::new(sx, sy, sz),
            goal,
            seed,
            &self.config,
        );
        q.flying = player.flying;
        q.can_fly = player.may_fly;
        q.in_water = player.in_water;
        q.max_jump_height = player.max_jump_height;
        q.move_speed_scale = player.move_speed_scale;
        q.max_step_height = self.config.resolve_step_height(player.native_step_height);
        q.can_breathe_underwater = player.can_breathe_underwater;
        q.water_speed_scale = player.water_speed_scale;
        q.safe_fall_distance = player.safe_fall_distance;
        let speed_sq = player.vx * player.vx + player.vz * player.vz;
        q.preferred_yaw_deg = Some(if speed_sq > 0.06 * 0.06 {
            mc_yaw_deg(player.vx, player.vz)
        } else {
            player.yaw
        });
        if include_avoids && !self.avoided_failed.is_empty() {
            q.avoided_nodes = self.avoided_failed.clone();
            q.avoid_penalty = 18.0;
        }
        q
    }
}
