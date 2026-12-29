//! Core route query, node, status, failure code, and plan data structures.

use std::time::Duration;

use crate::config::{CalibratedParams, HyperionConfig, SpeedRegime};
use crate::math::{BlockPos3i, pack_pos, unpack_pos};
use crate::voxel::DEFAULT_STEP_HEIGHT;

#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum MoveKind {
    Walk = 0,
    Step = 1,
    Jump = 2,
    Drop = 3,
    Swim = 4,
    Fly = 5,
    Climb = 6,
}

impl MoveKind {
    #[inline(always)]
    pub const fn from_u8(v: u8) -> Self {
        match v {
            0 => Self::Walk,
            1 => Self::Step,
            2 => Self::Jump,
            3 => Self::Drop,
            4 => Self::Swim,
            5 => Self::Fly,
            _ => Self::Climb,
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Walk => "WALK",
            Self::Step => "STEP",
            Self::Jump => "JUMP",
            Self::Drop => "DROP",
            Self::Swim => "SWIM",
            Self::Fly => "FLY",
            Self::Climb => "CLIMB",
        }
    }

    #[inline(always)]
    pub const fn is_special(self) -> bool {
        matches!(
            self,
            Self::Drop | Self::Jump | Self::Climb | Self::Swim | Self::Fly
        )
    }
}

#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct RouteNode {
    pub x: i32,
    pub y: i32,
    pub z: i32,
    pub surface_y: f64,
    pub move_kind: MoveKind,
    /// Optional sub-block continuous XZ waypoint produced by `AnyAngleSmoother` (`x + 0.5` by default).
    pub wx: f64,
    pub wz: f64,
}

impl RouteNode {
    #[inline(always)]
    pub fn grid(x: i32, y: i32, z: i32, surface_y: f64, move_kind: MoveKind) -> Self {
        Self {
            x,
            y,
            z,
            surface_y,
            move_kind,
            wx: x as f64 + 0.5,
            wz: z as f64 + 0.5,
        }
    }

    #[inline(always)]
    pub fn pos(&self) -> BlockPos3i {
        BlockPos3i::new(self.x, self.y, self.z)
    }
}

#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum RouteStatus {
    Success = 0,
    Partial = 1,
    Failed = 2,
    Cancelled = 3,
}

#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum FailureCode {
    None = 0,
    StartUnloaded = 1,
    StartUnstandable = 2,
    GoalUnreachable = 3,
    DirectLineBlocked = 4,
    BudgetExhausted = 5,
    Timeout = 6,
    Cancelled = 7,
    UnknownSolver = 8,
    NoEligibleSolver = 9,
}

#[derive(Clone, Debug)]
pub struct RouteQuery {
    pub start: BlockPos3i,
    pub goal: BlockPos3i,
    pub flying: bool,
    pub can_fly: bool,
    pub in_water: bool,
    pub variation_seed: u64,
    pub variation_strength: f32,
    pub wall_cost: f32,
    pub jump_cost: f32,
    pub drop_cost: f32,
    pub goal_weight: f32,
    pub max_iterations: usize,
    pub timeout_ms: u64,
    pub heatness: f32,
    pub preferred_yaw_deg: Option<f32>,
    pub avoided_nodes: Vec<u64>,
    pub avoid_penalty: f32,
    pub max_jump_height: f32,
    pub move_speed_scale: f32,
    pub max_step_height: f32,
    pub can_breathe_underwater: bool,
    pub water_speed_scale: f32,
    pub safe_fall_distance: f32,
    pub enable_head_hitter_boost: bool,
    pub enable_sprint_swim: bool,
    pub enable_any_angle_smoothing: bool,
    pub enable_coarse_macro_graph: bool,
    pub calibrated: CalibratedParams,
}

impl RouteQuery {
    pub fn new(start: BlockPos3i, goal: BlockPos3i) -> Self {
        Self::from_config(start, goal, 4242, &HyperionConfig::default())
    }

    pub fn from_config(
        start: BlockPos3i,
        goal: BlockPos3i,
        seed: u64,
        cfg: &HyperionConfig,
    ) -> Self {
        Self {
            start,
            goal,
            flying: false,
            can_fly: false,
            in_water: false,
            variation_seed: seed,
            variation_strength: cfg.variation_strength,
            wall_cost: cfg.wall_cost,
            jump_cost: cfg.jump_cost,
            drop_cost: cfg.drop_cost,
            goal_weight: cfg.goal_weight,
            max_iterations: 60_000,
            timeout_ms: 250,
            heatness: cfg.heatness,
            preferred_yaw_deg: None,
            avoided_nodes: Vec::new(),
            avoid_penalty: 0.0,
            max_jump_height: 1.25,
            move_speed_scale: 1.0,
            max_step_height: cfg.resolve_step_height(DEFAULT_STEP_HEIGHT),
            can_breathe_underwater: false,
            water_speed_scale: 1.0,
            safe_fall_distance: 3.0,
            enable_head_hitter_boost: cfg.enable_head_hitter_boost,
            enable_sprint_swim: cfg.enable_sprint_swim,
            enable_any_angle_smoothing: cfg.enable_any_angle_smoothing,
            enable_coarse_macro_graph: cfg.enable_coarse_macro_graph,
            calibrated: cfg.calibrated,
        }
    }

    #[inline(always)]
    pub fn speed_regime(&self) -> SpeedRegime {
        SpeedRegime::classify(self.move_speed_scale)
    }

    #[inline(always)]
    pub fn has_avoided_nodes(&self) -> bool {
        !self.avoided_nodes.is_empty() && self.avoid_penalty > 0.0
    }

    #[inline]
    pub fn avoid_penalty_for(&self, x: i32, y: i32, z: i32) -> f32 {
        if self.avoided_nodes.is_empty() || self.avoid_penalty <= 0.0 {
            return 0.0;
        }
        let key = pack_pos(x, y, z);
        for &ak in &self.avoided_nodes {
            if ak == key {
                return self.avoid_penalty;
            }
            let (ax, ay, az) = unpack_pos(ak);
            if ax == x && az == z && (ay - y).abs() <= 1 {
                return self.avoid_penalty;
            }
        }
        0.0
    }
}

#[derive(Clone, Debug)]
pub struct SolverAttempt {
    pub solver_id: &'static str,
    pub score: f64,
    pub status: RouteStatus,
    pub node_count: usize,
    pub nodes_expanded: usize,
    pub solve_nanos: u64,
    pub failure_code: FailureCode,
}

#[derive(Clone, Debug)]
pub struct RoutePlan {
    pub solver_id: &'static str,
    pub nodes: Vec<RouteNode>,
    pub total_cost: f64,
    pub nodes_expanded: usize,
    pub solve_nanos: u64,
    pub status: RouteStatus,
    pub failure_code: FailureCode,
    pub note: String,
    pub fail_pos: Option<BlockPos3i>,
    pub attempts: Vec<SolverAttempt>,
}

impl RoutePlan {
    #[inline(always)]
    pub fn is_usable(&self) -> bool {
        matches!(self.status, RouteStatus::Success | RouteStatus::Partial) && !self.nodes.is_empty()
    }

    #[inline(always)]
    pub fn solve_millis(&self) -> f64 {
        self.solve_nanos as f64 / 1_000_000.0
    }

    pub fn success(
        solver_id: &'static str,
        nodes: Vec<RouteNode>,
        total_cost: f64,
        nodes_expanded: usize,
        solve_nanos: u64,
        note: impl Into<String>,
    ) -> Self {
        Self {
            solver_id,
            nodes,
            total_cost,
            nodes_expanded,
            solve_nanos,
            status: RouteStatus::Success,
            failure_code: FailureCode::None,
            note: note.into(),
            fail_pos: None,
            attempts: Vec::new(),
        }
    }

    pub fn partial(
        solver_id: &'static str,
        nodes: Vec<RouteNode>,
        total_cost: f64,
        nodes_expanded: usize,
        solve_nanos: u64,
        failure_code: FailureCode,
        note: impl Into<String>,
    ) -> Self {
        Self {
            solver_id,
            nodes,
            total_cost,
            nodes_expanded,
            solve_nanos,
            status: RouteStatus::Partial,
            failure_code,
            note: note.into(),
            fail_pos: None,
            attempts: Vec::new(),
        }
    }

    pub fn no_path(
        solver_id: &'static str,
        nodes_expanded: usize,
        solve_nanos: u64,
        failure_code: FailureCode,
        note: impl Into<String>,
        fail_pos: Option<BlockPos3i>,
    ) -> Self {
        Self {
            solver_id,
            nodes: Vec::new(),
            total_cost: f64::INFINITY,
            nodes_expanded,
            solve_nanos,
            status: RouteStatus::Failed,
            failure_code,
            note: note.into(),
            fail_pos,
            attempts: Vec::new(),
        }
    }

    pub fn cancelled(solver_id: &'static str, nodes_expanded: usize, solve_nanos: u64) -> Self {
        Self {
            solver_id,
            nodes: Vec::new(),
            total_cost: f64::INFINITY,
            nodes_expanded,
            solve_nanos,
            status: RouteStatus::Cancelled,
            failure_code: FailureCode::Cancelled,
            note: "Cancelled".to_string(),
            fail_pos: None,
            attempts: Vec::new(),
        }
    }
}

#[inline(always)]
pub fn duration_nanos(d: Duration) -> u64 {
    d.as_nanos().min(u64::MAX as u128) as u64
}
