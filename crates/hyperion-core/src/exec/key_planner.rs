//! Gamer-instinct keyboard press/hold duration planner (`KeyHoldPlanner`):
//! 1. **Speed-Regime Physics:**
//!    - Vanilla / Speed I (`< 1.35x`): non-metronomic sprint-jump + active head-hitter hopping.
//!    - Speed II (`1.35–2.20x`): flat ground sprint + active head-hitter hopping in 2-high tunnels.
//!    - High Speed (`2.20–5.00x+`): stay grounded (air accel stays 0.02!), flow over 1-block hills with step height, use Jump Boost for cliffs/chasms.
//! 2. **Zero-Sneak Continuous-Sprint 1-Block Parkour:** never presses `SHIFT` during ground travel;
//!    uses back-edge takeoff + `AirPhysics` mid-air W-pulse timing to land cleanly pillar-to-pillar.
//! 3. **Early In-Stride Jumps Across Uneven Terrain:** launches `+1` sprint-jumps early in stride without dropping sprint or bonking shins.
//! 4. **MC 1.13+ Sprint-Swimming:** submerges 1 block below surface with `W + CTRL` and pops briefly only when air < 30%.

use crate::config::{CalibratedParams, SpeedRegime};
use crate::exec::MovementInputState;
use crate::exec::air_physics::{
    clears_front_step, compute_horizontal_clear_travel, predict_air_travel,
    predict_pulse_jump_travel,
};
use crate::exec::collision::CollisionAssessment;
use crate::exec::mpc_flow::MpcFlowDecision;
use crate::exec::skipper::SkipResult;
use crate::math::{SplitMix64, wrap_degrees_f32};
use crate::search::types::MoveKind;

const FWD_ENTER_DEG: f32 = 72.0;

/// Bitmask flags explaining why open-runway sprint-jumping was blocked on a ground tick.
pub const SJ_BLK_CONFIG_OFF: u32 = 1 << 0;
pub const SJ_BLK_REGIME_HIGH: u32 = 1 << 1;
pub const SJ_BLK_JUMP_BOOST: u32 = 1 << 2;
pub const SJ_BLK_NO_SPRINT: u32 = 1 << 3;
pub const SJ_BLK_LILY_PAD: u32 = 1 << 4;
pub const SJ_BLK_LOW_SPEED: u32 = 1 << 5;
pub const SJ_BLK_REL_YAW: u32 = 1 << 6;
pub const SJ_BLK_STRAFE_HELD: u32 = 1 << 7;
pub const SJ_BLK_KIND_BAD: u32 = 1 << 8;
pub const SJ_BLK_STEEP_CLIMB: u32 = 1 << 9;
pub const SJ_BLK_UPCOMING_GAP: u32 = 1 << 10;
pub const SJ_BLK_CLIFF_DROP: u32 = 1 << 11;
pub const SJ_BLK_TALISMAN_STEP: u32 = 1 << 12;
pub const SJ_BLK_WALL_DEADZONE: u32 = 1 << 13;
pub const SJ_BLK_GAP_JUMP: u32 = 1 << 14;
pub const SJ_BLK_DROP_GUARD: u32 = 1 << 15;
pub const SJ_BLK_CANOPY: u32 = 1 << 16;
pub const SJ_BLK_LOW_CEIL: u32 = 1 << 17;
pub const SJ_BLK_OBSTACLE: u32 = 1 << 18;
pub const SJ_BLK_LAND_BLOCK: u32 = 1 << 19;
pub const SJ_BLK_LATERAL_BIAS: u32 = 1 << 20;
pub const SJ_BLK_RUNWAY_SHORT: u32 = 1 << 21;
pub const SJ_BLK_TURN_SHARP: u32 = 1 << 22;
pub const SJ_BLK_GOAL_CLOSE: u32 = 1 << 23;
pub const SJ_BLK_AIRBORNE: u32 = 1 << 24;
const FWD_RELEASE_DEG: f32 = 84.0;
const STRAFE_ENTER_DEG: f32 = 52.0;
const STRAFE_RELEASE_DEG: f32 = 38.0;
const MIN_STRAFE_HOLD_TICKS: u32 = 3;

pub struct PlanContext<'a> {
    pub px: f64,
    pub py: f64,
    pub pz: f64,
    pub vx: f64,
    pub vy: f64,
    pub vz: f64,
    pub player_yaw: f32,
    pub on_ground: bool,
    pub horizontal_collision: bool,
    pub in_water: bool,
    pub under_water: bool,
    pub is_swimming_pose: bool,
    pub air_supply: i32,
    pub can_breathe_underwater: bool,
    pub flying: bool,
    pub may_fly: bool,
    pub food_level: i32,
    pub sprinting: bool,
    pub using_item: bool,
    pub on_scaffolding: bool,
    pub on_climbable: bool,
    pub ladder_wall_dx: i32,
    pub ladder_wall_dz: i32,
    pub max_jump_height: f32,
    pub move_speed_scale: f32,
    pub max_step_height: f32,
    pub dist_to_goal_xz: f64,
    pub goal_radius: f32,
    pub sprint_enabled: bool,
    pub sprint_jump_enabled: bool,
    pub head_hitter_enabled: bool,
    pub sprint_swim_enabled: bool,
    pub early_jumps_enabled: bool,
    pub no_sneak_parkour: bool,
    pub calibrated: CalibratedParams,
    pub skip: &'a SkipResult,
    pub col: &'a CollisionAssessment,
    pub mpc: &'a MpcFlowDecision,
}

pub struct KeyHoldPlanner {
    rng: SplitMix64,
    fwd_held: bool,
    back_held: bool,
    left_held: bool,
    right_held: bool,
    left_hold_ticks: u32,
    right_hold_ticks: u32,
    prev_left_held: bool,
    prev_right_held: bool,
    jump_hold_remaining: u32,
    jump_cooldown_ticks: u32,
    sprint_jump_wait_ticks: u32,
    consecutive_zero_dwell_hops: u32,
    sprint_break_ticks: u32,
    sprint_break_cooldown: u32,
    corner_unwedge_hold_ticks: u32,
    fly_double_tap_phase: u32,
    ticks_since_last_fly_jump: u32,
    fly_ascend_holding: bool,
    fly_descend_holding: bool,
    prev_jump_held: bool,
    prev_on_ground: bool,
    swim_float_holding: bool,
    breath_pop_ticks: u32,
    parkour_air_ticks: usize,
    parkour_w_budget: usize,
    prev_player_yaw: f32,
    has_prev_yaw: bool,
    last_sj_block_mask: u32,
    last_rel_yaw_deg: f32,
    last_do_open_sj: bool,
    last_do_head_hitter: bool,
    talisman_climb_cooldown_ticks: u32,
    pivot_stall_ticks: u32,
    zero_key_stall_ticks: u32,
    prev_py: f64,
}

impl Default for KeyHoldPlanner {
    fn default() -> Self {
        Self::new(1)
    }
}

impl KeyHoldPlanner {
    pub fn new(seed: u64) -> Self {
        Self {
            rng: SplitMix64::new(seed),
            fwd_held: false,
            back_held: false,
            left_held: false,
            right_held: false,
            left_hold_ticks: 0,
            right_hold_ticks: 0,
            prev_left_held: false,
            prev_right_held: false,
            jump_hold_remaining: 0,
            jump_cooldown_ticks: 0,
            sprint_jump_wait_ticks: 0,
            consecutive_zero_dwell_hops: 0,
            sprint_break_ticks: 0,
            sprint_break_cooldown: 0,
            corner_unwedge_hold_ticks: 0,
            fly_double_tap_phase: 0,
            ticks_since_last_fly_jump: 10,
            fly_ascend_holding: false,
            fly_descend_holding: false,
            prev_jump_held: false,
            prev_on_ground: false,
            swim_float_holding: false,
            breath_pop_ticks: 0,
            parkour_air_ticks: 0,
            parkour_w_budget: 99,
            prev_player_yaw: 0.0,
            has_prev_yaw: false,
            last_sj_block_mask: 0,
            last_rel_yaw_deg: 0.0,
            last_do_open_sj: false,
            last_do_head_hitter: false,
            talisman_climb_cooldown_ticks: 0,
            pivot_stall_ticks: 0,
            zero_key_stall_ticks: 0,
            prev_py: 0.0,
        }
    }

    pub fn reset(&mut self, seed: u64) {
        *self = Self::new(seed);
    }

    pub fn soft_reset_for_repath(&mut self) {
        self.jump_cooldown_ticks = 0;
        self.sprint_jump_wait_ticks = 0;
        self.consecutive_zero_dwell_hops = 0;
        self.sprint_break_ticks = 0;
        self.sprint_break_cooldown = 0;
        self.corner_unwedge_hold_ticks = 0;
        self.fly_double_tap_phase = 0;
        self.ticks_since_last_fly_jump = 10;
        self.fly_ascend_holding = false;
        self.fly_descend_holding = false;
        self.swim_float_holding = false;
        self.breath_pop_ticks = 0;
        self.back_held = false;
        self.talisman_climb_cooldown_ticks = 0;
        self.pivot_stall_ticks = 0;
        self.zero_key_stall_ticks = 0;
    }

    pub fn tick(&mut self, ctx: &PlanContext<'_>) -> MovementInputState {
        self.jump_cooldown_ticks = self.jump_cooldown_ticks.saturating_sub(1);
        self.sprint_jump_wait_ticks = self.sprint_jump_wait_ticks.saturating_sub(1);
        self.sprint_break_cooldown = self.sprint_break_cooldown.saturating_sub(1);
        self.breath_pop_ticks = self.breath_pop_ticks.saturating_sub(1);
        self.talisman_climb_cooldown_ticks = self.talisman_climb_cooldown_ticks.saturating_sub(1);
        if self.ticks_since_last_fly_jump < 100 {
            self.ticks_since_last_fly_jump += 1;
        }

        let skip = ctx.skip;
        let col = ctx.col;
        let kind = skip.active_kind;
        if ctx.max_step_height > 0.75
            && ((kind == MoveKind::Step && skip.target_y > ctx.py + 0.55)
                || (ctx.on_ground && self.prev_on_ground && (ctx.py - self.prev_py) > 0.65))
        {
            self.talisman_climb_cooldown_ticks = 16;
        }
        let regime = SpeedRegime::classify(ctx.move_speed_scale);
        let airborne = !ctx.on_ground && !ctx.in_water && !ctx.flying && kind != MoveKind::Climb;

        if airborne {
            self.parkour_air_ticks += 1;
            self.corner_unwedge_hold_ticks = 0;
        } else {
            self.parkour_air_ticks = 0;
            self.parkour_w_budget = 99;
            self.corner_unwedge_hold_ticks = self.corner_unwedge_hold_ticks.saturating_sub(1);
        }

        let dx = skip.target_x - ctx.px;
        let dz = skip.target_z - ctx.pz;
        let horiz_dist_sq = dx * dx + dz * dz;
        let horiz_dist = if horiz_dist_sq > 1e-8 { horiz_dist_sq.sqrt() } else { 0.0 };
        let speed_sq = ctx.vx * ctx.vx + ctx.vz * ctx.vz;
        let speed_now = speed_sq.sqrt();
        let speed_horizon_mult = (ctx.move_speed_scale as f64).max(1.0);
        let eff_goal_dist = (ctx.dist_to_goal_xz - ctx.goal_radius as f64).max(0.0);

        let desired_yaw = if horiz_dist_sq > 1e-8 {
            (-dx).atan2(dz).to_degrees() as f32
        } else {
            ctx.player_yaw
        };
        let mut rel_yaw = if horiz_dist_sq > 1e-8 {
            wrap_degrees_f32(desired_yaw - ctx.player_yaw)
        } else {
            0.0
        };
        let mut abs_rel_yaw = rel_yaw.abs();

        let vertical_climb_at_target = kind == MoveKind::Jump
            && !skip.gap_jump
            && horiz_dist < 0.30
            && skip.landing_y > ctx.py + 0.45;
        if vertical_climb_at_target {
            rel_yaw = 0.0;
            abs_rel_yaw = 0.0;
        }
        self.last_rel_yaw_deg = rel_yaw;
        self.last_do_open_sj = false;
        self.last_do_head_hitter = false;
        self.last_sj_block_mask = if !ctx.on_ground {
            SJ_BLK_AIRBORNE
        } else if ctx.in_water || matches!(kind, MoveKind::Climb | MoveKind::Fly) {
            SJ_BLK_KIND_BAD
        } else {
            SJ_BLK_AIRBORNE
        };

        // Vine snag immediate escape
        if col.vine_snag_escape {
            let edx = col.escape_dir_x as f64;
            let edz = col.escape_dir_z as f64;
            let esc_yaw = if edx * edx + edz * edz > 1e-6 {
                (-edx).atan2(edz).to_degrees() as f32
            } else {
                ctx.player_yaw
            };
            let esc_rel = wrap_degrees_f32(esc_yaw - ctx.player_yaw);
            let a = esc_rel.abs();
            self.fwd_held = a < 60.0;
            self.back_held = a > 120.0;
            self.left_held = esc_rel < -30.0 && esc_rel > -150.0;
            self.right_held = esc_rel > 30.0 && esc_rel < 150.0;
            self.jump_hold_remaining = 0;
            self.prev_jump_held = false;
            self.prev_on_ground = ctx.on_ground;
            self.prev_left_held = self.left_held;
            self.prev_right_held = self.right_held;
            self.prev_player_yaw = ctx.player_yaw;
            self.has_prev_yaw = true;
            self.prev_py = ctx.py;
            return MovementInputState {
                forward: self.fwd_held,
                backward: self.back_held,
                left: self.left_held,
                right: self.right_held,
                jump: false,
                sneak: false,
                sprint: false,
            };
        }

        let stop_deadzone = ((ctx.on_ground || ctx.in_water)
            && !skip.gap_jump
            && kind != MoveKind::Jump
            && eff_goal_dist < 0.55
            && ((horiz_dist_sq < 0.12 * 0.12
                && (skip.target_y - ctx.py).abs() <= 0.65
                && matches!(kind, MoveKind::Walk | MoveKind::Step | MoveKind::Drop | MoveKind::Fly))
                || (kind == MoveKind::Climb && horiz_dist_sq < 0.18 * 0.18 && (skip.target_y - ctx.py).abs() < 0.45)))
            || (kind == MoveKind::Fly
                && ctx.flying
                && eff_goal_dist < 0.55
                && horiz_dist_sq < 0.25 * 0.25
                && (skip.target_y - ctx.py).abs() < 0.45);

        let yaw_delta = if self.has_prev_yaw {
            wrap_degrees_f32(ctx.player_yaw - self.prev_player_yaw)
        } else {
            0.0
        };
        let turning_toward = self.has_prev_yaw && (rel_yaw * yaw_delta > 0.0) && yaw_delta.abs() >= 2.0;
        let pre_turning_corner =
            self.has_prev_yaw && skip.upcoming_turn_deg >= 40.0 && horiz_dist < 3.2 && yaw_delta.abs() >= 1.5;

        let mut back_air_brake = false;
        if stop_deadzone {
            self.fwd_held = false;
            self.back_held = false;
            self.left_held = false;
            self.right_held = false;
            self.left_hold_ticks = 0;
            self.right_hold_ticks = 0;
        } else if ctx.mpc.active {
            // Unified Mouse-First Continuous Flow driven by MPC rollouts
            self.fwd_held = ctx.mpc.hold_w;
            self.left_held = ctx.mpc.hold_left;
            self.right_held = ctx.mpc.hold_right;
            self.back_held = ctx.mpc.hold_back;
            self.left_hold_ticks = if self.left_held { self.left_hold_ticks + 1 } else { 0 };
            self.right_hold_ticks = if self.right_held { self.right_hold_ticks + 1 } else { 0 };

            // Immediate hazard sidestep safety even while flowing
            if !airborne && col.imminent_hazard_on_velocity && col.lateral_avoid_bias.abs() >= 0.25 && abs_rel_yaw < 75.0 {
                self.left_held = col.lateral_avoid_bias < 0.0;
                self.right_held = col.lateral_avoid_bias > 0.0;
            }

            // Exact-block coast-in & anti-orbit right near destination when goal_radius <= 0.15
            if !airborne && ctx.on_ground && ctx.goal_radius <= 0.15 {
                let vel_along_goal = if speed_now > 1e-4 && horiz_dist > 0.05 {
                    (ctx.vx * dx + ctx.vz * dz) / horiz_dist
                } else {
                    0.0
                };
                let coast_mult = if speed_now > 0.36 {
                    (ctx.calibrated.goal_coast_mult as f64 + 0.16).min(1.85)
                } else {
                    ctx.calibrated.goal_coast_mult as f64
                };
                let pred_coast = vel_along_goal.max(0.0) * coast_mult;
                let decel_win = (pred_coast + 0.50).max(1.15);
                let anti_orbit_r = (1.60 * speed_horizon_mult).clamp(2.60, 4.50);
                if eff_goal_dist < decel_win
                    && horiz_dist < decel_win
                    && vel_along_goal > 0.06
                    && pred_coast >= eff_goal_dist - 0.22
                {
                    self.fwd_held = false;
                    self.left_held = false;
                    self.right_held = false;
                } else if eff_goal_dist < anti_orbit_r && horiz_dist < anti_orbit_r && (speed_sq >= 0.05 * 0.05 || abs_rel_yaw > 72.0) {
                    let vel_dot_goal = if speed_now > 1e-4 && horiz_dist > 0.05 {
                        (ctx.vx * dx + ctx.vz * dz) / (speed_now * horiz_dist)
                    } else {
                        1.0
                    };
                    let gate = if speed_sq < 0.05 * 0.05 { 72.0 } else { 36.0 };
                    if abs_rel_yaw > gate || (speed_sq > 0.08 * 0.08 && vel_dot_goal < 0.45) {
                        self.fwd_held = false;
                        self.left_held = false;
                        self.right_held = false;
                        let rad = (ctx.player_yaw as f64).to_radians();
                        let vel_dot_fwd = ctx.vx * (-rad.sin()) + ctx.vz * rad.cos();
                        self.back_held = eff_goal_dist > 1.45
                            && vel_dot_fwd > 0.16
                            && vel_dot_goal < -0.25
                            && speed_sq > 0.24 * 0.24
                            && abs_rel_yaw < 50.0;
                    }
                }
            }

            // Corner snag unwedge if physically snagged or MPC flagged bonks
            if !airborne && ctx.on_ground && col.corner_unwedge && (speed_now < 0.045 || !ctx.mpc.bonk_free) {
                self.corner_unwedge_hold_ticks = self.corner_unwedge_hold_ticks.max(2);
                self.fwd_held = false;
                self.back_held = true;
                self.left_held = col.lateral_avoid_bias < -0.25;
                self.right_held = col.lateral_avoid_bias > 0.25;
            }
        } else {
            let lead_cap = if speed_now < 0.14 { 10.0 } else { 28.0 };
            let eff_fwd_rel = if turning_toward {
                (abs_rel_yaw - (yaw_delta.abs() * 2.0).min(lead_cap)).max(0.0)
            } else {
                abs_rel_yaw
            };
            let fwd_enter_deg = if speed_now < 0.14 { 62.0 } else { FWD_ENTER_DEG };
            self.fwd_held = if self.fwd_held {
                eff_fwd_rel < FWD_RELEASE_DEG && abs_rel_yaw < 92.0
            } else {
                eff_fwd_rel < fwd_enter_deg && abs_rel_yaw < 82.0
            };
            if vertical_climb_at_target {
                self.fwd_held = true;
            }
            let mid_air_fwd_yaw = if kind == MoveKind::Drop || ctx.max_jump_height > 1.65 {
                145.0
            } else {
                138.0
            };
            if airborne && abs_rel_yaw < mid_air_fwd_yaw && ctx.dist_to_goal_xz > 0.35 {
                self.fwd_held = true;
            }

            // Mid-air zero-sneak parkour & high-speed Jump Boost momentum control via exact AirPhysics!
            if airborne && skip.gap_jump {
                let jx = skip.target_x - skip.takeoff_x;
                let jz = skip.target_z - skip.takeoff_z;
                let jlen = (jx * jx + jz * jz).sqrt();
                if jlen > 1e-4 {
                    let jux = jx / jlen;
                    let juz = jz / jlen;
                    let along = (ctx.px - skip.takeoff_x) * jux + (ctx.pz - skip.takeoff_z) * juz;
                    let air_proj = ctx.vx * jux + ctx.vz * juz;
                    let rem_w = along
                        + predict_air_travel(air_proj, ctx.vy, ctx.py, skip.landing_y, true, false, ctx.sprinting);
                    let rem_coast = along
                        + predict_air_travel(air_proj, ctx.vy, ctx.py, skip.landing_y, false, false, false);
                    if skip.jump_gap_dist <= 2.35 && skip.tight_gap_landing {
                        if self.parkour_air_ticks >= self.parkour_w_budget && rem_coast >= skip.jump_gap_dist - 0.25 {
                            self.fwd_held = false;
                        } else if rem_w < skip.jump_gap_dist - 0.12 {
                            self.fwd_held = true;
                        } else if rem_w > skip.jump_gap_dist + 0.38 {
                            self.fwd_held = false;
                            if rem_coast > skip.jump_gap_dist + 0.50 && ctx.vy() < 0.18 {
                                back_air_brake = true;
                            }
                        }
                    } else if ctx.max_jump_height > 1.85 || ctx.move_speed_scale > 1.80 {
                        // High-speed / Jump Boost IV chasm landing control: prevent 12-block overshoots on 5-6 block platforms!
                        let target_land = skip.jump_gap_dist + 0.65;
                        if rem_w < skip.jump_gap_dist + 0.15 {
                            self.fwd_held = true;
                        } else if rem_w > target_land + 1.25 {
                            self.fwd_held = false;
                            if rem_coast > target_land + 1.65 && along > 0.25 {
                                back_air_brake = true;
                            }
                        }
                    } else if along >= -0.25 && along < skip.jump_gap_dist + 0.35 {
                        self.fwd_held = true;
                    }
                    if ctx.dist_to_goal_xz < 0.75 && along > skip.jump_gap_dist - 0.15 {
                        self.fwd_held = false;
                    }
                }
            } else if airborne
                && !skip.gap_jump
                && ctx.max_jump_height > 1.85
                && ctx.move_speed_scale > 1.80
                && ctx.dist_to_goal_xz < 12.0
                && horiz_dist > 0.1
            {
                // High-speed Jump Boost non-gap landing control near goal: never vault off the map past the finish!
                let vel_to_tgt = (ctx.vx * dx + ctx.vz * dz) / horiz_dist;
                let rem_coast = predict_air_travel(vel_to_tgt.max(0.0), ctx.vy, ctx.py, skip.landing_y, false, false, false);
                let rad = (ctx.player_yaw as f64).to_radians();
                let v_fwd = ctx.vx * (-rad.sin()) + ctx.vz * rad.cos();
                if rem_coast > ctx.dist_to_goal_xz + 1.0 || (vel_to_tgt < -0.05 && v_fwd > 0.15) {
                    self.fwd_held = false;
                    if rem_coast > ctx.dist_to_goal_xz + 1.8 || (vel_to_tgt < -0.05 && v_fwd > 0.15) {
                        back_air_brake = true;
                    }
                }
            }

            // Ladder descent: slow cleanly before the drop-in column, then hug the backing wall so we catch the top rung with 0 fall damage!
            let descending_ladder = kind == MoveKind::Climb && skip.target_y < ctx.py - 0.25;
            let ascending_wall_ladder = kind == MoveKind::Climb
                && ctx.on_climbable
                && (ctx.ladder_wall_dx != 0 || ctx.ladder_wall_dz != 0)
                && skip.target_y > ctx.py + 0.20;
            if descending_ladder {
                if ctx.on_climbable {
                    // Gently hold toward the backing wall if drifting outward so we NEVER slip off the ladder!
                    let wdx = ctx.ladder_wall_dx as f64;
                    let wdz = ctx.ladder_wall_dz as f64;
                    let outward_vel = -(ctx.vx * wdx + ctx.vz * wdz);
                    let off_wall = -((ctx.px - skip.target_x) * wdx + (ctx.pz - skip.target_z) * wdz);
                    if (ctx.ladder_wall_dx != 0 || ctx.ladder_wall_dz != 0) && (outward_vel > 0.015 || off_wall > -0.08) {
                        let wall_yaw = (-wdx).atan2(wdz).to_degrees() as f32;
                        let wrel = wrap_degrees_f32(wall_yaw - ctx.player_yaw);
                        self.fwd_held = wrel.abs() < 65.0;
                        self.back_held = wrel.abs() > 115.0;
                    } else {
                        self.fwd_held = false;
                        self.back_held = false;
                    }
                } else if !ctx.on_ground {
                    // Air-stepping down into ladder column below top ledge: nudge gently back toward the backing wall!
                    if ctx.ladder_wall_dx != 0 || ctx.ladder_wall_dz != 0 {
                        let wall_yaw = (-(ctx.ladder_wall_dx as f64)).atan2(ctx.ladder_wall_dz as f64).to_degrees() as f32;
                        let wrel = wrap_degrees_f32(wall_yaw - ctx.player_yaw);
                        self.fwd_held = wrel.abs() < 65.0;
                        self.back_held = wrel.abs() > 115.0;
                    } else {
                        self.fwd_held = false;
                        self.back_held = false;
                    }
                } else if ctx.on_ground && horiz_dist < 1.15 && speed_now > 0.11 {
                    // Ease speed before stepping off the ledge so we drop right into the 1-block ladder column!
                    self.fwd_held = false;
                }
            } else if ascending_wall_ladder && horiz_dist < 0.35 {
                let wall_yaw = (-(ctx.ladder_wall_dx as f64)).atan2(ctx.ladder_wall_dz as f64).to_degrees() as f32;
                self.fwd_held = wrap_degrees_f32(wall_yaw - ctx.player_yaw).abs() < 75.0;
            }

            let local_pivot_stalled = if !stop_deadzone
                && !airborne
                && ctx.on_ground
                && !ctx.in_water
                && abs_rel_yaw > 82.0
                && !turning_toward
                && yaw_delta.abs() < 2.0
                && speed_now < 0.06
                && horiz_dist < 6.0
            {
                self.pivot_stall_ticks = self.pivot_stall_ticks.saturating_add(1);
                self.pivot_stall_ticks >= 3
            } else {
                self.pivot_stall_ticks = 0;
                false
            };

            if !descending_ladder {
                // Humans never backpedal (`S`) toward a target behind them before turning their camera!
                // Legitimate `S` holds are handled explicitly by `back_air_brake`, `corner_unwedge`,
                // `anti_orbit` overshoot braking, `unplanned_drop_guard`, `descending_ladder`,
                // `vine_snag_escape`, and local spline-vs-cursor `local_pivot_stalled` deadlock recovery.
                self.back_held = back_air_brake
                    || (local_pivot_stalled
                        && !self.fwd_held
                        && kind != MoveKind::Climb
                        && abs_rel_yaw > 135.0);
            } else if back_air_brake {
                self.back_held = true;
            }

            // Pure-W dominant steering: suppress micro-strafes; never orbit near goal
            let near_goal_no_orbit = ctx.on_ground
                && !ctx.in_water
                && !ctx.horizontal_collision
                && !skip.gap_jump
                && kind != MoveKind::Jump
                && kind != MoveKind::Climb
                && eff_goal_dist < (1.55 * speed_horizon_mult).clamp(2.60, 4.50);
            let max_strafe_yaw = if local_pivot_stalled {
                155.0
            } else if ctx.horizontal_collision || airborne {
                125.0
            } else {
                88.0
            };
            let allow_strafe = !near_goal_no_orbit
                && !(skip.gap_jump && abs_rel_yaw < 85.0)
                && abs_rel_yaw <= max_strafe_yaw
                && !(turning_toward && !ctx.horizontal_collision && abs_rel_yaw < 115.0)
                && !(horiz_dist < 0.70 && !ctx.horizontal_collision && abs_rel_yaw < 115.0)
                && !(kind == MoveKind::Climb && horiz_dist_sq < 0.45 * 0.45);
            let want_left = allow_strafe && rel_yaw < 0.0;
            let want_right = allow_strafe && rel_yaw > 0.0;

            if !airborne && ctx.on_ground && col.corner_unwedge && kind != MoveKind::Jump && !skip.gap_jump {
                self.corner_unwedge_hold_ticks = self.corner_unwedge_hold_ticks.max(2);
            }

            let snag_blocked = ctx.horizontal_collision && speed_sq < 0.08 * 0.08;
            let dodge = kind != MoveKind::Jump
                && !skip.gap_jump
                && ((snag_blocked && col.lateral_avoid_bias.abs() >= 0.25)
                    || (!airborne
                        && col.imminent_hazard_on_velocity
                        && col.lateral_avoid_bias.abs() >= 0.25
                        && abs_rel_yaw < 75.0)
                    || (!airborne
                        && col.imminent_obstacle_on_velocity
                        && !turning_toward
                        && abs_rel_yaw < 75.0
                        && ctx.horizontal_collision));

            if dodge {
                if !airborne && ctx.on_ground && (col.corner_unwedge || self.corner_unwedge_hold_ticks > 0) {
                    self.fwd_held = false;
                }
                self.left_held = col.lateral_avoid_bias < 0.0;
                self.right_held = col.lateral_avoid_bias > 0.0;
                self.left_hold_ticks = if self.left_held { self.left_hold_ticks + 1 } else { 0 };
                self.right_hold_ticks = if self.right_held { self.right_hold_ticks + 1 } else { 0 };
            } else if !airborne
                && ctx.on_ground
                && (col.corner_unwedge || self.corner_unwedge_hold_ticks > 0)
                && kind != MoveKind::Jump
                && !skip.gap_jump
            {
                self.fwd_held = false;
                self.back_held = true;
                self.left_held = col.lateral_avoid_bias < -0.25;
                self.right_held = col.lateral_avoid_bias > 0.25;
            } else {
                let strafe_enter = if turning_toward || pre_turning_corner {
                    68.0
                } else if airborne {
                    68.0
                } else {
                    STRAFE_ENTER_DEG
                };
                let strafe_rel = if turning_toward || pre_turning_corner {
                    48.0
                } else {
                    STRAFE_RELEASE_DEG
                };
                if self.left_held && self.left_hold_ticks < MIN_STRAFE_HOLD_TICKS && want_left && abs_rel_yaw > 12.0 {
                    self.left_hold_ticks += 1;
                } else {
                    self.left_held = want_left && if self.left_held { abs_rel_yaw > strafe_rel } else { abs_rel_yaw >= strafe_enter };
                    self.left_hold_ticks = if self.left_held { self.left_hold_ticks + 1 } else { 0 };
                }
                if !self.left_held {
                    if self.right_held && self.right_hold_ticks < MIN_STRAFE_HOLD_TICKS && want_right && abs_rel_yaw > 12.0 {
                        self.right_hold_ticks += 1;
                    } else {
                        self.right_held = want_right && if self.right_held { abs_rel_yaw > strafe_rel } else { abs_rel_yaw >= strafe_enter };
                        self.right_hold_ticks = if self.right_held { self.right_hold_ticks + 1 } else { 0 };
                    }
                } else {
                    self.right_held = false;
                    self.right_hold_ticks = 0;
                }
            }

            // 1-tick neutral gap when flipping A <-> D directly
            if (self.prev_left_held && self.right_held) || (self.prev_right_held && self.left_held) {
                self.left_held = false;
                self.right_held = false;
                self.left_hold_ticks = 0;
                self.right_hold_ticks = 0;
            }

            // Momentum-predicted ground arrival coast-in
            let vel_along_goal = if speed_now > 1e-4 && horiz_dist > 0.05 {
                (ctx.vx * dx + ctx.vz * dz) / horiz_dist
            } else {
                0.0
            };
            let coast_mult = if speed_now > 0.36 {
                (ctx.calibrated.goal_coast_mult as f64 + 0.16).min(1.85)
            } else {
                ctx.calibrated.goal_coast_mult as f64
            };
            let pred_coast = vel_along_goal.max(0.0) * coast_mult;
            let decel_win = (pred_coast + 0.50).max(1.15);
            if ctx.on_ground
                && !ctx.in_water
                && !skip.gap_jump
                && !skip.upcoming_jump_soon
                && matches!(kind, MoveKind::Walk | MoveKind::Step | MoveKind::Fly)
                && (skip.target_y - ctx.py).abs() <= 0.65
                && eff_goal_dist < decel_win
                && horiz_dist < decel_win
                && vel_along_goal > 0.06
                && pred_coast >= eff_goal_dist - 0.22
            {
                self.fwd_held = false;
                self.back_held = false;
                self.left_held = false;
                self.right_held = false;
                self.left_hold_ticks = 0;
                self.right_hold_ticks = 0;
            }

            // Anti-orbit braking + Golden Rule of S near goal
            let anti_orbit_r = (1.60 * speed_horizon_mult).clamp(2.60, 4.50);
            if ctx.on_ground
                && !ctx.in_water
                && !skip.gap_jump
                && !skip.upcoming_jump_soon
                && matches!(kind, MoveKind::Walk | MoveKind::Step | MoveKind::Fly)
                && (skip.target_y - ctx.py).abs() <= 0.65
                && eff_goal_dist < anti_orbit_r
                && horiz_dist < anti_orbit_r
                && (speed_sq >= 0.05 * 0.05 || abs_rel_yaw > 72.0)
            {
                let vel_dot_goal = if speed_now > 1e-4 && horiz_dist > 0.05 {
                    (ctx.vx * dx + ctx.vz * dz) / (speed_now * horiz_dist)
                } else {
                    1.0
                };
                let gate = if speed_sq < 0.05 * 0.05 { 72.0 } else { 36.0 };
                if abs_rel_yaw > gate || (speed_sq > 0.08 * 0.08 && vel_dot_goal < 0.45) {
                    self.fwd_held = false;
                    self.left_held = false;
                    self.right_held = false;
                    let rad = (ctx.player_yaw as f64).to_radians();
                    let vel_dot_fwd = ctx.vx * (-rad.sin()) + ctx.vz * rad.cos();
                    self.back_held = eff_goal_dist > 1.45
                        && vel_dot_fwd > 0.16
                        && vel_dot_goal < -0.25
                        && speed_sq > 0.24 * 0.24
                        && abs_rel_yaw < 50.0;
                } else if eff_goal_dist < 1.45 && !ctx.horizontal_collision {
                    self.back_held = false;
                    self.left_held = false;
                    self.right_held = false;
                }
            }

            // Hard cliff/drop guard with true velocity-vector counter-braking (handles 400-500% hairpins)
            if !airborne
                && ctx.on_ground
                && !ctx.in_water
                && !skip.gap_jump
                && kind != MoveKind::Drop
                && col.unplanned_drop_guard
            {
                self.fwd_held = false;
                let rad = (ctx.player_yaw as f64).to_radians();
                let fx = -rad.sin();
                let fz = rad.cos();
                let rx = -fz;
                let rz = fx;
                let v_fwd = ctx.vx * fx + ctx.vz * fz;
                let v_right = ctx.vx * rx + ctx.vz * rz;
                if speed_sq > 0.08 * 0.08 && v_fwd > 0.06 {
                    self.back_held = true;
                }
                if speed_sq > 0.10 * 0.10 && v_right.abs() > 0.10 {
                    self.left_held = v_right > 0.0;
                    self.right_held = v_right < 0.0;
                }
            }
        }

        // Safety net: never sit frozen with zero directional keys when camera is already settled
        if !stop_deadzone
            && !airborne
            && ctx.on_ground
            && !ctx.in_water
            && !self.fwd_held
            && !self.back_held
            && !self.left_held
            && !self.right_held
            && speed_now < 0.05
            && !turning_toward
            && yaw_delta.abs() < 2.0
        {
            self.zero_key_stall_ticks = self.zero_key_stall_ticks.saturating_add(1);
            if self.zero_key_stall_ticks >= 4 {
                if abs_rel_yaw < 95.0 {
                    self.fwd_held = true;
                } else {
                    self.left_held = rel_yaw < 0.0;
                    self.right_held = rel_yaw >= 0.0;
                }
            }
        } else {
            self.zero_key_stall_ticks = 0;
        }

        // NEVER use sneak for normal ground travel (reserved strictly for flight/scaffolding/deep dive)!
        let mut sneak = false;

        // 3. Sprint policy: gamer NEVER casually lets go of sprint!
        let can_sprint = ctx.sprint_enabled && (ctx.food_level > 6 || ctx.flying || ctx.may_fly) && !ctx.using_item;
        let brake_scale = ctx.calibrated.corner_brake_horizon_scale as f64;
        let pred_stop_dist = speed_now * 2.40 * brake_scale;
        let sharp_turn_deg = if speed_horizon_mult >= 2.2 || speed_now > 0.42 {
            54.0
        } else if speed_horizon_mult > 1.35 || speed_now > 0.34 {
            58.0
        } else {
            125.0
        };
        let sharp_turn_dist = (pred_stop_dist * (0.78 + skip.upcoming_turn_deg / 115.0))
            .max(2.0 * speed_horizon_mult)
            .clamp(2.3, 5.8);
        let imminent_sharp_turn = skip.upcoming_turn_deg >= sharp_turn_deg && horiz_dist < sharp_turn_dist && !skip.gap_jump;

        // High-speed hairpin corner throttle lift (400-500% speed) — skipped when MPC is actively driving bonk-free flow
        if !(ctx.mpc.active && eff_goal_dist > 1.2)
            && !airborne
            && ctx.on_ground
            && !ctx.in_water
            && (speed_horizon_mult > 1.35 || speed_now > 0.36)
            && imminent_sharp_turn
            && matches!(kind, MoveKind::Walk | MoveKind::Step)
            && ((speed_sq > 0.36 * 0.36 && abs_rel_yaw > 22.0)
                || (speed_now > 0.42 && skip.upcoming_turn_deg >= 72.0 && horiz_dist <= (speed_now * 4.8).max(2.6)))
        {
            self.fwd_held = false;
        }

        let goal_sprint_drop = if ctx.goal_radius >= 0.75 {
            (speed_now * 1.15).clamp(0.45, 2.0)
        } else {
            (speed_now * 4.5)
                .max(if speed_horizon_mult > 1.35 { 1.15 * speed_horizon_mult } else { 0.95 })
                .clamp(0.95, 4.60)
        };
        let turn_brake_spd = 0.145 * speed_horizon_mult;
        let brake_turn_deg = if speed_horizon_mult >= 2.2 { 74.0 } else { 80.0 };
        let force_sprint_break = if ctx.mpc.active && eff_goal_dist > 1.2 {
            false
        } else {
            (skip.upcoming_turn_deg >= 140.0 && horiz_dist < (pred_stop_dist * 1.45).max(2.2) && !skip.gap_jump)
                || ((speed_horizon_mult > 1.25 || speed_now > 0.34)
                    && skip.upcoming_turn_deg >= brake_turn_deg
                    && horiz_dist < sharp_turn_dist
                    && speed_sq > turn_brake_spd * turn_brake_spd
                    && !skip.gap_jump)
                || (eff_goal_dist < goal_sprint_drop && speed_sq > turn_brake_spd * turn_brake_spd && kind != MoveKind::Jump)
        };

        if airborne {
            self.sprint_break_ticks = 0;
        } else if ctx.on_ground
            && !ctx.in_water
            && ctx.sprinting
            && can_sprint
            && force_sprint_break
            && self.sprint_break_cooldown == 0
            && kind != MoveKind::Jump
            && !col.request_recovery_jump
            && self.sprint_break_ticks == 0
        {
            self.sprint_break_ticks = 1;
            self.sprint_break_cooldown = 6;
        }

        let mut sprint_blocked = false;
        if self.sprint_break_ticks > 0 {
            self.sprint_break_ticks -= 1;
            self.fwd_held = false;
            sprint_blocked = true;
        }

        let mut sprint = false;
        if can_sprint && self.fwd_held && !sprint_blocked {
            if ctx.mpc.active && !ctx.in_water && !ctx.flying {
                sprint = ctx.mpc.hold_sprint && eff_goal_dist > goal_sprint_drop;
            } else if ctx.in_water && kind != MoveKind::Swim {
                // Shoreline climb-out: drop sprint so horizontal swim pose doesn't block jumpOutOfLiquid
                sprint = false;
            } else if kind == MoveKind::Swim || ctx.in_water {
                // Sprint-swim continuously horizontally; drop sprint on vertical waterfall ascent so SPACE climbs cleanly!
                let vertical_waterfall = kind == MoveKind::Swim && skip.target_y > ctx.py + 1.05;
                sprint = !vertical_waterfall
                    && abs_rel_yaw < 55.0
                    && ctx.dist_to_goal_xz > 1.6
                    && !(kind != MoveKind::Swim && ctx.horizontal_collision);
            } else if kind == MoveKind::Fly {
                sprint = abs_rel_yaw < 45.0 && ctx.dist_to_goal_xz > 6.5 && (skip.target_y - ctx.py) < 2.0;
            } else if kind != MoveKind::Climb && eff_goal_dist > goal_sprint_drop {
                let max_sprint_yaw = if airborne {
                    115.0
                } else if ctx.sprinting {
                    95.0
                } else {
                    88.0
                };
                // Keep sprint continuously across 1-block parkour chains & uneven early jumps!
                // On 400%+ speed + Jump Boost IV short chasms (<=6.5m), ease sprint right before launch so we don't fly 13 blocks over a 6-block island!
                let high_speed_jb_chasm_brake = skip.gap_jump
                    && !airborne
                    && ctx.move_speed_scale >= 2.2
                    && ctx.max_jump_height >= 2.5
                    && skip.jump_gap_dist <= 6.5
                    && speed_now > 0.45;
                let high_speed_jb_goal_brake = (kind == MoveKind::Jump || skip.early_climb_jump_ready)
                    && !airborne
                    && ctx.move_speed_scale >= 2.2
                    && ctx.max_jump_height >= 2.5
                    && ctx.dist_to_goal_xz < 11.0
                    && speed_now > 0.35;
                sprint = !high_speed_jb_chasm_brake
                    && !high_speed_jb_goal_brake
                    && abs_rel_yaw < max_sprint_yaw
                    && (airborne || !imminent_sharp_turn);
            }
        }

        // 4. Jump, Head-Hitter, Early Jump, No-Sneak Parkour, Sprint-Swim & Climb control
        let diving_to_submerged = kind == MoveKind::Swim
            && !skip.swim_surface_target
            && skip.target_y < ctx.py - 0.85;
        if (kind == MoveKind::Drop && !skip.safe_downhill_jump_ok)
            || diving_to_submerged
            || (kind == MoveKind::Climb && skip.target_y <= ctx.py + 0.12)
            || (kind == MoveKind::Fly && skip.target_y <= ctx.py + 0.35)
        {
            self.jump_hold_remaining = 0;
        } else if !ctx.on_ground && !ctx.in_water && self.jump_hold_remaining > 0 && (skip.upcoming_jump_soon || skip.gap_jump) {
            self.jump_hold_remaining = 0;
        } else if !self.prev_on_ground && ctx.on_ground && !ctx.in_water {
            self.jump_hold_remaining = 0;
            if matches!(kind, MoveKind::Walk | MoveKind::Step | MoveKind::Drop) {
                if skip.head_hitter_runway && ctx.head_hitter_enabled && regime != SpeedRegime::HighSpeed {
                    // Tight, natural gamer rhythm under 2-block head-hitter ceilings (0–1 tick dwell)!
                    self.sprint_jump_wait_ticks = if self.rng.next_f32() < 0.82 { 0 } else { 1 };
                    self.consecutive_zero_dwell_hops += 1;
                } else {
                    // Non-metronomic open-ground sprint-jump cadence (sjIntervalStd >= 0.30 ticks!)
                    let p0 = if self.consecutive_zero_dwell_hops >= 4 {
                        (ctx.calibrated.sj_zero_dwell_prob - 0.28).max(0.30)
                    } else {
                        ctx.calibrated.sj_zero_dwell_prob
                    };
                    let r = self.rng.next_f32();
                    if r < p0 {
                        self.sprint_jump_wait_ticks = 0;
                        self.consecutive_zero_dwell_hops += 1;
                    } else if r < p0 + 0.18 {
                        self.sprint_jump_wait_ticks = 1;
                        self.consecutive_zero_dwell_hops = 0;
                    } else {
                        self.sprint_jump_wait_ticks = 2;
                        self.consecutive_zero_dwell_hops = 0;
                    }
                }
            } else {
                self.sprint_jump_wait_ticks = 0;
                self.consecutive_zero_dwell_hops = 0;
            }
        }

        let mut jump = false;
        let need_jump_release = self.prev_jump_held;

        if self.jump_hold_remaining > 0 {
            jump = true;
            self.jump_hold_remaining -= 1;
        } else if ctx.in_water {
            if kind != MoveKind::Swim && kind != MoveKind::Drop {
                // Clean shoreline climb-out (vanilla jumpOutOfLiquid)
                let allow_tap = !ctx.on_ground || ctx.under_water || !need_jump_release;
                if allow_tap
                    && (horiz_dist <= 1.35 || ctx.horizontal_collision || ctx.under_water)
                    && (skip.target_y >= ctx.py - 0.15 || ctx.horizontal_collision || ctx.under_water)
                {
                    jump = true;
                }
                sneak = false;
            } else if ctx.sprint_swim_enabled && skip.sprint_swim_depth_ok {
                // TRUE MC 1.13+ SPRINT-SWIMMING (5.61 b/s submerged, ZERO space-bobbing!)
                // Only pop up for a brief 0.4s breath if air drops below 30% and no Water Breathing.
                if !ctx.can_breathe_underwater && ctx.air_supply < 90 && self.breath_pop_ticks == 0 {
                    self.breath_pop_ticks = 8;
                }
                if self.breath_pop_ticks > 0 {
                    jump = true;
                    sneak = false;
                } else {
                    // Stay smoothly submerged in horizontal sprint-swim pose!
                    // If riding too high at the surface (`!under_water` and `!is_swimming_pose`), gently sink to engage sprint-swim.
                    let dy_sub = skip.target_y - ctx.py;
                    if !ctx.under_water && !ctx.is_swimming_pose && dy_sub <= 0.15 {
                        sneak = !ctx.on_ground;
                        jump = false;
                    } else if dy_sub > 0.65 {
                        jump = true;
                        sneak = false;
                    } else if dy_sub < -0.65 && !ctx.on_ground {
                        sneak = true;
                        jump = false;
                    } else {
                        jump = false;
                        sneak = false;
                    }
                }
            } else if diving_to_submerged {
                sneak = !ctx.on_ground;
                jump = false;
            } else if skip.target_y > ctx.py + 0.80 {
                // Vertical waterfall ascent: hold SPACE cleanly to climb!
                jump = true;
                sneak = false;
            } else {
                // Shallow 1-block water fallback
                let desired_y = skip.target_y.floor() + 0.52;
                if ctx.under_water || ctx.horizontal_collision {
                    self.swim_float_holding = true;
                } else if self.swim_float_holding && ctx.py >= desired_y + 0.12 {
                    self.swim_float_holding = false;
                } else if !self.swim_float_holding && ctx.py < desired_y - 0.06 {
                    self.swim_float_holding = true;
                }
                jump = self.swim_float_holding;
                sneak = false;
            }
        } else if ctx.on_scaffolding && (kind == MoveKind::Drop || skip.target_y < ctx.py - 0.25) {
            sneak = true;
            jump = false;
        } else if kind == MoveKind::Climb {
            if skip.target_y > ctx.py + 0.08 || (ctx.horizontal_collision && skip.target_y >= ctx.py - 0.20) {
                jump = true;
            }
        } else if kind == MoveKind::Fly {
            if ctx.flying {
                let fly_dy = skip.target_y - ctx.py;
                self.fly_ascend_holding = if self.fly_ascend_holding { fly_dy > 0.08 } else { fly_dy > 0.45 };
                self.fly_descend_holding = if self.fly_descend_holding { fly_dy < -0.08 } else { fly_dy < -0.45 };
                if self.fly_ascend_holding || (ctx.horizontal_collision && speed_sq < 0.06 * 0.06) {
                    if self.prev_jump_held || self.ticks_since_last_fly_jump >= 8 {
                        jump = true;
                    }
                    self.fly_descend_holding = false;
                } else if self.fly_descend_holding && !ctx.on_ground {
                    sneak = true;
                }
            } else if ctx.may_fly {
                if self.fly_double_tap_phase == 0 && self.prev_jump_held {
                    jump = false;
                } else {
                    jump = self.fly_double_tap_phase != 1;
                    self.fly_double_tap_phase = (self.fly_double_tap_phase + 1) % 3;
                }
            }
        } else if ctx.on_ground && !need_jump_release {
            let mut explicit_jump = false;

            if kind == MoveKind::Jump {
                let jx = skip.target_x - skip.takeoff_x;
                let jz = skip.target_z - skip.takeoff_z;
                let jlen_sq = jx * jx + jz * jz;
                let (ux, uz) = if jlen_sq > 1e-8 {
                    let inv = 1.0 / jlen_sq.sqrt();
                    (jx * inv, jz * inv)
                } else if horiz_dist_sq > 1e-8 {
                    (dx / horiz_dist, dz / horiz_dist)
                } else {
                    (0.0, 0.0)
                };
                let along_takeoff = (ctx.px - skip.takeoff_x) * ux + (ctx.pz - skip.takeoff_z) * uz;
                let proj_speed = (ctx.vx * ux + ctx.vz * uz).max(0.0);
                let scaled_sprint_accel = 0.1274 * ctx.move_speed_scale as f64;
                let scaled_walk_accel = 0.098 * ctx.move_speed_scale as f64;
                let next_step = if self.fwd_held {
                    proj_speed + if sprint { scaled_sprint_accel } else { scaled_walk_accel }
                } else {
                    proj_speed
                };
                let pred_next_along = along_takeoff + next_step;

                if skip.gap_jump {
                    let at_takeoff_y = (ctx.py - skip.takeoff_y).abs() <= 0.35;
                    let max_along = (skip.jump_gap_dist - 0.85).min(1.10);
                    let emergency_edge = pred_next_along >= 0.74 || along_takeoff >= 0.55;
                    let max_jump_yaw = if skip.jump_gap_dist >= 2.8 {
                        if emergency_edge { 42.0 } else { 30.0 }
                    } else if emergency_edge {
                        64.0
                    } else {
                        50.0
                    };

                    let min_along_gate = if ctx.move_speed_scale >= 2.2 && ctx.max_jump_height >= 2.5 {
                        -1.05
                    } else {
                        -0.45
                    };
                    if self.fwd_held
                        && at_takeoff_y
                        && abs_rel_yaw < max_jump_yaw
                        && along_takeoff >= min_along_gate
                        && along_takeoff <= max_along
                    {
                        let upward_gap = skip.landing_y > skip.takeoff_y + 0.35;
                        let downward_gap = skip.landing_y < skip.takeoff_y - 0.45;
                        let sprint_ready = (ctx.sprinting && proj_speed >= 0.11 * speed_horizon_mult)
                            || next_step >= 0.24 * speed_horizon_mult;

                        if skip.jump_gap_dist <= 2.35 {
                            if upward_gap {
                                let clears = clears_front_step(
                                    along_takeoff,
                                    proj_speed,
                                    sprint,
                                    skip.takeoff_y,
                                    skip.landing_y,
                                    (skip.jump_gap_dist - 0.80).max(0.85),
                                    ctx.max_jump_height as f64,
                                );
                                let min_along = if sprint_ready { -0.05 } else { 0.22 };
                                explicit_jump = clears
                                    && along_takeoff <= 0.62
                                    && (along_takeoff >= min_along || pred_next_along >= 0.52);
                            } else if skip.tight_gap_landing && ctx.no_sneak_parkour {
                                // ZERO-SNEAK CONTINUOUS-SPRINT 1-BLOCK PARKOUR CHAIN:
                                // Jump early from back half of takeoff pillar (`parkour_back_edge_offset`)
                                // and compute exact AirPhysics W-hold ticks so player lands cleanly on pillar center!
                                let back_edge = ctx.calibrated.parkour_back_edge_offset as f64;
                                if along_takeoff >= back_edge || pred_next_along >= 0.48 {
                                    explicit_jump = true;
                                    let target_travel = (skip.jump_gap_dist - along_takeoff).clamp(1.2, 3.0);
                                    let mut best_w = 12usize;
                                    let mut best_err = f64::INFINITY;
                                    for wt in 1..=12 {
                                        let tr = predict_pulse_jump_travel(
                                            proj_speed,
                                            sprint,
                                            skip.takeoff_y,
                                            skip.landing_y,
                                            wt,
                                            ctx.max_jump_height as f64,
                                        );
                                        let err = (tr - target_travel).abs();
                                        if err < best_err {
                                            best_err = err;
                                            best_w = wt;
                                        }
                                    }
                                    self.parkour_w_budget = best_w;
                                }
                            } else {
                                let min_along = if proj_speed > 0.17 { -0.08 } else if downward_gap { 0.10 } else { 0.16 };
                                explicit_jump = along_takeoff >= min_along || pred_next_along >= 0.54;
                            }
                        } else if skip.jump_gap_dist <= 3.35 {
                            if sprint_ready || along_takeoff >= 0.45 || pred_next_along >= 0.74 {
                                explicit_jump = along_takeoff >= (if downward_gap { 0.25 } else { 0.34 })
                                    || pred_next_along >= 0.74;
                            }
                        } else if sprint_ready || along_takeoff >= 0.42 || pred_next_along >= 0.75 {
                            let min_a = if ctx.move_speed_scale >= 2.2 && ctx.max_jump_height >= 2.5 {
                                if skip.jump_gap_dist <= 5.5 { -0.75 } else { -0.40 }
                            } else {
                                0.22
                            };
                            explicit_jump = along_takeoff >= min_a || pred_next_along >= 0.75;
                        }
                    }
                } else {
                    // Step-up / uneven terrain EARLY IN-STRIDE JUMP (keep sprint!)
                    let dy_land = skip.landing_y - ctx.py;
                    let needs_jump = dy_land > ctx.max_step_height as f64
                        || (ctx.horizontal_collision && (dy_land > 0.40 || col.request_recovery_jump));
                    let within_reach = dy_land <= ctx.max_jump_height as f64 + 0.25;
                    let step_span = if skip.jump_gap_dist > 0.5 {
                        skip.jump_gap_dist
                    } else if jlen_sq > 1e-8 {
                        jlen_sq.sqrt()
                    } else {
                        1.0
                    };
                    let max_axis = ux.abs().max(uz.abs());
                    let wall_half = if max_axis > 1e-4 { (0.80 / max_axis).min(1.15) } else { 0.80 };
                    let dist_to_wall = (step_span - wall_half) - along_takeoff;
                    let will_sj = (ctx.sprinting || sprint) && !self.left_held && !self.right_held && !ctx.horizontal_collision;
                    let clear_travel = compute_horizontal_clear_travel(
                        dy_land,
                        ctx.max_jump_height as f64,
                        proj_speed,
                        ctx.move_speed_scale as f64,
                        will_sj,
                    );
                    let early_scale = if ctx.early_jumps_enabled {
                        ctx.calibrated.early_jump_lead_scale as f64
                    } else {
                        1.0
                    };
                    let lead_trigger = ((clear_travel + next_step + 0.12) * early_scale)
                        .max((proj_speed * 3.8 + 0.40).min(1.85))
                        .min(3.8);
                    let max_yaw = if ctx.horizontal_collision || dy_land > 1.35 { 115.0 } else { 68.0 };
                    explicit_jump = (self.fwd_held || (ctx.horizontal_collision && (self.left_held || self.right_held)) || (dy_land > 1.35 && horiz_dist < 2.2))
                        && abs_rel_yaw < max_yaw
                        && needs_jump
                        && within_reach
                        && (ctx.horizontal_collision || (dist_to_wall <= lead_trigger && dist_to_wall >= -0.45));
                    // On sheer multi-block Jump Boost ledges (+2..+5), keep moving forward toward the wall while launching!
                    if explicit_jump && dy_land > 1.35 {
                        self.fwd_held = true;
                        self.back_held = false;
                    }
                }
            } else if ctx.early_jumps_enabled
                && skip.early_climb_jump_ready
                && skip.early_jump_landing_y > ctx.py + ctx.max_step_height as f64
                && self.fwd_held
                && abs_rel_yaw < 42.0
                && !skip.gap_jump
            {
                // Proactive early in-stride jump before hitting a +1 uneven terrain block!
                let dy_land = skip.early_jump_landing_y - ctx.py;
                let clear_tr = compute_horizontal_clear_travel(
                    dy_land,
                    ctx.max_jump_height as f64,
                    speed_now,
                    ctx.move_speed_scale as f64,
                    sprint || ctx.sprinting,
                );
                let early_dist = (clear_tr * ctx.calibrated.early_jump_lead_scale as f64).clamp(0.75, 2.25);
                if skip.early_jump_wall_dist <= early_dist {
                    explicit_jump = true;
                }
            }

            let allow_recovery = col.request_recovery_jump
                && !skip.gap_jump
                && self.fwd_held
                && !self.back_held
                && (abs_rel_yaw < 115.0 || (ctx.horizontal_collision && horiz_dist < 1.35));

            // Head-hitter sprint-jumping! Enabled specifically under 2-block ceilings in Vanilla/Speed2!
            let do_head_hitter = ctx.head_hitter_enabled
                && skip.head_hitter_runway
                && regime != SpeedRegime::HighSpeed
                && ctx.max_jump_height <= 1.95
                && sprint
                && abs_rel_yaw < 28.0
                && !self.left_held
                && !self.right_held
                && !col.unplanned_drop_guard
                && !col.imminent_obstacle_on_velocity
                && !skip.upcoming_jump_soon
                && !skip.gap_jump
                && eff_goal_dist > (speed_now * 10.0).max(2.2);

            // Open-runway sprint-jumping: natural Vanilla/Speed1 locomotion across flat, oblique,
            // gentle-slope, and shallow-downhill terrain (disabled on 1-block Step Talisman climbs,
            // approaching 3+ block cliff drops, active shoulder dodges, and 220%+ HighSpeed).
            let open_sj_kind_ok = kind == MoveKind::Walk
                || (kind == MoveKind::Drop && skip.safe_downhill_jump_ok)
                || (kind == MoveKind::Step
                    && ctx.max_step_height <= 0.75
                    && (skip.target_y - ctx.py).abs() <= 0.55);

            let min_sj_runway = if ctx.mpc.active && ctx.mpc.bonk_free && ctx.max_step_height <= 0.75 { 2.2_f64 } else { 2.6_f64 };
            let max_sj_yaw = if ctx.mpc.active && ctx.mpc.bonk_free { 40.0 } else { 34.0 };
            let mut sj_blk = 0u32;
            if !ctx.sprint_jump_enabled { sj_blk |= SJ_BLK_CONFIG_OFF; }
            if regime != SpeedRegime::Vanilla { sj_blk |= SJ_BLK_REGIME_HIGH; }
            if ctx.max_jump_height > 2.60 { sj_blk |= SJ_BLK_JUMP_BOOST; }
            if !sprint { sj_blk |= SJ_BLK_NO_SPRINT; }
            if skip.on_lily_pad_chain { sj_blk |= SJ_BLK_LILY_PAD; }
            if !(ctx.sprinting || speed_sq >= 0.004) { sj_blk |= SJ_BLK_LOW_SPEED; }
            if abs_rel_yaw >= max_sj_yaw { sj_blk |= SJ_BLK_REL_YAW; }
            if self.left_held || self.right_held { sj_blk |= SJ_BLK_STRAFE_HELD; }
            if !open_sj_kind_ok { sj_blk |= SJ_BLK_KIND_BAD; }
            if skip.steep_climb_chain { sj_blk |= SJ_BLK_STEEP_CLIMB; }
            if skip.upcoming_gap_jump_soon { sj_blk |= SJ_BLK_UPCOMING_GAP; }
            if skip.upcoming_cliff_drop_soon { sj_blk |= SJ_BLK_CLIFF_DROP; }
            if skip.upcoming_talisman_step_soon || self.talisman_climb_cooldown_ticks > 0 { sj_blk |= SJ_BLK_TALISMAN_STEP; }
            if skip.step_wall_deadzone { sj_blk |= SJ_BLK_WALL_DEADZONE; }
            if skip.gap_jump { sj_blk |= SJ_BLK_GAP_JUMP; }
            if col.unplanned_drop_guard { sj_blk |= SJ_BLK_DROP_GUARD; }
            if col.canopy_blocked_above { sj_blk |= SJ_BLK_CANOPY; }
            if skip.low_ceiling_ahead { sj_blk |= SJ_BLK_LOW_CEIL; }
            if col.imminent_obstacle_on_velocity { sj_blk |= SJ_BLK_OBSTACLE; }
            if col.jump_landing_blocked { sj_blk |= SJ_BLK_LAND_BLOCK; }
            if col.lateral_avoid_bias.abs() >= 0.12 { sj_blk |= SJ_BLK_LATERAL_BIAS; }
            if skip.sprint_jump_runway_dist < min_sj_runway { sj_blk |= SJ_BLK_RUNWAY_SHORT; }
            if skip.near_turn_deg >= 38.0 { sj_blk |= SJ_BLK_TURN_SHARP; }
            if eff_goal_dist <= (speed_now * 10.0).max(2.4) { sj_blk |= SJ_BLK_GOAL_CLOSE; }

            let do_open_sprint_jump = sj_blk == 0;
            self.last_sj_block_mask = sj_blk;
            self.last_do_open_sj = do_open_sprint_jump;
            self.last_do_head_hitter = do_head_hitter;

            let canopy_blocks = col.canopy_blocked_above
                && !do_head_hitter
                && !skip.gap_jump
                && !ctx.horizontal_collision
                && !(kind == MoveKind::Jump && skip.landing_y > ctx.py + 0.58);

            let mpc_wants_jump = ctx.mpc.active
                && ctx.mpc.request_jump
                && !canopy_blocks
                && self.jump_cooldown_ticks == 0
                && self.sprint_jump_wait_ticks == 0;

            if (explicit_jump || allow_recovery) && !canopy_blocks {
                jump = true;
                self.jump_hold_remaining = if skip.upcoming_jump_soon || skip.gap_jump {
                    0
                } else if self.rng.next_f32() < 0.65 {
                    1
                } else {
                    2
                };
                self.jump_cooldown_ticks = 0;
            } else if mpc_wants_jump
                || (self.jump_cooldown_ticks == 0
                    && (do_head_hitter || do_open_sprint_jump)
                    && self.sprint_jump_wait_ticks == 0)
            {
                jump = true;
                self.jump_hold_remaining = if do_head_hitter {
                    0 // Short crisp space taps keep head-hitter cycle fast & rhythmic!
                } else if self.rng.next_f32() < 0.68 {
                    1
                } else {
                    2
                };
                self.jump_cooldown_ticks = 1;
            }
        }

        if jump && !self.prev_jump_held && ctx.may_fly && !ctx.flying && kind != MoveKind::Fly && self.ticks_since_last_fly_jump < 8 {
            jump = false;
            self.jump_hold_remaining = 0;
        }
        if jump && !self.prev_jump_held {
            self.ticks_since_last_fly_jump = 0;
        }

        self.prev_jump_held = jump;
        self.prev_on_ground = ctx.on_ground;
        self.prev_left_held = self.left_held;
        self.prev_right_held = self.right_held;
        self.prev_player_yaw = ctx.player_yaw;
        self.has_prev_yaw = true;
        self.prev_py = ctx.py;

        MovementInputState {
            forward: self.fwd_held,
            backward: self.back_held,
            left: self.left_held,
            right: self.right_held,
            jump,
            sneak,
            sprint,
        }
    }

    #[inline]
    pub fn last_sj_block_mask(&self) -> u32 {
        self.last_sj_block_mask
    }

    #[inline]
    pub fn last_rel_yaw_deg(&self) -> f32 {
        self.last_rel_yaw_deg
    }

    #[inline]
    pub fn last_do_open_sj(&self) -> bool {
        self.last_do_open_sj
    }

    #[inline]
    pub fn last_do_head_hitter(&self) -> bool {
        self.last_do_head_hitter
    }
}

trait PlanCtxExt {
    fn vy(&self) -> f64;
}
impl<'a> PlanCtxExt for PlanContext<'a> {
    #[inline(always)]
    fn vy(&self) -> f64 {
        self.vy
    }
}
