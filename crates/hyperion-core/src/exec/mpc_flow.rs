//! Short-Horizon Physics Rollout Controller (`MpcFlowController`).
//!
//! Demotes A* from rigid footsteps to a loose macro corridor and evaluates 18 smooth human
//! motion primitives `7` ticks ahead against `VoxelWorld` physics in `< 0.25 ms` with zero
//! heap allocations, keeping `W + Sprint` continuous and steering smoothly with the mouse.

use crate::config::SpeedRegime;
use crate::exec::collision::CollisionAssessment;
use crate::exec::skipper::SkipResult;
use crate::math::{clamp_f32, clamp_f64, jump_vy_for_height, smoothstep, wrap_degrees_f32};
use crate::search::types::{MoveKind, RouteNode};
use crate::voxel::{FLAG_TOP_HALF_ONLY, VoxelWorld, cell_clears_head};

const CORRIDOR_CAP: usize = 16;
const NUM_PRIMITIVES: usize = 18;
const PLAYER_HALF_W: f64 = 0.302;
const AIR_GRAVITY: f64 = 0.08;
const AIR_Y_DRAG: f64 = 0.98;
const AIR_HORIZ_DRAG: f64 = 0.91;
const SPRINT_JUMP_BOOST: f64 = 0.20;

const ARC_OFFSETS_DEG: [f32; 9] = [-40.0, -28.0, -18.0, -9.0, 0.0, 9.0, 18.0, 28.0, 40.0];
const JUMP_OFFSETS_DEG: [f32; 3] = [-10.0, 0.0, 10.0];

#[derive(Copy, Clone, Debug, Default)]
pub struct MpcFlowDecision {
    pub active: bool,
    pub steer_yaw_deg: f32,
    pub turn_urgency: f32,
    pub flow_target_x: f64,
    pub flow_target_y: f64,
    pub flow_target_z: f64,
    pub hold_w: bool,
    pub hold_back: bool,
    pub hold_sprint: bool,
    pub hold_left: bool,
    pub hold_right: bool,
    pub request_jump: bool,
    pub ease_throttle: bool,
    pub bonk_free: bool,
    pub narrow_corridor: bool,
}

pub struct MpcContext<'a> {
    pub px: f64,
    pub py: f64,
    pub pz: f64,
    pub vx: f64,
    pub vy: f64,
    pub vz: f64,
    pub yaw: f32,
    pub on_ground: bool,
    pub horizontal_collision: bool,
    pub in_water: bool,
    pub flying: bool,
    pub sprinting: bool,
    pub food_level: i32,
    pub may_fly: bool,
    pub using_item: bool,
    pub max_jump_height: f32,
    pub move_speed_scale: f32,
    pub max_step_height: f32,
    pub safe_fall_distance: f32,
    pub dist_goal_xz: f64,
    pub goal_radius: f32,
    pub sprint_enabled: bool,
    pub sprint_jump_enabled: bool,
    pub cursor_index: usize,
    pub skip: &'a SkipResult,
    pub col: &'a CollisionAssessment,
}

#[derive(Copy, Clone)]
enum PrimMode {
    ArcOffset(f32),
    CarrotPursuit(f64),
    StrafeFlow(f32),
    JumpOffset(f32),
    EaseCoast,
    BackBrake,
}

#[derive(Copy, Clone, Default)]
struct RolloutSummary {
    end_x: f64,
    end_y: f64,
    end_z: f64,
    mid_x: f64,
    mid_y: f64,
    mid_z: f64,
    final_yaw: f32,
    first_step_yaw: f32,
    bonk_ticks: u32,
    bonk_cost: f64,
    cliff_falls: u32,
    overhang_ticks: u32,
    hazard_hits: u32,
    hazard_near_ticks: u32,
    wall_hug_ticks: u32,
    speed_sum: f64,
    steps: u32,
}

pub struct MpcFlowController {
    last_prim_idx: Option<usize>,
    commit_ticks: u32,
}

impl Default for MpcFlowController {
    fn default() -> Self {
        Self::new()
    }
}

impl MpcFlowController {
    pub fn new() -> Self {
        Self {
            last_prim_idx: None,
            commit_ticks: 0,
        }
    }

    pub fn reset(&mut self) {
        self.last_prim_idx = None;
        self.commit_ticks = 0;
    }

    pub fn soft_reset_for_repath(&mut self) {
        self.last_prim_idx = None;
        self.commit_ticks = 0;
    }

    pub fn evaluate(
        &mut self,
        ctx: &MpcContext<'_>,
        nodes: &[RouteNode],
        world: &dyn VoxelWorld,
    ) -> MpcFlowDecision {
        let eff_goal_dist = (ctx.dist_goal_xz - ctx.goal_radius as f64).max(0.0);
        let speed_xz = (ctx.vx * ctx.vx + ctx.vz * ctx.vz).sqrt();
        let skip_dx = ctx.skip.target_x - ctx.px;
        let skip_dz = ctx.skip.target_z - ctx.pz;
        let dist_to_skip_target = (skip_dx * skip_dx + skip_dz * skip_dz).sqrt();

        let climbing_ledge = ctx.skip.active_kind == MoveKind::Jump
            && ctx.skip.landing_y > ctx.py + ctx.max_step_height as f64 + 0.05
            && dist_to_skip_target < 3.0;

        if nodes.is_empty()
            || ctx.in_water
            || ctx.flying
            || matches!(
                ctx.skip.active_kind,
                MoveKind::Swim | MoveKind::Climb | MoveKind::Fly
            )
            || ctx.skip.gap_jump
            || ctx.skip.upcoming_gap_jump_soon
            || ctx.skip.on_lily_pad_chain
            || ctx.col.vine_snag_escape
            || ctx.col.unplanned_drop_guard
            || climbing_ledge
            || (ctx.horizontal_collision && speed_xz < 0.09)
            || (eff_goal_dist < 0.60 && ctx.goal_radius <= 0.15)
        {
            self.last_prim_idx = None;
            self.commit_ticks = 0;
            return MpcFlowDecision::default();
        }

        // Stack-allocated local corridor window (zero heap allocs)
        let lo = ctx.cursor_index.min(nodes.len() - 1);
        let hi = (lo + CORRIDOR_CAP).min(nodes.len());
        let local = &nodes[lo..hi];
        if has_void_cliff_edge(local, world) {
            self.last_prim_idx = None;
            self.commit_ticks = 0;
            return MpcFlowDecision::default();
        }
        let local_len = local.len();
        let mut arc = [0.0_f64; CORRIDOR_CAP];
        for i in 1..local_len {
            let dx = local[i].wx - local[i - 1].wx;
            let dz = local[i].wz - local[i - 1].wz;
            arc[i] = arc[i - 1] + (dx * dx + dz * dz).sqrt();
        }

        let narrow_corridor = detect_narrow_corridor(local, world);

        let raw_look = if narrow_corridor {
            (1.75 + speed_xz * 3.8).clamp(1.75, 3.2)
        } else {
            (2.8 + speed_xz * 7.5).clamp(2.8, 8.5)
        };
        let look_ahead = raw_look.min(eff_goal_dist + 0.85);
        let (carrot_x, carrot_y, carrot_z) = sample_corridor(local, &arc[..local_len], ctx.px, ctx.pz, look_ahead);
        let cdx = carrot_x - ctx.px;
        let cdz = carrot_z - ctx.pz;
        let corridor_yaw = if cdx * cdx + cdz * cdz > 1e-6 {
            (-cdx).atan2(cdz).to_degrees() as f32
        } else {
            ctx.yaw
        };
        let err_to_corridor = wrap_degrees_f32(corridor_yaw - ctx.yaw);

        // Airborne non-gap sprint-jump flow: bypass near high-speed Jump Boost goals or narrow corridors
        // so KeyHoldPlanner's exact AirPhysics back_air_brake prevents landing overshoots.
        if !ctx.on_ground {
            if (ctx.max_jump_height > 1.85 && ctx.move_speed_scale > 1.80 && ctx.dist_goal_xz < 14.0)
                || narrow_corridor
            {
                self.last_prim_idx = None;
                self.commit_ticks = 0;
                return MpcFlowDecision::default();
            }
            let abs_err = err_to_corridor.abs();
            let can_sprint = ctx.sprint_enabled && (ctx.food_level > 6 || ctx.may_fly) && !ctx.using_item;
            return MpcFlowDecision {
                active: true,
                steer_yaw_deg: corridor_yaw,
                turn_urgency: (1.15 + smoothstep(25.0, 95.0, abs_err as f64) * 0.90) as f32,
                flow_target_x: carrot_x,
                flow_target_y: carrot_y,
                flow_target_z: carrot_z,
                hold_w: abs_err < 110.0,
                hold_back: false,
                hold_sprint: can_sprint && ctx.sprinting && abs_err < 95.0,
                hold_left: false,
                hold_right: false,
                request_jump: false,
                ease_throttle: false,
                bonk_free: true,
                narrow_corridor,
            };
        }

        // Camera-first 180° turnaround guard when stationary/slow
        if speed_xz < 0.14 && err_to_corridor.abs() > 78.0 {
            self.last_prim_idx = Some(16);
            self.commit_ticks = 0;
            return MpcFlowDecision {
                active: true,
                steer_yaw_deg: corridor_yaw,
                turn_urgency: 2.30,
                flow_target_x: carrot_x,
                flow_target_y: carrot_y,
                flow_target_z: carrot_z,
                hold_w: false,
                hold_back: false,
                hold_sprint: false,
                hold_left: false,
                hold_right: false,
                request_jump: false,
                ease_throttle: true,
                bonk_free: true,
                narrow_corridor,
            };
        }

        let regime = SpeedRegime::classify(ctx.move_speed_scale);
        let can_sprint = ctx.sprint_enabled && (ctx.food_level > 6 || ctx.may_fly) && !ctx.using_item;
        let overhead_tight = ceiling_blocks_at(world, ctx.px, ctx.py + 2.55, ctx.pz);
        let allow_mpc_jump = ctx.sprint_jump_enabled
            && ctx.max_step_height <= 0.75
            && ctx.skip.active_kind == MoveKind::Walk
            && !narrow_corridor
            && !overhead_tight
            && !ctx.col.canopy_blocked_above
            && !ctx.col.imminent_obstacle_on_velocity
            && !ctx.skip.low_ceiling_ahead
            && !ctx.skip.upcoming_jump_soon
            && !ctx.skip.upcoming_talisman_step_soon
            && !ctx.skip.upcoming_cliff_drop_soon
            && !ctx.skip.steep_climb_chain
            && !ctx.skip.step_wall_deadzone
            && ctx.skip.sprint_jump_runway_dist >= 3.2
            && ctx.skip.near_turn_deg < 28.0
            && eff_goal_dist >= 5.0
            && regime == SpeedRegime::Vanilla
            && ctx.max_jump_height <= 2.60;

        let horizon: usize = 7;
        let base_turn_rate = (14.5 + ctx.move_speed_scale as f64 * 4.0).clamp(15.0, 26.0);
        let free_band = if narrow_corridor { 0.26 } else { 1.25 };
        let expected_spd = (0.28 * ctx.move_speed_scale as f64).max(0.22);
        let coast_win = if ctx.goal_radius <= 0.15 {
            (speed_xz * 4.2 + 0.85).clamp(1.25, 4.20)
        } else {
            (speed_xz * 1.45 + 0.45).max(1.05)
        };
        let (start_arc, _) = project_onto_corridor(local, &arc[..local_len], ctx.px, ctx.pz);

        let mut best_idx = 9usize;
        let mut best_score = f64::NEG_INFINITY;
        let mut best_summary = RolloutSummary::default();

        for idx in 0..NUM_PRIMITIVES {
            let mode = match idx {
                0..=8 => PrimMode::ArcOffset(ARC_OFFSETS_DEG[idx]),
                9 => PrimMode::CarrotPursuit(22.0),
                10 => PrimMode::CarrotPursuit(34.0),
                11 => PrimMode::StrafeFlow(-35.0),
                12 => PrimMode::StrafeFlow(35.0),
                13..=15 => {
                    if !allow_mpc_jump {
                        continue;
                    }
                    PrimMode::JumpOffset(JUMP_OFFSETS_DEG[idx - 13])
                }
                16 => PrimMode::EaseCoast,
                _ => PrimMode::BackBrake,
            };

            if matches!(mode, PrimMode::BackBrake) && !(narrow_corridor && speed_xz > 0.34) {
                continue;
            }

            let summary = simulate_primitive(
                ctx,
                world,
                corridor_yaw,
                mode,
                horizon,
                base_turn_rate,
                can_sprint,
                narrow_corridor,
            );

            let (end_arc, end_lat_err) =
                project_onto_corridor(local, &arc[..local_len], summary.end_x, summary.end_z);
            let progress_arc = end_arc - start_arc;

            let mut score = 12.0 * progress_arc
                - 15.0 * (end_lat_err - free_band).max(0.0).powi(2)
                - 28.0 * (end_lat_err - 2.35).max(0.0).powi(2);
            let prim_target_yaw = match mode {
                PrimMode::ArcOffset(off) => wrap_degrees_f32(corridor_yaw + off),
                PrimMode::JumpOffset(off) => wrap_degrees_f32(corridor_yaw + off),
                _ => corridor_yaw,
            };
            let prim_yaw_delta = wrap_degrees_f32(prim_target_yaw - ctx.yaw).abs() as f64;
            score -= 0.06 * prim_yaw_delta;
            if narrow_corridor && eff_goal_dist > 1.2 {
                score -= 10.0 * (end_lat_err - 0.35).max(0.0);
            }

            if summary.hazard_hits > 0 || summary.cliff_falls > 0 {
                score -= 1200.0;
            }
            score -= 90.0 * summary.overhang_ticks as f64;
            score -= 85.0 * summary.hazard_near_ticks as f64;
            score -= 48.0 * summary.bonk_cost;
            score -= 2.4
                * summary.wall_hug_ticks as f64
                * (1.0 + (ctx.move_speed_scale as f64 - 1.0).max(0.0) * 0.45);

            let avg_spd = if summary.steps > 0 {
                summary.speed_sum / summary.steps as f64
            } else {
                0.0
            };
            score += 2.8 * (avg_spd / expected_spd).min(1.25);

            if matches!(mode, PrimMode::StrafeFlow(_)) {
                score -= 7.5;
            }
            if matches!(mode, PrimMode::JumpOffset(_)) {
                if summary.bonk_ticks > 0 {
                    score -= 35.0;
                } else {
                    score += 0.25;
                }
            }
            if matches!(mode, PrimMode::EaseCoast) {
                let narrow_corner_brake = narrow_corridor
                    && speed_xz > 0.34
                    && (err_to_corridor.abs() > 42.0
                        || (ctx.skip.upcoming_turn_deg >= 58.0 && ctx.skip.near_turn_deg >= 45.0));
                let coast_justified = (eff_goal_dist < coast_win && ctx.goal_radius <= 0.15)
                    || err_to_corridor.abs() > 82.0
                    || narrow_corner_brake;
                if !coast_justified {
                    score -= 120.0;
                }
            }

            if let Some(prev) = self.last_prim_idx {
                if prev == idx {
                    score += 2.0;
                } else if idx <= 8 && prev <= 8 && idx.abs_diff(prev) == 1 {
                    score += 1.0;
                }
            }

            if score > best_score {
                best_score = score;
                best_idx = idx;
                best_summary = summary;
            }
        }

        if self.last_prim_idx == Some(best_idx) {
            self.commit_ticks = self.commit_ticks.saturating_add(1);
        } else {
            self.last_prim_idx = Some(best_idx);
            self.commit_ticks = 0;
        }

        let mut steer_yaw_deg = match best_idx {
            0..=8 => wrap_degrees_f32(corridor_yaw + ARC_OFFSETS_DEG[best_idx]),
            13..=15 => wrap_degrees_f32(corridor_yaw + JUMP_OFFSETS_DEG[best_idx - 13]),
            _ => corridor_yaw,
        };
        if wrap_degrees_f32(corridor_yaw - steer_yaw_deg).abs() < 15.0 {
            let d = wrap_degrees_f32(corridor_yaw - steer_yaw_deg);
            steer_yaw_deg = wrap_degrees_f32(steer_yaw_deg + d * 0.45);
        }
        let _ = best_summary.first_step_yaw;

        let yaw_err = wrap_degrees_f32(steer_yaw_deg - ctx.yaw).abs();
        let turn_urgency = if (speed_xz < 0.14 && yaw_err > 75.0) || yaw_err >= 95.0 {
            2.30
        } else if ctx.move_speed_scale >= 2.2 {
            clamp_f32(
                (1.02 + smoothstep(18.0, 85.0, yaw_err as f64) * 0.83) as f32,
                1.0,
                1.85,
            )
        } else {
            clamp_f32(
                (1.02 + smoothstep(18.0, 85.0, yaw_err as f64) * 0.36) as f32,
                1.0,
                1.38,
            )
        };

        let is_ease = best_idx == 16;
        let is_brake = best_idx == 17;
        let hold_w = !is_ease && !is_brake;
        let hold_back = is_brake;
        let hold_left = best_idx == 11;
        let hold_right = best_idx == 12;
        let request_jump = (13..=15).contains(&best_idx);

        // If MPC couldn't avoid bonks on any primitive, allow KeyPlanner fallback flags
        let bonk_free = best_summary.bonk_ticks == 0;

        MpcFlowDecision {
            active: true,
            steer_yaw_deg,
            turn_urgency,
            flow_target_x: best_summary.mid_x,
            flow_target_y: best_summary.mid_y,
            flow_target_z: best_summary.mid_z,
            hold_w,
            hold_back,
            hold_sprint: can_sprint && hold_w && !(eff_goal_dist < 1.2 && ctx.goal_radius <= 0.15),
            hold_left,
            hold_right,
            request_jump,
            ease_throttle: is_ease || is_brake,
            bonk_free,
            narrow_corridor,
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn simulate_primitive(
    ctx: &MpcContext<'_>,
    world: &dyn VoxelWorld,
    corridor_yaw: f32,
    mode: PrimMode,
    horizon: usize,
    base_turn_rate: f64,
    can_sprint: bool,
    narrow_corridor: bool,
) -> RolloutSummary {
    let mut x = ctx.px;
    let mut y = ctx.py;
    let mut z = ctx.pz;
    let mut vx = ctx.vx;
    let mut vy = ctx.vy;
    let mut vz = ctx.vz;
    let mut sim_yaw = ctx.yaw;
    let mut on_ground = ctx.on_ground;

    let max_step = ctx.max_step_height as f64;
    let max_drop_blocks = (ctx.safe_fall_distance as i32).clamp(1, 3);
    let drop_fail_y = ctx.py - (ctx.safe_fall_distance as f64 - 0.5).max(2.6);

    let mut summary = RolloutSummary {
        end_x: x,
        end_y: y,
        end_z: z,
        mid_x: x,
        mid_y: y,
        mid_z: z,
        final_yaw: sim_yaw,
        first_step_yaw: sim_yaw,
        ..Default::default()
    };

    for tick in 0..horizon {
        let (target_yaw, turn_rate, drive_sign, want_sprint, move_offset_deg, do_jump) = match mode {
            PrimMode::ArcOffset(off) => {
                let tgt = if tick < 4 {
                    wrap_degrees_f32(corridor_yaw + off)
                } else {
                    corridor_yaw
                };
                (tgt, base_turn_rate, 1.0_f64, can_sprint, 0.0_f32, false)
            }
            PrimMode::CarrotPursuit(rate) => (corridor_yaw, rate, 1.0, can_sprint, 0.0, false),
            PrimMode::StrafeFlow(strafe_deg) => {
                (corridor_yaw, base_turn_rate, 1.0, can_sprint, strafe_deg, false)
            }
            PrimMode::JumpOffset(off) => (
                wrap_degrees_f32(corridor_yaw + off),
                base_turn_rate,
                1.0,
                can_sprint,
                0.0,
                tick == 0,
            ),
            PrimMode::EaseCoast => (corridor_yaw, 32.0, 0.0, false, 0.0, false),
            PrimMode::BackBrake => (corridor_yaw, 32.0, -1.0, false, 0.0, false),
        };

        let d_yaw = wrap_degrees_f32(target_yaw - sim_yaw) as f64;
        // Account for C2 mouse acceleration ramp on the first 2 ticks
        let eff_rate = if tick < 2 { turn_rate.min(15.0) } else { turn_rate };
        let step_yaw = clamp_f64(d_yaw, -eff_rate, eff_rate) as f32;
        sim_yaw = wrap_degrees_f32(sim_yaw + step_yaw);
        if tick == 0 {
            summary.first_step_yaw = sim_yaw;
        }

        let sprinting = drive_sign > 0.0 && want_sprint;
        let move_yaw_rad = (wrap_degrees_f32(sim_yaw + move_offset_deg) as f64).to_radians();
        let dir_x = -move_yaw_rad.sin();
        let dir_z = move_yaw_rad.cos();

        let slip = if on_ground {
            if world.is_ice(x.floor() as i32, (y - 0.1).floor() as i32, z.floor() as i32) {
                0.98
            } else {
                0.60
            }
        } else {
            1.0
        };
        let drag = if on_ground { slip * AIR_HORIZ_DRAG } else { AIR_HORIZ_DRAG };

        let accel = if drive_sign == 0.0 {
            0.0
        } else if on_ground {
            let base = if sprinting { 0.1274 } else { 0.098 };
            drive_sign * base * ctx.move_speed_scale as f64 * (0.60 / slip).powi(3)
        } else if sprinting {
            0.026
        } else {
            drive_sign * 0.02
        };

        vx += dir_x * accel;
        vz += dir_z * accel;

        if do_jump && on_ground {
            vy = jump_vy_for_height(ctx.max_jump_height as f64);
            if sprinting {
                let rad = (sim_yaw as f64).to_radians();
                vx += (-rad.sin()) * SPRINT_JUMP_BOOST;
                vz += rad.cos() * SPRINT_JUMP_BOOST;
            }
            on_ground = false;
        }

        // Advance X and Z separately with collision & step-up resolution
        let mut tick_bonk = false;
        let (nx, stepped_x, bonk_x) = try_move_axis(world, x, y, z, vx, 0.0, on_ground, max_step);
        x = nx;
        y = stepped_x;
        if bonk_x {
            vx = 0.0;
            tick_bonk = true;
        }

        let (nz, stepped_z, bonk_z) = try_move_axis(world, x, y, z, 0.0, vz, on_ground, max_step);
        z = nz;
        y = stepped_z;
        if bonk_z {
            vz = 0.0;
            tick_bonk = true;
        }
        if tick_bonk {
            summary.bonk_ticks += 1;
            summary.bonk_cost += 1.0 / (1.0 + 0.35 * tick as f64);
        }

        // Advance Y
        let next_y = y + vy;
        if vy <= 0.0 {
            if let Some(land_y) = ground_support_at(world, x, next_y, z, on_ground, max_step, y) {
                y = land_y;
                vy = 0.0;
                on_ground = true;
            } else {
                y = next_y;
                on_ground = false;
                vy = (vy - AIR_GRAVITY) * AIR_Y_DRAG;
            }
        } else {
            if ceiling_blocks_at(world, x, next_y + 1.80, z) {
                vy = 0.0;
            } else {
                y = next_y;
            }
            on_ground = false;
            vy = (vy - AIR_GRAVITY) * AIR_Y_DRAG;
        }

        // Safety checks: 4-corner AABB hazards, near-hazard margin, cliffs, lateral wall comfort
        let cx = x.floor() as i32;
        let cy = (y + 0.25).floor() as i32;
        let cz = z.floor() as i32;
        let mut hit_haz = false;
        for sx in [-PLAYER_HALF_W, PLAYER_HALF_W] {
            for sz in [-PLAYER_HALF_W, PLAYER_HALF_W] {
                let hbx = (x + sx).floor() as i32;
                let hbz = (z + sz).floor() as i32;
                if world.is_hazard(hbx, cy, hbz)
                    || world.is_hazard(hbx, cy + 1, hbz)
                    || world.is_hazard(hbx, cy - 1, hbz)
                    || world.traversal_penalty(hbx, cy, hbz) >= 4.0
                    || world.traversal_penalty(hbx, cy + 1, hbz) >= 4.0
                {
                    hit_haz = true;
                    break;
                }
            }
            if hit_haz {
                break;
            }
        }
        if hit_haz {
            summary.hazard_hits += 1;
        } else {
            let mut near_haz = false;
            for &(sx, sz) in &[(-0.48, 0.0), (0.48, 0.0), (0.0, -0.48), (0.0, 0.48)] {
                let hbx = (x + sx).floor() as i32;
                let hbz = (z + sz).floor() as i32;
                if world.is_hazard(hbx, cy, hbz)
                    || world.is_hazard(hbx, cy + 1, hbz)
                    || world.traversal_penalty(hbx, cy, hbz) >= 4.0
                {
                    near_haz = true;
                    break;
                }
            }
            if near_haz {
                summary.hazard_near_ticks += 1;
            }
        }
        if y < drop_fail_y && !world.is_water(cx, cy, cz) {
            summary.cliff_falls += 1;
        } else if ctx.skip.active_kind != MoveKind::Drop {
            let base_y = y.floor() as i32;
            if !on_ground && (vy <= 0.0 || y < ctx.py - 0.25) {
                if !has_support_within_drop(world, x, base_y, z, max_drop_blocks) {
                    summary.cliff_falls += 1;
                }
            } else if narrow_corridor && on_ground {
                let mut overhang = false;
                for sx in [-0.28_f64, 0.28_f64] {
                    for sz in [-0.28_f64, 0.28_f64] {
                        let obx = (x + sx).floor() as i32;
                        let obz = (z + sz).floor() as i32;
                        if !has_support_within_drop(world, obx as f64 + 0.5, base_y, obz as f64 + 0.5, max_drop_blocks) {
                            overhang = true;
                            break;
                        }
                    }
                    if overhang {
                        break;
                    }
                }
                if overhang {
                    summary.overhang_ticks += 1;
                }
            }
        }

        let rx = dir_z;
        let rz = -dir_x;
        for lat in [-0.68_f64, 0.68_f64] {
            let hx = (x + rx * lat).floor() as i32;
            let hz = (z + rz * lat).floor() as i32;
            if (hx != cx || hz != cz)
                && (!world.is_passable(hx, cy + 1, hz)
                    || world.is_bamboo(hx, cy + 1, hz)
                    || world.is_fence_or_tall_barrier(hx, cy, hz))
            {
                summary.wall_hug_ticks += 1;
            }
        }

        vx *= drag;
        vz *= drag;
        let spd = (vx * vx + vz * vz).sqrt();
        summary.speed_sum += spd;
        summary.steps += 1;

        if tick == horizon / 2 {
            summary.mid_x = x;
            summary.mid_y = y;
            summary.mid_z = z;
        }
    }

    summary.end_x = x;
    summary.end_y = y;
    summary.end_z = z;
    summary.final_yaw = sim_yaw;
    summary
}

#[inline]
fn has_support_within_drop(
    world: &dyn VoxelWorld,
    x: f64,
    base_y: i32,
    z: f64,
    max_drop: i32,
) -> bool {
    let bx = x.floor() as i32;
    let bz = z.floor() as i32;
    for dy in -1..=(max_drop + 1) {
        let by = base_y - dy;
        if world.is_standable(bx, by, bz)
            || world.is_water(bx, by, bz)
            || world.is_solid_support(bx, by - 1, bz)
        {
            return true;
        }
    }
    false
}

#[inline]
fn try_move_axis(
    world: &dyn VoxelWorld,
    x: f64,
    y: f64,
    z: f64,
    dx: f64,
    dz: f64,
    on_ground: bool,
    max_step: f64,
) -> (f64, f64, bool) {
    let tx = x + dx;
    let tz = z + dz;
    if !aabb_collides(world, tx, y, tz) {
        return (if dx != 0.0 { tx } else { tz }, y, false);
    }

    // Attempt vanilla auto-step up to `max_step`
    if on_ground {
        let mut best_step_y = f64::NAN;
        for sx in [-PLAYER_HALF_W, PLAYER_HALF_W] {
            for sz in [-PLAYER_HALF_W, PLAYER_HALF_W] {
                let bx = (tx + sx).floor() as i32;
                let bz = (tz + sz).floor() as i32;
                let base_by = y.floor() as i32;
                for oy in [0, 1] {
                    let s = world.standing_surface_y(bx, base_by + oy, bz);
                    if !s.is_nan() && s > y + 0.01 && s - y <= max_step + 0.02 {
                        if best_step_y.is_nan() || s > best_step_y {
                            best_step_y = s;
                        }
                    }
                }
            }
        }
        if !best_step_y.is_nan() && !aabb_collides(world, tx, best_step_y, tz) {
            return (if dx != 0.0 { tx } else { tz }, best_step_y, false);
        }
    }

    (if dx != 0.0 { x } else { z }, y, true)
}

#[inline]
fn aabb_collides(world: &dyn VoxelWorld, x: f64, y: f64, z: f64) -> bool {
    let min_bx = (x - PLAYER_HALF_W).floor() as i32;
    let max_bx = (x + PLAYER_HALF_W).floor() as i32;
    let min_bz = (z - PLAYER_HALF_W).floor() as i32;
    let max_bz = (z + PLAYER_HALF_W).floor() as i32;
    let min_by = (y + 0.02).floor() as i32;
    let max_by = (y + 1.78).floor() as i32;
    let feet_y = y + 0.02;
    let head_y = y + 1.78;

    for bx in min_bx..=max_bx {
        for bz in min_bz..=max_bz {
            for by in min_by..=max_by {
                let c = world.sample_cell(bx, by, bz);
                if world.is_bamboo(bx, by, bz) {
                    let (ox, oz) = world.bamboo_offset_xz(bx, by, bz);
                    let b_cx = bx as f64 + 0.5 + ox as f64;
                    let b_cz = bz as f64 + 0.5 + oz as f64;
                    if (x - b_cx).abs() < PLAYER_HALF_W + 0.14 && (z - b_cz).abs() < PLAYER_HALF_W + 0.14 {
                        return true;
                    }
                    continue;
                }
                let qh = c & 0xFF;
                if qh <= 1 {
                    continue;
                }
                let c_min = if (c & FLAG_TOP_HALF_ONLY) != 0 { by as f64 + 0.5 } else { by as f64 };
                let c_max = by as f64 + (qh as f64 / 128.0);
                if head_y > c_min + 0.01 && feet_y < c_max - 0.01 {
                    return true;
                }
            }
        }
    }
    false
}

#[inline]
fn ground_support_at(
    world: &dyn VoxelWorld,
    x: f64,
    cand_y: f64,
    z: f64,
    was_on_ground: bool,
    max_step: f64,
    prev_y: f64,
) -> Option<f64> {
    let min_bx = (x - 0.25).floor() as i32;
    let max_bx = (x + 0.25).floor() as i32;
    let min_bz = (z - 0.25).floor() as i32;
    let max_bz = (z + 0.25).floor() as i32;
    let snap_tol = if was_on_ground { max_step.min(0.45) + 0.05 } else { 0.12 };
    let mut highest = f64::NAN;

    for bx in min_bx..=max_bx {
        for bz in min_bz..=max_bz {
            let base_y = cand_y.floor() as i32;
            for by in (base_y - 1)..=(base_y + 1) {
                let s = world.standing_surface_y(bx, by, bz);
                if !s.is_nan()
                    && s >= cand_y - snap_tol
                    && s <= prev_y + 0.20
                    && (highest.is_nan() || s > highest)
                {
                    highest = s;
                }
            }
        }
    }
    if highest.is_nan() { None } else { Some(highest) }
}

#[inline]
fn ceiling_blocks_at(world: &dyn VoxelWorld, x: f64, head_top: f64, z: f64) -> bool {
    let by = head_top.floor() as i32;
    for sx in [-0.24_f64, 0.24_f64] {
        for sz in [-0.24_f64, 0.24_f64] {
            let bx = (x + sx).floor() as i32;
            let bz = (z + sz).floor() as i32;
            let c = world.sample_cell(bx, by, bz);
            if !cell_clears_head(c, by, head_top) {
                return true;
            }
        }
    }
    false
}

fn has_void_cliff_edge(local: &[RouteNode], world: &dyn VoxelWorld) -> bool {
    let check_n = local.len().min(6);
    for n in &local[..check_n] {
        let ny = n.surface_y.floor() as i32;
        for (ox, oz) in [(1, 0), (-1, 0), (0, 1), (0, -1)] {
            let ax = n.x + ox;
            let az = n.z + oz;
            let mut has_support = false;
            for dy in -1..=4 {
                let by = ny - dy;
                if world.is_standable(ax, by, az)
                    || world.is_water(ax, by, az)
                    || world.is_solid_support(ax, by - 1, az)
                {
                    has_support = true;
                    break;
                }
            }
            if !has_support {
                return true;
            }
        }
    }
    false
}

fn detect_narrow_corridor(local: &[RouteNode], world: &dyn VoxelWorld) -> bool {
    let check_n = local.len().min(10);
    for i in 0..check_n {
        let n = &local[i];
        if i > 0 && n.move_kind == MoveKind::Drop && (local[i - 1].surface_y - n.surface_y) > 1.8 {
            return true;
        }
        let ny = n.surface_y.floor() as i32;
        if world.is_ice(n.x, ny - 1, n.z) {
            return true;
        }
        for ox in -2..=2 {
            for oz in -2..=2 {
                if ox == 0 && oz == 0 {
                    continue;
                }
                let ax = n.x + ox;
                let az = n.z + oz;
                if world.is_hazard(ax, ny, az)
                    || world.is_hazard(ax, ny + 1, az)
                    || world.is_hazard(ax, ny - 1, az)
                    || world.is_fence_or_tall_barrier(ax, ny - 1, az)
                    || world.traversal_penalty(ax, ny, az) >= 4.0
                {
                    return true;
                }
                if ox.abs() + oz.abs() == 1
                    && (world.is_water(ax, ny, az)
                        || world.is_bamboo(ax, ny, az)
                        || (!world.is_solid_support(ax, ny - 1, az)
                            && !world.is_solid_support(ax, ny - 2, az)
                            && !world.is_solid_support(ax, ny - 3, az)))
                {
                    return true;
                }
            }
        }
    }
    false
}

fn project_onto_corridor(local: &[RouteNode], arc: &[f64], px: f64, pz: f64) -> (f64, f64) {
    if local.len() == 1 {
        let d = ((px - local[0].wx).powi(2) + (pz - local[0].wz).powi(2)).sqrt();
        return (0.0, d);
    }
    let mut best_d_sq = f64::MAX;
    let mut best_arc = 0.0_f64;
    for i in 0..(local.len() - 1) {
        let vx = local[i + 1].wx - local[i].wx;
        let vz = local[i + 1].wz - local[i].wz;
        let len_sq = vx * vx + vz * vz;
        let (t, d_sq) = if len_sq > 1e-6 {
            let t = (((px - local[i].wx) * vx + (pz - local[i].wz) * vz) / len_sq).clamp(0.0, 1.0);
            let qx = local[i].wx + vx * t;
            let qz = local[i].wz + vz * t;
            (t, (px - qx).powi(2) + (pz - qz).powi(2))
        } else {
            (0.0, (px - local[i].wx).powi(2) + (pz - local[i].wz).powi(2))
        };
        if d_sq < best_d_sq {
            best_d_sq = d_sq;
            best_arc = arc[i] + t * (arc[i + 1] - arc[i]);
        }
    }
    (best_arc, best_d_sq.sqrt())
}

fn sample_corridor(
    local: &[RouteNode],
    arc: &[f64],
    px: f64,
    pz: f64,
    look_ahead: f64,
) -> (f64, f64, f64) {
    let (cur_s, _) = project_onto_corridor(local, arc, px, pz);
    let tgt_s = (cur_s + look_ahead).min(arc[local.len() - 1]);
    if local.len() == 1 || tgt_s >= arc[local.len() - 1] {
        let last = local[local.len() - 1];
        return (last.wx, last.surface_y, last.wz);
    }
    for i in 0..(local.len() - 1) {
        if arc[i + 1] >= tgt_s {
            let seg = arc[i + 1] - arc[i];
            let t = if seg > 1e-6 { (tgt_s - arc[i]) / seg } else { 0.0 };
            return (
                local[i].wx + (local[i + 1].wx - local[i].wx) * t,
                local[i].surface_y + (local[i + 1].surface_y - local[i].surface_y) * t,
                local[i].wz + (local[i + 1].wz - local[i].wz) * t,
            );
        }
    }
    let last = local[local.len() - 1];
    (last.wx, last.surface_y, last.wz)
}
