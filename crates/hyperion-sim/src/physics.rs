//! Minecraft 26.3 closed-loop player physics simulator (`run_simulation`).
//!
//! Accurately simulates:
//! - Ground friction (`0.546` normal, `0.8918` packed/blue ice) + exact `(0.6/slip)^3` ice accel
//! - Exact vanilla horizontal air acceleration (`0.02`, sprinting `0.026` — NOT inflated by move_speed_scale!)
//! - Head-hitter ceiling velocity clipping (`vy = 0` on ceiling collision while keeping sprint-jump boost!)
//! - True MC 1.13+ sprint-swimming (`is_swimming_pose`, 0.60m hitbox, 3D pitch thrust ~5.61 b/s!)
//! - `STEP_HEIGHT` auto-step (0.605 vanilla vs 1.0625 step talisman)
//! - Exact cobweb, snow layers 1–8, top-slab `minY`, shifted bamboo AABBs, ladders, scaffolding, fall damage!

use std::ops::Deref;
use std::time::Instant;

use hyperion_core::config::HyperionConfig;
use hyperion_core::exec::executor::{ExecState, HyperionExecutor, PlayerSnapshot};
use hyperion_core::exec::telemetry::{RunTelemetry, TelemetryTick};
use hyperion_core::math::{BlockPos3i, clamp_f32, jump_vy_for_height, lerp_f64, wrap_degrees_f32};
use hyperion_core::search::types::MoveKind;
use hyperion_core::voxel::{
    BITS_DIR_SHIFT, FLAG_BAMBOO, FLAG_BOTTOM_STAIR, FLAG_HAZARD, FLAG_LOADED, FLAG_NO_JUMP,
    FLAG_PENALTY_LOW, FLAG_SOFT_LAND, FLAG_TOP_HALF_ONLY, HEIGHT_MASK, HorizDir, INV_QUANTIZE,
    SlabWorld, VoxelWorld, cell_is_fence, cell_solid,
};

use crate::presets::MovementPreset;

enum SimWorldRef<'a> {
    Shared(&'a SlabWorld),
    Owned(SlabWorld),
}

impl<'a> SimWorldRef<'a> {
    #[inline]
    fn make_mut(&mut self) -> &mut SlabWorld {
        if let Self::Shared(w) = *self {
            *self = Self::Owned(w.clone());
        }
        match self {
            Self::Owned(w) => w,
            Self::Shared(_) => unreachable!(),
        }
    }
}

impl<'a> Deref for SimWorldRef<'a> {
    type Target = SlabWorld;

    #[inline]
    fn deref(&self) -> &SlabWorld {
        match self {
            Self::Shared(w) => w,
            Self::Owned(w) => w,
        }
    }
}

#[derive(Clone, Debug)]
pub enum SimPerturbation {
    Knockback {
        tick: u32,
        dvx: f64,
        dvy: f64,
        dvz: f64,
    },
    ForwardShove {
        tick: u32,
        along_blocks: f64,
        lateral_blocks: f64,
        dvy: f64,
    },
    LagSpikeGlide {
        start_tick: u32,
        duration_ticks: u32,
        drift_vx: f64,
        drift_vz: f64,
    },
    ManualInputHijack {
        start_tick: u32,
        duration_ticks: u32,
        force_left: bool,
        force_right: bool,
        force_jump: bool,
        yaw_kick_deg: f32,
    },
}

#[derive(Clone, Debug)]
pub struct SimConfig {
    pub name: String,
    pub preset: MovementPreset,
    pub start: BlockPos3i,
    pub goal: BlockPos3i,
    pub initial_yaw: f32,
    pub max_ticks: u32,
    pub cam_frames_per_tick: u32,
    pub sensitivity: f64,
    pub seed: u64,
    pub expect_water: bool,
    pub forbid_damage: bool,
    pub dynamic_wall_tick: Option<u32>,
    pub dynamic_wall_pos: Option<BlockPos3i>,
    pub record_telemetry: bool,
    pub forced_solver: Option<&'static str>,
    pub perturbations: Vec<SimPerturbation>,
}

#[derive(Clone, Debug, Default)]
pub struct SimMetrics {
    pub name: String,
    pub preset: String,
    pub solver_id: String,
    pub arrived: bool,
    pub outcome: String,
    pub reason: String,
    pub ticks: u32,
    pub solve_ms: f64,
    pub avg_tick_us: f64,
    pub avg_frame_us: f64,
    pub dist_start_to_goal: f64,
    pub final_dist_xz: f64,
    pub avg_speed_bps: f64,
    pub damage_taken: f64,
    pub min_y: f64,
    pub wall_bonk_ticks: u32,
    pub sneak_ticks: u32,
    pub ground_sneak_ticks: u32,
    pub sprint_pct: f64,
    pub strafe_pct: f64,
    pub mid_air_w_drops: u32,
    pub jump_count: u32,
    pub sprint_jump_count: u32,
    pub head_hitter_hops: u32,
    pub sprint_swim_ticks: u32,
    pub underwater_ticks: u32,
    pub min_air: i32,
    pub sj_interval_std: f64,
    pub max_yaw_step: f64,
    pub replans: u32,
    pub elastic_rejoins: u32,
    pub backtrack_ticks: u32,
    pub yaw_reversal_snaps: u32,
    pub cursor_skips_count: u32,
    pub max_single_skip: u32,
    pub turnaround_backpedal_ticks: u32,
    pub turnaround_pre_rotate_move_ticks: u32,
    pub anomalies: Vec<String>,
    pub telemetry: Option<RunTelemetry>,
}

pub fn run_simulation(
    world_in: &SlabWorld,
    sim: &SimConfig,
    hyperion_cfg: &HyperionConfig,
    neural_weights: Option<&[u8]>,
) -> SimMetrics {
    let mut world = SimWorldRef::Shared(world_in);
    let mut exec = HyperionExecutor::new(hyperion_cfg.clone(), sim.seed);
    if let Some(w_bytes) = neural_weights {
        let _ = exec.load_neural_gaze_weights(w_bytes);
    }

    let start_surf = world.standing_surface_y(sim.start.x, sim.start.y, sim.start.z);
    let init_y = if start_surf.is_nan() {
        sim.start.y as f64
    } else {
        start_surf
    };
    let in_water_init = world.is_water(sim.start.x, sim.start.y, sim.start.z);

    let mut snap = PlayerSnapshot {
        x: sim.start.x as f64 + 0.5,
        y: init_y,
        z: sim.start.z as f64 + 0.5,
        vx: 0.0,
        vy: 0.0,
        vz: 0.0,
        yaw: sim.initial_yaw,
        pitch: 10.5,
        on_ground: !in_water_init,
        horizontal_collision: false,
        in_water: in_water_init,
        under_water: world.is_water(sim.start.x, (init_y + 1.55).floor() as i32, sim.start.z),
        is_swimming_pose: false,
        flying: false,
        may_fly: false,
        sprinting: false,
        using_item: false,
        on_climbable: world.is_climbable(sim.start.x, sim.start.y, sim.start.z),
        food_level: 20,
        air_supply: 300,
        max_jump_height: sim.preset.max_jump_height(),
        move_speed_scale: sim.preset.move_speed_scale(),
        native_step_height: sim.preset.step_height(),
        can_breathe_underwater: sim.preset.can_breathe_underwater(),
        water_speed_scale: sim.preset.water_speed_scale(),
        safe_fall_distance: sim.preset.safe_fall_distance(),
    };

    let started = exec.start_to(&snap, sim.goal, &*world, sim.forced_solver);
    let (solver_id, solve_ms) = exec
        .active_plan
        .as_ref()
        .map_or(("none".to_string(), 0.0), |p| (p.solver_id.to_string(), p.solve_millis()));

    let mut metrics = SimMetrics {
        name: sim.name.clone(),
        preset: sim.preset.id().to_string(),
        solver_id,
        solve_ms,
        dist_start_to_goal: sim.start.dist_xz(sim.goal),
        min_y: snap.y,
        min_air: 300,
        ..Default::default()
    };

    if !started {
        metrics.outcome = "NO_PATH".to_string();
        metrics.anomalies.push("NO_PATH".to_string());
        return metrics;
    }

    let mut telemetry = if sim.record_telemetry {
        Some(RunTelemetry::begin(
            1,
            &sim.name,
            sim.preset.id(),
            exec.active_plan.as_ref().unwrap(),
            sim.goal,
            false,
        ))
    } else {
        None
    };

    let jump_launch_vy = jump_vy_for_height(snap.max_jump_height as f64);
    let step_h = hyperion_cfg.resolve_step_height(snap.native_step_height) as f64;
    let frame_dt = 0.05 / sim.cam_frames_per_tick.max(1) as f64;

    let mut prev_x = snap.x;
    let mut prev_y = snap.y;
    let mut prev_z = snap.z;
    let mut fall_dist = 0.0_f64;
    let mut total_dist_travelled = 0.0_f64;
    let mut sprint_ticks = 0u32;
    let mut strafe_ticks = 0u32;
    let mut last_sj_tick: Option<u32> = None;
    let mut sj_intervals: Vec<f64> = Vec::new();
    let mut total_tick_ns = 0u128;
    let mut total_frame_ns = 0u128;
    let mut total_frames = 0u64;
    let mut minor_h_collision = false;
    let mut last_valid_input = hyperion_core::exec::MovementInputState::NONE;
    let mut prev_cursor = exec.cursor_index;
    let mut prev_replans = exec.replans;
    let mut yaw_hist = [snap.yaw; 15];
    let mut yaw_snap_cd = 0u32;

    for t in 1..=sim.max_ticks {
        // Dynamic obstacle event injection (e.g. dynamic_wall_replan at tick 25!)
        if let (Some(dtick), Some(dpos)) = (sim.dynamic_wall_tick, sim.dynamic_wall_pos) {
            if t == dtick {
                let w_mut = world.make_mut();
                for oz in -2..=2 {
                    for oy in 0..=2 {
                        w_mut.set_cell(dpos.x, dpos.y + oy, dpos.z + oz, cell_solid());
                    }
                }
                exec.notify_block_changed(dpos, true);
            }
        }

        // Environment flags
        snap.in_water = is_body_in_water(&*world, snap.x, snap.y, snap.z, snap.is_swimming_pose);
        let eye_h = if snap.is_swimming_pose { 0.40 } else { 1.55 };
        snap.under_water = world.is_water(
            snap.x.floor() as i32,
            (snap.y + eye_h).floor() as i32,
            snap.z.floor() as i32,
        );
        snap.on_climbable = is_body_on_climbable(&*world, snap.x, snap.y, snap.z);
        if snap.under_water && !snap.can_breathe_underwater {
            metrics.underwater_ticks += 1;
            snap.air_supply = (snap.air_supply - 1).max(0);
        } else {
            snap.air_supply = (snap.air_supply + 4).min(300);
        }
        if snap.air_supply < metrics.min_air {
            metrics.min_air = snap.air_supply;
        }

        // 1. 20 Hz Executor Tick
        let exec_input_yaw = snap.yaw;
        let t_tick0 = Instant::now();
        let mut input = exec.tick(&snap, &*world);
        total_tick_ns += t_tick0.elapsed().as_nanos();

        if exec.replans == prev_replans && exec.cursor_index > prev_cursor + 1 {
            let delta = (exec.cursor_index - prev_cursor) as u32;
            metrics.cursor_skips_count += 1;
            metrics.max_single_skip = metrics.max_single_skip.max(delta);
        }
        prev_cursor = exec.cursor_index;
        prev_replans = exec.replans;

        if exec.state == ExecState::Arrived {
            metrics.arrived = true;
            metrics.outcome = "ARRIVED".to_string();
            metrics.ticks = t;
            break;
        }
        if matches!(exec.state, ExecState::Stuck | ExecState::Stopped) {
            metrics.outcome = if exec.state == ExecState::Stuck { "STUCK" } else { "STOPPED" }.to_string();
            metrics.reason = format!("{} @({:.1},{:.1},{:.1}) cur={}/{}", exec.last_collision().reason, snap.x, snap.y, snap.z, exec.cursor_index, exec.active_plan.as_ref().map_or(0, |p| p.nodes.len()));
            metrics.ticks = t;
            break;
        }

        // 1b. Adversarial Perturbation Injection (knocks player forward/sideways, injects lag/hijack)
        let mut in_perturbation_grace = false;
        let mut in_hijack = false;
        let mut lag_frozen = false;
        for pert in &sim.perturbations {
            match *pert {
                SimPerturbation::Knockback { tick, dvx, dvy, dvz } => {
                    if t == tick {
                        snap.vx += dvx;
                        snap.vy += dvy;
                        snap.vz += dvz;
                        if dvy > 0.05 {
                            snap.on_ground = false;
                        }
                    }
                    if t >= tick && t <= tick + 2 {
                        in_perturbation_grace = true;
                    }
                }
                SimPerturbation::ForwardShove { tick, along_blocks, lateral_blocks, dvy } => {
                    if t == tick {
                        let spd = (snap.vx * snap.vx + snap.vz * snap.vz).sqrt();
                        let (ux, uz) = if spd > 0.06 {
                            (snap.vx / spd, snap.vz / spd)
                        } else {
                            let r = (snap.yaw as f64).to_radians();
                            (-r.sin(), r.cos())
                        };
                        let (rx, rz) = (-uz, ux);
                        let sdx = ux * along_blocks + rx * lateral_blocks;
                        let sdz = uz * along_blocks + rz * lateral_blocks;
                        let try_y = if !collides_box(&*world, snap.x, snap.y + 0.12, snap.z, 1.80) {
                            snap.y + 0.12
                        } else {
                            snap.y
                        };
                        let (nx, nz, _, _) = slide_horizontal(&*world, snap.x, try_y, snap.z, sdx, sdz, 1.80);
                        if !collides_box(&*world, nx, try_y, nz, 1.80) {
                            snap.x = nx;
                            snap.z = nz;
                            if dvy <= 0.05 {
                                let surf = resolve_surface_under_box(&*world, nx, try_y + 1.0, nz, snap.y - 2.0);
                                if !surf.is_nan()
                                    && surf >= snap.y - 2.0
                                    && surf <= snap.y + 1.1
                                    && !collides_box(&*world, nx, surf, nz, 1.80)
                                {
                                    snap.y = surf;
                                    snap.on_ground = true;
                                }
                            } else {
                                snap.y = try_y;
                            }
                        }
                        if dvy > 0.05 {
                            snap.vy += dvy;
                            snap.on_ground = false;
                        }
                    }
                    if t >= tick && t <= tick + 2 {
                        in_perturbation_grace = true;
                    }
                }
                SimPerturbation::LagSpikeGlide { start_tick, duration_ticks, drift_vx, drift_vz } => {
                    if t >= start_tick && t < start_tick + duration_ticks {
                        lag_frozen = true;
                        in_perturbation_grace = true;
                        snap.vx += drift_vx;
                        snap.vz += drift_vz;
                    } else if t >= start_tick && t <= start_tick + duration_ticks + 2 {
                        in_perturbation_grace = true;
                    }
                }
                SimPerturbation::ManualInputHijack {
                    start_tick,
                    duration_ticks,
                    force_left,
                    force_right,
                    force_jump,
                    yaw_kick_deg,
                } => {
                    if t == start_tick {
                        snap.yaw = wrap_degrees_f32(snap.yaw + yaw_kick_deg);
                    }
                    if t >= start_tick && t < start_tick + duration_ticks {
                        in_perturbation_grace = true;
                        in_hijack = true;
                        input.left = force_left;
                        input.right = force_right;
                        if force_jump {
                            input.jump = true;
                        }
                    } else if t >= start_tick && t <= start_tick + duration_ticks + 2 {
                        in_perturbation_grace = true;
                        in_hijack = true;
                    }
                }
            }
        }
        if lag_frozen {
            input = last_valid_input;
        } else {
            last_valid_input = input;
        }

        // 2. Render-Rate Camera Frames (60 / 144 / 240 Hz)
        let mut last_aim = None;
        for f in 0..sim.cam_frames_per_tick.max(1) {
            let alpha = (f + 1) as f64 / sim.cam_frames_per_tick.max(1) as f64;
            let rx = lerp_f64(alpha, prev_x, snap.x);
            let ry = lerp_f64(alpha, prev_y, snap.y);
            let rz = lerp_f64(alpha, prev_z, snap.z);
            let tf0 = Instant::now();
            let aim = exec.step_camera(&snap, rx, ry, rz, frame_dt, sim.sensitivity, false, &*world);
            total_frame_ns += tf0.elapsed().as_nanos();
            total_frames += 1;

            let step_deg = aim.turn.applied_dyaw_deg.abs();
            if step_deg > metrics.max_yaw_step {
                metrics.max_yaw_step = step_deg;
            }
            snap.yaw = aim.yaw;
            snap.pitch = aim.pitch;
            last_aim = Some(aim);
        }

        yaw_snap_cd = yaw_snap_cd.saturating_sub(1);
        let h_idx = (t as usize) % 15;
        if t > 15 && !in_hijack && yaw_snap_cd == 0 {
            if wrap_degrees_f32(snap.yaw - yaw_hist[h_idx]).abs() >= 95.0 {
                metrics.yaw_reversal_snaps += 1;
                yaw_snap_cd = 15;
            }
        }
        yaw_hist[h_idx] = snap.yaw;

        // Metrics tracking
        if input.sneak {
            metrics.sneak_ticks += 1;
            let on_scaff = world.is_scaffolding(
                snap.x.floor() as i32,
                (snap.y + 0.1).floor() as i32,
                snap.z.floor() as i32,
            );
            if snap.on_ground && !snap.in_water && !snap.flying && !on_scaff {
                metrics.ground_sneak_ticks += 1;
            }
        }
        if input.left || input.right {
            strafe_ticks += 1;
        }

        let active_kind = exec.last_skip().map_or(MoveKind::Walk, |s| s.active_kind);
        let head_hitter_now = exec.last_skip().is_some_and(|s| s.head_hitter_runway);
        let dist_goal_xz = ((sim.goal.x as f64 + 0.5 - snap.x).powi(2)
            + (sim.goal.z as f64 + 0.5 - snap.z).powi(2))
        .sqrt();
        let airborne_now = !snap.on_ground && !snap.in_water && !matches!(active_kind, MoveKind::Climb | MoveKind::Fly);
        if airborne_now && !input.forward && dist_goal_xz > 1.8 && active_kind != MoveKind::Drop
            && !exec.last_skip().is_some_and(|s| s.tight_gap_landing)
        {
            metrics.mid_air_w_drops += 1;
        }
        if let Some(skip) = exec.last_skip() {
            let tdx = skip.target_x - snap.x;
            let tdz = skip.target_z - snap.z;
            if tdx * tdx + tdz * tdz > 0.35 * 0.35
                && snap.on_ground
                && !snap.on_climbable
                && !snap.horizontal_collision
                && active_kind != MoveKind::Climb
                && dist_goal_xz > 1.2
            {
                let desired_yaw = (-tdx).atan2(tdz).to_degrees() as f32;
                let rel_yaw_abs = wrap_degrees_f32(desired_yaw - exec_input_yaw).abs();
                if input.backward && rel_yaw_abs > 105.0 {
                    metrics.turnaround_backpedal_ticks += 1;
                }
                if (input.backward || input.left || input.right || input.forward)
                    && rel_yaw_abs > 92.0
                    && !in_perturbation_grace
                {
                    metrics.turnaround_pre_rotate_move_ticks += 1;
                }
            }
        }

        if let Some(ref mut tel) = telemetry {
            let aim = last_aim.unwrap_or_default();
            tel.push_tick(TelemetryTick {
                tick: t,
                x: snap.x,
                y: snap.y,
                z: snap.z,
                vx: snap.vx,
                vy: snap.vy,
                vz: snap.vz,
                yaw: snap.yaw,
                pitch: snap.pitch,
                target_yaw: aim.target_yaw,
                target_pitch: aim.target_pitch,
                yaw_vel: exec.last_yaw_velocity(),
                on_ground: snap.on_ground,
                in_water: snap.in_water,
                under_water: snap.under_water,
                is_swimming: snap.is_swimming_pose,
                sprinting: snap.sprinting,
                air_supply: snap.air_supply,
                cursor: exec.cursor_index,
                target: exec.target_index,
                kind: active_kind,
                keys_mask: input.key_mask(),
                head_hitter: head_hitter_now,
                note: exec.last_collision().reason.clone(),
            });
        }

        // 3. Exact Minecraft 26.3 Movement Physics Integration
        prev_x = snap.x;
        prev_y = snap.y;
        prev_z = snap.z;

        let fwd_imp = (if input.forward { 1.0_f64 } else { 0.0 }) - (if input.backward { 1.0 } else { 0.0 });
        let str_imp = (if input.left { 1.0_f64 } else { 0.0 }) - (if input.right { 1.0 } else { 0.0 });
        let norm = (fwd_imp * fwd_imp + str_imp * str_imp).sqrt();
        let norm_fwd = if norm > 1e-4 { fwd_imp / norm } else { 0.0 };
        let norm_str = if norm > 1e-4 { str_imp / norm } else { 0.0 };

        if input.sprint && norm_fwd >= 0.8 && (!snap.horizontal_collision || minor_h_collision) {
            snap.sprinting = true;
        } else if norm_fwd < 0.8 || (snap.horizontal_collision && !minor_h_collision) || !input.forward {
            snap.sprinting = false;
        }
        if snap.sprinting {
            sprint_ticks += 1;
        }

        // Minecraft 1.13+ horizontal sprint-swim pose update (`LivingEntity.updateSwimming`)
        if snap.sprinting && snap.under_water && snap.in_water {
            snap.is_swimming_pose = true;
        } else if !snap.in_water || !snap.sprinting {
            snap.is_swimming_pose = false;
        }
        if snap.is_swimming_pose {
            metrics.sprint_swim_ticks += 1;
        }

        let pre_ground = snap.on_ground;
        let on_scaff = world.is_scaffolding(
            snap.x.floor() as i32,
            (snap.y + 0.1).floor() as i32,
            snap.z.floor() as i32,
        );

        let yaw_rad = (snap.yaw as f64).to_radians();
        let pitch_rad = (snap.pitch as f64).to_radians();
        let sin_y = yaw_rad.sin();
        let cos_y = yaw_rad.cos();

        if snap.flying {
            if input.jump { snap.vy += 0.15; }
            if input.sneak { snap.vy -= 0.15; }
        } else if snap.in_water {
            if snap.is_swimming_pose {
                // True MC 1.13+ 3D pitch-guided sprint-swim propulsion (~5.61 b/s in open water!)
                let look_y = -pitch_rad.sin();
                let look_h = pitch_rad.cos();
                let swim_mult = snap.water_speed_scale as f64;
                let thrust = 0.028 * swim_mult;
                snap.vx += (-sin_y * look_h * norm_fwd + cos_y * norm_str) * thrust;
                snap.vz += (cos_y * look_h * norm_fwd + sin_y * norm_str) * thrust;
                let target_vy = look_y * 0.14;
                snap.vy += (target_vy - snap.vy) * 0.16;
                if input.jump {
                    snap.vy += 0.055;
                } else if input.sneak {
                    snap.vy -= 0.045;
                }
            } else {
                if input.jump {
                    if snap.horizontal_collision {
                        snap.vy = 0.30; // jumpOutOfLiquid shore hop
                    } else {
                        snap.vy = (snap.vy + 0.045).min(0.22); // smooth vanilla vertical swim ascent!
                    }
                } else if input.sneak {
                    snap.vy -= 0.04;
                } else {
                    snap.vy -= 0.02;
                }
                let accel = 0.025 * snap.water_speed_scale as f64;
                snap.vx += (-sin_y * norm_fwd + cos_y * norm_str) * accel;
                snap.vz += (cos_y * norm_fwd + sin_y * norm_str) * accel;
            }
        } else if on_scaff {
            if input.jump { snap.vy = 0.15; }
            else if input.sneak { snap.vy = -0.15; }
            else { snap.vy = snap.vy.max(-0.08); }
        } else if snap.on_climbable {
            if input.jump || snap.horizontal_collision { snap.vy = 0.20; }
            else if input.sneak { snap.vy = 0.0; }
            else { snap.vy = (snap.vy - 0.08).max(-0.15); }
        } else if snap.on_ground && input.jump {
            let below_c = world.sample_cell(
                snap.x.floor() as i32,
                (snap.y - 0.15).floor() as i32,
                snap.z.floor() as i32,
            );
            let honey_block = (below_c & (FLAG_PENALTY_LOW | FLAG_NO_JUMP)) == (FLAG_PENALTY_LOW | FLAG_NO_JUMP);
            snap.vy = if honey_block { jump_launch_vy * 0.5 } else { jump_launch_vy };
            metrics.jump_count += 1;
            if snap.sprinting {
                snap.vx += -sin_y * 0.20;
                snap.vz += cos_y * 0.20;
                if matches!(active_kind, MoveKind::Walk | MoveKind::Step) {
                    metrics.sprint_jump_count += 1;
                    if head_hitter_now {
                        metrics.head_hitter_hops += 1;
                    }
                    if let Some(prev_t) = last_sj_tick {
                        sj_intervals.push((t - prev_t) as f64);
                    }
                    last_sj_tick = Some(t);
                }
            }
            snap.on_ground = false;
        }

        // Ground / Air / Climb horizontal acceleration (BIT-EXACT: air accel is 0.02 / 0.026 independent of speedScale!)
        if !snap.in_water {
            let on_ice = pre_ground
                && world.is_ice(
                    snap.x.floor() as i32,
                    (snap.y - 0.3).floor() as i32,
                    snap.z.floor() as i32,
                );
            let slip = if on_ice { 0.98 } else { 0.60 };
            let ice_mult = if pre_ground { (0.60_f64 / slip).powi(3) } else { 1.0 };
            let accel = if snap.flying {
                0.05 * 2.15 * if snap.sprinting { 1.4 } else { 1.0 }
            } else if pre_ground {
                0.1 * 0.98 * ice_mult * snap.move_speed_scale as f64 * if snap.sprinting { 1.3 } else { 1.0 }
            } else {
                // Exact vanilla air accel (0.02 walk, 0.026 sprint) — independent of MOVEMENT_SPEED!
                if snap.sprinting { 0.026 } else { 0.020 }
            };
            snap.vx += (-sin_y * norm_fwd + cos_y * norm_str) * accel;
            snap.vz += (cos_y * norm_fwd + sin_y * norm_str) * accel;
        }

        // Cobweb / sweet berry slow drag
        let bx_c = snap.x.floor() as i32;
        let by_c = (snap.y + 0.1).floor() as i32;
        let bz_c = snap.z.floor() as i32;
        let box_pen = world
            .traversal_penalty(bx_c, by_c, bz_c)
            .max(world.traversal_penalty(bx_c, by_c + 1, bz_c));
        if box_pen >= 10.0 {
            snap.vx *= 0.25;
            snap.vz *= 0.25;
            snap.vy *= 0.05;
        } else if box_pen >= 5.0 {
            snap.vx *= 0.80;
            snap.vz *= 0.80;
        }

        let below_c = world.sample_cell(bx_c, (snap.y - 0.15).floor() as i32, bz_c);
        if pre_ground && (below_c & FLAG_PENALTY_LOW) != 0 {
            let is_honey = (below_c & FLAG_NO_JUMP) != 0;
            let is_soul_sand = (below_c & FLAG_SOFT_LAND) == 0 && (below_c & HEIGHT_MASK) <= 116;
            if is_honey || is_soul_sand {
                snap.vx *= 0.4;
                snap.vz *= 0.4;
            }
        }

        let body_h = if snap.is_swimming_pose { 0.60 } else { 1.80 };

        // Exact Mojang Entity.collide(): larger horizontal axis first + grounded slide vs stepped slide!
        let orig_vx = snap.vx;
        let orig_vz = snap.vz;
        let (gx, gz, g_hit_x, g_hit_z) = slide_horizontal(&*world, snap.x, snap.y, snap.z, orig_vx, orig_vz, body_h);
        let mut final_hit_x = g_hit_x;
        let mut final_hit_z = g_hit_z;

        if snap.on_ground && (g_hit_x || g_hit_z) {
            let mut up_lo = 0.0_f64;
            let mut up_hi = step_h;
            if !collides_box(&*world, snap.x, snap.y + step_h, snap.z, body_h) {
                up_lo = step_h;
            } else {
                for _ in 0..6 {
                    let mid = 0.5 * (up_lo + up_hi);
                    if !collides_box(&*world, snap.x, snap.y + mid, snap.z, body_h) {
                        up_lo = mid;
                    } else {
                        up_hi = mid;
                    }
                }
            }
            if up_lo > 0.05 {
                let (sx, sz, s_hit_x, s_hit_z) =
                    slide_horizontal(&*world, snap.x, snap.y + up_lo, snap.z, orig_vx, orig_vz, body_h);
                let stepped_surf = resolve_surface_under_box(&*world, sx, snap.y + up_lo, sz, snap.y);
                let step_dist_sq = (sx - snap.x).powi(2) + (sz - snap.z).powi(2);
                let ground_dist_sq = (gx - snap.x).powi(2) + (gz - snap.z).powi(2);
                if !stepped_surf.is_nan()
                    && stepped_surf <= snap.y + step_h + 1e-4
                    && !collides_box(&*world, sx, stepped_surf, sz, body_h)
                    && step_dist_sq > ground_dist_sq + 1e-6
                {
                    snap.x = sx;
                    snap.z = sz;
                    snap.y = stepped_surf;
                    final_hit_x = s_hit_x;
                    final_hit_z = s_hit_z;
                } else {
                    snap.x = gx;
                    snap.z = gz;
                }
            } else {
                snap.x = gx;
                snap.z = gz;
            }
        } else {
            snap.x = gx;
            snap.z = gz;
        }

        if final_hit_x { snap.vx = 0.0; }
        if final_hit_z { snap.vz = 0.0; }
        let blocked_h = final_hit_x || final_hit_z;
        let intended_h = orig_vx.hypot(orig_vz);
        let blocked_comp = (if final_hit_x { orig_vx } else { 0.0 })
            .hypot(if final_hit_z { orig_vz } else { 0.0 });
        minor_h_collision = blocked_h && intended_h > 1e-4 && (blocked_comp / intended_h) < 0.24;
        snap.horizontal_collision = blocked_h;

        // Vertical collision (ceiling head-hitter clip + ground landing + slime bounce + fall damage!)
        let next_y = snap.y + snap.vy;
        if snap.vy > 0.0 {
            if !collides_box(&*world, snap.x, next_y, snap.z, body_h) {
                snap.y = next_y;
                snap.on_ground = false;
            } else {
                // Exact head-hitter ceiling collision: binary-search flush to ceiling & clip vy = 0
                // while preserving 100% horizontal sprint-jump burst!
                let mut lo = 0.0;
                let mut hi = 1.0;
                for _ in 0..6 {
                    let mid = 0.5 * (lo + hi);
                    if !collides_box(&*world, snap.x, snap.y + snap.vy * mid, snap.z, body_h) {
                        lo = mid;
                    } else {
                        hi = mid;
                    }
                }
                snap.y += snap.vy * lo;
                snap.vy = 0.0;
                snap.on_ground = false;
            }
        } else {
            let land_surf = resolve_surface_under_box(&*world, snap.x, snap.y, snap.z, next_y);
            if !land_surf.is_nan() && next_y <= land_surf + 1e-4 {
                let land_below_c = world.sample_cell(
                    snap.x.floor() as i32,
                    (land_surf - 0.1).floor() as i32,
                    snap.z.floor() as i32,
                );
                if !snap.on_ground && fall_dist > snap.safe_fall_distance as f64 && !snap.in_water {
                    let soft = world.is_soft_landing(
                        snap.x.floor() as i32,
                        (land_surf - 0.1).floor() as i32,
                        snap.z.floor() as i32,
                    );
                    if !soft {
                        let dmg = (fall_dist - snap.safe_fall_distance as f64).ceil();
                        metrics.damage_taken += dmg;
                    }
                }
                let is_slime_bounce = !snap.on_ground
                    && fall_dist > 0.5
                    && !input.sneak
                    && (land_below_c & (FLAG_PENALTY_LOW | FLAG_SOFT_LAND | FLAG_NO_JUMP))
                        == (FLAG_PENALTY_LOW | FLAG_SOFT_LAND);
                let impact_vy = snap.vy;
                snap.y = land_surf;
                if is_slime_bounce {
                    snap.vy = (-impact_vy).min(0.85);
                    snap.on_ground = false;
                } else {
                    snap.vy = 0.0;
                    snap.on_ground = true;
                }
                fall_dist = 0.0;
            } else {
                let dy_fall = (snap.y - next_y).max(0.0);
                if !snap.in_water && !snap.on_climbable && !snap.flying {
                    fall_dist += dy_fall;
                } else {
                    fall_dist = 0.0;
                }
                snap.y = next_y;
                snap.on_ground = false;
            }
        }

        // Drag & Gravity
        if snap.flying {
            snap.vx *= 0.91;
            snap.vz *= 0.91;
            snap.vy *= 0.60;
        } else if snap.in_water {
            let w_drag = if snap.is_swimming_pose { 0.90 } else { 0.80 };
            snap.vx *= w_drag;
            snap.vz *= w_drag;
            snap.vy *= 0.80;
        } else {
            let sup_x = snap.x.floor() as i32;
            let sup_y = (snap.y - 0.3).floor() as i32;
            let sup_z = snap.z.floor() as i32;
            let on_ice = snap.on_ground && world.is_ice(sup_x, sup_y, sup_z);
            let sup_c = if snap.on_ground { world.sample_cell(sup_x, sup_y, sup_z) } else { 0 };
            let on_slime = snap.on_ground
                && (sup_c & (FLAG_PENALTY_LOW | FLAG_SOFT_LAND | FLAG_NO_JUMP))
                    == (FLAG_PENALTY_LOW | FLAG_SOFT_LAND);
            let h_drag = if snap.on_ground {
                if on_ice {
                    0.98 * 0.91
                } else if on_slime {
                    0.80 * 0.91
                } else {
                    0.60 * 0.91
                }
            } else {
                0.91
            };
            snap.vx *= h_drag;
            snap.vz *= h_drag;
            if !snap.on_ground && !snap.on_climbable && !on_scaff {
                snap.vy = (snap.vy - 0.08) * 0.98;
            }
        }

        if snap.vx.abs() < 0.003 { snap.vx = 0.0; }
        if snap.vz.abs() < 0.003 { snap.vz = 0.0; }
        if snap.vy.abs() < 0.003 && snap.on_ground { snap.vy = 0.0; }

        let step_dist = ((snap.x - prev_x).powi(2) + (snap.z - prev_z).powi(2)).sqrt();
        total_dist_travelled += step_dist;
        if !in_perturbation_grace && active_kind != MoveKind::Climb {
            let gdx = sim.goal.x as f64 + 0.5 - snap.x;
            let gdz = sim.goal.z as f64 + 0.5 - snap.z;
            let d_goal = (gdx * gdx + gdz * gdz).sqrt();
            let h_spd = (snap.vx * snap.vx + snap.vz * snap.vz).sqrt();
            if h_spd > 0.08 && d_goal > 2.0 {
                let dot = (snap.vx * gdx + snap.vz * gdz) / (h_spd * d_goal);
                if dot < -0.35 {
                    metrics.backtrack_ticks += 1;
                }
            }
        }
        if snap.y < metrics.min_y {
            metrics.min_y = snap.y;
        }
        if snap.y < -20.0 {
            metrics.outcome = "VOID".to_string();
            metrics.reason = format!(
                "Fell into void @({:.1},{:.1},{:.1}) cur={}/{}",
                snap.x,
                snap.y,
                snap.z,
                exec.cursor_index,
                exec.active_plan.as_ref().map_or(0, |p| p.nodes.len())
            );
            metrics.ticks = t;
            break;
        }
        let rising_jump_wall = !snap.on_ground && snap.vy > 0.08 && active_kind == MoveKind::Jump;
        if snap.horizontal_collision
            && (snap.vx * snap.vx + snap.vz * snap.vz).sqrt() < 0.045
            && !rising_jump_wall
            && !matches!(active_kind, MoveKind::Climb | MoveKind::Swim)
            && !snap.in_water
        {
            metrics.wall_bonk_ticks += 1;
        }

        // Hazard damage check (lava/cactus/powder snow)
        if world.is_hazard(snap.x.floor() as i32, (snap.y + 0.1).floor() as i32, snap.z.floor() as i32) {
            metrics.damage_taken += 2.0;
        }

        metrics.ticks = t;
    }

    if metrics.outcome.is_empty() {
        metrics.outcome = "TIMEOUT".to_string();
        metrics.reason = format!(
            "@({:.1},{:.1},{:.1}) cur={}/{}",
            snap.x,
            snap.y,
            snap.z,
            exec.cursor_index,
            exec.active_plan.as_ref().map_or(0, |p| p.nodes.len())
        );
    }

    metrics.final_dist_xz = ((sim.goal.x as f64 + 0.5 - snap.x).powi(2)
        + (sim.goal.z as f64 + 0.5 - snap.z).powi(2))
    .sqrt();
    let ticks_f = metrics.ticks.max(1) as f64;
    metrics.avg_speed_bps = total_dist_travelled / (ticks_f * 0.05);
    metrics.sprint_pct = (sprint_ticks as f64 / ticks_f) * 100.0;
    metrics.strafe_pct = (strafe_ticks as f64 / ticks_f) * 100.0;
    metrics.avg_tick_us = (total_tick_ns as f64 / ticks_f) / 1_000.0;
    metrics.avg_frame_us = if total_frames > 0 {
        (total_frame_ns as f64 / total_frames as f64) / 1_000.0
    } else {
        0.0
    };
    metrics.replans = exec.replans;
    metrics.elastic_rejoins = exec.elastic_rejoins;

    if sj_intervals.len() >= 2 {
        let mean = sj_intervals.iter().sum::<f64>() / sj_intervals.len() as f64;
        let var = sj_intervals.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / sj_intervals.len() as f64;
        metrics.sj_interval_std = var.sqrt();
    }

    // Anomaly evaluation matching SurvivalLab rules
    if !metrics.arrived {
        metrics.anomalies.push(format!("NOT_ARRIVED({})", metrics.outcome));
    }
    if sim.forbid_damage && metrics.damage_taken > 0.01 {
        metrics.anomalies.push(format!("DAMAGE({:.1})", metrics.damage_taken));
    } else if metrics.damage_taken > 5.01 {
        metrics.anomalies.push(format!("HEAVY_DAMAGE({:.1})", metrics.damage_taken));
    }
    if metrics.ground_sneak_ticks > 0 {
        metrics.anomalies.push(format!("GROUND_SNEAK({})", metrics.ground_sneak_ticks));
    }
    if metrics.wall_bonk_ticks >= 6 {
        metrics.anomalies.push(format!("WALL_BONKS({})", metrics.wall_bonk_ticks));
    }
    if metrics.strafe_pct >= 28.0 {
        metrics.anomalies.push(format!("HIGH_STRAFE({:.1}%)", metrics.strafe_pct));
    }
    if metrics.min_air < 120 {
        metrics.anomalies.push(format!("LOW_AIR({})", metrics.min_air));
    }

    if let Some(ref mut tel) = telemetry {
        tel.outcome = metrics.outcome.clone();
        tel.replans = metrics.replans;
        tel.elastic_rejoins = metrics.elastic_rejoins;
        tel.damage_taken = metrics.damage_taken;
    }
    metrics.telemetry = telemetry;
    metrics
}

/// Slides horizontally resolving the larger displacement axis first (matching Mojang `Entity.collide`).
fn slide_horizontal(
    world: &dyn VoxelWorld,
    x: f64,
    y: f64,
    z: f64,
    dx: f64,
    dz: f64,
    body_h: f64,
) -> (f64, f64, bool, bool) {
    let mut cx = x;
    let mut cz = z;
    let hit_x;
    let hit_z;

    let step_x = |cx_in: f64, cz_in: f64| -> (f64, bool) {
        if dx.abs() < 1e-12 {
            return (cx_in, false);
        }
        if !collides_box(world, cx_in + dx, y, cz_in, body_h) {
            return (cx_in + dx, false);
        }
        let mut lo = 0.0;
        let mut hi = 1.0;
        for _ in 0..6 {
            let mid = 0.5 * (lo + hi);
            if !collides_box(world, cx_in + dx * mid, y, cz_in, body_h) {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        (cx_in + dx * lo, true)
    };

    let step_z = |cx_in: f64, cz_in: f64| -> (f64, bool) {
        if dz.abs() < 1e-12 {
            return (cz_in, false);
        }
        if !collides_box(world, cx_in, y, cz_in + dz, body_h) {
            return (cz_in + dz, false);
        }
        let mut lo = 0.0;
        let mut hi = 1.0;
        for _ in 0..6 {
            let mid = 0.5 * (lo + hi);
            if !collides_box(world, cx_in, y, cz_in + dz * mid, body_h) {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        (cz_in + dz * lo, true)
    };

    if dx.abs() >= dz.abs() {
        (cx, hit_x) = step_x(cx, cz);
        (cz, hit_z) = step_z(cx, cz);
    } else {
        (cz, hit_z) = step_z(cx, cz);
        (cx, hit_x) = step_x(cx, cz);
    }
    (cx, cz, hit_x, hit_z)
}

#[inline]
fn fence_connects_to(world: &dyn VoxelWorld, bx: i32, by: i32, bz: i32) -> bool {
    let c = world.sample_cell(bx, by, bz);
    if (c & FLAG_LOADED) == 0 {
        return false;
    }
    cell_is_fence(c) || (c & HEIGHT_MASK) >= 128
}

/// Exact AABB collision check against packed voxel heights, `FLAG_TOP_HALF_ONLY`, fences, and bamboo stalks!
fn collides_box(world: &dyn VoxelWorld, px: f64, py: f64, pz: f64, body_h: f64) -> bool {
    const HALF_W: f64 = 0.299;
    let min_x = (px - HALF_W).floor() as i32;
    let max_x = (px + HALF_W).floor() as i32;
    let min_z = (pz - HALF_W).floor() as i32;
    let max_z = (pz + HALF_W).floor() as i32;
    let min_y = (py - 0.5).floor() as i32;
    let max_y = (py + body_h - 0.001).floor() as i32;

    for bx in min_x..=max_x {
        for bz in min_z..=max_z {
            for by in min_y..=max_y {
                let c = world.sample_cell(bx, by, bz);
                if (c & FLAG_LOADED) == 0 {
                    continue; // Unloaded space below/outside world is air, not an invisible solid wall
                }
                if (c & FLAG_HAZARD) != 0 && (c & HEIGHT_MASK) == 0 {
                    continue; // fluid lava / powder snow doesn't block movement box
                }
                let qh = c & HEIGHT_MASK;
                if qh <= 1 {
                    continue;
                }
                let box_min_y = by as f64 + if (c & FLAG_TOP_HALF_ONLY) != 0 { 0.5 } else { 0.0 };
                let box_max_y = by as f64 + qh as f64 * INV_QUANTIZE;
                if py + body_h <= box_min_y + 1e-4 || py >= box_max_y - 1e-4 {
                    continue;
                }
                if cell_is_fence(c) {
                    let fx0 = bx as f64 + if fence_connects_to(world, bx - 1, by, bz) { 0.0 } else { 0.375 };
                    let fx1 = bx as f64 + if fence_connects_to(world, bx + 1, by, bz) { 1.0 } else { 0.625 };
                    let fz0 = bz as f64 + if fence_connects_to(world, bx, by, bz - 1) { 0.0 } else { 0.375 };
                    let fz1 = bz as f64 + if fence_connects_to(world, bx, by, bz + 1) { 1.0 } else { 0.625 };
                    let hit_post = (px + HALF_W > bx as f64 + 0.375)
                        && (px - HALF_W < bx as f64 + 0.625)
                        && (pz + HALF_W > bz as f64 + 0.375)
                        && (pz - HALF_W < bz as f64 + 0.625);
                    let hit_arm_x = (px + HALF_W > fx0)
                        && (px - HALF_W < fx1)
                        && (pz + HALF_W > bz as f64 + 0.4375)
                        && (pz - HALF_W < bz as f64 + 0.5625);
                    let hit_arm_z = (px + HALF_W > bx as f64 + 0.4375)
                        && (px - HALF_W < bx as f64 + 0.5625)
                        && (pz + HALF_W > fz0)
                        && (pz - HALF_W < fz1);
                    if hit_post || hit_arm_x || hit_arm_z {
                        return true;
                    }
                    continue;
                }
                if (c & FLAG_BAMBOO) != 0 {
                    // Exact shifted bamboo stalk AABB (`0.1875` wide centered at `0.5 + offset`)
                    let (ox, oz) = world.bamboo_offset_xz(bx, by, bz);
                    let cx = bx as f64 + 0.5 + ox as f64;
                    let cz = bz as f64 + 0.5 + oz as f64;
                    if (px + HALF_W > cx - 0.09375)
                        && (px - HALF_W < cx + 0.09375)
                        && (pz + HALF_W > cz - 0.09375)
                        && (pz - HALF_W < cz + 0.09375)
                    {
                        return true;
                    }
                    continue;
                }
                if (c & FLAG_BOTTOM_STAIR) != 0 {
                    // Real Minecraft bottom stair has two boxes: lower half [0..0.5] full XZ,
                    // upper half [0.5..1.0] on the ascending half! Allows smooth 0.5 -> 1.0 step-up!
                    let lower_top = by as f64 + 0.5;
                    if py < lower_top - 1e-4 && py + body_h > by as f64 + 1e-4 {
                        return true;
                    }
                    if py + body_h > lower_top + 1e-4 && py < by as f64 + 1.0 - 1e-4 {
                        let dir = HorizDir::from_ord(c >> BITS_DIR_SHIFT);
                        let (ux0, ux1, uz0, uz1) = match dir {
                            HorizDir::East => (bx as f64 + 0.5, bx as f64 + 1.0, bz as f64, bz as f64 + 1.0),
                            HorizDir::West => (bx as f64, bx as f64 + 0.5, bz as f64, bz as f64 + 1.0),
                            HorizDir::South => (bx as f64, bx as f64 + 1.0, bz as f64 + 0.5, bz as f64 + 1.0),
                            HorizDir::North => (bx as f64, bx as f64 + 1.0, bz as f64, bz as f64 + 0.5),
                        };
                        if px + HALF_W > ux0 && px - HALF_W < ux1 && pz + HALF_W > uz0 && pz - HALF_W < uz1 {
                            return true;
                        }
                    }
                    continue;
                }
                return true;
            }
        }
    }
    false
}

/// Resolves highest solid supporting surface beneath the player's `0.6x0.6` footprint between `min_y..=max_y`.
fn resolve_surface_under_box(world: &dyn VoxelWorld, px: f64, max_y: f64, pz: f64, min_y: f64) -> f64 {
    const HALF_W: f64 = 0.299;
    let min_x = (px - HALF_W).floor() as i32;
    let max_x = (px + HALF_W).floor() as i32;
    let min_z = (pz - HALF_W).floor() as i32;
    let max_z = (pz + HALF_W).floor() as i32;
    let y_lo = (min_y - 1.5).floor() as i32;
    let y_hi = max_y.floor() as i32;

    let mut best = f64::NAN;
    for bx in min_x..=max_x {
        for bz in min_z..=max_z {
            for by in y_lo..=y_hi {
                let c = world.sample_cell(bx, by, bz);
                if (c & FLAG_LOADED) == 0 || (c & FLAG_BAMBOO) != 0 {
                    continue;
                }
                let qh = c & HEIGHT_MASK;
                if qh <= 1 {
                    if world.is_scaffolding(bx, by, bz) {
                        let top = (by + 1) as f64;
                        if top <= max_y + 0.02 && top >= min_y - 0.5 && (best.is_nan() || top > best) {
                            best = top;
                        }
                    }
                    continue;
                }
                if (c & FLAG_BOTTOM_STAIR) != 0 {
                    let dir = HorizDir::from_ord(c >> BITS_DIR_SHIFT);
                    let (ux0, ux1, uz0, uz1) = match dir {
                        HorizDir::East => (bx as f64 + 0.5, bx as f64 + 1.0, bz as f64, bz as f64 + 1.0),
                        HorizDir::West => (bx as f64, bx as f64 + 0.5, bz as f64, bz as f64 + 1.0),
                        HorizDir::South => (bx as f64, bx as f64 + 1.0, bz as f64 + 0.5, bz as f64 + 1.0),
                        HorizDir::North => (bx as f64, bx as f64 + 1.0, bz as f64, bz as f64 + 0.5),
                    };
                    let on_upper = px + HALF_W > ux0 && px - HALF_W < ux1 && pz + HALF_W > uz0 && pz - HALF_W < uz1;
                    let top = by as f64 + if on_upper { 1.0 } else { 0.5 };
                    if top <= max_y + 0.02 && top >= min_y - 0.5 && (best.is_nan() || top > best) {
                        best = top;
                    }
                    continue;
                }
                let top = by as f64 + qh as f64 * INV_QUANTIZE;
                if top <= max_y + 0.02 && top >= min_y - 0.5 && (best.is_nan() || top > best) {
                    best = top;
                }
            }
        }
    }
    best
}

fn is_body_in_water(world: &dyn VoxelWorld, px: f64, py: f64, pz: f64, swimming_pose: bool) -> bool {
    let bx = px.floor() as i32;
    let bz = pz.floor() as i32;
    let y0 = (py + 0.1).floor() as i32;
    let y1 = (py + if swimming_pose { 0.45 } else { 1.2 }).floor() as i32;
    world.is_water(bx, y0, bz) || world.is_water(bx, y1, bz)
}

fn is_body_on_climbable(world: &dyn VoxelWorld, px: f64, py: f64, pz: f64) -> bool {
    let bx = px.floor() as i32;
    let bz = pz.floor() as i32;
    let y0 = (py + 0.1).floor() as i32;
    world.is_climbable(bx, y0, bz) || world.is_climbable(bx, y0 + 1, bz)
}

#[allow(dead_code)]
fn clamp_pitch(p: f32) -> f32 {
    clamp_f32(p, -90.0, 90.0)
}
