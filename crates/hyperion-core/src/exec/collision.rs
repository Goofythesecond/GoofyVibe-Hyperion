//! Real-time collision awareness, bamboo-offset & shoulder feelers, stepped velocity raycast,
//! momentum-predicted drop guard (ground & ice), and sliding-window stuck / off-route detection.

use crate::math::smoothstep;
use crate::search::types::MoveKind;
use crate::voxel::VoxelWorld;

const WINDOW_SIZE: usize = 40;
const STUCK_WINDOW_TICKS: usize = 18;
const SLOW_STUCK_WINDOW_TICKS: usize = 36;
const STUCK_MIN_PROGRESS: f64 = 0.14;
const OFF_ROUTE_LIMIT: f64 = 4.5;
const VEL_LOOK_DISTS: [f64; 5] = [0.45, 0.90, 1.40, 1.95, 2.45];

#[derive(Clone, Debug, Default)]
pub struct CollisionAssessment {
    pub lateral_avoid_bias: f32,
    pub request_recovery_jump: bool,
    pub unplanned_drop_guard: bool,
    pub stuck: bool,
    pub off_route: bool,
    pub reason: String,
    pub canopy_blocked_above: bool,
    pub imminent_obstacle_on_velocity: bool,
    pub imminent_hazard_on_velocity: bool,
    pub vine_snag_escape: bool,
    pub escape_dir_x: f32,
    pub escape_dir_z: f32,
    pub corner_unwedge: bool,
    pub jump_landing_blocked: bool,
}

pub struct CollisionAwareness {
    hist_x: [f64; WINDOW_SIZE],
    hist_y: [f64; WINDOW_SIZE],
    hist_z: [f64; WINDOW_SIZE],
    hist_count: usize,
    hist_head: usize,
    accidental_vine_ticks: u32,
    recent_ladder_ticks: u32,
    horiz_snag_ticks: u32,
    fallen_below_ticks: u32,
    snag_anchor_x: f64,
    snag_anchor_z: f64,
    avoid_commit_sign: i32,
    avoid_commit_ticks: u32,
    best_goal_dist: f64,
    no_progress_ticks: u32,
    loop_anchor_x: f64,
    loop_anchor_z: f64,
    snag_loop_ticks: u32,
    best_cursor_index: usize,
    last_progress_y: f64,
}

impl Default for CollisionAwareness {
    fn default() -> Self {
        Self::new()
    }
}

impl CollisionAwareness {
    pub fn new() -> Self {
        Self {
            hist_x: [0.0; WINDOW_SIZE],
            hist_y: [0.0; WINDOW_SIZE],
            hist_z: [0.0; WINDOW_SIZE],
            hist_count: 0,
            hist_head: 0,
            accidental_vine_ticks: 0,
            recent_ladder_ticks: 0,
            horiz_snag_ticks: 0,
            fallen_below_ticks: 0,
            snag_anchor_x: 0.0,
            snag_anchor_z: 0.0,
            avoid_commit_sign: 0,
            avoid_commit_ticks: 0,
            best_goal_dist: f64::INFINITY,
            no_progress_ticks: 0,
            loop_anchor_x: 0.0,
            loop_anchor_z: 0.0,
            snag_loop_ticks: 0,
            best_cursor_index: 0,
            last_progress_y: f64::NAN,
        }
    }

    pub fn reset(&mut self) {
        self.hist_count = 0;
        self.hist_head = 0;
        self.accidental_vine_ticks = 0;
        self.recent_ladder_ticks = 0;
        self.horiz_snag_ticks = 0;
        self.fallen_below_ticks = 0;
        self.snag_anchor_x = 0.0;
        self.snag_anchor_z = 0.0;
        self.avoid_commit_sign = 0;
        self.avoid_commit_ticks = 0;
        self.best_goal_dist = f64::INFINITY;
        self.no_progress_ticks = 0;
        self.loop_anchor_x = 0.0;
        self.loop_anchor_z = 0.0;
        self.snag_loop_ticks = 0;
        self.best_cursor_index = 0;
        self.last_progress_y = f64::NAN;
    }

    #[allow(clippy::too_many_arguments)]
    pub fn assess(
        &mut self,
        px: f64,
        py: f64,
        pz: f64,
        vx: f64,
        vz: f64,
        on_ground: bool,
        horizontal_collision: bool,
        in_water: bool,
        active_kind: MoveKind,
        cursor_x: f64,
        cursor_y: f64,
        cursor_z: f64,
        cursor_index: usize,
        target_x: f64,
        target_y: f64,
        target_z: f64,
        dist_to_goal_xz: f64,
        special_transition_soon: bool,
        on_climbable: bool,
        max_jump_height: f32,
        max_step_height: f32,
        world: &dyn VoxelWorld,
    ) -> CollisionAssessment {
        // 1. Sliding window position history
        self.hist_x[self.hist_head] = px;
        self.hist_y[self.hist_head] = py;
        self.hist_z[self.hist_head] = pz;
        self.hist_head = (self.hist_head + 1) % WINDOW_SIZE;
        if self.hist_count < WINDOW_SIZE {
            self.hist_count += 1;
        }

        let to_tx = target_x - px;
        let to_tz = target_z - pz;
        let target_dist_sq = to_tx * to_tx + to_tz * to_tz;
        let target_dist = if target_dist_sq > 1e-8 { target_dist_sq.sqrt() } else { 0.0 };
        let cur_dx = cursor_x - px;
        let cur_dz = cursor_z - pz;
        let cur_dist_sq = cur_dx * cur_dx + cur_dz * cur_dz;
        let dir_x = if target_dist > 1e-4 { to_tx / target_dist } else { 0.0 };
        let dir_z = if target_dist > 1e-4 { to_tz / target_dist } else { 0.0 };
        let right_x = -dir_z;
        let right_z = dir_x;
        let left_x = dir_z;
        let left_z = -dir_x;

        let speed_sq = vx * vx + vz * vz;
        let speed = if speed_sq > 1e-6 { speed_sq.sqrt() } else { 0.0 };
        let foot_y = (py + 0.349).floor() as i32;
        let cur_x = px.floor() as i32;
        let cur_z = pz.floor() as i32;
        let max_step = max_step_height as f64;
        let in_slow = world.traversal_penalty(cur_x, foot_y, cur_z) >= 4.0
            || world.traversal_penalty(cur_x, foot_y + 1, cur_z) >= 4.0;
        let eff_speed_eps_sq = if in_slow { 0.015 * 0.015 } else { 0.08 * 0.08 };

        let mut out = CollisionAssessment::default();

        // Ladder grace tracking
        let in_ladder = world.is_ladder(cur_x, foot_y, cur_z) || world.is_ladder(cur_x, foot_y + 1, cur_z);
        if active_kind == MoveKind::Climb || in_ladder {
            self.recent_ladder_ticks = 10;
        } else if self.recent_ladder_ticks > 0 {
            self.recent_ladder_ticks -= 1;
        }

        // Accidental vine snag escape
        if active_kind != MoveKind::Climb
            && active_kind != MoveKind::Fly
            && !on_ground
            && !in_water
            && !in_ladder
            && self.recent_ladder_ticks == 0
        {
            if on_climbable || world.is_vine(cur_x, foot_y, cur_z) || world.is_vine(cur_x, foot_y + 1, cur_z) {
                self.accidental_vine_ticks += 1;
                if speed_sq < 0.03 * 0.03 || (self.accidental_vine_ticks >= 4 && horizontal_collision) {
                    out.vine_snag_escape = true;
                    let mut ex = 0.0;
                    let mut ez = 0.0;
                    if !world.is_passable(cur_x + 1, foot_y, cur_z) { ex -= 1.0; }
                    if !world.is_passable(cur_x - 1, foot_y, cur_z) { ex += 1.0; }
                    if !world.is_passable(cur_x, foot_y, cur_z + 1) { ez -= 1.0; }
                    if !world.is_passable(cur_x, foot_y, cur_z - 1) { ez += 1.0; }
                    if ex * ex + ez * ez < 1e-4 {
                        ex = to_tx;
                        ez = to_tz;
                    }
                    let l = (ex * ex + ez * ez).sqrt();
                    if l > 1e-4 {
                        out.escape_dir_x = (ex / l) as f32;
                        out.escape_dir_z = (ez / l) as f32;
                    }
                }
            } else {
                self.accidental_vine_ticks = 0;
            }
        } else {
            self.accidental_vine_ticks = 0;
        }

        // Horizontal snag counter + anti-W-S-W-S snag loop detector
        let snag_eligible = !in_water
            && (dist_to_goal_xz > 0.35 || (target_y - py).abs() > 0.55)
            && matches!(active_kind, MoveKind::Walk | MoveKind::Step | MoveKind::Jump);
        if snag_eligible && on_ground && horizontal_collision && speed_sq < eff_speed_eps_sq {
            let adx = px - self.snag_anchor_x;
            let adz = pz - self.snag_anchor_z;
            if self.horiz_snag_ticks == 0 || adx * adx + adz * adz > 0.25 * 0.25 {
                self.snag_anchor_x = px;
                self.snag_anchor_z = pz;
                self.horiz_snag_ticks = 1;
            } else {
                self.horiz_snag_ticks += 1;
            }
            if self.snag_loop_ticks == 0 || (px - self.loop_anchor_x).hypot(pz - self.loop_anchor_z) > 1.05 {
                self.loop_anchor_x = px;
                self.loop_anchor_z = pz;
                self.snag_loop_ticks = 1;
            } else {
                self.snag_loop_ticks += 1;
            }
        } else {
            self.horiz_snag_ticks = self.horiz_snag_ticks.saturating_sub(1);
            if self.snag_loop_ticks > 0 && (px - self.loop_anchor_x).hypot(pz - self.loop_anchor_z) > 1.15 {
                self.snag_loop_ticks = 0;
            }
        }
        if self.snag_loop_ticks >= 14 {
            out.stuck = true;
            out.reason = "Wall snag loop".to_string();
            return out;
        }

        let allow_step_up = target_y > py + max_step;
        let target_bx = target_x.floor() as i32;
        let target_bz = target_z.floor() as i32;
        let cursor_bx = cursor_x.floor() as i32;
        let cursor_bz = cursor_z.floor() as i32;

        // Recovery jump when rubbing a climbable ledge above max_step_height
        let jump_cap = (max_jump_height as f64).max(1.25);
        if horizontal_collision
            && on_ground
            && !(cursor_y < py - 0.35 && target_y < py - 0.35)
            && world.can_jump_from(cur_x, foot_y, cur_z)
            && matches!(active_kind, MoveKind::Walk | MoveKind::Step | MoveKind::Jump)
        {
            let apex_head_y = (py + 1.80).floor() as i32 + 1;
            if world.is_passable(cur_x, apex_head_y, cur_z) {
                let cur_d = cur_dist_sq.sqrt();
                let (cux, cuz) = if cur_d > 1e-4 { (cur_dx / cur_d, cur_dz / cur_d) } else { (0.0, 0.0) };
                let axis_x = if dir_x.abs() > 0.25 { dir_x.signum() } else { 0.0 };
                let axis_z = if dir_z.abs() > 0.25 { dir_z.signum() } else { 0.0 };
                let probe_dirs = [
                    (dir_x, dir_z),
                    (cux, cuz),
                    (axis_x, 0.0),
                    (0.0, axis_z),
                ];
                let intentional_high_jump = active_kind == MoveKind::Jump && target_y > py + 1.35;
                let max_up_check = if intentional_high_jump && max_jump_height > 1.55 {
                    (max_jump_height.ceil() as i32).min(5)
                } else {
                    1
                };
                let eff_rec_jump_cap = if intentional_high_jump { jump_cap + 0.10 } else { 1.25 };
                'rec_jump: for &(pdx, pdz) in &probe_dirs {
                    if pdx * pdx + pdz * pdz < 1e-4 {
                        continue;
                    }
                    for dist_p in [0.42_f64, 0.62] {
                        let ax = (px + pdx * dist_p).floor() as i32;
                        let az = (pz + pdz * dist_p).floor() as i32;
                        if ax == cur_x && az == cur_z {
                            continue;
                        }
                        for oy in 0..=max_up_check {
                            let up_s = world.standing_surface_y(ax, foot_y + oy, az);
                            if !up_s.is_nan()
                                && (up_s - py > max_step || (self.horiz_snag_ticks >= 2 && up_s - py > 0.50))
                                && up_s - py <= eff_rec_jump_cap
                            {
                                out.request_recovery_jump = true;
                                break 'rec_jump;
                            }
                        }
                    }
                }
            }
        }

        // Allow cornerUnwedge only when NOT trying to jump up a climbable Jump Boost ledge
        let climbing_ledge = active_kind == MoveKind::Jump && target_y > py + max_step;
        let allow_jump_unwedge = active_kind == MoveKind::Jump && !climbing_ledge && py >= target_y - 0.15 && self.horiz_snag_ticks >= 6;
        out.corner_unwedge = on_ground
            && !out.request_recovery_jump
            && !climbing_ledge
            && self.horiz_snag_ticks >= 4
            && (active_kind != MoveKind::Jump || allow_jump_unwedge);

        // 2. Shoulder & Proactive Tall-Obstacle / Bamboo / Cobweb Feelers
        if target_dist_sq > 0.35 * 0.35 && active_kind != MoveKind::Climb && !climbing_ledge {
            let grounded_or_water = on_ground || in_water || active_kind == MoveKind::Fly;
            if grounded_or_water && active_kind != MoveKind::Drop {
                let clx = (px + dir_x * 0.30 + left_x * 0.31).floor() as i32;
                let clz = (pz + dir_z * 0.30 + left_z * 0.31).floor() as i32;
                let crx = (px + dir_x * 0.30 + right_x * 0.31).floor() as i32;
                let crz = (pz + dir_z * 0.30 + right_z * 0.31).floor() as i32;
                if clx != crx || clz != crz {
                    let lb = !(clx == cur_x && clz == cur_z)
                        && !(clx == target_bx && clz == target_bz)
                        && is_shoulder_blocked(world, clx, foot_y, clz, py, max_step, jump_cap, allow_step_up);
                    let rb = !(crx == cur_x && crz == cur_z)
                        && !(crx == target_bx && crz == target_bz)
                        && is_shoulder_blocked(world, crx, foot_y, crz, py, max_step, jump_cap, allow_step_up);
                    let mag = if horizontal_collision || speed_sq < eff_speed_eps_sq { 0.35 } else { 0.22 };
                    if lb && !rb && (in_water || is_safe_escape(world, crx, foot_y, crz, active_kind)) {
                        out.lateral_avoid_bias = mag;
                    } else if rb && !lb && (in_water || is_safe_escape(world, clx, foot_y, clz, active_kind)) {
                        out.lateral_avoid_bias = -mag;
                    } else if on_ground && matches!(active_kind, MoveKind::Walk | MoveKind::Step) {
                        // Proactive 0.58m tall obstacle / bamboo / cobweb feeler
                        let flx = (px + dir_x * 0.55 + left_x * 0.58).floor() as i32;
                        let flz = (pz + dir_z * 0.55 + left_z * 0.58).floor() as i32;
                        let frx = (px + dir_x * 0.55 + right_x * 0.58).floor() as i32;
                        let frz = (pz + dir_z * 0.55 + right_z * 0.58).floor() as i32;
                        let fl_b = is_tall_obstacle_or_hazard(world, flx, foot_y, flz)
                            && !(flx == cur_x && flz == cur_z)
                            && !(flx == target_bx && flz == target_bz);
                        let fr_b = is_tall_obstacle_or_hazard(world, frx, foot_y, frz)
                            && !(frx == cur_x && frz == cur_z)
                            && !(frx == target_bx && frz == target_bz);
                        if fl_b && !fr_b {
                            out.lateral_avoid_bias = 0.22;
                        } else if fr_b && !fl_b {
                            out.lateral_avoid_bias = -0.22;
                        }
                    }
                }

                // 2b. Stepped-elevation predictive velocity raycast
                if active_kind != MoveKind::Jump && speed > 0.08 {
                    let speed_scale = (speed / 0.28).clamp(1.0, 2.4);
                    let max_cap = (2.45 * speed_scale).min((target_dist - 0.45).max(0.0));
                    let haz_cap = (2.45 * speed_scale).min((dist_to_goal_xz - 0.25).max(0.0));
                    let scan_cap = max_cap.max(haz_cap);
                    if scan_cap >= 0.25 {
                        let vdx = vx / speed;
                        let vdz = vz / speed;
                        let vrx = -vdz;
                        let vrz = vdx;
                        let vlx = vdz;
                        let vlz = -vdx;
                        let mut probe_py = py;
                        let mut probe_fy = foot_y;
                        for (pi, &raw_d) in VEL_LOOK_DISTS.iter().enumerate() {
                            let d = (if pi == 0 { raw_d } else { raw_d * speed_scale }).min(scan_cap);
                            if d < 0.20 {
                                continue;
                            }
                            let pbx = px + vdx * d;
                            let pbz = pz + vdz * d;
                            let pxi = pbx.floor() as i32;
                            let pzi = pbz.floor() as i32;
                            if (pxi == cur_x && pzi == cur_z)
                                || (pxi == target_bx && pzi == target_bz)
                                || (pxi == cursor_bx && pzi == cursor_bz)
                            {
                                continue;
                            }
                            let is_haz = world.is_hazard(pxi, probe_fy, pzi) || world.is_hazard(pxi, probe_fy + 1, pzi);
                            if is_haz
                                || (d <= max_cap
                                    && is_shoulder_blocked(world, pxi, probe_fy, pzi, probe_py, max_step, jump_cap, allow_step_up))
                            {
                                out.imminent_obstacle_on_velocity = true;
                                if is_haz {
                                    out.imminent_hazard_on_velocity = true;
                                }
                                let rx_c = (pxi as f64 + 0.5 + vrx).floor() as i32;
                                let rz_c = (pzi as f64 + 0.5 + vrz).floor() as i32;
                                let lx_c = (pxi as f64 + 0.5 + vlx).floor() as i32;
                                let lz_c = (pzi as f64 + 0.5 + vlz).floor() as i32;
                                let open_r = !is_shoulder_blocked(world, rx_c, probe_fy, rz_c, probe_py, max_step, jump_cap, allow_step_up)
                                    && is_safe_escape(world, rx_c, probe_fy, rz_c, active_kind);
                                let open_l = !is_shoulder_blocked(world, lx_c, probe_fy, lz_c, probe_py, max_step, jump_cap, allow_step_up)
                                    && is_safe_escape(world, lx_c, probe_fy, lz_c, active_kind);
                                let sign = if open_r && !open_l {
                                    1
                                } else if open_l && !open_r {
                                    -1
                                } else if open_r && open_l {
                                    if self.avoid_commit_ticks > 0 && self.avoid_commit_sign != 0 {
                                        self.avoid_commit_sign
                                    } else if to_tx * vrx + to_tz * vrz >= 0.0 {
                                        1
                                    } else {
                                        -1
                                    }
                                } else {
                                    0
                                };
                                if sign != 0 {
                                    let mag = (0.44 + 0.26 * (1.0 - smoothstep(0.45, 2.2 * speed_scale, d))) as f32;
                                    out.lateral_avoid_bias = if sign > 0 {
                                        out.lateral_avoid_bias.max(mag)
                                    } else {
                                        out.lateral_avoid_bias.min(-mag)
                                    };
                                    self.avoid_commit_sign = sign;
                                    self.avoid_commit_ticks = 8;
                                }
                                break;
                            } else if active_kind != MoveKind::Fly {
                                // Advance elevation smoothly across stairs/slopes & 1-block talisman steps!
                                for oy in [1, 0, -1] {
                                    let ns = world.standing_surface_y(pxi, probe_fy + oy, pzi);
                                    if !ns.is_nan() && (ns - probe_py).abs() <= max_step + 0.05 {
                                        probe_py = ns;
                                        probe_fy = (probe_py + 0.349).floor() as i32;
                                        break;
                                    }
                                }
                            }
                        }
                    }
                }

                // Overhead canopy check (never blocks intentional head-hitter flat sprinting!)
                let head_y = (py + 1.80).floor() as i32 + 1;
                if !world.is_passable(cur_x, head_y, cur_z) {
                    out.canopy_blocked_above = true;
                }
            }
        }
        if !out.imminent_obstacle_on_velocity && self.avoid_commit_ticks > 0 {
            self.avoid_commit_ticks -= 1;
            if self.avoid_commit_ticks == 0 {
                self.avoid_commit_sign = 0;
            }
        }
        if out.corner_unwedge && out.lateral_avoid_bias.abs() < 0.25 && target_dist_sq > 1e-4 {
            let lwx = (px + left_x * 0.75).floor() as i32;
            let lwz = (pz + left_z * 0.75).floor() as i32;
            let rwx = (px + right_x * 0.75).floor() as i32;
            let rwz = (pz + right_z * 0.75).floor() as i32;
            let open_l = !is_shoulder_blocked(world, lwx, foot_y, lwz, py, max_step, jump_cap, allow_step_up)
                && is_safe_escape(world, lwx, foot_y, lwz, active_kind);
            let open_r = !is_shoulder_blocked(world, rwx, foot_y, rwz, py, max_step, jump_cap, allow_step_up)
                && is_safe_escape(world, rwx, foot_y, rwz, active_kind);
            let sign = if open_r && !open_l {
                1
            } else if open_l && !open_r {
                -1
            } else if self.avoid_commit_sign != 0 {
                self.avoid_commit_sign
            } else {
                1
            };
            self.avoid_commit_sign = sign;
            self.avoid_commit_ticks = 8;
            out.lateral_avoid_bias = sign as f32 * 0.45;
        }

        // 2c. Full jump-arc clearance raycast along velocity heading (prevents tree-trunk bonks without false-blocking +1 hills)
        if on_ground && !in_water && matches!(active_kind, MoveKind::Walk | MoveKind::Step | MoveKind::Drop) {
            let (jx, jz) = if speed > 0.08 {
                (vx / speed, vz / speed)
            } else {
                (dir_x, dir_z)
            };
            if jx * jx + jz * jz > 0.25 {
                let (jrx, jrz) = (-jz, jx);
                'jump_arc: for d in [0.85_f64, 1.55, 2.25, 2.95, 3.65] {
                    for lat in [0.0_f64, -0.28, 0.28] {
                        let px_i = (px + jx * d + jrx * lat).floor() as i32;
                        let pz_i = (pz + jz * d + jrz * lat).floor() as i32;
                        if px_i == cur_x && pz_i == cur_z {
                            continue;
                        }
                        if world.is_hazard(px_i, foot_y, pz_i)
                            || world.is_bamboo(px_i, foot_y, pz_i)
                            || world.traversal_penalty(px_i, foot_y, pz_i) >= 2.0
                            || !world.is_passable(px_i, foot_y + 1, pz_i)
                        {
                            out.jump_landing_blocked = true;
                            break 'jump_arc;
                        }
                        let ch = world.collision_height(px_i, foot_y, pz_i);
                        let blocked = if d <= 1.0 {
                            ch > max_step || !world.is_passable(px_i, foot_y + 2, pz_i)
                        } else if d <= 3.1 {
                            !world.is_passable(px_i, foot_y + 2, pz_i)
                        } else {
                            ch > max_step && !world.is_passable(px_i, foot_y + 2, pz_i)
                        };
                        if blocked {
                            out.jump_landing_blocked = true;
                            break 'jump_arc;
                        }
                    }
                }
            }
        }

        // 3. Momentum-predicted unplanned drop guard (normal ground & packed/blue ice)
        if !special_transition_soon
            && on_ground
            && matches!(active_kind, MoveKind::Walk | MoveKind::Step)
            && !in_water
        {
            let (cdx, cdz) = if speed > 0.08 { (vx / speed, vz / speed) } else { (dir_x, dir_z) };
            let on_ice = world.is_ice(cur_x, foot_y - 1, cur_z);
            if target_y >= py - 1.15 && (cdx * cdx + cdz * cdz) > 0.25 {
                let max_look = if on_ice {
                    (speed * 6.8).clamp(1.10, 4.50)
                } else if speed > 0.24 {
                    (speed * 5.2).clamp(0.82, 3.65)
                } else {
                    0.78
                };
                let mut d = 0.78;
                while d <= max_look + 0.05 {
                    let probe_d = d.min(max_look);
                    let ax = (px + cdx * probe_d).floor() as i32;
                    let az = (pz + cdz * probe_d).floor() as i32;
                    let on_route = (ax == cursor_bx && az == cursor_bz) || (ax == target_bx && az == target_bz);
                    if !on_route && world.is_passable(ax, foot_y, az) && world.is_passable(ax, foot_y + 1, az) {
                        let mut has_footing = false;
                        for dy in -3..=1 {
                            if world.is_standable(ax, foot_y + dy, az)
                                || world.is_water(ax, foot_y + dy, az)
                                || world.is_solid_support(ax, foot_y + dy - 1, az)
                            {
                                has_footing = true;
                                break;
                            }
                        }
                        if !has_footing {
                            out.unplanned_drop_guard = true;
                            break;
                        }
                    } else if !world.is_passable(ax, foot_y, az) || !world.is_passable(ax, foot_y + 1, az) {
                        break;
                    }
                    if probe_d >= max_look {
                        break;
                    }
                    d += 0.68;
                }
            }
        }

        // 4. Sliding-window stuck, off-route & fallen-below-route detection
        let req_win = if in_slow || in_water || active_kind == MoveKind::Climb {
            SLOW_STUCK_WINDOW_TICKS
        } else {
            STUCK_WINDOW_TICKS
        };
        if self.hist_count >= req_win
            && (dist_to_goal_xz > 0.85 || (target_y - py).abs() > 0.55 || horizontal_collision)
        {
            let old_idx = (self.hist_head + WINDOW_SIZE - req_win) % WINDOW_SIZE;
            let moved_sq = (px - self.hist_x[old_idx]).powi(2)
                + (py - self.hist_y[old_idx]).powi(2)
                + (pz - self.hist_z[old_idx]).powi(2);
            if moved_sq < STUCK_MIN_PROGRESS * STUCK_MIN_PROGRESS {
                out.stuck = true;
                out.reason = "No movement progress".to_string();
                return out;
            }
        }

        let advanced_cursor = cursor_index > self.best_cursor_index;
        let changed_y = self.last_progress_y.is_nan() || (py - self.last_progress_y).abs() >= 0.85;
        if dist_to_goal_xz + 0.45 < self.best_goal_dist || advanced_cursor || changed_y {
            if dist_to_goal_xz < self.best_goal_dist {
                self.best_goal_dist = dist_to_goal_xz;
            }
            if cursor_index > self.best_cursor_index {
                self.best_cursor_index = cursor_index;
            }
            self.last_progress_y = py;
            self.no_progress_ticks = 0;
        } else if !in_slow
            && !in_water
            && active_kind != MoveKind::Climb
            && !(active_kind == MoveKind::Jump && target_y > py + 1.5)
            && (dist_to_goal_xz > 1.5 || (target_y - py).abs() > 0.55 || self.horiz_snag_ticks >= 4)
        {
            self.no_progress_ticks += 1;
            if self.no_progress_ticks >= 50 {
                out.stuck = true;
                out.reason = "Oscillation / no goal progress".to_string();
                return out;
            }
        } else if active_kind == MoveKind::Climb || in_water {
            self.no_progress_ticks = 0;
        }

        // Measure perpendicular distance to segment cursor -> target (so long smooth chords / big Jump Boost arcs never false-flag!)
        let seg_x = target_x - cursor_x;
        let seg_z = target_z - cursor_z;
        let seg_len_sq = seg_x * seg_x + seg_z * seg_z;
        let seg_dist_sq = if seg_len_sq > 1e-4 {
            let t = (((px - cursor_x) * seg_x + (pz - cursor_z) * seg_z) / seg_len_sq).clamp(0.0, 1.0);
            let qx = cursor_x + seg_x * t;
            let qz = cursor_z + seg_z * t;
            (px - qx).powi(2) + (pz - qz).powi(2)
        } else {
            cur_dist_sq.min(target_dist_sq)
        };
        let off_limit = OFF_ROUTE_LIMIT
            + if !on_ground { (max_jump_height as f64 - 1.25).max(0.0) * 1.6 } else { 0.0 }
            + (speed - 0.30).max(0.0) * 5.0
            + if in_water { 4.5 } else { 0.0 };
        let min_route_dist_sq = cur_dist_sq.min(target_dist_sq).min(seg_dist_sq);
        if min_route_dist_sq > off_limit * off_limit {
            out.stuck = true;
            out.off_route = true;
            out.reason = "Off-route drift".to_string();
            return out;
        }

        let ref_min_y = cursor_y.min(target_y);
        if on_ground && active_kind != MoveKind::Drop && py < ref_min_y - (jump_cap + 1.25) {
            self.fallen_below_ticks += 1;
            if self.fallen_below_ticks >= 4 {
                out.stuck = true;
                out.off_route = true;
                out.reason = "Fell below route".to_string();
                return out;
            }
        } else {
            self.fallen_below_ticks = 0;
        }

        out
    }
}

#[inline]
fn is_tall_obstacle_or_hazard(world: &dyn VoxelWorld, x: i32, fy: i32, z: i32) -> bool {
    !world.is_passable(x, fy + 1, z)
        || world.is_fence_or_tall_barrier(x, fy, z)
        || world.is_bamboo(x, fy, z)
        || world.is_hazard(x, fy, z)
        || world.traversal_penalty(x, fy, z) >= 4.0
        || world.traversal_penalty(x, fy + 1, z) >= 4.0
}

#[inline]
fn is_shoulder_blocked(
    world: &dyn VoxelWorld,
    x: i32,
    fy: i32,
    z: i32,
    py: f64,
    max_step: f64,
    max_jump: f64,
    allow_step_up: bool,
) -> bool {
    if world.is_hazard(x, fy, z)
        || world.is_hazard(x, fy + 1, z)
        || world.is_fence_or_tall_barrier(x, fy - 1, z)
        || world.is_bamboo(x, fy, z)
        || world.is_bamboo(x, fy + 1, z)
        || world.traversal_penalty(x, fy, z) >= 2.0
        || world.traversal_penalty(x, fy + 1, z) >= 2.0
        || !world.bamboo_corridor_width_ok(x, fy, z)
    {
        return true;
    }
    if allow_step_up {
        let max_up = (max_jump.ceil() as i32).clamp(1, 6);
        for up in 1..=max_up {
            let up_s = world.standing_surface_y(x, fy + up, z);
            if !up_s.is_nan() && up_s - py <= max_jump + 0.10 {
                return false;
            }
        }
    }
    if !world.is_passable(x, fy + 1, z) {
        return true;
    }
    let ch = world.collision_height(x, fy, z);
    ch > max_step
}

#[inline]
fn is_safe_escape(world: &dyn VoxelWorld, x: i32, fy: i32, z: i32, kind: MoveKind) -> bool {
    if kind == MoveKind::Fly || kind == MoveKind::Swim {
        return !world.is_hazard(x, fy, z);
    }
    if world.is_hazard(x, fy, z) || world.is_hazard(x, fy - 1, z) {
        return false;
    }
    for dy in -2..=1 {
        if world.is_standable(x, fy + dy, z) || world.is_solid_support(x, fy + dy - 1, z) {
            return true;
        }
    }
    false
}
