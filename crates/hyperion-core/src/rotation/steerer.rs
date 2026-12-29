//! Humanized camera & gaze steering engine (`HumanLookSteerer`):
//! - Plan-time `[0.25, 0.50, 0.25]` XZ + Y spline smoothing (pinning gap jumps & climbs)
//! - Salvucci-Gray two-point focal blend + Land & Lee inside-curve tangent-point shift
//! - Jump-bob-immune ground reference pitch + true 1.13+ sprint-swim diving pitch control!
//! - 20 Hz `NeuralGazePolicy` macro human gaze blending -> 60–240+ Hz frame-rate-invariant
//!   jerk-limited C2 tracking + OU SDN noise + 8–12 Hz wrist tremor + bit-exact vanilla GCD!

use crate::math::{SplitMix64, clamp_f32, clamp_f64, smoothstep, wrap_degrees_f32, wrap_degrees_f64};
use crate::rotation::gcd::{GcdAccumulator, QuantizedTurn};
use crate::rotation::neural_gaze::{GAZE_INPUT_DIM, GazeMacroIntent, NeuralGazePolicy};
use crate::rotation::neuromotor::{MotorNoiseState, SessionHandProfile};
use crate::search::types::{MoveKind, RouteNode};

const DEADZONE_ENTER_DEG: f64 = 0.35;
const DEADZONE_EXIT_DEG: f64 = 1.05;
const DEADZONE_ENTER_VEL: f64 = 3.5;

#[repr(C)]
#[derive(Copy, Clone, Debug, Default)]
pub struct AimStepResult {
    pub yaw: f32,
    pub pitch: f32,
    pub target_yaw: f32,
    pub target_pitch: f32,
    pub turn: QuantizedTurn,
    pub yaw_vel_deg_per_sec: f32,
}

#[derive(Clone, Debug)]
pub struct LookContext {
    pub rx: f64,
    pub ry: f64,
    pub rz: f64,
    pub vx: f64,
    pub vy: f64,
    pub vz: f64,
    pub on_ground: bool,
    pub in_water: bool,
    pub under_water: bool,
    pub is_sprint_swimming: bool,
    pub head_hitter_active: bool,
    pub cursor_index: usize,
    pub active_kind: MoveKind,
    pub gap_jump: bool,
    pub gap_target_x: f64,
    pub gap_landing_y: f64,
    pub gap_target_z: f64,
    pub active_target_x: f64,
    pub active_target_y: f64,
    pub active_target_z: f64,
    pub lateral_avoid_bias: f32,
    pub current_yaw: f32,
    pub current_pitch: f32,
    pub ladder_wall_dx: i32,
    pub ladder_wall_dz: i32,
    pub dist_to_goal_xz: f64,
    pub neural_gaze_blend: f32,
    pub look_dist_scale: f32,
    pub pitch_slope_gain: f32,
    pub dt_sec: f64,
    pub mpc_active: bool,
    pub mpc_steer_yaw: f32,
    pub mpc_urgency: f32,
    pub goal_x: f64,
    pub goal_z: f64,
}

pub struct HumanLookSteerer {
    // Smoothed polyline state
    sx: Vec<f64>,
    sy: Vec<f64>,
    sz: Vec<f64>,
    arc_len: Vec<f64>,

    // Continuous gaze tracking state
    smoothed_look_dist: f64,
    prev_sp: f64,
    sp_init: bool,
    smoothed_theta_ahead: f64,
    smoothed_avoid_bias: f32,
    smoothed_target_yaw: f32,
    target_yaw_init: bool,
    ref_ground_y: f64,
    ref_ground_init: bool,
    smoothed_raw_pitch: f32,
    pitch_filter_init: bool,
    last_valid_target_yaw: f32,
    yaw_init: bool,
    recommended_urgency: f32,

    // 20 Hz Neural Gaze accumulator
    neural_policy: NeuralGazePolicy,
    neural_accum_sec: f64,
    prev_20hz_yaw: f32,
    prev_20hz_pitch: f32,
    has_prev_20hz: bool,
    last_neural_intent: GazeMacroIntent,

    // 60–240+ Hz Neuromotor kinematics + GCD state
    hand: SessionHandProfile,
    rng: SplitMix64,
    sdn_noise: MotorNoiseState,
    gcd: GcdAccumulator,
    ou_tempo_state: f64,
    tempo_scale: f64,
    yaw_settled: bool,
    pitch_settled: bool,
    yaw_vel: f64,
    yaw_acc: f64,
    pitch_vel: f64,
    pitch_acc: f64,
    settle_bias: f64,
    settle_rolled: bool,
    last_turn_sign: i32,
    rest_pitch_deg: f32,
    scan_yaw_ou: f64,
    scan_pitch_ou: f64,
    glance_cooldown_sec: f64,
    glance_elapsed_sec: f64,
    glance_duration_sec: f64,
    glance_yaw_deg: f32,
    glance_pitch_deg: f32,

    pub target_yaw: f32,
    pub target_pitch: f32,
}

impl Default for HumanLookSteerer {
    fn default() -> Self {
        Self::new(1)
    }
}

impl HumanLookSteerer {
    pub fn new(seed: u64) -> Self {
        let mut rng = SplitMix64::new(seed);
        let rest_pitch_deg = 4.5 + rng.next_f32() * 4.0;
        Self {
            sx: Vec::new(),
            sy: Vec::new(),
            sz: Vec::new(),
            arc_len: Vec::new(),
            smoothed_look_dist: 5.5,
            prev_sp: 0.0,
            sp_init: false,
            smoothed_theta_ahead: 0.0,
            smoothed_avoid_bias: 0.0,
            smoothed_target_yaw: 0.0,
            target_yaw_init: false,
            ref_ground_y: 0.0,
            ref_ground_init: false,
            smoothed_raw_pitch: rest_pitch_deg,
            pitch_filter_init: false,
            last_valid_target_yaw: 0.0,
            yaw_init: false,
            recommended_urgency: 1.0,
            neural_policy: NeuralGazePolicy::new_unloaded(),
            neural_accum_sec: 0.0,
            prev_20hz_yaw: 0.0,
            prev_20hz_pitch: 0.0,
            has_prev_20hz: false,
            last_neural_intent: GazeMacroIntent::NEUTRAL,
            hand: SessionHandProfile::from_seed(seed ^ 0x51A7_BEEF),
            rng,
            sdn_noise: MotorNoiseState::new(0.050),
            gcd: GcdAccumulator::new(),
            ou_tempo_state: 0.0,
            tempo_scale: 1.0,
            yaw_settled: true,
            pitch_settled: true,
            yaw_vel: 0.0,
            yaw_acc: 0.0,
            pitch_vel: 0.0,
            pitch_acc: 0.0,
            settle_bias: 0.0,
            settle_rolled: false,
            last_turn_sign: 0,
            rest_pitch_deg,
            scan_yaw_ou: 0.0,
            scan_pitch_ou: 0.0,
            glance_cooldown_sec: 2.2 + rng.next_f64() * 2.0,
            glance_elapsed_sec: 0.0,
            glance_duration_sec: 0.0,
            glance_yaw_deg: 0.0,
            glance_pitch_deg: 0.0,
            target_yaw: 0.0,
            target_pitch: rest_pitch_deg,
        }
    }

    pub fn enable_embedded_neural_weights(&mut self) {
        self.neural_policy = NeuralGazePolicy::new_embedded();
    }

    pub fn load_neural_weights(&mut self, bytes: &[u8]) -> Result<(), &'static str> {
        self.neural_policy.load_bytes(bytes)
    }

    pub fn has_neural_weights(&self) -> bool {
        self.neural_policy.is_loaded()
    }

    pub fn reset(&mut self, seed: u64) {
        let saved_policy = self.neural_policy.clone();
        *self = Self::new(seed);
        self.neural_policy = saved_policy;
        self.neural_policy.reset_state();
    }

    pub fn set_path(&mut self, nodes: &[RouteNode]) {
        self.build_smoothed_polyline(nodes);
        self.sp_init = false;
        self.ref_ground_init = false;
        self.pitch_filter_init = false;
        self.yaw_init = false;
        self.target_yaw_init = false;
        self.settle_bias = 0.0;
        self.settle_rolled = false;
        self.neural_policy.reset_state();
    }

    pub fn repath_soft(&mut self, nodes: &[RouteNode]) {
        self.build_smoothed_polyline(nodes);
        self.sp_init = false;
        self.settle_bias = 0.0;
        self.settle_rolled = false;
        self.yaw_settled = false;
        self.pitch_settled = false;
    }

    #[inline(always)]
    pub fn recommended_urgency(&self) -> f32 {
        self.recommended_urgency
    }

    #[inline(always)]
    pub fn yaw_velocity(&self) -> f32 {
        self.yaw_vel as f32
    }

    fn build_smoothed_polyline(&mut self, nodes: &[RouteNode]) {
        let n = nodes.len();
        self.sx.clear();
        self.sy.clear();
        self.sz.clear();
        self.arc_len.clear();
        if n == 0 {
            return;
        }
        let mut px = Vec::with_capacity(n);
        let mut py = Vec::with_capacity(n);
        let mut pz = Vec::with_capacity(n);
        let mut orig_x = Vec::with_capacity(n);
        let mut orig_z = Vec::with_capacity(n);
        let mut hard_pin = vec![false; n];
        let mut soft_pin = vec![false; n];

        for (i, node) in nodes.iter().enumerate() {
            px.push(node.wx);
            py.push(node.surface_y);
            pz.push(node.wz);
            orig_x.push(node.wx);
            orig_z.push(node.wz);
            match node.move_kind {
                MoveKind::Climb => {
                    hard_pin[i] = true;
                    if i > 0 { hard_pin[i - 1] = true; }
                }
                MoveKind::Jump => {
                    let is_gap = i > 0 && ((node.x - nodes[i - 1].x).abs() > 1 || (node.z - nodes[i - 1].z).abs() > 1);
                    if is_gap {
                        hard_pin[i] = true;
                        hard_pin[i - 1] = true;
                    } else {
                        soft_pin[i] = true;
                        if i > 0 { soft_pin[i - 1] = true; }
                    }
                }
                MoveKind::Drop => {
                    soft_pin[i] = true;
                    if i > 0 { soft_pin[i - 1] = true; }
                }
                _ => {}
            }
        }

        // 4 passes of bounded [0.25, 0.50, 0.25] XZ smoothing (<= 0.24m deviation)
        if n >= 3 {
            let mut nx = vec![0.0; n];
            let mut nz = vec![0.0; n];
            for _ in 0..4 {
                nx[0] = px[0];
                nz[0] = pz[0];
                nx[n - 1] = px[n - 1];
                nz[n - 1] = pz[n - 1];
                for i in 1..(n - 1) {
                    let side = if hard_pin[i] { 0.0 } else if soft_pin[i] { 0.12 } else { 0.25 };
                    let mid = 1.0 - 2.0 * side;
                    let mut cx = px[i - 1] * side + px[i] * mid + px[i + 1] * side;
                    let mut cz = pz[i - 1] * side + pz[i] * mid + pz[i + 1] * side;
                    let dx = cx - orig_x[i];
                    let dz = cz - orig_z[i];
                    let d_sq = dx * dx + dz * dz;
                    if d_sq > 0.24 * 0.24 {
                        let sc = 0.24 / d_sq.sqrt();
                        cx = orig_x[i] + dx * sc;
                        cz = orig_z[i] + dz * sc;
                    }
                    nx[i] = cx;
                    nz[i] = cz;
                }
                px.copy_from_slice(&nx);
                pz.copy_from_slice(&nz);
            }

            // 3 passes of Y smoothing for smooth ramp pitch
            let mut ny = vec![0.0; n];
            for _ in 0..3 {
                ny[0] = py[0];
                ny[n - 1] = py[n - 1];
                for i in 1..(n - 1) {
                    let side = if hard_pin[i] { 0.0 } else if soft_pin[i] { 0.18 } else { 0.25 };
                    let mid = 1.0 - 2.0 * side;
                    ny[i] = py[i - 1] * side + py[i] * mid + py[i + 1] * side;
                }
                py.copy_from_slice(&ny);
            }
        }

        let mut arc = Vec::with_capacity(n);
        arc.push(0.0);
        for i in 1..n {
            let xz = ((px[i] - px[i - 1]).powi(2) + (pz[i] - pz[i - 1]).powi(2)).sqrt();
            let dy = if xz < 1e-6 { (py[i] - py[i - 1]).abs() * 0.55 } else { 0.0 };
            arc.push(arc[i - 1] + xz + dy);
        }

        self.sx = px;
        self.sy = py;
        self.sz = pz;
        self.arc_len = arc;
    }

    pub fn update_look_target(&mut self, ctx: &LookContext) {
        let n = self.sx.len();
        if n == 0 {
            self.target_yaw = ctx.current_yaw;
            self.target_pitch = 2.5;
            return;
        }
        let dt = ctx.dt_sec.clamp(0.001, 0.05);
        if !self.yaw_init {
            self.last_valid_target_yaw = ctx.current_yaw;
            self.yaw_init = true;
        }

        // 1. Monotonic arc-length projection onto smoothed spline near cursor
        let (sp, y_path) = if n == 1 {
            (0.0, self.sy[0])
        } else {
            let seg_lo = ctx.cursor_index.saturating_sub(1).min(n - 2);
            let seg_hi = (ctx.cursor_index + 6).min(n - 2);
            if self.sp_init && self.prev_sp < self.arc_len[seg_lo] {
                self.prev_sp = self.arc_len[seg_lo];
            }
            let mut best_seg = seg_lo;
            let mut best_t = 0.0;
            let mut best_score = f64::MAX;
            for i in seg_lo..=seg_hi {
                let vx = self.sx[i + 1] - self.sx[i];
                let vz = self.sz[i + 1] - self.sz[i];
                let denom = vx * vx + vz * vz;
                let (t, d_sq) = if denom > 1e-6 {
                    let t = (((ctx.rx - self.sx[i]) * vx + (ctx.rz - self.sz[i]) * vz) / denom).clamp(0.0, 1.0);
                    let qx = self.sx[i] + vx * t;
                    let qz = self.sz[i] + vz * t;
                    (t, (ctx.rx - qx).powi(2) + (ctx.rz - qz).powi(2))
                } else {
                    (0.0, (ctx.rx - self.sx[i]).powi(2) + (ctx.rz - self.sz[i]).powi(2))
                };
                let cand_sp = self.arc_len[i] + t * (self.arc_len[i + 1] - self.arc_len[i]);
                let mut score = d_sq;
                if self.sp_init {
                    if cand_sp < self.prev_sp - 0.15 {
                        let back = (self.prev_sp - 0.15) - cand_sp;
                        score += 0.12 * back * back;
                    } else {
                        let fwd = cand_sp - self.prev_sp;
                        score += 0.04 * fwd * fwd;
                    }
                }
                if score < best_score {
                    best_score = score;
                    best_seg = i;
                    best_t = t;
                }
            }
            (
                self.arc_len[best_seg] + best_t * (self.arc_len[best_seg + 1] - self.arc_len[best_seg]),
                self.sy[best_seg] + best_t * (self.sy[best_seg + 1] - self.sy[best_seg]),
            )
        };
        self.prev_sp = sp;
        self.sp_init = true;

        // 2. Corner anticipation tangents (+0.6m, +2.4m, +5.0m, +9.0m)
        let t0 = self.sample_tangent(sp + 0.6);
        let t1 = self.sample_tangent(sp + 2.4);
        let t2 = self.sample_tangent(sp + 5.0);
        let t3 = self.sample_tangent(sp + 9.0);
        let signed_ang_1 = signed_angle_deg(t0, t1);
        let signed_ang_2 = signed_angle_deg(t0, t2);
        let signed_ang_3 = signed_angle_deg(t0, t3);
        let raw_theta = signed_ang_1.abs().max(0.85 * signed_ang_2.abs());
        self.smoothed_theta_ahead += (raw_theta - self.smoothed_theta_ahead) * (1.0 - (-dt / 0.10).exp());
        let c_near = clamp_f64(self.smoothed_theta_ahead / 90.0, 0.0, 1.0);

        // Smooth lateral avoidance bias
        let raw_bias = match ctx.active_kind {
            MoveKind::Walk | MoveKind::Step | MoveKind::Drop => ctx.lateral_avoid_bias,
            MoveKind::Jump => ctx.lateral_avoid_bias * 0.35,
            _ => 0.0,
        };
        self.smoothed_avoid_bias += (raw_bias - self.smoothed_avoid_bias) * (1.0 - (-dt / 0.12).exp()) as f32;

        let base_look = match ctx.active_kind {
            MoveKind::Climb => 2.0,
            MoveKind::Drop => 5.5,
            MoveKind::Jump => if ctx.gap_jump { 3.2 } else { 4.8 },
            MoveKind::Swim => 5.5,
            MoveKind::Fly => 8.5,
            _ => 6.4 * ctx.look_dist_scale as f64,
        };
        let look_raw = (base_look - (base_look - 3.0).max(0.0) * 0.50 * smoothstep(0.15, 0.85, c_near)).max(2.4);
        self.smoothed_look_dist += (look_raw - self.smoothed_look_dist) * (1.0 - (-dt / 0.18).exp());

        // 3. Salvucci-Gray two-point focal blend + inside-curve tangent shift
        let p_near = self.sample_polyline(sp + 0.55 * self.smoothed_look_dist);
        let p_mid = self.sample_polyline(sp + self.smoothed_look_dist);
        let p_far = self.sample_polyline(sp + 1.45 * self.smoothed_look_dist);
        let w_far = 0.25 * (1.0 - smoothstep(110.0, 155.0, signed_ang_2.abs()));
        let w_near = 0.20;
        let w_mid = 0.80 - w_far;
        let mut fx = w_near * p_near.0 + w_mid * p_mid.0 + w_far * p_far.0;
        let mut fy = w_near * p_near.1 + w_mid * p_mid.1 + w_far * p_far.1;
        let mut fz = w_near * p_near.2 + w_mid * p_mid.2 + w_far * p_far.2;

        if ctx.gap_jump {
            // Only blend gap landing target when it is still AHEAD of us (never spin camera backward mid-air!)
            let gdx = ctx.gap_target_x - ctx.rx;
            let gdz = ctx.gap_target_z - ctx.rz;
            if gdx * t0.0 + gdz * t0.1 > 0.35 {
                let mix = 0.68;
                fx = fx * (1.0 - mix) + ctx.gap_target_x * mix;
                fy = fy * (1.0 - mix) + ctx.gap_landing_y * mix;
                fz = fz * (1.0 - mix) + ctx.gap_target_z * mix;
            }
        } else if ctx.active_kind == MoveKind::Climb && (ctx.ladder_wall_dx != 0 || ctx.ladder_wall_dz != 0) && ctx.gap_landing_y > ctx.ry + 0.20 {
            fx = ctx.rx + ctx.ladder_wall_dx as f64 * 2.0;
            fz = ctx.rz + ctx.ladder_wall_dz as f64 * 2.0;
            fy = fy.max(ctx.gap_landing_y + 1.0);
        }

        let dx = fx - ctx.rx;
        let dz = fz - ctx.rz;
        let horiz = (dx * dx + dz * dz).sqrt();
        let mut raw_yaw = if horiz >= 0.35 {
            let y = (-dx).atan2(dz).to_degrees() as f32;
            self.last_valid_target_yaw = y;
            y
        } else {
            self.last_valid_target_yaw
        };
        if ctx.mpc_active && !ctx.gap_jump && ctx.active_kind != MoveKind::Climb {
            let diff = wrap_degrees_f32(ctx.mpc_steer_yaw - raw_yaw);
            let mix = 0.78 + 0.22 * smoothstep(14.0, 42.0, diff.abs() as f64) as f32;
            raw_yaw = wrap_degrees_f32(raw_yaw + diff * mix);
        } else {
            raw_yaw = wrap_degrees_f32(raw_yaw + self.smoothed_avoid_bias * 22.0);
        }

        // 4. Jump-bob-immune refGroundY + True Sprint-Swim Pitch
        if !self.ref_ground_init {
            self.ref_ground_y = if ctx.on_ground || ctx.in_water || matches!(ctx.active_kind, MoveKind::Climb | MoveKind::Fly) {
                ctx.ry
            } else {
                y_path
            };
            self.ref_ground_init = true;
        } else {
            let (goal_ref, tau_g) = if matches!(ctx.active_kind, MoveKind::Climb | MoveKind::Fly) {
                (ctx.ry, 0.18)
            } else if ctx.in_water || ctx.active_kind == MoveKind::Swim {
                (if ctx.under_water { ctx.ry } else { y_path }, 0.35)
            } else if ctx.on_ground || ctx.ry < self.ref_ground_y - 0.35 {
                (ctx.ry, 0.14)
            } else {
                (y_path, 0.35)
            };
            self.ref_ground_y += (goal_ref - self.ref_ground_y) * (1.0 - (-dt / tau_g).exp());
        }

        let terrain_dy = fy - self.ref_ground_y;
        let safe_horiz = horiz.max(match ctx.active_kind {
            MoveKind::Climb | MoveKind::Fly => 0.60,
            MoveKind::Walk | MoveKind::Step => 4.00,
            _ => 2.60,
        });
        let slope_pitch = -terrain_dy.atan2(safe_horiz).to_degrees() as f32;

        let raw_pitch = match ctx.active_kind {
            MoveKind::Climb => clamp_f32((-26.0 * (terrain_dy / 1.4).tanh()) as f32, -32.0, 32.0),
            MoveKind::Jump if ctx.gap_jump => clamp_f32(6.5 + 0.52 * slope_pitch, -18.0, 24.0),
            MoveKind::Drop => clamp_f32(3.5 + 0.38 * slope_pitch, -12.0, 20.0),
            MoveKind::Swim => {
                if ctx.is_sprint_swimming {
                    // Natural horizontal sprint-swim gaze: slightly tilted down (+6..+12 deg) when diving
                    // to engage horizontal swim pose, then level/slope-following underwater!
                    let dive_bias = if !ctx.under_water { 11.0 } else { 2.5 };
                    clamp_f32(dive_bias + 0.65 * slope_pitch, -38.0, 38.0)
                } else {
                    clamp_f32(-1.5 + 0.40 * slope_pitch, -18.0, 14.0)
                }
            }
            MoveKind::Fly => clamp_f32(0.75 * slope_pitch, -55.0, 55.0),
            _ => {
                // Natural slight downward terrain gaze bias (~5–9 deg resting terrain focus)
                let rest = self.rest_pitch_deg + 1.8 * smoothstep(0.10, 0.75, c_near) as f32;
                clamp_f32(rest + ctx.pitch_slope_gain * slope_pitch, -16.0, 26.0)
            }
        };

        // 5. Step 20 Hz Neural Gaze Policy
        self.neural_accum_sec += dt;
        if self.neural_accum_sec >= 0.05 {
            self.neural_accum_sec -= 0.05;
            if self.neural_policy.is_loaded() && ctx.neural_gaze_blend > 0.01 {
                let d_yaw_20 = if self.has_prev_20hz {
                    wrap_degrees_f32(ctx.current_yaw - self.prev_20hz_yaw)
                } else {
                    0.0
                };
                let d_pitch_20 = if self.has_prev_20hz {
                    ctx.current_pitch - self.prev_20hz_pitch
                } else {
                    0.0
                };
                let speed_xz = (ctx.vx * ctx.vx + ctx.vz * ctx.vz).sqrt() as f32;
                let yaw_err_norm = wrap_degrees_f32(raw_yaw - ctx.current_yaw) / 90.0;
                let feats: [f32; GAZE_INPUT_DIM] = [
                    yaw_err_norm.clamp(-2.0, 2.0),
                    (signed_ang_1 / 90.0) as f32,
                    (signed_ang_2 / 90.0) as f32,
                    (signed_ang_3 / 90.0) as f32,
                    (terrain_dy / 4.0).clamp(-2.0, 2.0) as f32,
                    (slope_pitch / 45.0).clamp(-1.5, 1.5),
                    (speed_xz / 0.50).clamp(0.0, 3.0),
                    (ctx.vy as f32 / 0.50).clamp(-2.0, 2.0),
                    if ctx.on_ground { 1.0 } else { 0.0 },
                    if ctx.in_water { 1.0 } else { 0.0 },
                    if ctx.is_sprint_swimming { 1.0 } else { 0.0 },
                    if ctx.gap_jump { 1.0 } else { 0.0 },
                    if ctx.head_hitter_active { 1.0 } else { 0.0 },
                    if ctx.active_kind == MoveKind::Climb { 1.0 } else { 0.0 },
                    if ctx.active_kind == MoveKind::Drop { 1.0 } else { 0.0 },
                    (d_yaw_20 / 30.0).clamp(-2.0, 2.0),
                    (d_pitch_20 / 20.0).clamp(-2.0, 2.0),
                    (ctx.current_pitch / 45.0).clamp(-2.0, 2.0),
                    (self.yaw_vel as f32 / 240.0).clamp(-2.5, 2.5),
                    (self.pitch_vel as f32 / 120.0).clamp(-2.5, 2.5),
                    (ctx.dist_to_goal_xz.min(30.0) / 30.0) as f32,
                    ctx.lateral_avoid_bias,
                    self.hand.handedness_sign as f32,
                    (self.tempo_scale as f32 - 1.0) * 5.0,
                ];
                self.last_neural_intent = self.neural_policy.step_20hz(&feats);
            } else {
                self.last_neural_intent = GazeMacroIntent::NEUTRAL;
            }
            self.prev_20hz_yaw = ctx.current_yaw;
            self.prev_20hz_pitch = ctx.current_pitch;
            self.has_prev_20hz = true;
        }

        // Gentle bounded Ornstein-Uhlenbeck peripheral terrain scan + living curiosity glances on calm open runs
        let speed_xz = (ctx.vx * ctx.vx + ctx.vz * ctx.vz).sqrt();
        let calm_scan = matches!(ctx.active_kind, MoveKind::Walk | MoveKind::Step)
            && !ctx.gap_jump
            && !ctx.head_hitter_active
            && ctx.dist_to_goal_xz > 3.5;
        let phi = (-dt / 0.60).exp();
        if calm_scan {
            let diff_sd = (1.0 - phi * phi).sqrt();
            self.scan_yaw_ou = (self.scan_yaw_ou * phi + 1.85 * diff_sd * self.rng.next_gaussian()).clamp(-4.2, 4.2);
            self.scan_pitch_ou = (self.scan_pitch_ou * phi + 1.95 * diff_sd * self.rng.next_gaussian()).clamp(-4.5, 4.5);
        } else {
            self.scan_yaw_ou *= phi * phi;
            self.scan_pitch_ou *= phi * phi;
        }

        let glance_safe = calm_scan
            && speed_xz > 0.14
            && self.smoothed_theta_ahead < 28.0
            && ctx.dist_to_goal_xz > 6.5
            && ctx.lateral_avoid_bias.abs() < 0.10;
        let mut glance_dy = 0.0_f32;
        let mut glance_dp = 0.0_f32;
        if glance_safe {
            if self.glance_duration_sec > 0.0 {
                self.glance_elapsed_sec += dt;
                let u = self.glance_elapsed_sec / self.glance_duration_sec;
                if u >= 1.0 {
                    self.glance_duration_sec = 0.0;
                    self.glance_cooldown_sec = 2.8 + self.rng.next_f64() * 2.6;
                } else {
                    let env = (std::f64::consts::PI * u).sin() as f32;
                    glance_dy = self.glance_yaw_deg * env;
                    glance_dp = self.glance_pitch_deg * env;
                }
            } else {
                self.glance_cooldown_sec -= dt;
                if self.glance_cooldown_sec <= 0.0 {
                    self.glance_duration_sec = 0.40 + self.rng.next_f64() * 0.35;
                    self.glance_elapsed_sec = 0.0;
                    let gdx = ctx.goal_x - ctx.rx;
                    let gdz = ctx.goal_z - ctx.rz;
                    let goal_yaw = if gdx * gdx + gdz * gdz > 1.0 {
                        (-gdx).atan2(gdz).to_degrees() as f32
                    } else {
                        raw_yaw
                    };
                    let landmark_diff = wrap_degrees_f32(goal_yaw - raw_yaw);
                    let sign = if landmark_diff.abs() > 8.0 && self.rng.next_f64() < 0.65 {
                        landmark_diff.signum()
                    } else if self.rng.next_f64() < 0.5 {
                        1.0
                    } else {
                        -1.0
                    };
                    self.glance_yaw_deg = sign * (5.0 + self.rng.next_f32() * 6.0);
                    self.glance_pitch_deg = -3.5 + self.rng.next_f32() * 5.5;
                }
            }
        } else {
            self.glance_duration_sec = 0.0;
            self.glance_cooldown_sec = self.glance_cooldown_sec.max(1.2);
        }

        // Blend neural macro human gaze intent cleanly (scaled by distance/safety so parkour/climb stays exact)
        let safe_blend = if ctx.gap_jump || ctx.active_kind == MoveKind::Climb || ctx.dist_to_goal_xz < 2.2 {
            ctx.neural_gaze_blend * 0.25
        } else {
            ctx.neural_gaze_blend
        };
        let blended_yaw = wrap_degrees_f32(
            raw_yaw + self.last_neural_intent.yaw_lead_offset_deg * safe_blend + self.scan_yaw_ou as f32 + glance_dy,
        );
        let blended_pitch = clamp_f32(
            raw_pitch + self.last_neural_intent.pitch_offset_deg * safe_blend + self.scan_pitch_ou as f32 + glance_dp,
            -75.0,
            75.0,
        );

        if !self.target_yaw_init {
            self.smoothed_target_yaw = blended_yaw;
            self.target_yaw_init = true;
        } else {
            let jump = wrap_degrees_f32(blended_yaw - self.smoothed_target_yaw);
            let big_turn = (speed_xz < 0.14 && jump.abs() > 68.0)
                || (speed_xz > 0.42 && jump.abs() > 65.0)
                || ctx.mpc_urgency > 1.75;
            let max_slew = if big_turn { 420.0 } else { 265.0 };
            let tau_yaw = if big_turn { 0.055 } else { 0.092 };
            let step = (jump * (1.0 - (-dt / tau_yaw).exp()) as f32).clamp(-max_slew * dt as f32, max_slew * dt as f32);
            self.smoothed_target_yaw = wrap_degrees_f32(self.smoothed_target_yaw + step);
        }

        if !self.pitch_filter_init {
            self.smoothed_raw_pitch = blended_pitch;
            self.pitch_filter_init = true;
        } else {
            let tau_p = if ctx.gap_jump || ctx.active_kind == MoveKind::Climb || ctx.is_sprint_swimming {
                0.14
            } else {
                0.26
            };
            self.smoothed_raw_pitch += (blended_pitch - self.smoothed_raw_pitch) * (1.0 - (-dt / tau_p).exp()) as f32;
        }

        let yaw_err = wrap_degrees_f32(self.smoothed_target_yaw - ctx.current_yaw).abs();
        let mut raw_urg = (0.95
            + 0.50 * smoothstep(25.0, 85.0, self.smoothed_theta_ahead)
            + if ctx.gap_jump { 0.55 } else { 0.0 }
            + if ctx.active_kind == MoveKind::Jump && !ctx.gap_jump { 0.30 } else { 0.0 }
            + if ctx.active_kind == MoveKind::Climb { 0.25 } else { 0.0 }) as f32;
        raw_urg *= 1.0 + (self.last_neural_intent.urgency_mult - 1.0) * safe_blend;
        let turnaround_urg = (0.95 + 1.10 * smoothstep(45.0, 145.0, yaw_err as f64)) as f32;
        raw_urg = raw_urg.max(turnaround_urg);
        if ctx.mpc_active {
            raw_urg = raw_urg.max(ctx.mpc_urgency);
        }
        if speed_xz > 0.30 && (self.smoothed_theta_ahead >= 45.0 || yaw_err > 40.0) {
            raw_urg = raw_urg.max(clamp_f32(1.32 + (speed_xz as f32 - 0.28) * 2.4, 1.35, 2.25));
        } else if ctx.dist_to_goal_xz < 3.5 && yaw_err > 36.0 {
            raw_urg = raw_urg.max(2.05);
        }
        let tau_urg = if raw_urg > self.recommended_urgency { 0.035 } else { 0.12 };
        self.recommended_urgency += (raw_urg - self.recommended_urgency) * (1.0 - (-dt / tau_urg).exp()) as f32;

        self.target_yaw = self.smoothed_target_yaw;
        self.target_pitch = clamp_f32(self.smoothed_raw_pitch, -75.0, 75.0);
    }

    /// Steps 60–240+ Hz frame-rate-invariant jerk-limited C2 tracking + OU SDN + bit-exact vanilla GCD!
    #[allow(clippy::too_many_arguments)]
    pub fn step_frame(
        &mut self,
        current_yaw: f32,
        current_pitch: f32,
        dt_sec: f64,
        sensitivity: f64,
        urgency: f32,
        humanized: bool,
        scoping: bool,
    ) -> AimStepResult {
        let dt = dt_sec.clamp(0.001, 0.05);
        let u_clamp = clamp_f32(urgency, 0.5, 2.5) as f64;
        let tgt_y = self.target_yaw;
        let tgt_p = clamp_f32(self.target_pitch, -85.0, 85.0);

        let (raw_dy, raw_dp) = if !humanized {
            let gain = 1.0 - (-18.0 * u_clamp * dt).exp();
            self.yaw_vel = 0.0;
            self.yaw_acc = 0.0;
            self.pitch_vel = 0.0;
            self.pitch_acc = 0.0;
            (
                wrap_degrees_f32(tgt_y - current_yaw) as f64 * gain,
                (tgt_p - current_pitch) as f64 * gain,
            )
        } else {
            let raw_yaw_err = wrap_degrees_f64((tgt_y - current_yaw) as f64);
            let raw_pitch_err = (tgt_p - current_pitch) as f64;

            let turn_sign = if raw_yaw_err.abs() > 3.0 {
                if raw_yaw_err > 0.0 { 1 } else { -1 }
            } else {
                0
            };
            if turn_sign != 0 && self.last_turn_sign != 0 && turn_sign != self.last_turn_sign {
                self.settle_rolled = false;
            }
            if turn_sign != 0 {
                self.last_turn_sign = turn_sign;
            }

            // Subtle velocity-coupled natural overshoot on big turns (> 50 deg)
            if raw_yaw_err.abs() < 18.0 {
                self.settle_rolled = false;
            } else if !self.settle_rolled && raw_yaw_err.abs() > 50.0 && self.yaw_vel.abs() < 48.0 {
                self.settle_rolled = true;
                if self.rng.next_f64() < 0.22 {
                    let amp = clamp_f64(raw_yaw_err.abs() * 0.022, 0.8, 2.2);
                    self.settle_bias = raw_yaw_err.signum() * amp;
                }
            }
            if raw_yaw_err.abs() < 4.0 && self.settle_bias.abs() > 1e-4 {
                self.settle_bias *= (-dt / 0.18).exp();
            }

            self.ou_tempo_state = self.hand.step_ou_tempo(dt, &mut self.rng, self.ou_tempo_state);
            self.tempo_scale = self.hand.tempo_multiplier(self.ou_tempo_state);

            // Learned neural fixation gate widens calm straightaway deadzone naturally
            let fix_pad = self.last_neural_intent.fixation_gate as f64 * 0.85;
            if self.yaw_settled {
                if raw_yaw_err.abs() > DEADZONE_EXIT_DEG + fix_pad || self.yaw_vel.abs() > 8.0 {
                    self.yaw_settled = false;
                }
            } else if raw_yaw_err.abs() <= DEADZONE_ENTER_DEG && self.yaw_vel.abs() < DEADZONE_ENTER_VEL {
                self.yaw_settled = true;
            }
            if self.pitch_settled {
                if raw_pitch_err.abs() > DEADZONE_EXIT_DEG + fix_pad || self.pitch_vel.abs() > 8.0 {
                    self.pitch_settled = false;
                }
            } else if raw_pitch_err.abs() <= DEADZONE_ENTER_DEG && self.pitch_vel.abs() < DEADZONE_ENTER_VEL {
                self.pitch_settled = true;
            }

            let wrist_arc = self.hand.handedness_sign as f64
                * clamp_f64(self.yaw_vel / 240.0, -1.0, 1.0)
                * self.hand.wrist_arc_gain
                * smoothstep(45.0, 140.0, self.yaw_vel.abs());

            let eff_yaw_err = raw_yaw_err + self.settle_bias;
            let eff_pitch_err = raw_pitch_err + wrist_arc;

            let u_eff = u_clamp * self.tempo_scale;
            let fitts_vel = 0.88 + 0.34 * smoothstep(25.0, 125.0, raw_yaw_err.abs());
            let max_yaw_vel = clamp_f64(290.0 * u_eff * fitts_vel, 180.0, 740.0);
            let max_pitch_vel = clamp_f64(175.0 * u_eff, 110.0, 420.0);

            let sub_steps = ((dt / 0.012).ceil() as usize).max(1);
            let sub_dt = dt / sub_steps as f64;
            let mut dy_total = 0.0;
            let mut dp_total = 0.0;

            for _ in 0..sub_steps {
                if !self.yaw_settled {
                    let rem_y = eff_yaw_err - dy_total;
                    // Critically-damped jerk-limited S-curve pursuit (bell-shaped velocity profile!)
                    let wn_y = 14.5 * u_eff.sqrt();
                    let des_acc_y = wn_y * wn_y * rem_y - 1.85 * wn_y * self.yaw_vel;
                    let max_acc_y = 2600.0 * u_eff;
                    let cl_acc_y = clamp_f64(des_acc_y, -max_acc_y, max_acc_y);
                    let max_jerk_y = 28_000.0 * u_eff;
                    let d_acc_y = clamp_f64(cl_acc_y - self.yaw_acc, -max_jerk_y * sub_dt, max_jerk_y * sub_dt);
                    self.yaw_acc += d_acc_y;
                    self.yaw_vel = clamp_f64(self.yaw_vel + self.yaw_acc * sub_dt, -max_yaw_vel, max_yaw_vel);
                    dy_total += self.yaw_vel * sub_dt;
                } else {
                    let d = (-18.0 * sub_dt).exp();
                    self.yaw_vel *= d;
                    self.yaw_acc *= d;
                }

                if !self.pitch_settled {
                    let rem_p = eff_pitch_err - dp_total;
                    let wn_p = 12.0 * u_eff.sqrt();
                    let des_acc_p = wn_p * wn_p * rem_p - 1.90 * wn_p * self.pitch_vel;
                    let max_acc_p = 1600.0 * u_eff;
                    let cl_acc_p = clamp_f64(des_acc_p, -max_acc_p, max_acc_p);
                    let max_jerk_p = 18_000.0 * u_eff;
                    let d_acc_p = clamp_f64(cl_acc_p - self.pitch_acc, -max_jerk_p * sub_dt, max_jerk_p * sub_dt);
                    self.pitch_acc += d_acc_p;
                    self.pitch_vel = clamp_f64(self.pitch_vel + self.pitch_acc * sub_dt, -max_pitch_vel, max_pitch_vel);
                    dp_total += self.pitch_vel * sub_dt;
                } else {
                    let d = (-18.0 * sub_dt).exp();
                    self.pitch_vel *= d;
                    self.pitch_acc *= d;
                }
            }

            // Add Harris & Wolpert signal-dependent motor noise + 8–12 Hz physiological tremor
            let speed_2d = (self.yaw_vel * self.yaw_vel + self.pitch_vel * self.pitch_vel).sqrt();
            let accel_2d = (self.yaw_acc * self.yaw_acc + self.pitch_acc * self.pitch_acc).sqrt();
            if speed_2d > 4.0 || !self.yaw_settled || !self.pitch_settled {
                let (along_n, cross_n) = self.sdn_noise.step(
                    dt,
                    speed_2d,
                    accel_2d,
                    1.0,
                    0.85,
                    self.hand.tremor_freq_hz,
                    &mut self.rng,
                );
                let (uy, up) = if speed_2d > 1e-3 {
                    (self.yaw_vel / speed_2d, self.pitch_vel / speed_2d)
                } else {
                    (1.0, 0.0)
                };
                dy_total += along_n * uy - cross_n * up;
                dp_total += along_n * up + cross_n * uy;
            }

            (dy_total, dp_total)
        };

        let turn = self.gcd.quantize(raw_dy, raw_dp, sensitivity, scoping);
        let new_yaw = wrap_degrees_f32(current_yaw + turn.applied_dyaw_deg as f32);
        let new_pitch = clamp_f32(current_pitch + turn.applied_dpitch_deg as f32, -90.0, 90.0);

        AimStepResult {
            yaw: new_yaw,
            pitch: new_pitch,
            target_yaw: tgt_y,
            target_pitch: tgt_p,
            turn,
            yaw_vel_deg_per_sec: self.yaw_vel as f32,
        }
    }

    fn sample_polyline(&self, target_arc: f64) -> (f64, f64, f64) {
        let n = self.sx.len();
        if n == 0 {
            return (0.0, 0.0, 0.0);
        }
        if n == 1 || target_arc <= 0.0 {
            return (self.sx[0], self.sy[0], self.sz[0]);
        }
        let total = self.arc_len[n - 1];
        if target_arc >= total {
            return (self.sx[n - 1], self.sy[n - 1], self.sz[n - 1]);
        }
        let mut lo = 0usize;
        let mut hi = n - 1;
        while lo + 1 < hi {
            let mid = (lo + hi) >> 1;
            if self.arc_len[mid] <= target_arc {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        let seg = self.arc_len[lo + 1] - self.arc_len[lo];
        let t = if seg > 1e-6 { (target_arc - self.arc_len[lo]) / seg } else { 0.0 };
        (
            self.sx[lo] + (self.sx[lo + 1] - self.sx[lo]) * t,
            self.sy[lo] + (self.sy[lo + 1] - self.sy[lo]) * t,
            self.sz[lo] + (self.sz[lo + 1] - self.sz[lo]) * t,
        )
    }

    fn sample_tangent(&self, s: f64) -> (f64, f64) {
        let n = self.sx.len();
        if n <= 1 {
            let rad = (self.last_valid_target_yaw as f64).to_radians();
            return (-rad.sin(), rad.cos());
        }
        let total = self.arc_len[n - 1];
        let sc = clamp_f64(s, 0.0, total);
        let s1 = (sc - 1.2).min((total - 2.4).max(0.0)).max(0.0);
        let s2 = (s1 + 2.4).min(total);
        let a = self.sample_polyline(s1);
        let b = self.sample_polyline(s2);
        let dx = b.0 - a.0;
        let dz = b.2 - a.2;
        let l = (dx * dx + dz * dz).sqrt();
        if l < 1e-5 {
            let rad = (self.last_valid_target_yaw as f64).to_radians();
            return (-rad.sin(), rad.cos());
        }
        (dx / l, dz / l)
    }
}

#[inline]
fn signed_angle_deg(a: (f64, f64), b: (f64, f64)) -> f64 {
    let dot = clamp_f64(a.0 * b.0 + a.1 * b.1, -1.0, 1.0);
    let cross = a.0 * b.1 - a.1 * b.0;
    cross.atan2(dot).to_degrees()
}
