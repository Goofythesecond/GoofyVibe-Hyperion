//! Runtime configuration, speed-regime classification, and tunable comfort/steering profiles.

use crate::math::clamp_f32;

/// Movement speed regime determining optimal gamer locomotion tactics.
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum SpeedRegime {
    /// Vanilla or Speed I (`move_speed_scale < 1.35`): continuous sprint-jump + head-hitter boost.
    Vanilla = 0,
    /// Speed II (`1.35 <= move_speed_scale < 2.20`): flat ground sprint + head-hitter boost in 2-high tunnels.
    Speed2 = 1,
    /// High Speed 220%–500%+ (`move_speed_scale >= 2.20`): stay grounded (air accel stays 0.02!),
    /// exploit 1-block step talisman up terrain, use Jump Boost strictly for cliffs/chasms.
    HighSpeed = 2,
}

impl SpeedRegime {
    #[inline(always)]
    pub fn classify(move_speed_scale: f32) -> Self {
        if move_speed_scale < 1.35 {
            Self::Vanilla
        } else if move_speed_scale < 2.20 {
            Self::Speed2
        } else {
            Self::HighSpeed
        }
    }
}

/// Continuously tunable comfort, timing, and rotation parameters exposed over C FFI.
/// Flat `#[repr(C)]` struct so foreign callers can inspect or override presets directly.
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct CalibratedParams {
    /// Comfort penalty for low ceiling when NOT in head-hitter speed regime.
    pub canopy_penalty: f32,
    /// Speed bonus (negative cost) for 2-block head-hitter ceilings in Vanilla / Speed II regimes.
    pub head_hitter_bonus: f32,
    /// Adjacent tall-wall comfort penalty multiplier.
    pub wall_comfort_mult: f32,
    /// Cost multiplier for 1-block-submerged sprint-swim cells (relative to walking).
    pub sprint_swim_cost_mult: f32,
    /// Lookahead lead multiplier for early in-stride `+1` jumps across uneven terrain.
    pub early_jump_lead_scale: f32,
    /// Back-edge takeoff offset on tight 1-block parkour chains (`along_takeoff` target).
    pub parkour_back_edge_offset: f32,
    /// Corner braking horizon multiplier for high-speed turns (300%–500%).
    pub corner_brake_horizon_scale: f32,
    /// Goal coast-in friction multiplier (vanilla exact = 1.203, plus human margin).
    pub goal_coast_mult: f32,
    /// Blend weight `[0.0, 1.0]` of the trained Neural Gaze Policy over analytical spline targets.
    pub neural_gaze_blend: f32,
    /// Base gaze look-ahead distance multiplier.
    pub gaze_look_dist_scale: f32,
    /// Pitch slope anticipation gain during climbs and drops.
    pub pitch_slope_gain: f32,
    /// Sprint-jump zero-dwell streak probability `[0.0, 1.0]` (controls natural cadence variance).
    pub sj_zero_dwell_prob: f32,
}

impl Default for CalibratedParams {
    fn default() -> Self {
        Self {
            canopy_penalty: 0.22,
            head_hitter_bonus: 0.38419,
            wall_comfort_mult: 0.24678,
            sprint_swim_cost_mult: 1.11892,
            early_jump_lead_scale: 1.18216,
            parkour_back_edge_offset: -0.40137,
            corner_brake_horizon_scale: 1.10652,
            goal_coast_mult: 1.44211,
            neural_gaze_blend: 0.52765,
            gaze_look_dist_scale: 0.85936,
            pitch_slope_gain: 0.36088,
            sj_zero_dwell_prob: 0.76732,
        }
    }
}

impl CalibratedParams {
    pub const NUM_PARAMS: usize = 12;

    pub fn to_array(&self) -> [f32; Self::NUM_PARAMS] {
        [
            self.canopy_penalty,
            self.head_hitter_bonus,
            self.wall_comfort_mult,
            self.sprint_swim_cost_mult,
            self.early_jump_lead_scale,
            self.parkour_back_edge_offset,
            self.corner_brake_horizon_scale,
            self.goal_coast_mult,
            self.neural_gaze_blend,
            self.gaze_look_dist_scale,
            self.pitch_slope_gain,
            self.sj_zero_dwell_prob,
        ]
    }

    pub fn from_array(a: &[f32; Self::NUM_PARAMS]) -> Self {
        Self {
            canopy_penalty: clamp_f32(a[0], 0.0, 1.5),
            head_hitter_bonus: clamp_f32(a[1], 0.0, 0.65),
            wall_comfort_mult: clamp_f32(a[2], 0.0, 1.2),
            sprint_swim_cost_mult: clamp_f32(a[3], 0.85, 2.2),
            early_jump_lead_scale: clamp_f32(a[4], 0.6, 1.8),
            parkour_back_edge_offset: clamp_f32(a[5], -0.45, 0.20),
            corner_brake_horizon_scale: clamp_f32(a[6], 0.6, 1.8),
            goal_coast_mult: clamp_f32(a[7], 1.05, 1.85),
            neural_gaze_blend: clamp_f32(a[8], 0.0, 1.0),
            gaze_look_dist_scale: clamp_f32(a[9], 0.65, 1.55),
            pitch_slope_gain: clamp_f32(a[10], 0.15, 0.85),
            sj_zero_dwell_prob: clamp_f32(a[11], 0.35, 0.92),
        }
    }
}

/// Top-level runtime configuration for Hyperion pathfinding, execution, and humanization.
#[derive(Clone, Debug)]
pub struct HyperionConfig {
    /// Human play-style heatness in `[0.0, 1.0]`: `0.0` = chill comfort, `0.5` = natural gamer, `1.0` = sweaty parkour.
    pub heatness: f32,
    /// Deterministic bilinear tie-break route variety `[0.0, 1.0]`.
    pub variation_strength: f32,
    pub wall_cost: f32,
    pub jump_cost: f32,
    pub drop_cost: f32,
    pub goal_weight: f32,
    /// Optional arrival tolerance radius in blocks (`0.0` = exact block center arrival).
    pub goal_radius: f32,
    /// Explicit 1-block auto-step talisman override.
    /// When `Some(h)` (e.g. `Some(1.0625)`), takes `max(native_step_height, h)`.
    /// When `None`, auto-uses native player `Attributes.STEP_HEIGHT`.
    pub step_talisman_override: Option<f32>,
    pub enable_sprint: bool,
    pub enable_sprint_jump: bool,
    pub enable_head_hitter_boost: bool,
    pub enable_sprint_swim: bool,
    pub enable_early_jumps: bool,
    pub enable_no_sneak_parkour: bool,
    pub enable_any_angle_smoothing: bool,
    pub enable_coarse_macro_graph: bool,
    pub enable_human_look: bool,
    pub enable_neural_gaze: bool,
    pub enable_auto_repath: bool,
    pub enable_fallback_solvers: bool,
    /// Median human reaction time (ms) to *unexpected* world changes (e.g., sudden dynamic wall).
    /// Static visible terrain ahead is always anticipated proactively (0 ms delay).
    pub surprise_reaction_median_ms: f32,
    pub surprise_reaction_min_ms: f32,
    pub surprise_reaction_max_ms: f32,
    pub calibrated: CalibratedParams,
}

impl Default for HyperionConfig {
    fn default() -> Self {
        Self {
            heatness: 0.50,
            variation_strength: 0.25,
            wall_cost: 1.5,
            jump_cost: 6.0,
            drop_cost: 2.0,
            goal_weight: 1.8,
            goal_radius: 0.0,
            step_talisman_override: None,
            enable_sprint: true,
            enable_sprint_jump: true,
            enable_head_hitter_boost: true,
            enable_sprint_swim: true,
            enable_early_jumps: true,
            enable_no_sneak_parkour: true,
            enable_any_angle_smoothing: true,
            enable_coarse_macro_graph: true,
            enable_human_look: true,
            enable_neural_gaze: true,
            enable_auto_repath: true,
            enable_fallback_solvers: true,
            surprise_reaction_median_ms: 255.0,
            surprise_reaction_min_ms: 210.0,
            surprise_reaction_max_ms: 325.0,
            calibrated: CalibratedParams::default(),
        }
    }
}

impl HyperionConfig {
    /// Resolves effective step height combining native attribute and explicit talisman override.
    #[inline(always)]
    pub fn resolve_step_height(&self, native_step_height: f32) -> f32 {
        let base = if native_step_height.is_finite() && native_step_height > 0.1 {
            native_step_height
        } else {
            0.605
        };
        match self.step_talisman_override {
            Some(ov) if ov.is_finite() => base.max(ov),
            _ => base,
        }
    }
}
