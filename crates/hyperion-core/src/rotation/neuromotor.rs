//! Biomechanically grounded human motor-control primitives:
//! - Session-consistent `SessionHandProfile` (handedness, Plamondon right-skew, wrist arc, tremor freq)
//! - C2-continuous warped Flash-Hogan minimum-jerk trajectory + exact analytic derivative
//! - Frame-rate-invariant discrete Ornstein-Uhlenbeck Signal-Dependent Noise (Harris & Wolpert)
//!   + physiological 8.4–11.6 Hz wrist tremor & resting fixation micro-sway

use crate::math::{SplitMix64, clamp_f64};

#[derive(Copy, Clone, Debug)]
pub struct SessionHandProfile {
    pub handedness_sign: i32,
    pub preferred_skew_alpha: f64,
    pub wrist_arc_gain: f64,
    pub tremor_freq_hz: f64,
    pub fitts_tempo_bias: f64,
}

impl SessionHandProfile {
    pub fn from_seed(seed: u64) -> Self {
        let mut r = SplitMix64::new(seed);
        Self {
            handedness_sign: if r.next_bool() { 1 } else { -1 },
            preferred_skew_alpha: 0.24 + r.next_f64() * 0.14,
            wrist_arc_gain: 0.42 + r.next_f64() * 0.24,
            tremor_freq_hz: 8.4 + r.next_f64() * 3.2,
            fitts_tempo_bias: 0.94 + r.next_f64() * 0.12,
        }
    }

    #[inline]
    pub fn step_ou_tempo(&self, dt: f64, rng: &mut SplitMix64, state: f64) -> f64 {
        if dt > 0.0 && dt < 0.25 {
            let phi = (-dt / 26.0).exp();
            let sigma = (1.0 - phi * phi).max(0.0).sqrt();
            state * phi + sigma * rng.next_gaussian()
        } else {
            state
        }
    }

    #[inline]
    pub fn tempo_multiplier(&self, ou_state: f64) -> f64 {
        clamp_f64(self.fitts_tempo_bias * (1.0 + 0.065 * ou_state), 0.86, 1.16)
    }
}

/// C2-continuous warped Flash-Hogan minimum-jerk progress in `[0, 1]`.
/// `skew_alpha > 0` shifts peak velocity to ~36–41% of duration (Plamondon right-skewed velocity bell).
#[inline]
pub fn warped_progress(u: f64, skew_alpha: f64) -> f64 {
    if u <= 0.0 {
        return 0.0;
    }
    if u >= 1.0 {
        return 1.0;
    }
    let a = clamp_f64(skew_alpha, -0.70, 0.70);
    let w = clamp_f64(u + a * u * (1.0 - u), 0.0, 1.0);
    let w3 = w * w * w;
    w3 * (10.0 + w * (-15.0 + 6.0 * w))
}

/// Exact analytic time-derivative of `warped_progress` (units: `1/s`).
#[inline]
pub fn warped_velocity(u: f64, duration_sec: f64, skew_alpha: f64) -> f64 {
    if duration_sec <= 1e-6 || u <= 0.0 || u >= 1.0 {
        return 0.0;
    }
    let a = clamp_f64(skew_alpha, -0.70, 0.70);
    let w = clamp_f64(u + a * u * (1.0 - u), 0.0, 1.0);
    let dw_du = 1.0 + a * (1.0 - 2.0 * u);
    let mw = 1.0 - w;
    let ds_dw = 30.0 * w * w * mw * mw;
    (ds_dw * dw_du) / duration_sec
}

/// Frame-rate-invariant discrete Ornstein-Uhlenbeck motor noise + 8–12 Hz physiological tremor.
#[derive(Copy, Clone, Debug)]
pub struct MotorNoiseState {
    tau_sec: f64,
    along_ou: f64,
    cross_ou: f64,
    tremor_phase: f64,
}

impl MotorNoiseState {
    pub fn new(tau_sec: f64) -> Self {
        Self {
            tau_sec: tau_sec.max(0.015),
            along_ou: 0.0,
            cross_ou: 0.0,
            tremor_phase: 0.0,
        }
    }

    pub fn reset(&mut self) {
        self.along_ou = 0.0;
        self.cross_ou = 0.0;
    }

    /// Advances motor noise for `dt` and returns `(along_deg, cross_deg)` angular perturbations.
    /// Statistically invariant across 30–500 Hz render rates!
    #[allow(clippy::too_many_arguments)]
    #[inline]
    pub fn step(
        &mut self,
        dt: f64,
        speed_deg_per_sec: f64,
        accel_deg_per_sec2: f64,
        along_gain: f64,
        cross_gain: f64,
        tremor_freq_hz: f64,
        rng: &mut SplitMix64,
    ) -> (f64, f64) {
        if dt <= 0.0 {
            return (0.0, 0.0);
        }
        let cdt = dt.min(0.05);
        let phi = (-cdt / self.tau_sec).exp();
        let sigma = (1.0 - phi * phi).max(0.0).sqrt();

        self.along_ou = self.along_ou * phi + sigma * rng.next_gaussian();
        self.cross_ou = self.cross_ou * phi + sigma * rng.next_gaussian();
        self.tremor_phase = (self.tremor_phase + std::f64::consts::TAU * tremor_freq_hz * cdt)
            % std::f64::consts::TAU;

        let drive = speed_deg_per_sec.max(0.0) + 0.16 * accel_deg_per_sec2.max(0.0);
        let eff_scale = (drive * 0.012 + 0.18) * cdt;
        let tremor = self.tremor_phase.sin() * (0.010 * (1.0 + (drive / 180.0).min(2.0)) * cdt);

        (
            self.along_ou * along_gain * eff_scale,
            self.cross_ou * cross_gain * eff_scale + tremor,
        )
    }
}
