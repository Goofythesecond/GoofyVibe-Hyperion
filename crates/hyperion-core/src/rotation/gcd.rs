//! Bit-exact vanilla Minecraft sensitivity GCD quantization & sub-pixel remainder conservation.

use crate::math::clamp_f64;

/// Computes exact vanilla Minecraft `MouseHandler.turnPlayer` sensitivity multiplier:
/// `f = sensitivity * 0.6 + 0.2`, `g = f^3`, `sens_factor = scoping ? g : g * 8.0`.
#[inline(always)]
pub fn vanilla_sens_factor(sensitivity: f64, scoping: bool) -> f64 {
    let f = clamp_f64(sensitivity, 0.0, 1.0) * 0.6 + 0.2;
    let g = f * f * f;
    if scoping { g } else { g * 8.0 }
}

/// Exact vanilla angular degree quantum per single integer mouse count (`sens_factor * 0.15`).
#[inline(always)]
pub fn vanilla_mouse_gcd(sensitivity: f64, scoping: bool) -> f64 {
    vanilla_sens_factor(sensitivity, scoping) * 0.15
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq)]
pub struct QuantizedTurn {
    /// Integer mouse counts along yaw (`dx` passed to `player.turn(yaw_steps * sens_factor, ...)`).
    pub yaw_steps: i32,
    /// Integer mouse counts along pitch.
    pub pitch_steps: i32,
    pub sens_factor: f64,
    /// Exact quantized degrees applied (`steps * sens_factor * 0.15`).
    pub applied_dyaw_deg: f64,
    pub applied_dpitch_deg: f64,
}

/// Accumulates sub-pixel fractional degree remainder across frames so total rotation is conserved
/// with zero drift while every emitted step lies 100% on the exact vanilla hardware GCD grid.
#[derive(Copy, Clone, Debug, Default)]
pub struct GcdAccumulator {
    yaw_rem_deg: f64,
    pitch_rem_deg: f64,
}

impl GcdAccumulator {
    pub const fn new() -> Self {
        Self {
            yaw_rem_deg: 0.0,
            pitch_rem_deg: 0.0,
        }
    }

    pub fn reset(&mut self) {
        self.yaw_rem_deg = 0.0;
        self.pitch_rem_deg = 0.0;
    }

    #[inline]
    pub fn quantize(
        &mut self,
        raw_dyaw_deg: f64,
        raw_dpitch_deg: f64,
        sensitivity: f64,
        scoping: bool,
    ) -> QuantizedTurn {
        let sens_factor = vanilla_sens_factor(sensitivity, scoping);
        let gcd = sens_factor * 0.15;
        if !gcd.is_finite() || gcd <= 1e-12 {
            return QuantizedTurn {
                sens_factor,
                ..Default::default()
            };
        }
        let total_y = raw_dyaw_deg + self.yaw_rem_deg;
        let total_p = raw_dpitch_deg + self.pitch_rem_deg;
        let y_steps = (total_y / gcd).round() as i32;
        let p_steps = (total_p / gcd).round() as i32;
        let applied_y = y_steps as f64 * gcd;
        let applied_p = p_steps as f64 * gcd;
        self.yaw_rem_deg = clamp_f64(total_y - applied_y, -gcd * 0.5, gcd * 0.5);
        self.pitch_rem_deg = clamp_f64(total_p - applied_p, -gcd * 0.5, gcd * 0.5);
        QuantizedTurn {
            yaw_steps: y_steps,
            pitch_steps: p_steps,
            sens_factor,
            applied_dyaw_deg: applied_y,
            applied_dpitch_deg: applied_p,
        }
    }
}
