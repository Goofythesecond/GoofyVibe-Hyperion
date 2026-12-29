//! Exact vanilla Minecraft 1D jump, air-drag, head-hitter ceiling-clip & zero-sneak parkour physics.
//!
//! In vanilla Minecraft (`LivingEntity.getFlyingSpeed()`), airborne horizontal acceleration stays
//! fixed at `0.02` (`0.026` sprinting) independent of `Attributes.MOVEMENT_SPEED`, while ground
//! acceleration scales with `move_speed_scale`. Modeling this accurately eliminates overshoot/undershoot
//! errors at 400%–500% speed and keeps early-jump and 1-block parkour timing exact.

use crate::math::jump_vy_for_height;

pub const JUMP_VY: f64 = 0.42;
pub const GRAVITY: f64 = 0.08;
pub const Y_DRAG: f64 = 0.98;
pub const AIR_DRAG: f64 = 0.91;
pub const AIR_ACCEL: f64 = 0.02;
pub const SPRINT_AIR_ACCEL: f64 = 0.026;
pub const SPRINT_JUMP_BOOST: f64 = 0.20;

/// Predicts remaining horizontal travel (blocks) from an airborne state until feet reach `landing_y`.
pub fn predict_air_travel(
    horiz_speed: f64,
    vy: f64,
    py: f64,
    landing_y: f64,
    hold_w: bool,
    hold_s: bool,
    sprinting: bool,
) -> f64 {
    let mut y = py;
    let mut vel_y = vy;
    let mut v = horiz_speed;
    let mut dist = 0.0;
    let accel = if sprinting { SPRINT_AIR_ACCEL } else { AIR_ACCEL };
    let push = if hold_w {
        accel
    } else if hold_s {
        -AIR_ACCEL
    } else {
        0.0
    };

    for _ in 0..32 {
        v += push;
        dist += v;
        y += vel_y;
        vel_y = (vel_y - GRAVITY) * Y_DRAG;
        v *= AIR_DRAG;
        if vel_y < 0.0 && y <= landing_y + 0.02 {
            break;
        }
    }
    dist
}

/// Checks whether a takeoff clears `landing_y` before reaching `front_wall_along`
/// (prevents tick-2/3 shin bonks on upward +1 step/parkour jumps).
#[allow(clippy::too_many_arguments)]
pub fn clears_front_step(
    along_takeoff: f64,
    horiz_speed: f64,
    sprint_jump: bool,
    takeoff_y: f64,
    landing_y: f64,
    front_wall_along: f64,
    max_jump_height: f64,
) -> bool {
    if landing_y <= takeoff_y + 0.20 {
        return true;
    }
    let mut y = takeoff_y;
    let mut vel_y = jump_vy_for_height(max_jump_height);
    let boost = if sprint_jump { SPRINT_JUMP_BOOST } else { 0.0 };
    let mut v = horiz_speed + boost;
    let accel = if sprint_jump { SPRINT_AIR_ACCEL } else { AIR_ACCEL };
    let mut x = along_takeoff;

    for _ in 0..10 {
        v += accel;
        let next_x = x + v;
        let next_y = y + vel_y;
        if next_x >= front_wall_along && next_y < landing_y - 0.02 {
            return false;
        }
        if next_y >= landing_y {
            return true;
        }
        x = next_x;
        y = next_y;
        vel_y = (vel_y - GRAVITY) * Y_DRAG;
        v *= AIR_DRAG;
    }
    false
}

/// Computes horizontal distance traveled before feet rise above `dy_landing` during a jump.
/// Used for exact early-jump timing across uneven terrain (+1 to +5 Jump Boost ledges).
pub fn compute_horizontal_clear_travel(
    dy_landing: f64,
    max_jump_height: f64,
    proj_speed: f64,
    move_speed_scale: f64,
    will_sprint_jump: bool,
) -> f64 {
    let spd_scale = move_speed_scale.max(0.5);
    let ground_push = if will_sprint_jump {
        SPRINT_JUMP_BOOST + 0.1274 * spd_scale
    } else {
        0.098 * spd_scale
    };
    let air_accel = if will_sprint_jump { SPRINT_AIR_ACCEL } else { AIR_ACCEL };
    let mut v = proj_speed + ground_push;
    let mut vy = jump_vy_for_height(max_jump_height);
    let target_clear = dy_landing.max(0.65);
    let mut py = 0.0;
    let mut travel = v;
    v = v * 0.546 + air_accel;

    for _ in 1..18 {
        py += vy;
        vy = (vy - GRAVITY) * Y_DRAG;
        if py >= target_clear || vy <= 0.0 {
            break;
        }
        travel += v;
        v = v * AIR_DRAG + air_accel;
    }
    travel
}

/// Computes exact horizontal travel for a sprint-jump on flat ground holding `W` for `w_ticks`
/// airborne ticks and coasting the remainder (zero Shift, zero S!).
pub fn predict_pulse_jump_travel(
    takeoff_speed: f64,
    sprint_jump: bool,
    takeoff_y: f64,
    landing_y: f64,
    w_ticks: usize,
    max_jump_height: f64,
) -> f64 {
    let mut y = takeoff_y;
    let mut vy = jump_vy_for_height(max_jump_height);
    let mut v = takeoff_speed + if sprint_jump { SPRINT_JUMP_BOOST } else { 0.0 };
    let mut dist = 0.0;
    for t in 0..30 {
        let accel = if t < w_ticks {
            if sprint_jump { SPRINT_AIR_ACCEL } else { AIR_ACCEL }
        } else {
            0.0
        };
        v += accel;
        dist += v;
        y += vy;
        vy = (vy - GRAVITY) * Y_DRAG;
        v *= AIR_DRAG;
        if vy < 0.0 && y <= landing_y + 0.02 {
            break;
        }
    }
    dist
}

/// Predicts airtime ticks under a 2-block head-hitter ceiling (`ceil_gap` in `[1.85, 2.15]`):
/// ceiling bonk clips `vy = 0.0` immediately, cutting airtime from 12 ticks down to 4–5 ticks!
pub fn predict_head_hitter_airtime(ceil_gap: f64) -> usize {
    let head_room = (ceil_gap - 1.80).max(0.05);
    let mut y = 0.0;
    let mut vy = JUMP_VY;
    for t in 1..=14 {
        let ny = y + vy;
        if ny >= head_room {
            y = head_room;
            vy = 0.0;
        } else {
            y = ny;
        }
        vy = (vy - GRAVITY) * Y_DRAG;
        if vy < 0.0 && y <= 0.01 {
            return t;
        }
    }
    5
}
