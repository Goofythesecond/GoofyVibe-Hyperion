//! Biomechanically grounded human camera rotation engine:
//! - 20 Hz `NeuralGazePolicy` (pure-Rust aligned f32 2-layer GRU)
//! - 60–240+ Hz frame-rate-invariant `NeuromotorKinematics` (C2 minimum jerk, OU SDN, 8–12 Hz tremor)
//! - Bit-exact vanilla Minecraft GCD quantization & sub-pixel remainder conservation (`gcd`)
//! - Continuous spline gaze + Salvucci-Gray + Land-Lee tangent + sprint-swim pitch (`steerer`)

pub mod gcd;
pub mod neural_gaze;
pub mod neuromotor;
pub mod steerer;
