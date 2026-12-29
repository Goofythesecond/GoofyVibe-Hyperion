//! All 10 Hyperion survival movement presets (vanilla, Speed II, 400%-500% Speed, Jump Boost IV/V,
//! Dolphin's Grace, and 1-block auto-step talisman combinations).

use hyperion_core::math::compute_max_jump_height;

#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum MovementPreset {
    Vanilla = 0,
    Speed2 = 1,
    Speed4 = 2,
    JumpBoost = 3,
    Galatea = 4,
    GalateaMax = 5,
    Dolphin = 6,
    StepTalisman = 7,
    GalateaStep = 8,
    GalateaMaxStep = 9,
    StepTalismanExact = 10,
    Speed200StepExact = 11,
    VanillaJump1 = 12,
}

impl MovementPreset {
    pub const ALL: [Self; 10] = [
        Self::Vanilla,
        Self::Speed2,
        Self::Speed4,
        Self::JumpBoost,
        Self::Galatea,
        Self::GalateaMax,
        Self::Dolphin,
        Self::StepTalisman,
        Self::GalateaStep,
        Self::GalateaMaxStep,
    ];

    pub const REAL_WORLD_MIX: [Self; 6] = [
        Self::Vanilla,
        Self::StepTalismanExact,
        Self::Speed2,
        Self::Speed200StepExact,
        Self::GalateaStep,
        Self::GalateaMaxStep,
    ];

    pub const fn id(self) -> &'static str {
        match self {
            Self::Vanilla => "vanilla",
            Self::Speed2 => "speed2",
            Self::Speed4 => "speed4",
            Self::JumpBoost => "jump_boost",
            Self::Galatea => "galatea",
            Self::GalateaMax => "galatea_max",
            Self::Dolphin => "dolphin",
            Self::StepTalisman => "step_talisman",
            Self::GalateaStep => "galatea_step",
            Self::GalateaMaxStep => "galatea_max_step",
            Self::StepTalismanExact => "step_talisman_exact",
            Self::Speed200StepExact => "speed200_step_exact",
            Self::VanillaJump1 => "vanilla_jump1",
        }
    }

    pub const fn move_speed_scale(self) -> f32 {
        match self {
            Self::Vanilla | Self::VanillaJump1 | Self::JumpBoost | Self::Dolphin | Self::StepTalisman | Self::StepTalismanExact => 1.0,
            Self::Speed2 => 1.40,
            Self::Speed200StepExact => 2.0,
            Self::Speed4 | Self::Galatea | Self::GalateaStep => 4.0,
            Self::GalateaMax | Self::GalateaMaxStep => 5.0,
        }
    }

    /// Vanilla jump boost adds `0.1 * (amp + 1)` to base `0.42` `vy`.
    pub fn max_jump_height(self) -> f32 {
        let boost = match self {
            Self::VanillaJump1 => 0.10,                                  // Jump Boost I (amp=0, ~1.83 blocks)
            Self::JumpBoost | Self::Galatea | Self::GalateaStep => 0.40, // Jump Boost IV (amp=3)
            Self::GalateaMax | Self::GalateaMaxStep => 0.50,             // Jump Boost V (amp=4)
            _ => 0.0,
        };
        compute_max_jump_height(0.42 + boost, 0.08)
    }

    pub const fn step_height(self) -> f32 {
        match self {
            Self::StepTalisman | Self::GalateaStep | Self::GalateaMaxStep => 1.0625,
            Self::StepTalismanExact | Self::Speed200StepExact => 1.00,
            _ => 0.605,
        }
    }

    pub const fn can_breathe_underwater(self) -> bool {
        matches!(
            self,
            Self::Galatea | Self::GalateaMax | Self::Dolphin | Self::GalateaStep | Self::GalateaMaxStep
        )
    }

    pub const fn water_speed_scale(self) -> f32 {
        match self {
            Self::Dolphin => 1.85,
            _ => 1.0,
        }
    }

    pub const fn safe_fall_distance(self) -> f32 {
        match self {
            Self::JumpBoost | Self::Galatea | Self::GalateaStep => 6.0,
            Self::GalateaMax | Self::GalateaMaxStep => 8.0,
            _ => 3.0,
        }
    }
}
