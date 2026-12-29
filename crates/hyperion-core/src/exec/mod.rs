//! Runtime survival execution engine: pure-pursuit skipping, collision awareness,
//! speed-regime key planning, elastic local recovery, and JSONL telemetry recording.

pub mod air_physics;
pub mod collision;
pub mod elastic;
pub mod executor;
pub mod key_planner;
pub mod mpc_flow;
pub mod skipper;
pub mod telemetry;

#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct MovementInputState {
    pub forward: bool,
    pub backward: bool,
    pub left: bool,
    pub right: bool,
    pub jump: bool,
    pub sneak: bool,
    pub sprint: bool,
}

impl MovementInputState {
    pub const NONE: Self = Self {
        forward: false,
        backward: false,
        left: false,
        right: false,
        jump: false,
        sneak: false,
        sprint: false,
    };

    #[inline]
    pub fn key_mask(&self) -> u8 {
        let mut m = 0u8;
        if self.forward { m |= 1; }
        if self.backward { m |= 2; }
        if self.left { m |= 4; }
        if self.right { m |= 8; }
        if self.sprint { m |= 16; }
        if self.jump { m |= 32; }
        if self.sneak { m |= 64; }
        m
    }

    pub fn format_keys(&self) -> String {
        let mut parts = Vec::with_capacity(5);
        if self.forward { parts.push("W"); }
        if self.backward { parts.push("S"); }
        if self.left { parts.push("A"); }
        if self.right { parts.push("D"); }
        if self.sprint { parts.push("CTRL"); }
        if self.jump { parts.push("SPACE"); }
        if self.sneak { parts.push("SHIFT"); }
        if parts.is_empty() {
            "NONE".to_string()
        } else {
            parts.join("+")
        }
    }
}
