//! Compact JSONL telemetry recorder (`RunTelemetry`) for 20 Hz simulation traces.

use crate::exec::MovementInputState;
use crate::math::BlockPos3i;
use crate::search::types::{MoveKind, RoutePlan};

#[derive(Clone, Debug)]
pub struct TelemetryTick {
    pub tick: u32,
    pub x: f64,
    pub y: f64,
    pub z: f64,
    pub vx: f64,
    pub vy: f64,
    pub vz: f64,
    pub yaw: f32,
    pub pitch: f32,
    pub target_yaw: f32,
    pub target_pitch: f32,
    pub yaw_vel: f32,
    pub on_ground: bool,
    pub in_water: bool,
    pub under_water: bool,
    pub is_swimming: bool,
    pub sprinting: bool,
    pub air_supply: i32,
    pub cursor: usize,
    pub target: usize,
    pub kind: MoveKind,
    pub keys_mask: u8,
    pub head_hitter: bool,
    pub note: String,
}

#[derive(Clone, Debug, Default)]
pub struct RunTelemetry {
    pub run_id: u32,
    pub scenario: String,
    pub preset: String,
    pub solver_id: String,
    pub solve_ms: f64,
    pub nodes_expanded: usize,
    pub goal: BlockPos3i,
    pub plan_path: Vec<(i32, i32, i32, f64, MoveKind)>,
    pub outcome: String,
    pub reason: String,
    pub is_repath: bool,
    pub ticks: Vec<TelemetryTick>,
    pub replans: u32,
    pub elastic_rejoins: u32,
    pub damage_taken: f64,
}

impl RunTelemetry {
    pub fn begin(
        run_id: u32,
        scenario: impl Into<String>,
        preset: impl Into<String>,
        plan: &RoutePlan,
        goal: BlockPos3i,
        is_repath: bool,
    ) -> Self {
        let plan_path = plan
            .nodes
            .iter()
            .map(|n| (n.x, n.y, n.z, n.surface_y, n.move_kind))
            .collect();
        Self {
            run_id,
            scenario: scenario.into(),
            preset: preset.into(),
            solver_id: plan.solver_id.to_string(),
            solve_ms: plan.solve_millis(),
            nodes_expanded: plan.nodes_expanded,
            goal,
            plan_path,
            outcome: "RUNNING".to_string(),
            reason: String::new(),
            is_repath,
            ticks: Vec::with_capacity(256),
            replans: 0,
            elastic_rejoins: 0,
            damage_taken: 0.0,
        }
    }

    pub fn push_tick(&mut self, t: TelemetryTick) {
        self.ticks.push(t);
    }

    /// Serializes a single compact JSON line (zero external serde dependency).
    pub fn to_jsonl_line(&self) -> String {
        let mut s = String::with_capacity(4096 + self.ticks.len() * 140);
        s.push('{');
        s.push_str(&format!(
            "\"runId\":{},\"scenario\":\"{}\",\"preset\":\"{}\",\"outcome\":\"{}\",\"reason\":\"{}\",\"isRepath\":{},\"replans\":{},\"elasticRejoins\":{},\"damageTaken\":{:.3},",
            self.run_id,
            escape_json(&self.scenario),
            escape_json(&self.preset),
            escape_json(&self.outcome),
            escape_json(&self.reason),
            self.is_repath,
            self.replans,
            self.elastic_rejoins,
            self.damage_taken,
        ));
        s.push_str(&format!(
            "\"plan\":{{\"solver\":\"{}\",\"solveMs\":{:.3},\"expanded\":{},\"goal\":[{},{},{}],\"path\":[",
            escape_json(&self.solver_id),
            self.solve_ms,
            self.nodes_expanded,
            self.goal.x,
            self.goal.y,
            self.goal.z,
        ));
        for (i, &(x, y, z, sy, k)) in self.plan_path.iter().enumerate() {
            if i > 0 { s.push(','); }
            s.push_str(&format!("[{},{},{},{:.2},\"{}\"]", x, y, z, sy, k.as_str()));
        }
        s.push_str("]},\"ticks\":[");
        for (i, t) in self.ticks.iter().enumerate() {
            if i > 0 { s.push(','); }
            s.push_str(&format!(
                "{{\"t\":{},\"pos\":[{:.4},{:.4},{:.4}],\"vel\":[{:.4},{:.4},{:.4}],\"rot\":[{:.3},{:.3}],\"trot\":[{:.2},{:.2}],\"yvel\":{:.2},\"g\":{},\"w\":{},\"uw\":{},\"sw\":{},\"sp\":{},\"air\":{},\"cur\":{},\"tgt\":{},\"k\":\"{}\",\"km\":{},\"hh\":{}}}",
                t.tick,
                t.x, t.y, t.z,
                t.vx, t.vy, t.vz,
                t.yaw, t.pitch,
                t.target_yaw, t.target_pitch,
                t.yaw_vel,
                t.on_ground as u8,
                t.in_water as u8,
                t.under_water as u8,
                t.is_swimming as u8,
                t.sprinting as u8,
                t.air_supply,
                t.cursor,
                t.target,
                t.kind.as_str(),
                t.keys_mask,
                t.head_hitter as u8,
            ));
        }
        s.push_str("]}");
        s
    }
}

fn escape_json(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            _ => out.push(c),
        }
    }
    out
}

pub fn format_keys_mask(mask: u8) -> String {
    MovementInputState {
        forward: (mask & 1) != 0,
        backward: (mask & 2) != 0,
        left: (mask & 4) != 0,
        right: (mask & 8) != 0,
        sprint: (mask & 16) != 0,
        jump: (mask & 32) != 0,
        sneak: (mask & 64) != 0,
    }
    .format_keys()
}
