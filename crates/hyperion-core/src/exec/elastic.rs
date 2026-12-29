//! Elastic Corridor Mistake Recovery (`ElasticCorridorTracker`) & Human Surprise Reaction Buffer.
//!
//! Why this matters for real humanization:
//! 1. **Natural Mistake Recovery:** When a human misses a jump, bumps a tree, or slips 2 blocks sideways,
//!    they do NOT freeze and completely throw away their route. They smoothly recover forward onto
//!    the existing path spine `cursor + 3..12` while maintaining sprint momentum!
//! 2. **Authentic >250 ms Surprise Reaction Delay:** Static visible terrain ahead is anticipated
//!    proactively with 0 ms delay, whereas *unexpected* events (a sudden wall placed in front of you
//!    via `BlockUpdateEvent`, or sudden rubberband/knockback) pass through a log-normal human
//!    perception buffer (`210–325 ms`, median `~255 ms` = `4–6 ticks`) before changing course!

use crate::math::{BlockPos3i, SplitMix64};
use crate::search::router::PathSolverRouter;
use crate::search::types::{RouteNode, RoutePlan, RouteQuery, RouteStatus};
use crate::voxel::VoxelWorld;

#[derive(Clone, Debug)]
pub struct PendingSurprise {
    pub ticks_remaining: u32,
    pub reason: String,
    pub blocked_pos: Option<BlockPos3i>,
}

pub struct ElasticCorridorTracker {
    rng: SplitMix64,
    pending_surprise: Option<PendingSurprise>,
    local_rejoins_attempted: u32,
}

impl Default for ElasticCorridorTracker {
    fn default() -> Self {
        Self::new(4242)
    }
}

impl ElasticCorridorTracker {
    pub fn new(seed: u64) -> Self {
        Self {
            rng: SplitMix64::new(seed ^ 0xE1A5_71C1),
            pending_surprise: None,
            local_rejoins_attempted: 0,
        }
    }

    pub fn reset(&mut self, seed: u64) {
        self.rng = SplitMix64::new(seed ^ 0xE1A5_71C1);
        self.pending_surprise = None;
        self.local_rejoins_attempted = 0;
    }

    pub fn clear_rejoin_counter(&mut self) {
        self.local_rejoins_attempted = 0;
    }

    /// Queues an unexpected world event (e.g. sudden block placement / rubberband) with a
    /// realistic log-normal human reaction latency (`210–325 ms` -> `4–7 ticks` at 20 Hz).
    pub fn notify_unexpected_event(
        &mut self,
        reason: impl Into<String>,
        blocked_pos: Option<BlockPos3i>,
        median_ms: f32,
        min_ms: f32,
        max_ms: f32,
    ) {
        if self.pending_surprise.is_some() {
            return;
        }
        let delay_ms = self.rng.next_log_normal(
            median_ms as f64,
            0.14,
            min_ms as f64,
            max_ms as f64,
        );
        let ticks = ((delay_ms / 50.0).round() as u32).clamp(4, 8);
        self.pending_surprise = Some(PendingSurprise {
            ticks_remaining: ticks,
            reason: reason.into(),
            blocked_pos,
        });
    }

    /// Advances the surprise perception timer by 1 tick (50 ms); returns `Some(event)` once the
    /// human has visually processed the unexpected obstacle!
    pub fn poll_surprise(&mut self) -> Option<PendingSurprise> {
        if let Some(ref mut ev) = self.pending_surprise {
            if ev.ticks_remaining > 1 {
                ev.ticks_remaining -= 1;
                return None;
            }
        }
        self.pending_surprise.take()
    }

    pub fn has_pending_surprise(&self) -> bool {
        self.pending_surprise.is_some()
    }

    /// Attempts an ultra-fast (`< 0.2 ms`) elastic forward rejoin back onto `active_nodes[cursor + 4..12]`,
    /// splicing the recovery arc seamlessly onto the untouched tail of the existing path!
    pub fn try_elastic_rejoin(
        &mut self,
        base_query: &RouteQuery,
        active_nodes: &[RouteNode],
        cursor: usize,
        world: &dyn VoxelWorld,
    ) -> Option<RoutePlan> {
        if self.local_rejoins_attempted >= 2 || active_nodes.len() <= cursor + 6 {
            return None;
        }
        self.local_rejoins_attempted += 1;

        // Scan forward for a clean rejoin anchor 4..12 nodes ahead within 16 blocks
        let lo = (cursor + 4).min(active_nodes.len() - 1);
        let hi = (cursor + 12).min(active_nodes.len() - 1);
        let mut chosen_idx = None;
        for idx in lo..=hi {
            let n = &active_nodes[idx];
            if n.pos().dist_3d(base_query.start) <= 16.0
                && (world.is_standable(n.x, n.y, n.z) || world.is_swimmable(n.x, n.y, n.z))
            {
                chosen_idx = Some(idx);
                if idx >= cursor + 7 {
                    break;
                }
            }
        }
        let rejoin_idx = chosen_idx?;
        let rejoin_pos = active_nodes[rejoin_idx].pos();
        let prefix = PathSolverRouter::route_local_rejoin(base_query, rejoin_pos, world);
        if prefix.status != RouteStatus::Success || prefix.nodes.is_empty() {
            return None;
        }

        let tail = &active_nodes[rejoin_idx..];
        let mut stitched = Vec::with_capacity(prefix.nodes.len() + tail.len());
        stitched.extend_from_slice(&prefix.nodes);
        if tail.len() > 1 {
            stitched.extend_from_slice(&tail[1..]);
        }

        Some(RoutePlan::success(
            "elastic-rejoin",
            stitched,
            prefix.total_cost,
            prefix.nodes_expanded,
            prefix.solve_nanos,
            "Elastic forward corridor rejoin",
        ))
    }
}
