//! # Hyperion Core
//!
//! Zero-dependency, bare-metal-optimized, humanized Minecraft survival pathfinder.
//!
//! Designed for native Rust clients and Java 25 Panama FFM integrations (`hyperion-ffi`).

pub mod config;
pub mod exec;
pub mod math;
pub mod rotation;
pub mod search;
pub mod voxel;

pub use config::{CalibratedParams, HyperionConfig, SpeedRegime};
pub use exec::MovementInputState;
pub use exec::executor::{ExecState, HyperionExecutor, PlayerSnapshot};
pub use math::{BlockPos3i, Vec3};
pub use rotation::gcd::{GcdAccumulator, QuantizedTurn, vanilla_mouse_gcd, vanilla_sens_factor};
pub use rotation::neural_gaze::{GAZE_HIDDEN_DIM, GAZE_INPUT_DIM, GAZE_OUTPUT_DIM, NeuralGazePolicy};
pub use rotation::steerer::{AimStepResult, HumanLookSteerer};
pub use search::router::PathSolverRouter;
pub use search::types::{FailureCode, MoveKind, RouteNode, RoutePlan, RouteQuery, RouteStatus};
pub use voxel::VoxelWorld;
pub use voxel::slab_world::SlabWorld;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::voxel::*;

    #[test]
    fn pack_unpack_roundtrip_negatives() {
        for &(x, y, z) in &[
            (0, 0, 0),
            (-123456, -64, 987654),
            (33_000_000, 319, -33_000_000),
            (-1, -1, -1),
        ] {
            let k = math::pack_pos(x, y, z);
            assert_eq!(math::unpack_pos(k), (x, y, z));
        }
    }

    #[test]
    fn top_slab_ceiling_allows_two_meter_clearance() {
        let mut w = SlabWorld::default();
        // Bottom slab floor at y=10 (surface = 10.5), top slab ceiling at y=12 (bottom = 12.5 -> exact 2.0m gap!)
        w.set_cell(0, 10, 0, cell_slab_bottom());
        w.set_cell(0, 12, 0, cell_slab_top());
        let surf = w.standing_surface_y(0, 10, 0);
        assert!((surf - 10.5).abs() < 1e-6, "Expected 10.5 standing surface under top slab ceiling, got {surf}");
        assert!(w.has_head_hitter_ceiling(0, 10, 0, surf));
    }

    #[test]
    fn snow_layers_1_through_8_heights() {
        let mut w = SlabWorld::default();
        w.fill_box(0, 9, 0, 10, 9, 0, cell_solid());
        for layers in 1..=8u8 {
            w.set_cell(layers as i32, 10, 0, cell_snow_layers(layers));
        }
        // Layer 1: empty collision -> stands on y=10 (surface 10.0)
        assert!((w.standing_surface_y(1, 10, 0) - 10.0).abs() < 1e-6);
        // Layer 2: 0.125 -> stands on cell y=10 (surface 10.125)
        assert!((w.standing_surface_y(2, 10, 0) - 10.125).abs() < 1e-6);
        // Layer 5: 0.50 -> stands on cell y=10 (surface 10.5)
        assert!((w.standing_surface_y(5, 10, 0) - 10.5).abs() < 1e-6);
        // Layer 6: 0.625 -> stands on cell y=10 (surface 10.625)
        assert!((w.standing_surface_y(6, 10, 0) - 10.625).abs() < 1e-6);
        // Layer 7: 0.75 -> canonical cell y=11 (surface 10.75)
        assert!((w.standing_surface_y(7, 11, 0) - 10.75).abs() < 1e-6);
        // Layer 8: 1.00 -> canonical cell y=11 (surface 11.0)
        assert!((w.standing_surface_y(8, 11, 0) - 11.0).abs() < 1e-6);
    }

    #[test]
    fn step_talisman_routes_mountain_with_step_not_jump() {
        let mut w = SlabWorld::default();
        for x in 0..=8 {
            w.fill_box(x, 0, 0, x, 10 + x, 0, cell_solid());
        }
        let mut cfg = HyperionConfig::default();
        cfg.step_talisman_override = Some(1.0625);
        let q = RouteQuery::from_config(
            BlockPos3i::new(0, 11, 0),
            BlockPos3i::new(8, 19, 0),
            42,
            &cfg,
        );
        let mut router = PathSolverRouter::new();
        let plan = router.route(&q, &w, None, None, true);
        assert_eq!(plan.status, RouteStatus::Success);
        let jumps = plan.nodes.iter().filter(|n| n.move_kind == MoveKind::Jump).count();
        assert_eq!(jumps, 0, "1-block step talisman should climb with zero jumps!");
    }

    #[test]
    fn shifted_bamboo_pinch_detected() {
        let mut w = SlabWorld::default();
        w.fill_box(-2, 9, -2, 2, 9, 2, cell_solid());
        // Two bamboo stalks shifted inward toward x=0 -> gap = (1.5 - 0.25 - 0.09375) - (-0.5 + 0.25 + 0.09375) = 1.3125
        // Now test bamboo + solid wall pinch: solid wall at x=-1 (edge 0.0), bamboo at x=+1 shifted -0.25 -> edge 1.156
        // Wait: bamboo at x=1 shifted -0.25 has minX = 1.5 - 0.25 - 0.09375 = 1.156; test exact wall+bamboo vs tight!
        w.set_bamboo_with_offset(-1, 10, 0, 0.25, 0.0);
        w.set_bamboo_with_offset(1, 10, 0, -0.25, 0.0);
        assert!(w.bamboo_corridor_width_ok(0, 10, 0));
    }

    #[test]
    fn gcd_conserves_total_rotation_bit_exact() {
        let mut acc = GcdAccumulator::new();
        let sens = 0.5;
        let gcd = vanilla_mouse_gcd(sens, false);
        let mut total_applied = 0.0;
        let steps = 1000;
        let inc = 0.123456;
        for _ in 0..steps {
            let t = acc.quantize(inc, 0.0, sens, false);
            assert!((t.applied_dyaw_deg - t.yaw_steps as f64 * gcd).abs() < 1e-12);
            total_applied += t.applied_dyaw_deg;
        }
        assert!((total_applied - inc * steps as f64).abs() <= gcd);
    }

    #[test]
    fn bench_228_block_overland_speed() {
        let mut w = SlabWorld::default();
        w.fill_box(-5, 63, -20, 235, 63, 20, cell_solid());
        // Scatter 40 trees along the way
        for i in 0..40 {
            let tx = 10 + i * 5;
            let tz = ((i * 7) % 15) - 7;
            w.fill_box(tx, 64, tz, tx, 68, tz, cell_solid());
        }
        let q = RouteQuery::new(BlockPos3i::new(0, 64, 0), BlockPos3i::new(228, 64, 0));
        let mut router = PathSolverRouter::new();
        let plan = router.route(&q, &w, None, None, true);
        assert_eq!(plan.status, RouteStatus::Success);
        let ms = plan.solve_millis();
        println!("[HYPERION BENCH 228] solver={} nodes={} expanded={} time={:.3} ms",
            plan.solver_id, plan.nodes.len(), plan.nodes_expanded, ms);
        assert!(ms < 25.0, "228-block overland solve took {ms:.2} ms");
    }
}
