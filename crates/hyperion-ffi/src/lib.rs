//! Portable C99 ABI (`libhyperion_ffi.so` / `hyperion_ffi.dll`) for:
//! - Rust clients (linking `hyperion-core` directly or via C ABI)
//! - Java 25 Fabric via `java.lang.foreign` Panama FFM (zero JNI boilerplate)
//! - C / C++ / Zig native integrations

#![allow(clippy::missing_safety_doc)]

use std::slice;

use hyperion_core::config::{CalibratedParams, HyperionConfig};
use hyperion_core::exec::MovementInputState;
use hyperion_core::exec::executor::{ExecDebugSnapshot, HyperionExecutor, PlayerSnapshot};
use hyperion_core::math::BlockPos3i;
use hyperion_core::rotation::steerer::AimStepResult;
use hyperion_core::voxel::SlabWorld;

pub const HYPERION_ABI_VERSION: u32 = 1;

/// Flat C-compatible configuration struct.
#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct FfiConfig {
    pub heatness: f32,
    pub variation_strength: f32,
    pub wall_cost: f32,
    pub jump_cost: f32,
    pub drop_cost: f32,
    pub goal_weight: f32,
    /// `<= 0.0` means auto-read native `PlayerSnapshot.native_step_height`;
    /// `> 0.0` (e.g. `1.0625`) overrides with explicit 1-block auto-step talisman height.
    pub step_talisman_override: f32,
    pub enable_sprint: u8,
    pub enable_sprint_jump: u8,
    pub enable_head_hitter_boost: u8,
    pub enable_sprint_swim: u8,
    pub enable_early_jumps: u8,
    pub enable_no_sneak_parkour: u8,
    pub enable_human_look: u8,
    pub enable_neural_gaze: u8,
    pub enable_auto_repath: u8,
    pub enable_fallback_solvers: u8,
    pub _pad: [u8; 2],
    pub surprise_reaction_median_ms: f32,
    pub surprise_reaction_min_ms: f32,
    pub surprise_reaction_max_ms: f32,
    pub calibrated: CalibratedParams,
}

impl From<&HyperionConfig> for FfiConfig {
    fn from(c: &HyperionConfig) -> Self {
        Self {
            heatness: c.heatness,
            variation_strength: c.variation_strength,
            wall_cost: c.wall_cost,
            jump_cost: c.jump_cost,
            drop_cost: c.drop_cost,
            goal_weight: c.goal_weight,
            step_talisman_override: c.step_talisman_override.unwrap_or(0.0),
            enable_sprint: c.enable_sprint as u8,
            enable_sprint_jump: c.enable_sprint_jump as u8,
            enable_head_hitter_boost: c.enable_head_hitter_boost as u8,
            enable_sprint_swim: c.enable_sprint_swim as u8,
            enable_early_jumps: c.enable_early_jumps as u8,
            enable_no_sneak_parkour: c.enable_no_sneak_parkour as u8,
            enable_human_look: c.enable_human_look as u8,
            enable_neural_gaze: c.enable_neural_gaze as u8,
            enable_auto_repath: c.enable_auto_repath as u8,
            enable_fallback_solvers: c.enable_fallback_solvers as u8,
            _pad: [0; 2],
            surprise_reaction_median_ms: c.surprise_reaction_median_ms,
            surprise_reaction_min_ms: c.surprise_reaction_min_ms,
            surprise_reaction_max_ms: c.surprise_reaction_max_ms,
            calibrated: c.calibrated,
        }
    }
}

impl FfiConfig {
    fn to_hyperion(&self) -> HyperionConfig {
        let mut cfg = HyperionConfig::default();
        cfg.heatness = self.heatness;
        cfg.variation_strength = self.variation_strength;
        cfg.wall_cost = self.wall_cost;
        cfg.jump_cost = self.jump_cost;
        cfg.drop_cost = self.drop_cost;
        cfg.goal_weight = self.goal_weight;
        cfg.step_talisman_override = if self.step_talisman_override > 0.1 {
            Some(self.step_talisman_override)
        } else {
            None
        };
        cfg.enable_sprint = self.enable_sprint != 0;
        cfg.enable_sprint_jump = self.enable_sprint_jump != 0;
        cfg.enable_head_hitter_boost = self.enable_head_hitter_boost != 0;
        cfg.enable_sprint_swim = self.enable_sprint_swim != 0;
        cfg.enable_early_jumps = self.enable_early_jumps != 0;
        cfg.enable_no_sneak_parkour = self.enable_no_sneak_parkour != 0;
        cfg.enable_human_look = self.enable_human_look != 0;
        cfg.enable_neural_gaze = self.enable_neural_gaze != 0;
        cfg.enable_auto_repath = self.enable_auto_repath != 0;
        cfg.enable_fallback_solvers = self.enable_fallback_solvers != 0;
        cfg.surprise_reaction_median_ms = self.surprise_reaction_median_ms;
        cfg.surprise_reaction_min_ms = self.surprise_reaction_min_ms;
        cfg.surprise_reaction_max_ms = self.surprise_reaction_max_ms;
        cfg.calibrated = self.calibrated;
        cfg
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn hyperion_version_abi() -> u32 {
    HYPERION_ABI_VERSION
}

#[unsafe(no_mangle)]
pub extern "C" fn hyperion_default_config() -> FfiConfig {
    FfiConfig::from(&HyperionConfig::default())
}

// ==================== SlabWorld Lifecycle & Ingestion ====================

#[unsafe(no_mangle)]
pub extern "C" fn hyperion_world_new() -> *mut SlabWorld {
    Box::into_raw(Box::new(SlabWorld::default()))
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn hyperion_world_free(world: *mut SlabWorld) {
    if !world.is_null() {
        unsafe { drop(Box::from_raw(world)) };
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn hyperion_world_clear(world: *mut SlabWorld) {
    if let Some(w) = unsafe { world.as_mut() } {
        *w = SlabWorld::default();
    }
}

/// Zero-copy 16x16x16 slab ingest: `cells_4096` must point to 4096 packed `u32` cells
/// indexed by `((x & 15) << 8) | ((z & 15) << 4) | (y & 15)`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn hyperion_world_push_slab(
    world: *mut SlabWorld,
    sx: i32,
    sy: i32,
    sz: i32,
    cells_4096: *const u32,
) {
    if world.is_null() || cells_4096.is_null() {
        return;
    }
    let w = unsafe { &mut *world };
    let sl = unsafe { slice::from_raw_parts(cells_4096, 4096) };
    let mut arr = [0u32; 4096];
    arr.copy_from_slice(sl);
    w.insert_slab_raw(sx, sy, sz, &arr);
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn hyperion_world_set_cell(
    world: *mut SlabWorld,
    x: i32,
    y: i32,
    z: i32,
    packed_cell: u32,
) {
    if let Some(w) = unsafe { world.as_mut() } {
        w.set_cell(x, y, z, packed_cell);
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn hyperion_world_set_bamboo_offset(
    world: *mut SlabWorld,
    x: i32,
    y: i32,
    z: i32,
    ox: f32,
    oz: f32,
) {
    if let Some(w) = unsafe { world.as_mut() } {
        w.set_bamboo_with_offset(x, y, z, ox, oz);
    }
}

// ==================== HyperionExecutor Lifecycle & Execution ====================

#[unsafe(no_mangle)]
pub unsafe extern "C" fn hyperion_exec_new(
    cfg: *const FfiConfig,
    seed: u64,
) -> *mut HyperionExecutor {
    let hcfg = if cfg.is_null() {
        HyperionConfig::default()
    } else {
        unsafe { (*cfg).to_hyperion() }
    };
    Box::into_raw(Box::new(HyperionExecutor::new(hcfg, seed)))
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn hyperion_exec_free(exec: *mut HyperionExecutor) {
    if !exec.is_null() {
        unsafe { drop(Box::from_raw(exec)) };
    }
}

/// Loads trained `HYPG` v1 neural gaze weights from memory buffer. Returns `0` on success, `-1` on error.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn hyperion_exec_load_gaze_weights(
    exec: *mut HyperionExecutor,
    ptr: *const u8,
    len: usize,
) -> i32 {
    if exec.is_null() || ptr.is_null() || len < 20 {
        return -1;
    }
    let ex = unsafe { &mut *exec };
    let bytes = unsafe { slice::from_raw_parts(ptr, len) };
    if ex.load_neural_gaze_weights(bytes).is_ok() {
        0
    } else {
        -1
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn hyperion_exec_set_step_talisman(
    exec: *mut HyperionExecutor,
    override_step_height: f32,
) {
    if let Some(ex) = unsafe { exec.as_mut() } {
        ex.config.step_talisman_override = if override_step_height > 0.1 {
            Some(override_step_height)
        } else {
            None
        };
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn hyperion_exec_set_heatness(
    exec: *mut HyperionExecutor,
    heatness: f32,
) {
    if let Some(ex) = unsafe { exec.as_mut() } {
        if heatness.is_finite() {
            ex.config.heatness = heatness.clamp(0.0, 1.0);
        }
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn hyperion_exec_set_goal_radius(
    exec: *mut HyperionExecutor,
    radius: f32,
) {
    if let Some(ex) = unsafe { exec.as_mut() } {
        if radius.is_finite() {
            ex.config.goal_radius = radius.clamp(0.0, 16.0);
        }
    }
}

/// Writes active route cursor/total and up to `max_nodes` `[wx, surface_y, wz, move_kind]` floats.
/// Returns the number of nodes written.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn hyperion_exec_get_route_info(
    exec: *const HyperionExecutor,
    out_cursor: *mut u32,
    out_total: *mut u32,
    out_nodes_xyzk: *mut f32,
    max_nodes: u32,
) -> u32 {
    let Some(ex) = (unsafe { exec.as_ref() }) else {
        return 0;
    };
    let Some(ref plan) = ex.active_plan else {
        if !out_cursor.is_null() {
            unsafe { *out_cursor = 0 };
        }
        if !out_total.is_null() {
            unsafe { *out_total = 0 };
        }
        return 0;
    };
    let n = plan.nodes.len();
    if !out_cursor.is_null() {
        unsafe { *out_cursor = ex.cursor_index as u32 };
    }
    if !out_total.is_null() {
        unsafe { *out_total = n as u32 };
    }
    if out_nodes_xyzk.is_null() || max_nodes == 0 || n == 0 {
        return 0;
    }
    let start = ex.cursor_index.min(n - 1);
    let count = (n - start).min(max_nodes as usize);
    let dst = unsafe { slice::from_raw_parts_mut(out_nodes_xyzk, count * 4) };
    for i in 0..count {
        let node = &plan.nodes[start + i];
        dst[i * 4] = node.wx as f32;
        dst[i * 4 + 1] = node.surface_y as f32;
        dst[i * 4 + 2] = node.wz as f32;
        dst[i * 4 + 3] = (node.move_kind as u8) as f32;
    }
    count as u32
}

/// Returns exact Rust path calculation time in nanoseconds for the active plan (0 if none).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn hyperion_exec_last_solve_nanos(exec: *const HyperionExecutor) -> u64 {
    let Some(ex) = (unsafe { exec.as_ref() }) else {
        return 0;
    };
    ex.active_plan.as_ref().map(|p| p.solve_nanos).unwrap_or(0)
}

/// Fills a zero-allocation `ExecDebugSnapshot` struct with internal planner & sprint-jump diagnostics.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn hyperion_exec_get_debug(
    exec: *const HyperionExecutor,
    out_dbg: *mut ExecDebugSnapshot,
) -> i32 {
    let Some(ex) = (unsafe { exec.as_ref() }) else {
        return -1;
    };
    if out_dbg.is_null() {
        return -2;
    }
    unsafe {
        *out_dbg = ex.debug_snapshot();
    }
    0
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn hyperion_exec_start(
    exec: *mut HyperionExecutor,
    player: *const PlayerSnapshot,
    gx: i32,
    gy: i32,
    gz: i32,
    world: *const SlabWorld,
) -> i32 {
    if exec.is_null() || player.is_null() || world.is_null() {
        return 0;
    }
    let ex = unsafe { &mut *exec };
    let p = unsafe { &*player };
    let w = unsafe { &*world };
    if ex.start_to(p, BlockPos3i::new(gx, gy, gz), w, None) {
        1
    } else {
        0
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn hyperion_exec_notify_block(
    exec: *mut HyperionExecutor,
    x: i32,
    y: i32,
    z: i32,
    became_solid: u8,
) {
    if let Some(ex) = unsafe { exec.as_mut() } {
        ex.notify_block_changed(BlockPos3i::new(x, y, z), became_solid != 0);
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn hyperion_exec_tick(
    exec: *mut HyperionExecutor,
    player: *const PlayerSnapshot,
    world: *const SlabWorld,
    out_state: *mut u8,
) -> MovementInputState {
    if exec.is_null() || player.is_null() || world.is_null() {
        if !out_state.is_null() {
            unsafe { *out_state = 4 };
        }
        return MovementInputState::NONE;
    }
    let ex = unsafe { &mut *exec };
    let p = unsafe { &*player };
    let w = unsafe { &*world };
    let inp = ex.tick(p, w);
    if !out_state.is_null() {
        unsafe { *out_state = ex.state as u8 };
    }
    inp
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn hyperion_exec_step_camera(
    exec: *mut HyperionExecutor,
    player: *const PlayerSnapshot,
    rx: f64,
    ry: f64,
    rz: f64,
    dt_sec: f64,
    sensitivity: f64,
    scoping: u8,
    world: *const SlabWorld,
) -> AimStepResult {
    if exec.is_null() || player.is_null() || world.is_null() {
        return AimStepResult::default();
    }
    let ex = unsafe { &mut *exec };
    let p = unsafe { &*player };
    let w = unsafe { &*world };
    ex.step_camera(p, rx, ry, rz, dt_sec, sensitivity, scoping != 0, w)
}

#[cfg(test)]
mod tests {
    use super::*;
    use hyperion_core::voxel::cell_solid;

    #[test]
    fn ffi_abi_runtime_roundtrip() {
        assert_eq!(hyperion_version_abi(), 1);
        assert_eq!(std::mem::size_of::<ExecDebugSnapshot>(), 112);

        let cfg = hyperion_default_config();
        assert!((cfg.heatness - 0.5).abs() < 1e-5);

        unsafe {
            let world = hyperion_world_new();
            assert!(!world.is_null());
            for x in -2..=12 {
                for z in -2..=2 {
                    hyperion_world_set_cell(world, x, 64, z, cell_solid());
                }
            }

            let exec = hyperion_exec_new(&cfg, 42);
            assert!(!exec.is_null());
            hyperion_exec_set_goal_radius(exec, 1.5);

            let player = PlayerSnapshot {
                x: 0.5,
                y: 65.0,
                z: 0.5,
                yaw: -90.0,
                on_ground: true,
                ..Default::default()
            };
            let ok = hyperion_exec_start(exec, &player, 10, 65, 0, world);
            assert_eq!(ok, 1, "expected FFI start route to succeed");

            let mut state = 0u8;
            let inp = hyperion_exec_tick(exec, &player, world, &mut state);
            assert_eq!(state, 1, "expected Executing state");
            assert!(inp.forward, "expected forward key held toward +X goal");

            let aim = hyperion_exec_step_camera(exec, &player, player.x, player.y, player.z, 1.0 / 60.0, 0.5, 0, world);
            assert!(aim.yaw.is_finite() && aim.pitch.is_finite());

            let mut dbg = ExecDebugSnapshot::default();
            assert_eq!(hyperion_exec_get_debug(exec, &mut dbg), 0);
            assert_eq!(dbg.state, 1);
            assert!(dbg.route_len >= 2);

            hyperion_exec_free(exec);
            hyperion_world_free(world);
        }
    }
}
