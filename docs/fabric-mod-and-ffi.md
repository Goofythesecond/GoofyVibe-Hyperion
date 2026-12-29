# Fabric 26.3 Mod & C99 FFI Integration

Hyperion runs natively inside Minecraft `26.3` (Fabric, Java 25) with **zero JNI boilerplate** by loading `libhyperion_ffi.so` / `hyperion_ffi.dll` through `java.lang.foreign` Panama FFM. The same shared library and C99 header (`crates/hyperion-ffi/include/hyperion.h`) can be embedded into C, C++, Zig, or native Rust hosts.

---

## Fabric Mod Architecture (`fabric-mod/`)

### Native Bridge (`HyperionNative.java`)
- Extracts the bundled platform shared library (`natives/linux-x86_64/libhyperion_ffi.so` or `natives/windows-x86_64/hyperion_ffi.dll`) from mod resources (with local `target/` fallback during dev runs) and binds C functions via `Linker.nativeLinker()`.
- Uses pre-allocated persistent `Arena.ofShared()` buffers for `HyperionPlayerSnapshot`, `HyperionExecDebugSnapshot` (`112` bytes), `4096`-int slab transfers, and route node queries so per-tick execution stays allocation-light.

### World Sync (`FabricSlabSync.java`)
- Translates Minecraft `BlockState` / `VoxelShape` instances into Hyperion's 32-bit packed words—preserving stairs direction, top/bottom slabs (`FLAG_TOP_HALF_ONLY`), snow layers `1–8`, bamboo XZ offsets, ladders, vines, scaffolding, cobwebs, lily pads, ice, and hazards.
- Incrementally syncs chunks on load (`ClientChunkEvents.CHUNK_LOAD`), chunk boundary crossings, and single block updates (`ClientLevelMixin` -> `onBlockChanged` -> `hyperion_exec_notify_block`).

### Execution & Mixins (`HyperionClientController.java`)
- **20 Hz Client Tick**: Pushes live `LocalPlayer` position, velocity, attributes (`MOVEMENT_SPEED`, `STEP_HEIGHT`, `JUMP_STRENGTH`, `GRAVITY`, `SAFE_FALL_DISTANCE`, `WATER_MOVEMENT_EFFICIENCY`), potion effects, and hunger/air supply -> drives vanilla `KeyMapping` presses.
- **Render Frame (`GameRendererMixin`)**: Calls `hyperion_exec_step_camera` with interpolated position (`partialTick`), delta time, and live mouse sensitivity + scoping state, applying exact vanilla integer GCD steps via `player.turn(dx, dy)`.

### Elevated Ambient Wisps & Checkpoint Renderer (`HyperionDebugRenderer.java`)
Triggered from `DebugRendererMixin`:
- **`CLEAN` (default)**:
  - Resamples the active route into a smooth Catmull-Rom curve elevated above the terrain (`+0.68 m` ground, `+1.05 m` jumps, `+0.52 m` swim/climb).
  - Draws a whisper-faint warm-ivory filament (`width = 1.05f` with near/far alpha fade) and flowing warm-ivory / honey-gold **ambient wisps** (`2.35 b/s`, sinusoidal float/drift/breath, 2-segment curved tails) paired with subtle `ParticleTypes.END_ROD` motes.
  - Renders a warm-gold goal arrival ring with 4 cardinal tick marks, a floating rotating 3D octahedron checkpoint with 2 orbiting companion wisps, an understated distance label beyond `4.5 m`, and a compact single-line corner pill when active.
- **`VERBOSE`**: Overlays raw target vectors, velocity arrows, and the 5-line diagnostic HUD (`speed regime`, `step height`, `solve/tick µs`, `sprint-jump blocker mask`, `bonks`, `replans`).
- **`OFF`**: Disables gizmos and HUD.

JSONL debug logs for every live run are automatically written under `fabric-mod/run/hyperion-debug/` (`HyperionDebugRecorder.java`).

---

## C99 FFI Integration (`crates/hyperion-ffi`)

Include [`crates/hyperion-ffi/include/hyperion.h`](../crates/hyperion-ffi/include/hyperion.h) and link `libhyperion_ffi.so` (Linux) or `hyperion_ffi.dll` (Windows):

```c
#include "hyperion.h"

HyperionWorld* world = hyperion_world_new();
HyperionConfig cfg = hyperion_default_config();
HyperionExecutor* exec = hyperion_exec_new(&cfg, 42);
hyperion_exec_set_goal_radius(exec, 2.0f);

// Push 16x16x16 slabs or individual cells, then call hyperion_exec_start(...)
// Loop at 20 Hz:
uint8_t exec_state = 0;
HyperionMovementInput keys = hyperion_exec_tick(exec, &player, world, &exec_state);

// Loop every render frame:
HyperionAimStep aim = hyperion_exec_step_camera(exec, &player, rx, ry, rz, dt, sens, 0, world);

hyperion_exec_free(exec);
hyperion_world_free(world);
```

### ABI Lifecycle Summary
- `hyperion_version_abi()` -> returns `1`
- `hyperion_world_new` / `hyperion_world_free` / `hyperion_world_clear`
- `hyperion_world_push_slab` / `hyperion_world_set_cell` / `hyperion_world_set_bamboo_offset`
- `hyperion_exec_new` / `hyperion_exec_free` / `hyperion_exec_load_gaze_weights`
- `hyperion_exec_set_step_talisman` / `hyperion_exec_set_heatness` / `hyperion_exec_set_goal_radius`
- `hyperion_exec_start` / `hyperion_exec_notify_block` / `hyperion_exec_tick` / `hyperion_exec_step_camera`
- `hyperion_exec_get_route_info` / `hyperion_exec_last_solve_nanos` / `hyperion_exec_get_debug`
