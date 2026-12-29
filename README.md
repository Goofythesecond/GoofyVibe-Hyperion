# Hyperion Pathfinder

A portable, zero-dependency Rust survival pathfinder, Minecraft `26.3` physics simulator, C99 FFI library, and Fabric `26.3` client mod designed around **humanized gamer movement** rather than rigid waypoint chasing.

Hyperion pairs a multi-solver comfort path planner with a short-horizon physics rollout controller (`MpcFlowController`), a continuous mouse-first steering & biomechanically grounded neuromotor rotation engine (`HumanLookSteerer`), and clean world-space visuals (elevated ambient wisps and a rotating 3D checkpoint).

---

## Highlights

- **Comfort-First Hierarchical Planning**: 10 specialized solvers (`DirectLine`, `ShortRange`, `StairSlab`, `VerticalClimb`, `Obstacle`, `Bamboo`, `Water`, `Flight`, `HumanFlow`, `LongRange`) backed by a generation-stamped SoA A\* arena, an 8x8 coarse comfort macro-graph, speed-scaled wall clearance costs, any-angle string pulling (`AnyAngleSmoother`), and obstacle clearance nudging.
- **Mouse-First Short-Horizon MPC Flow**: Demotes A\* nodes to a loose corridor and rolls out 18 stacked motion primitives `7` ticks ahead (`< 0.25 ms`, zero heap allocation) against `VoxelWorld` collisions, 4-corner hazards, overhangs, and step heights—keeping `W + CTRL` fluidly held while steering around trees and terrain with smooth mouse arcs.
- **Biomechanically Grounded Camera & Rotation**: Unified MPC target blending, a 20 Hz pure-Rust 2-layer GRU gaze policy (`NeuralGazePolicy`, 167 KB `HYPG` v1 weights), periodic curiosity glances on calm stretches, Flash-Hogan C2 minimum-jerk velocity profiles, Ornstein-Uhlenbeck signal-dependent motor noise, 8.4–11.6 Hz wrist tremor, and bit-exact vanilla Minecraft sensitivity GCD quantization (`GcdAccumulator`).
- **Full Survival Tech & Movement Regimes**:
  - **Vanilla / Speed I / Speed II**: Non-metronomic sprint-jumping, active 2-high ceiling **head-hitter hopping** (`10.08 b/s`), zero-sneak 1-block parkour pulse control, and early in-stride `+1` jumps.
  - **High Speed (220%–500%+) & Jump Boost I–V**: Grounded sprint flow, wide curve clearance, multi-block cliff vaults, and air-physics overshoot braking.
  - **1-Block Step Talisman (`STEP_HEIGHT`)**: Auto-detects native `Attributes.STEP_HEIGHT` (plus optional override) to climb 1-block terrain and mountains without unnecessary jumps.
  - **Edge Cases**: Submerged MC 1.13+ sprint-swimming, ladders/vines/scaffolding, lily pads, top slabs (`FLAG_TOP_HALF_ONLY`), 1–8 layer snow, shifted bamboo hitbox offsets, cobwebs, sweet berries, and ice.
- **Clean Ambient Visuals (Fabric `26.3`)**: Elevated Catmull-Rom curve with flowing warm-ivory & honey-gold ambient wisps (`ParticleTypes.END_ROD` motes), a thin gold goal-radius ring with cardinal ticks, a floating rotating 3D octahedron checkpoint, and a minimal corner pill HUD (`clean`, `verbose`, and `off` modes).

---

## Repository Layout

| Path | Purpose |
| --- | --- |
| [`crates/hyperion-core`](crates/hyperion-core) | Zero-dependency Rust pathfinder, voxel representation, MPC flow controller, key planner, and neuromotor rotation engine |
| [`crates/hyperion-ffi`](crates/hyperion-ffi) | Lean C99 ABI shared library (`libhyperion_ffi.so` / `hyperion_ffi.dll`) and [`hyperion.h`](crates/hyperion-ffi/include/hyperion.h) |
| [`crates/hyperion-sim`](crates/hyperion-sim) | Headless MC `26.3` physics simulator, 36 survival arenas, 12 adversarial node-skipping courses, 10-biome generator, and `hyperion-bench` CLI |
| [`fabric-mod`](fabric-mod) | Minecraft `26.3` Fabric client mod calling Rust natively via Java 25 Panama FFM (zero JNI) |
| [`scripts/extract_mc_world.py`](scripts/extract_mc_world.py) | Converts real Minecraft `26.3` Anvil `.mca` region saves into compact `HSW1` binary fixtures |
| [`docs`](docs) | Architecture, movement/humanization, Fabric/FFI integration, and simulation/benchmark documentation |

---

## Benchmark Results

Measured in `--release` on `hyperion-core` / `hyperion-sim`:

| Suite | Result | Notes |
| --- | --- | --- |
| Unit Tests (`cargo test --workspace --release`) | **26 / 26 passed** | 8 `hyperion-core`, 1 `hyperion-ffi`, 17 `hyperion-sim` (0 warnings) |
| 36-Arena Survival Gauntlet | **36 / 36 arrived (36 / 36 clean)** | Avg tick `163.2 µs`, avg frame `23.3 µs`, avg speed `7.24 b/s`, `0` ground sneak |
| Adversarial Node-Skipping Gauntlet | **12 / 12 arrived** | Avg speed `8.53 b/s`, `0` replans, `2` total backtrack ticks across knockbacks/hijacks/lag glides |
| Procedural 10-Biome Stress (200 worlds) | **197 / 200 arrived (98.5%), 174 / 200 clean (87.0%)** | Avg speed `10.12 b/s`, `2.44` bonks/run, `0` ground sneak |
| Real MC `26.3` Overworld Wander (200 legs) | **187 / 200 arrived (93.5%), 134 / 200 clean (67.0%)** | Avg tick `226.0 µs`, avg speed `8.39 b/s`, `0` ground sneak |

---

## Quick Start

### Prerequisites
- **Rust** toolchain supporting edition `2024` (optional `x86_64-pc-windows-gnu` target + `mingw-w64` for Windows `.dll` cross-compilation)
- **Java 25** (required by `fabric-mod` for `java.lang.foreign` Panama FFM and Minecraft `26.3`)
- **Python 3** (only if extracting Anvil `.mca` chunks with `scripts/extract_mc_world.py`)

### Run Rust Tests & Benchmarks
```bash
cargo test --workspace --release
cargo run --release -p hyperion-sim --bin hyperion-bench -- --all-arenas
cargo run --release -p hyperion-sim --bin hyperion-bench -- --no-arenas --adversarial
```

### Build Native FFI Libraries
```bash
# Linux shared library -> target/x86_64-unknown-linux-gnu/release/libhyperion_ffi.so
cargo build --release -p hyperion-ffi --target x86_64-unknown-linux-gnu

# Windows DLL (cross-compiled from Linux) -> target/x86_64-pc-windows-gnu/release/hyperion_ffi.dll
cargo build --release -p hyperion-ffi --target x86_64-pc-windows-gnu
```

### Build & Run the Fabric `26.3` Dev Client
Build `libhyperion_ffi.so` (and/or `hyperion_ffi.dll`) first so Gradle packages the native libraries inside `natives/`:
```bash
cd fabric-mod
./gradlew build --no-daemon
./gradlew runClient --no-daemon
```
The compiled mod JAR is output to `fabric-mod/build/libs/hyperion-fabric-0.1.0+mc26.3.jar`.

---

## In-Game Commands

| Command | Description |
| --- | --- |
| `/hyperion goto <x> <y> <z> [radius]` | Route to world coordinates with optional arrival radius |
| `/hyperion here <dx> <dy> <dz> [radius]` | Route relative to current position |
| `/hyperion radius [blocks]` | Get or set default arrival radius (`0.0–12.0`, default `2.0`) |
| `/hyperion wander [radius]` | Continuously pick random safe surface points within `12–120` blocks |
| `/hyperion visuals <clean\|verbose\|off>` | Switch between ambient wisps + checkpoint (`clean`), full telemetry (`verbose`), or hidden (`off`) |
| `/hyperion talisman <on\|off\|height>` | Override 1-block auto-step height (`off` reads native `Attributes.STEP_HEIGHT`) |
| `/hyperion heat <0.0..1.0>` | Adjust human style heatness (`0.0` relaxed comfort, `0.5` balanced, `1.0` aggressive) |
| `/hyperion status` / `/hyperion stop` | Inspect route state or stop active pathing |
| `/hyperion test <speed\|jump\|step\|swim\|feed\|preset>` | Apply client/server test effects or presets (`vanilla`, `speed2`, `talisman`, `galatea`, `mach5`, `reset`) |
| `/hyperion debug <on\|verbose\|off\|dump\|resync>` | Toggle visuals, dump tick diagnostics to chat, or resync nearby chunks |

---

## Documentation

- [Architecture & Execution Pipeline](docs/architecture.md)
- [Movement Regimes & Humanization](docs/movement-and-humanization.md)
- [Fabric 26.3 Mod & C99 FFI Integration](docs/fabric-mod-and-ffi.md)
- [Simulation Suite & Benchmarks](docs/simulation-and-benchmarks.md)

---

## License

Released under the [MIT License](LICENSE).
