# Architecture & Execution Pipeline

Hyperion separates global terrain planning from sub-second local physics flow and render-rate camera kinematics. Everything in `crates/hyperion-core` compiles with **zero external runtime crates**, making it fast, deterministic, and portable across native Rust hosts and foreign runtimes.

```mermaid
flowchart TD
    W["SlabWorld (16x16x16 bit-packed u32 cells)"] --> R["PathSolverRouter (10 specialized solvers)"]
    R --> G["CoarseComfortGraph (8x8 chunk-surface spine)"]
    G --> A["A* SoA Arena + Open-Addressed Hash + 4-ary Heap"]
    A --> S["AnyAngleSmoother + Clearance Nudge"]
    S --> K["NodeSkipper (4-stage forward re-anchoring & lookahead)"]
    K --> C["CollisionAwareness (feelers, drop guard, snag window)"]
    C --> M["MpcFlowController (18 primitives x 7 ticks)"]
    M --> P["KeyHoldPlanner (regime keys, jumps, sprint-swim)"]
    M --> L["HumanLookSteerer (MPC blend + 20 Hz GRU + C2 + GCD)"]
    C -->|Blocked / off-route| E["ElasticCorridorTracker (255ms surprise delay + forward rejoin)"]
```

---

## 1. Compact Voxel Storage (`crates/hyperion-core/src/voxel`)

World blocks are stored in `SlabWorld` as 64-byte cache-line-aligned `16×16×16` slabs (`16 KB` per populated section) indexed by a custom `u64` hash map (`FastU64Hasher`). Each block cell packs collision geometry and traversal traits into a single `u32`:

- Bits `0..7` (`HEIGHT_MASK`): quantized collision height (`0..128` for `1.0`, `64` for `0.5` slabs, `192` for `1.5` fences).
- Bit `8` (`FLAG_LOADED`) & Bit `30` (`FLAG_SAMPLED`): chunk/cell availability markers.
- Geometric & material flags: `FLAG_STAIR_OR_SLAB`, `FLAG_WATER`, `FLAG_HAZARD`, `FLAG_CLIMBABLE`, `FLAG_VINE`, `FLAG_PENALTY_HIGH`, `FLAG_PENALTY_LOW`, `FLAG_BOTTOM_STAIR`, `FLAG_SCAFFOLDING`, `FLAG_UNSTANDABLE`, `FLAG_NO_JUMP`, `FLAG_BAMBOO`, `FLAG_ICE`, `FLAG_SOFT_LAND`, `FLAG_BUBBLE_UP`, `FLAG_PENALTY_EXTREME`, `FLAG_SNOW_LAYER`, `FLAG_LADDER`, `FLAG_LILY_PAD`.
- Bit `31` (`FLAG_TOP_HALF_ONLY`): distinguishes top slabs, upside-down stairs, and top trapdoors (`min_y = 0.5`) so bottom slabs (`y + 0.5`) under top slabs (`y + 2.5`) preserve full `2.0 m` clearance.

`SlabWorld` also exports a binary `HSW1` serialization format (`save_hsw` / `load_hsw`) preserving slabs and explicit bamboo offsets for offline benchmarks.

---

## 2. Hierarchical Search & Smoothing (`crates/hyperion-core/src/search`)

### Fast A\* Arena (`astar.rs`)
- Thread-local Structure-of-Arrays (SoA) node arena with generation stamps (`O(1)` reset without zeroing buffers).
- Power-of-2 open-addressed hash table (`<= 0.50` load factor) and 4-ary min-heap (`d = 4`).
- Directional turn-cost lookup table, stagnation early-abort, and partial-prefix fallback when goals are unreachable or out of loaded range.

### 8×8 Coarse Macro-Graph (`coarse_graph.rs`)
- Builds an 8-block overland macro spine for longer routes (`>= 24` blocks), favoring wide open terrain, head-hitter tunnels, and dry ridges while pruning fine A\* expansions.

### 10 Specialized Solvers (`solvers.rs` & `router.rs`)
`PathSolverRouter` evaluates a quick `TerrainProbe` around start/goal and picks the best solver with automatic hysteresis and fallback chaining:
1. `DirectLineSolver` — zero-allocation fast path when an unobstructed step-height-valid line exists.
2. `ShortRangeSolver` — low-latency local A\* for short hops.
3. `StairSlabSolver` — smooth `Step`-preferring solver for slabs and stairs.
4. `VerticalClimbSolver` — ladders, vines, Jump Boost ascents, and controlled multi-block drops.
5. `ObstacleSolver` — tight fences, walls, low ceilings, and slalom gaps.
6. `BambooSolver` — checks exact deterministic `±0.25 m` XZ bamboo stalk offsets for true `>= 0.60 m` hitbox clearance.
7. `WaterSolver` — 1-block-submerged sprint-swim channels, bubble columns, and shoreline exits.
8. `FlightSolver` — 26-connected 3D creative flight.
9. `HumanFlowSolver` — macro-spine-guided overland flow with comfort margins.
10. `LongRangeSolver` — weighted A\* fallback for large mixed terrain.

### Any-Angle Smoothing & Clearance Nudging (`smoother.rs`)
`smooth_any_angle` pulls walkable `Walk`/`Step` spans into smooth chords verified for step continuity, `0.35 m` shoulders, headroom, and `0.72 m` cobweb margins while keeping `Jump`, `Drop`, `Climb`, `Swim`, and `Fly` vertices pinned. Finally, `nudge_waypoints_for_clearance` shifts interior waypoints up to `0.26 m` away from one-sided walls, trunks, fences, bamboo, or hazards.

---

## 3. Survival Execution Loop (`crates/hyperion-core/src/exec`)

Running at 20 Hz inside `HyperionExecutor::tick()`:

1. **Cursor Skipping (`skipper.rs`)**: `evaluate_skip` advances past reached or overshot nodes, runs a 4-stage forward re-anchoring scanner across up to `+20` nodes (recovering cleanly from knockbacks, lag glides, S-curve shortcuts, and water drift), and extracts lookahead flags (`head_hitter_runway`, `early_climb_jump_ready`, `sprint_swim_depth_ok`, `upcoming_talisman_step_soon`, `on_lily_pad_chain`).
2. **Collision Awareness (`collision.rs`)**: Maintains a 40-tick sliding progress window, shoulder & tall-obstacle feelers, stepped velocity raycasts, momentum-predicted drop guards (including ice braking), vine snag escapes, and off-route drift checks.
3. **Short-Horizon MPC Flow (`mpc_flow.rs`)**:
   - Evaluates **18 zero-allocation stacked primitives** over a `7`-tick physics horizon:
     - `0..=8`: `W + Sprint` smooth mouse arcs anchored around corridor heading (`±9°`, `±18°`, `±28°`, `±40°`, `0°`).
     - `9..=10`: Direct corridor carrot pursuit (`22°/t` and `34°/t`).
     - `11..=12`: Mouse-first subtle `W+A` / `W+D` sidestep flow.
     - `13..=15`: Open sprint-jump candidates (`-10°`, `0°`, `+10°`) enabled only when ceiling clearance, step height, runway, and turn angle permit.
     - `16..=17`: Controlled coast (`EaseCoast`) and narrow-corridor counter-brake (`BackBrake`).
   - Scores each rollout for forward corridor progress, lateral comfort band, wall-hug avoidance, 4-corner hazard & near-hazard avoidance, immediate cliff/overhang safety, and action-commitment hysteresis.
   - Bypasses cleanly for `Swim`, `Climb`, `Fly`, gap jumps, lily-pad chains, vine/drop guards, multi-block climbs, sheer void tightropes (`has_void_cliff_edge`), active wall snags, and airborne Jump Boost goal approaches.
4. **Keyboard Planner (`key_planner.rs`)**: Applies MPC decisions on open ground flow while handling exact `AirPhysics` zero-sneak parkour pulses, Jump Boost chasm control, head-hitter hopping, sprint-swim submergence, ladders/scaffolding, and speed-regime sprinting.
5. **Elastic Recovery (`elastic.rs`)**: Buffers unexpected world mutations behind a log-normal human reaction delay (`210–325 ms`, median `255 ms`) and prioritizes local forward spline rejoins (`cursor + 4..12`) before resorting to a full replan.

---

## 4. Camera & Rotation Pipeline (`crates/hyperion-core/src/rotation`)

Running every render frame (`step_camera()` at 60–240+ Hz):

- **Target Blending (`steerer.rs`)**: Blends Salvucci-Gray two-point curve lookahead with MPC flow steering urgency, applies velocity-coupled lazy overshoot on `> 50°` turns, adds jump-bob-immune pitch tracking (including sprint-swim dive pitch), and triggers bounded periodic curiosity glances on calm stretches.
- **20 Hz Macro Gaze Policy (`neural_gaze.rs`)**: A pure-Rust 2-layer GRU (`24 -> 64 -> 64 -> 4`, `HYPG` v1 weights embedded via `include_bytes!`) contributes subtle pre-turn anticipation, natural pitch offsets, and fixation gating.
- **Neuromotor Kinematics (`neuromotor.rs`)**: Warped Flash-Hogan C2 minimum-jerk tracking with session-consistent handedness, wrist arc coupling, Ornstein-Uhlenbeck signal-dependent motor noise, and `8.4–11.6 Hz` tremor.
- **Exact GCD Quantization (`gcd.rs`)**: Quantizes every mouse step onto the exact vanilla `MouseHandler.turnPlayer` sensitivity grid while conserving sub-pixel remainders across frames.
