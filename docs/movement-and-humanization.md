# Movement Regimes & Humanization

Hyperion models movement around real Minecraft physics constraints and player muscle memory rather than blindly chasing block centers.

---

## Speed Regimes

`SpeedRegime` (`crates/hyperion-core/src/config.rs`) classifies `move_speed_scale` (`Attributes.MOVEMENT_SPEED / 0.10` without sprint) into three distinct locomotion strategies:

| Regime | `move_speed_scale` | Strategy |
| --- | --- | --- |
| `Vanilla` | `< 1.35x` | Continuous non-metronomic sprint-jumping, active 2-high ceiling **head-hitter hopping** (`~8.8–10.1 b/s`), early in-stride `+1` jumps, and 1-block no-sneak parkour. |
| `Speed2` | `1.35x – 2.20x` | Grounded flat sprinting + active head-hitter hopping under 2-block ceilings. |
| `HighSpeed` | `>= 2.20x` (up to `500%+`) | Stays grounded on open terrain (because airborne acceleration in MC stays fixed at `0.026` even at `500%` speed!), flows smoothly up 1-block ridges with Step Talisman, and reserves Jump Boost IV/V for `+2..+5` cliffs and chasms. |

---

## Humanized Movement Principles

### 1. Continuous Mouse-First Driving
Human players rarely release `W` mid-stride to pivot on a grid corner. When `MpcFlowController` is active, Hyperion keeps `W + CTRL` held through curves and steers smoothly around trunks and terrain features via camera arcs. Only genuine cliff hazards, sheer void tightropes, `180°` stationary turnarounds, or physical wall snags lift throttle or engage directional counter-braking.

### 2. Camera-First 180° Turnarounds
When a destination starts behind the player (`abs(rel_yaw) > 78°` at low speed), Hyperion rotates the camera smoothly toward the corridor first (`turn_urgency = 2.30`) before pressing `W`, eliminating unnatural backpedaling (`S`) and blind crab-strafing before the turn finishes.

### 3. Comfort Routing & Clearance Nudging
At high speeds (`200%–500%`), shortest-path diagonal corner cutting causes frequent wall bonks. `transitions.rs` multiplies tall-wall and 2-sided squeeze penalties by up to `2.65×` with `move_speed_scale`, and `nudge_waypoints_for_clearance` pushes walkable nodes up to `0.26 m` into open lanes away from one-sided obstacles.

### 4. Survival Movement Mechanics
- **Zero-Sneak 1-Block Parkour (`air_physics.rs`)**: Computes exact takeoff timing from `parkour_back_edge_offset` and predicts the optimal airborne `W`-hold tick budget (`predict_pulse_jump_travel`) so consecutive 1-block gaps are cleared at sprint speed with zero `SHIFT` presses.
- **Head-Hitter Ceilings (`voxel/mod.rs`, `key_planner.rs`)**: Detects multi-block `1.82–2.25 m` low ceilings (including bottom-slab floor + top-slab ceiling tunnels) and triggers rapid short-hop `SPACE` rhythms to gain head-clip speed boosts.
- **1-Block Auto-Step Talisman (`config.rs`, `skipper.rs`)**: Automatically uses `PlayerSnapshot.native_step_height` (`>= 1.0` vs vanilla `0.605`), or an explicit `step_talisman_override`. `upcoming_talisman_step_soon` (`5.2 m` lookahead + `16`-tick cooldown) prevents wasteful sprint-jumps when climbing 1-block stepped terrain at vanilla speed.
- **Jump Boost I–V Support**: Open sprint-jumping remains active under Jump Boost I–II (`max_jump_height <= 2.60`) in `Vanilla` regime; higher Jump Boost (`IV–V`) unlocks multi-block cliff vaults and `5–6` block chasms with air-brake landing control (`back_air_brake`) so the player does not overshoot platforms.
- **True MC 1.13+ Sprint-Swimming**: Submerges `1` block below water surface (`W + CTRL`) at `~5.5 b/s` rather than surface space-bobbing, briefly surfacing for `0.4 s` only when `air_supply < 90` and underwater breathing is absent.
- **Minecraft Terrain Edge Cases**:
  - **Snow layers `1..8`**: Exact `0.0` (1 layer) through `0.75` (7 layers) and `1.0` (8 layers) step/headroom resolution, avoiding `powder_snow` hazards with 4-corner AABB + `0.48 m` proximity margins.
  - **Bamboo & Cobwebs**: Deterministic per-block `±0.25 m` XZ bamboo offset checks for `>= 0.60 m` player passability, plus `0.72 m` cobweb/sweet-berry avoidance buffers.
  - **Ladders, Vines & Scaffolding**: Wall-hugging climb control on ladders (`ladder_wall_dir`), safe step-off descent into ladder columns, scaffolding descend sneaking, and immediate lateral escape on accidental vine snags.
  - **Lily Pads**: Un-smoothed exact center stepping across lily-pad bridges over water.

---

## Tuning & Configuration (`HyperionConfig`)

Key runtime fields in `crates/hyperion-core/src/config.rs`:

| Field | Default | Effect |
| --- | --- | --- |
| `heatness` | `0.50` | Playstyle aggression (`0.0` relaxed wide lines, `0.5` balanced gamer, `1.0` tight/fast lines) |
| `goal_radius` | `0.0` (`2.0` in Fabric mod) | Horizontal arrival tolerance around destination block center |
| `step_talisman_override` | `None` | `None` reads native `native_step_height`; `Some(h)` enforces `max(native, h)` |
| `variation_strength` | `0.25` | Deterministic bilinear tie-break variety so repeated routes look distinct |
| `surprise_reaction_median_ms` | `255.0` | Human perception delay (`210–325 ms`) applied to unexpected dynamic obstacles/rubberbands |
| `enable_human_look` / `enable_neural_gaze` | `true` / `true` | Toggles C2 neuromotor tracking + 20 Hz embedded GRU gaze offsets |
| `enable_sprint_jump` / `enable_head_hitter_boost` / `enable_sprint_swim` / `enable_early_jumps` / `enable_no_sneak_parkour` | all `true` | Individual movement tech toggles |
