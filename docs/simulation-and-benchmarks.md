# Simulation Suite & Benchmarks

`crates/hyperion-sim` validates movement mechanics, edge cases, and real-world traversal offline using a closed-loop Minecraft `26.3` physics simulator (`physics.rs`) running on all host CPU cores.

---

## Physics Fidelity (`crates/hyperion-sim/src/physics.rs`)

- **Ground & Ice Friction**: Standard `0.60` slipperiness (`0.546` tick decay) and packed/blue ice `0.98` slipperiness with `(0.60 / slip)^3` acceleration scaling.
- **Vanilla Airborne Acceleration**: Fixed `0.02` walk / `0.026` sprint air acceleration independent of `MOVEMENT_SPEED` so `400%–500%` jumps match live Minecraft physics.
- **Ceiling & Step Collision**: Horizontal axis-by-axis Mojang collision resolution (`0.60 × 1.80 m`, shrinking to `0.60 × 0.60 m` while sprint-swimming), auto-step up to `STEP_HEIGHT`, head-hitter `vy = 0` ceiling clipping, cobweb/honey/soul-sand/sweet-berry slowdowns, and fall/powder-snow/hazard damage tracking.
- **Camera Quantization**: Steps `exec.step_camera()` across multiple render subframes per tick and checks `yaw_reversal_snaps` (>= `95°` within 15 ticks).

---

## Built-In Test Suites

### 1. 36 Survival Sky-Arenas (`arenas.rs`)
Covers standard locomotion plus complex edge cases across `Vanilla`, `VanillaJump1`, `StepTalisman`, `Speed2`, `JumpBoost` (IV), `Dolphin`, `Galatea` (400% + Jump IV + 1-block step), and `GalateaMax` (500% + Jump V + 1-block step):
- Plains sprint, dense forest slalom, tree bypass, steep mountains, terraced cliff drops
- 1–3 block parkour gaps, consecutive zero-sneak 1-block pillar parkour chains
- Head-hitter 2-high tunnels, uneven `+1` early-jump hills, 1-block Step Talisman mountain & alpine gauntlets
- Bottom/top slab corridors, stairs, 1–8 snow layers + powder snow avoidance, shifted bamboo offset thickets
- Submerged sprint-swim rivers, waterfalls, lily-pad bridges, ladders, vines, cobwebs, ice slaloms, dynamic obstacle replans, 400% skybridge hairpins

### 2. 12 Adversarial Node-Skipping Courses (`adversarial.rs`)
Injects deliberate mid-run chaos (`ForwardShove`, `Knockback`, `ManualInputHijack`, `LagSpikeGlide`) on plains, forests, S-curves, hill jumps, downhill drops, ice skids, gap jumps, `500%` shoves, step-talisman sidesteps, water cross-currents, pillar overshoots, and double-chaos canyon hills. Verifies smooth forward cursor skipping without backtracking (`bktk = 0`) or snap reversals.

### 3. 10-Biome Procedural Stress Generator
Deterministically builds varied natural hills, forests, snowy taigas, rivers, head-hitter caves, cobweb patches, step ridges, bamboo groves, and initial turnaround orientations across hundreds of seeds.

### 4. Real MC `26.3` Overworld Wander
Loads `.hsw` fixtures extracted from actual Minecraft `26.3` region files and chains random outdoor overland legs across mixed presets (`Vanilla`, `StepTalismanExact`, `Speed2`, `Speed200StepExact`, `GalateaStep`, `GalateaMaxStep`).

---

## Extracting Real Minecraft `26.3` Worlds

Use `scripts/extract_mc_world.py` to convert Anvil `.mca` region files from a saved Minecraft world into an `.hsw` (`HSW1`) binary fixture:

```bash
python3 scripts/extract_mc_world.py \
  --world-dir path/to/minecraft/saves/MyWorld \
  --out build/real_overworld.hsw \
  --radius-chunks 16
```

---

## Running `hyperion-bench` CLI

```bash
# Run all 36 arenas
cargo run --release -p hyperion-sim --bin hyperion-bench -- --all-arenas

# Run 12 adversarial courses + 40-leg chaos wander on extracted overworld
cargo run --release -p hyperion-sim --bin hyperion-bench -- \
  --no-arenas --adversarial --real-world build/real_overworld.hsw

# Run 200 procedural worlds + 200 real-world wander legs and print top 20 worst cases
cargo run --release -p hyperion-sim --bin hyperion-bench -- \
  --no-arenas --real-world build/real_overworld.hsw \
  --wander-legs 200 --procedural 200 --show-worst 20
```

Common flags:
- `--all-arenas` / `--no-arenas` — enable or skip the 36 sky-arenas
- `--adversarial` — run the 12 perturbation courses (plus 40 chaos wander legs if `--real-world` is set)
- `--procedural <N>` — run `N` 10-biome procedural worlds
- `--real-world <path.hsw>` & `--wander-legs <N>` — run `N` chained wander legs on a real world fixture
- `--show-worst <N>` — print the `N` slowest/failed runs with anomaly tags (`WALL_BONKS`, `HIGH_STRAFE`, `REPLAY`/`NOT_ARRIVED`, `GROUND_SNEAK`)
- `--export <dir>` — export arena and procedural telemetry JSONL logs
