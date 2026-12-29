//! 36 survival sky-arena courses (26 standard scenarios + 10 Hyperion edge-case & talisman courses)
//! plus a deterministic procedural multi-biome natural terrain generator.

use hyperion_core::math::{BlockPos3i, SplitMix64};
use hyperion_core::voxel::{
    FLAG_LOADED, FLAG_PENALTY_LOW, FLAG_SAMPLED, HorizDir, SlabWorld, VoxelWorld, cell_air,
    cell_bamboo, cell_block_height, cell_cobweb, cell_fence, cell_hazard, cell_honey, cell_ice,
    cell_ladder, cell_lily_pad, cell_powder_snow, cell_slab_bottom, cell_slab_top, cell_slime,
    cell_snow_layers, cell_solid, cell_stair_bottom, cell_sweet_berry, cell_vine, cell_water,
};

use crate::physics::SimConfig;
use crate::presets::MovementPreset;

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum ArenaId {
    // Core 26 Survival Lab Courses
    PlainsSprint,
    TreeBypass,
    SteepMountain,
    TerracedCliffDrop,
    ParkourGaps,
    OneBlockParkourChain,
    LadderClimb,
    LilyPadBridge,
    RiverSwimExit,
    CanyonBridgeVsWaterfall,
    SlabStairsAscent,
    VineCobwebBamboo,
    IceSlalom,
    GalateaHighspeedHills,
    GalateaCanyonBridge,
    DynamicWallReplan,
    GalateaSkybridgeHairpins,
    GalateaMaxMach5Slalom,
    GalateaVerticalCliffs,
    GalateaMegaParkourChasm,
    GalateaAlpineGauntlet,
    Speed2DenseForestSprint,
    JumpBoostTowerSpiral,
    GalateaWaterfallEscape,
    GalateaMixedHazards,
    ControlledFallShortcut,
    // 10 New Hyperion Edge-Case / Gamer-Tech / Talisman Courses
    HeadhitterTunnelSprint,
    SprintSwimRiverLong,
    SnowLayersSlope,
    TopSlabLowCorridor,
    OneBlockParkourNoSneak,
    UnevenEarlyJumpHills,
    TalismanStepMountain,
    TalismanMach5Alpine,
    BambooOffsetThicket,
    LadderSpeedAscentDescent,
}

impl ArenaId {
    pub const ALL: [Self; 36] = [
        Self::PlainsSprint,
        Self::TreeBypass,
        Self::SteepMountain,
        Self::TerracedCliffDrop,
        Self::ParkourGaps,
        Self::OneBlockParkourChain,
        Self::LadderClimb,
        Self::LilyPadBridge,
        Self::RiverSwimExit,
        Self::CanyonBridgeVsWaterfall,
        Self::SlabStairsAscent,
        Self::VineCobwebBamboo,
        Self::IceSlalom,
        Self::GalateaHighspeedHills,
        Self::GalateaCanyonBridge,
        Self::DynamicWallReplan,
        Self::GalateaSkybridgeHairpins,
        Self::GalateaMaxMach5Slalom,
        Self::GalateaVerticalCliffs,
        Self::GalateaMegaParkourChasm,
        Self::GalateaAlpineGauntlet,
        Self::Speed2DenseForestSprint,
        Self::JumpBoostTowerSpiral,
        Self::GalateaWaterfallEscape,
        Self::GalateaMixedHazards,
        Self::ControlledFallShortcut,
        Self::HeadhitterTunnelSprint,
        Self::SprintSwimRiverLong,
        Self::SnowLayersSlope,
        Self::TopSlabLowCorridor,
        Self::OneBlockParkourNoSneak,
        Self::UnevenEarlyJumpHills,
        Self::TalismanStepMountain,
        Self::TalismanMach5Alpine,
        Self::BambooOffsetThicket,
        Self::LadderSpeedAscentDescent,
    ];

    pub const fn name(self) -> &'static str {
        match self {
            Self::PlainsSprint => "plains_sprint",
            Self::TreeBypass => "tree_bypass",
            Self::SteepMountain => "steep_mountain",
            Self::TerracedCliffDrop => "terraced_cliff_drop",
            Self::ParkourGaps => "parkour_gaps",
            Self::OneBlockParkourChain => "one_block_parkour_chain",
            Self::LadderClimb => "ladder_climb",
            Self::LilyPadBridge => "lily_pad_bridge",
            Self::RiverSwimExit => "river_swim_exit",
            Self::CanyonBridgeVsWaterfall => "canyon_bridge_vs_waterfall",
            Self::SlabStairsAscent => "slab_stairs_ascent",
            Self::VineCobwebBamboo => "vine_cobweb_bamboo",
            Self::IceSlalom => "ice_slalom",
            Self::GalateaHighspeedHills => "galatea_highspeed_hills",
            Self::GalateaCanyonBridge => "galatea_canyon_bridge",
            Self::DynamicWallReplan => "dynamic_wall_replan",
            Self::GalateaSkybridgeHairpins => "galatea_skybridge_hairpins",
            Self::GalateaMaxMach5Slalom => "galatea_max_mach5_slalom",
            Self::GalateaVerticalCliffs => "galatea_vertical_cliffs",
            Self::GalateaMegaParkourChasm => "galatea_mega_parkour_chasm",
            Self::GalateaAlpineGauntlet => "galatea_alpine_gauntlet",
            Self::Speed2DenseForestSprint => "speed2_dense_forest_sprint",
            Self::JumpBoostTowerSpiral => "jump_boost_tower_spiral",
            Self::GalateaWaterfallEscape => "galatea_waterfall_escape",
            Self::GalateaMixedHazards => "galatea_mixed_hazards",
            Self::ControlledFallShortcut => "controlled_fall_shortcut",
            Self::HeadhitterTunnelSprint => "headhitter_tunnel_sprint",
            Self::SprintSwimRiverLong => "sprint_swim_river_long",
            Self::SnowLayersSlope => "snow_layers_slope",
            Self::TopSlabLowCorridor => "top_slab_low_corridor",
            Self::OneBlockParkourNoSneak => "one_block_parkour_nosneak",
            Self::UnevenEarlyJumpHills => "uneven_early_jump_hills",
            Self::TalismanStepMountain => "talisman_step_mountain",
            Self::TalismanMach5Alpine => "talisman_mach5_alpine",
            Self::BambooOffsetThicket => "bamboo_offset_thicket",
            Self::LadderSpeedAscentDescent => "ladder_speed_ascent_descent",
        }
    }
}

pub fn build_arena(id: ArenaId) -> (SlabWorld, SimConfig) {
    let mut w = SlabWorld::new(0, 255, true);
    let base_y = 64;
    let mut cfg = SimConfig {
        name: id.name().to_string(),
        preset: MovementPreset::Vanilla,
        start: BlockPos3i::new(0, base_y + 1, 0),
        goal: BlockPos3i::new(36, base_y + 1, 0),
        initial_yaw: -90.0, // facing +X
        max_ticks: 380,
        cam_frames_per_tick: 3,
        sensitivity: 0.5,
        seed: (id as u64 + 1) * 1337 + 42,
        expect_water: false,
        forbid_damage: true,
        dynamic_wall_tick: None,
        dynamic_wall_pos: None,
        record_telemetry: true,
        forced_solver: None,
        perturbations: Vec::new(),
    };

    match id {
        ArenaId::PlainsSprint => {
            w.fill_box(-3, base_y, -6, 44, base_y, 6, cell_solid());
            cfg.goal = BlockPos3i::new(40, base_y + 1, 0);
        }
        ArenaId::TreeBypass => {
            w.fill_box(-3, base_y, -8, 38, base_y, 8, cell_solid());
            for &(tx, tz) in &[(8, 0), (16, 1), (22, -1), (28, 0)] {
                place_tree(&mut w, tx, base_y + 1, tz);
            }
            cfg.goal = BlockPos3i::new(35, base_y + 1, 0);
        }
        ArenaId::SteepMountain => {
            w.fill_box(-3, base_y, -6, 4, base_y, 6, cell_solid());
            let mut y = base_y;
            for x in 5..=26 {
                if x % 2 == 1 { y += 1; }
                w.fill_box(x, base_y, -5, x, y, 5, cell_solid());
            }
            w.fill_box(27, base_y, -5, 32, y, 5, cell_solid());
            cfg.goal = BlockPos3i::new(30, y + 1, 0);
            cfg.max_ticks = 420;
        }
        ArenaId::TerracedCliffDrop => {
            let top_y = base_y + 12;
            w.fill_box(-3, top_y, -5, 6, top_y, 5, cell_solid());
            w.fill_box(7, top_y - 3, -5, 13, top_y - 3, 5, cell_solid());
            w.fill_box(14, top_y - 6, -5, 20, top_y - 6, 5, cell_solid());
            w.fill_box(21, top_y - 9, -5, 27, top_y - 9, 5, cell_solid());
            w.fill_box(28, base_y, -5, 35, base_y, 5, cell_solid());
            cfg.start = BlockPos3i::new(0, top_y + 1, 0);
            cfg.goal = BlockPos3i::new(32, base_y + 1, 0);
        }
        ArenaId::ParkourGaps => {
            w.fill_box(-2, base_y, -3, 4, base_y, 3, cell_solid());
            // 1-block gap, 2-block gap, 3-block gap
            w.fill_box(6, base_y, -2, 10, base_y, 2, cell_solid());
            w.fill_box(13, base_y, -2, 18, base_y, 2, cell_solid());
            w.fill_box(22, base_y, -2, 28, base_y, 2, cell_solid());
            cfg.goal = BlockPos3i::new(26, base_y + 1, 0);
        }
        ArenaId::OneBlockParkourChain | ArenaId::OneBlockParkourNoSneak => {
            w.fill_box(-2, base_y, -2, 3, base_y, 2, cell_solid());
            // 5 consecutive 1-block gaps (X _ X _ X _ X _ X)
            for i in 1..=5 {
                let px = 3 + i * 2;
                w.set_cell(px, base_y, 0, cell_solid());
            }
            w.fill_box(15, base_y, -2, 20, base_y, 2, cell_solid());
            cfg.goal = BlockPos3i::new(18, base_y + 1, 0);
        }
        ArenaId::LadderClimb => {
            w.fill_box(-2, base_y, -3, 5, base_y, 3, cell_solid());
            // Backing wall at x=6, ladder on x=5 facing West (-X)
            w.fill_box(6, base_y + 1, -2, 6, base_y + 10, 2, cell_solid());
            for ly in (base_y + 1)..=(base_y + 10) {
                w.set_cell(5, ly, 0, cell_ladder(HorizDir::West));
            }
            w.fill_box(6, base_y + 10, -3, 14, base_y + 10, 3, cell_solid());
            cfg.goal = BlockPos3i::new(12, base_y + 11, 0);
        }
        ArenaId::LilyPadBridge => {
            w.fill_box(-2, base_y, -4, 3, base_y, 4, cell_solid());
            w.fill_box(4, base_y - 3, -4, 20, base_y - 3, 4, cell_solid());
            w.fill_box(4, base_y - 2, -4, 20, base_y, 4, cell_water());
            for x in 4..=20 {
                let z = if x % 5 == 0 { 1 } else { 0 };
                w.set_cell(x, base_y + 1, z, cell_lily_pad());
                if x % 5 == 0 {
                    w.set_cell(x, base_y + 1, 0, cell_lily_pad());
                }
            }
            w.fill_box(21, base_y, -4, 27, base_y, 4, cell_solid());
            cfg.goal = BlockPos3i::new(25, base_y + 1, 0);
        }
        ArenaId::RiverSwimExit => {
            w.fill_box(-2, base_y, -5, 4, base_y, 5, cell_solid());
            w.fill_box(5, base_y - 4, -5, 24, base_y - 4, 5, cell_solid());
            w.fill_box(5, base_y - 3, -5, 24, base_y, 5, cell_water());
            w.fill_box(25, base_y, -5, 32, base_y, 5, cell_solid());
            cfg.goal = BlockPos3i::new(30, base_y + 1, 0);
            cfg.expect_water = true;
            cfg.max_ticks = 460;
        }
        ArenaId::CanyonBridgeVsWaterfall => {
            w.fill_box(-2, base_y, -5, 5, base_y, 5, cell_solid());
            // Deep canyon pool below + clean bridge at z=3
            w.fill_box(6, base_y - 14, -5, 20, base_y - 14, 5, cell_solid());
            w.fill_box(6, base_y - 13, -5, 20, base_y - 12, 5, cell_water());
            // Waterfall column on side
            w.fill_box(19, base_y - 12, -3, 19, base_y, -3, cell_water());
            // 2-wide dry bridge across canyon
            w.fill_box(6, base_y, 2, 20, base_y, 3, cell_solid());
            w.fill_box(21, base_y, -5, 28, base_y, 5, cell_solid());
            cfg.goal = BlockPos3i::new(26, base_y + 1, 0);
        }
        ArenaId::SlabStairsAscent => {
            w.fill_box(-2, base_y, -3, 3, base_y, 3, cell_solid());
            let mut y = base_y;
            for step in 0..10 {
                let x = 4 + step * 2;
                w.fill_box(x, y + 1, -2, x, y + 1, 2, cell_slab_bottom());
                w.fill_box(x + 1, y + 1, -2, x + 1, y + 1, 2, cell_solid());
                y += 1;
            }
            w.fill_box(24, y, -3, 30, y, 3, cell_solid());
            cfg.goal = BlockPos3i::new(28, y + 1, 0);
        }
        ArenaId::VineCobwebBamboo => {
            w.fill_box(-2, base_y, -7, 34, base_y, 7, cell_solid());
            // Cobweb patches & sweet berries with clear bypass lanes
            for &(x, z) in &[(7, 0), (8, 0), (8, 1), (14, -1), (15, 0), (22, 0), (22, -1)] {
                w.set_cell(x, base_y + 1, z, cell_cobweb());
            }
            for &(x, z) in &[(11, 2), (18, -2), (25, 1)] {
                w.set_cell(x, base_y + 1, z, cell_sweet_berry());
            }
            for &(x, z) in &[(10, -1), (13, 1), (19, 0), (21, 2), (26, -1)] {
                for y in (base_y + 1)..=(base_y + 5) {
                    w.set_cell(x, y, z, cell_bamboo());
                }
            }
            // Hanging vines
            w.set_cell(16, base_y + 2, 0, cell_vine(false));
            w.set_cell(16, base_y + 1, 0, cell_vine(false));
            cfg.goal = BlockPos3i::new(31, base_y + 1, 0);
            cfg.max_ticks = 440;
        }
        ArenaId::IceSlalom => {
            w.fill_box(-2, base_y, -6, 36, base_y, 6, cell_ice());
            w.fill_box(-2, base_y, -6, 3, base_y, 6, cell_solid());
            w.fill_box(32, base_y, -6, 36, base_y, 6, cell_solid());
            for &(wx, z0, z1) in &[(10, -6, 1), (18, -1, 6), (26, -6, 1)] {
                w.fill_box(wx, base_y + 1, z0, wx, base_y + 3, z1, cell_solid());
            }
            cfg.goal = BlockPos3i::new(34, base_y + 1, 0);
        }
        ArenaId::GalateaHighspeedHills => {
            cfg.preset = MovementPreset::Galatea;
            cfg.forbid_damage = false;
            w.fill_box(-3, base_y, -8, 60, base_y, 8, cell_solid());
            for x in 6..=54 {
                let h = ((x as f64 * 0.22).sin() * 2.2 + 2.2).round() as i32;
                w.fill_box(x, base_y, -7, x, base_y + h, 7, cell_solid());
            }
            cfg.goal = BlockPos3i::new(57, base_y + 1, 0);
        }
        ArenaId::GalateaCanyonBridge => {
            cfg.preset = MovementPreset::Galatea;
            w.fill_box(-2, base_y, -4, 6, base_y, 4, cell_solid());
            w.fill_box(7, base_y, -1, 34, base_y, 1, cell_solid());
            w.fill_box(35, base_y, -4, 42, base_y, 4, cell_solid());
            cfg.goal = BlockPos3i::new(39, base_y + 1, 0);
        }
        ArenaId::DynamicWallReplan => {
            w.fill_box(-2, base_y, -6, 34, base_y, 6, cell_solid());
            cfg.goal = BlockPos3i::new(30, base_y + 1, 0);
            cfg.dynamic_wall_tick = Some(25);
            cfg.dynamic_wall_pos = Some(BlockPos3i::new(14, base_y + 1, 0));
            cfg.max_ticks = 420;
        }
        ArenaId::GalateaSkybridgeHairpins => {
            cfg.preset = MovementPreset::Galatea;
            // 3-wide void skybridge with 90-degree hairpins at 400% speed!
            w.fill_box(-2, base_y, -1, 14, base_y, 1, cell_solid());
            w.fill_box(12, base_y, 1, 14, base_y, 14, cell_solid());
            w.fill_box(12, base_y, 12, 28, base_y, 14, cell_solid());
            w.fill_box(26, base_y, 0, 28, base_y, 14, cell_solid());
            w.fill_box(26, base_y, -1, 38, base_y, 1, cell_solid());
            cfg.goal = BlockPos3i::new(36, base_y + 1, 0);
        }
        ArenaId::GalateaMaxMach5Slalom => {
            cfg.preset = MovementPreset::GalateaMax;
            w.fill_box(-2, base_y, -7, 48, base_y, 7, cell_solid());
            for &(px, pz) in &[(10, 0), (16, 2), (22, -2), (28, 1), (34, -1), (40, 0)] {
                w.fill_box(px, base_y + 1, pz, px, base_y + 3, pz, cell_solid());
            }
            cfg.goal = BlockPos3i::new(45, base_y + 1, 0);
        }
        ArenaId::GalateaVerticalCliffs => {
            cfg.preset = MovementPreset::Galatea;
            cfg.forbid_damage = false;
            w.fill_box(-2, base_y, -4, 4, base_y, 4, cell_solid());
            let mut y = base_y;
            for step in 0..5 {
                y += 3; // +3 sheer ledges requiring Jump Boost IV!
                let x0 = 5 + step * 5;
                w.fill_box(x0, base_y, -4, x0 + 4, y, 4, cell_solid());
            }
            cfg.goal = BlockPos3i::new(28, y + 1, 0);
        }
        ArenaId::GalateaMegaParkourChasm => {
            cfg.preset = MovementPreset::Galatea;
            cfg.forbid_damage = false;
            w.fill_box(-2, base_y, -3, 4, base_y, 3, cell_solid());
            // 4-block chasm, 5-block chasm, elevated +2 chasm
            w.fill_box(9, base_y, -3, 14, base_y, 3, cell_solid());
            w.fill_box(20, base_y, -3, 25, base_y, 3, cell_solid());
            w.fill_box(30, base_y + 2, -3, 37, base_y + 2, 3, cell_solid());
            cfg.goal = BlockPos3i::new(34, base_y + 3, 0);
        }
        ArenaId::GalateaAlpineGauntlet => {
            cfg.preset = MovementPreset::Galatea;
            cfg.forbid_damage = false;
            cfg.expect_water = true;
            w.fill_box(-2, base_y, -6, 6, base_y, 6, cell_solid());
            w.fill_box(7, base_y, -6, 16, base_y + 3, 6, cell_solid());
            place_tree(&mut w, 11, base_y + 4, 0);
            w.fill_box(17, base_y + 3, -1, 25, base_y + 3, 1, cell_solid());
            w.fill_box(26, base_y - 3, -6, 38, base_y - 3, 6, cell_solid());
            w.fill_box(26, base_y - 2, -6, 38, base_y, 6, cell_water());
            w.fill_box(39, base_y - 3, -6, 48, base_y, 6, cell_solid());
            cfg.goal = BlockPos3i::new(45, base_y + 1, 0);
            cfg.max_ticks = 520;
        }
        ArenaId::Speed2DenseForestSprint => {
            cfg.preset = MovementPreset::Speed2;
            w.fill_box(-2, base_y, -9, 44, base_y, 9, cell_solid());
            for &(tx, tz) in &[(7, 0), (11, -3), (12, 3), (17, 1), (21, -2), (25, 2), (29, 0), (35, -2), (36, 2)] {
                place_tree(&mut w, tx, base_y + 1, tz);
            }
            cfg.goal = BlockPos3i::new(41, base_y + 1, 0);
        }
        ArenaId::JumpBoostTowerSpiral => {
            cfg.preset = MovementPreset::JumpBoost;
            cfg.forbid_damage = false;
            // Solid terraced spiral tower (+3 sheer walls per tier, no overhanging traps)
            w.fill_box(-2, base_y, -2, 4, base_y, 4, cell_solid());
            w.fill_box(5, base_y, -2, 7, base_y + 3, 4, cell_solid());
            w.fill_box(-2, base_y, 5, 7, base_y + 6, 7, cell_solid());
            w.fill_box(-5, base_y, -2, -3, base_y + 9, 7, cell_solid());
            w.fill_box(-5, base_y, -5, 4, base_y + 12, -3, cell_solid());
            cfg.goal = BlockPos3i::new(2, base_y + 13, -4);
            cfg.max_ticks = 480;
        }
        ArenaId::GalateaWaterfallEscape => {
            cfg.preset = MovementPreset::Galatea;
            cfg.forbid_damage = false;
            cfg.expect_water = true;
            // Pool at base_y - 8 with cliff-backed waterfall climbing up to base_y
            w.fill_box(-2, base_y - 9, -3, 6, base_y - 9, 3, cell_solid());
            w.fill_box(-2, base_y - 8, -3, 4, base_y - 7, 3, cell_water());
            w.fill_box(4, base_y - 8, -1, 4, base_y, 1, cell_water());
            w.fill_box(5, base_y - 9, -3, 14, base_y, 3, cell_solid());
            cfg.start = BlockPos3i::new(0, base_y - 8, 0);
            cfg.goal = BlockPos3i::new(11, base_y + 1, 0);
            cfg.max_ticks = 480;
        }
        ArenaId::GalateaMixedHazards => {
            cfg.preset = MovementPreset::Galatea;
            w.fill_box(-2, base_y, -7, 38, base_y, 7, cell_solid());
            w.fill_box(12, base_y, -6, 22, base_y, 6, cell_ice());
            for &(x, z) in &[(8, 0), (15, 0), (25, 1), (26, -1)] {
                w.set_cell(x, base_y + 1, z, cell_cobweb());
            }
            w.set_cell(19, base_y, 2, cell_honey());
            w.set_cell(28, base_y + 1, 0, cell_sweet_berry());
            w.set_cell(30, base_y + 1, 2, cell_fence());
            cfg.goal = BlockPos3i::new(35, base_y + 1, 0);
        }
        ArenaId::ControlledFallShortcut => {
            let top_y = base_y + 5;
            w.fill_box(-2, top_y, -4, 6, top_y, 4, cell_solid());
            // 5-block quick controlled drop straight ahead (1 heart vs 36-block winding detour)
            w.fill_box(7, base_y, -4, 18, base_y, 4, cell_solid());
            // Lethal 14-block trap on side
            w.fill_box(7, base_y - 14, 5, 12, base_y - 14, 8, cell_solid());
            cfg.start = BlockPos3i::new(0, top_y + 1, 0);
            cfg.goal = BlockPos3i::new(15, base_y + 1, 0);
            cfg.forbid_damage = false;
        }

        // ================= 10 NEW HYPERION COURSES =================

        ArenaId::HeadhitterTunnelSprint => {
            // 38-block 2-high ceiling tunnel: Vanilla gamer MUST head-hitter sprint-jump (>= 7.5–9.0 b/s)!
            w.fill_box(-2, base_y, -2, 42, base_y, 2, cell_solid());
            w.fill_box(2, base_y + 3, -2, 38, base_y + 3, 2, cell_solid()); // ceiling at y+3 -> 2.0m clearance!
            cfg.goal = BlockPos3i::new(40, base_y + 1, 0);
            cfg.max_ticks = 260;
        }
        ArenaId::SprintSwimRiverLong => {
            // 42-block deep river: MUST dive 1 block under and sprint-swim at >= 4.5 b/s (NOT 2.2 b/s space-bobbing!)
            w.fill_box(-2, base_y, -4, 3, base_y, 4, cell_solid());
            w.fill_box(4, base_y - 4, -4, 44, base_y - 4, 4, cell_solid());
            w.fill_box(4, base_y - 3, -4, 44, base_y, 4, cell_water());
            w.fill_box(45, base_y, -4, 51, base_y, 4, cell_solid());
            cfg.goal = BlockPos3i::new(49, base_y + 1, 0);
            cfg.expect_water = true;
            cfg.max_ticks = 340;
        }
        ArenaId::SnowLayersSlope => {
            // Gradual 1..8 snow layer ramp + powder snow trap on side!
            w.fill_box(-2, base_y, -5, 32, base_y, 5, cell_solid());
            for layers in 1..=8u8 {
                let x = 4 + (layers as i32) * 2;
                w.fill_box(x, base_y + 1, -3, x + 1, base_y + 1, 3, cell_snow_layers(layers));
            }
            // Powder snow hazard in center of second half — must route cleanly around it!
            w.fill_box(22, base_y + 1, -4, 32, base_y + 1, 4, cell_solid());
            w.set_cell(25, base_y + 2, 0, cell_powder_snow());
            w.set_cell(26, base_y + 2, 0, cell_powder_snow());
            cfg.goal = BlockPos3i::new(30, base_y + 2, 0);
        }
        ArenaId::TopSlabLowCorridor => {
            // Bottom slab floor (y+0.5) + Top slab ceiling at y+2 (bottom at y+2.5) = exact 2.0m clearance!
            // Ceiling opens at x=18 so bottom stairs ascending from x=19 have full headroom!
            w.fill_box(-2, base_y, -3, 3, base_y, 3, cell_solid());
            for x in 4..=18 {
                w.fill_box(x, base_y + 1, -2, x, base_y + 1, 2, cell_slab_bottom());
                if x <= 17 {
                    w.fill_box(x, base_y + 3, -2, x, base_y + 3, 2, cell_slab_top());
                }
            }
            for step in 0..4 {
                let x = 19 + step;
                let y = base_y + 1 + step;
                w.fill_box(x, y, -2, x, y, 2, cell_stair_bottom(HorizDir::East));
            }
            w.fill_box(23, base_y + 4, -3, 29, base_y + 4, 3, cell_solid());
            cfg.goal = BlockPos3i::new(27, base_y + 5, 0);
        }
        ArenaId::UnevenEarlyJumpHills => {
            // Staggered +1 uneven blocks spaced 3–4 blocks apart: tests early in-stride sprint jumps without bonks!
            w.fill_box(-2, base_y, -4, 5, base_y, 4, cell_solid());
            w.fill_box(6, base_y + 1, -4, 10, base_y + 1, 4, cell_solid());
            w.fill_box(11, base_y + 2, -4, 15, base_y + 2, 4, cell_solid());
            w.fill_box(16, base_y + 1, -4, 20, base_y + 1, 4, cell_solid());
            w.fill_box(21, base_y + 2, -4, 25, base_y + 2, 4, cell_solid());
            w.fill_box(26, base_y + 3, -4, 34, base_y + 3, 4, cell_solid());
            cfg.goal = BlockPos3i::new(32, base_y + 4, 0);
        }
        ArenaId::TalismanStepMountain => {
            // Vanilla speed + 1-Block Step Talisman up a 14-block mountain: MUST climb with ZERO jumps!
            cfg.preset = MovementPreset::StepTalisman;
            w.fill_box(-2, base_y, -4, 3, base_y, 4, cell_solid());
            for step in 1..=14 {
                let x = 3 + step;
                w.fill_box(x, base_y, -4, x, base_y + step, 4, cell_solid());
            }
            w.fill_box(18, base_y, -4, 24, base_y + 14, 4, cell_solid());
            cfg.goal = BlockPos3i::new(22, base_y + 15, 0);
        }
        ArenaId::TalismanMach5Alpine => {
            // 500% Speed + Jump Boost V + 1-Block Step Talisman combined alpine gauntlet!
            cfg.preset = MovementPreset::GalateaMaxStep;
            cfg.forbid_damage = false;
            w.fill_box(-2, base_y, -6, 6, base_y, 6, cell_solid());
            // 1-block terraces (step talisman shines at 500% speed!)
            for step in 1..=8 {
                let x = 6 + step * 2;
                w.fill_box(x, base_y, -5, x + 1, base_y + step, 5, cell_solid());
            }
            // Followed by +4 Jump Boost V cliff vault + downhill terraces
            w.fill_box(23, base_y, -5, 32, base_y + 12, 5, cell_solid());
            w.fill_box(33, base_y, -5, 44, base_y + 8, 5, cell_solid());
            cfg.goal = BlockPos3i::new(41, base_y + 9, 0);
        }
        ArenaId::BambooOffsetThicket => {
            // Dense bamboo grove with adversarial inward XZ offsets pinching narrow gaps below 0.60m!
            w.fill_box(-2, base_y, -7, 32, base_y, 7, cell_solid());
            // Create a physically impassable pinched slot at (10, z=0) flanked by bamboo shifted inward,
            // while z=+3 is wide open!
            for y in (base_y + 1)..=(base_y + 5) {
                w.set_bamboo_with_offset(10, y, -1, 0.0, 0.25);
                w.set_cell(10, y, 1, cell_solid());
                w.set_bamboo_with_offset(15, y, 0, 0.20, -0.20);
                w.set_bamboo_with_offset(16, y, 2, -0.22, 0.18);
                w.set_bamboo_with_offset(20, y, -1, 0.15, 0.22);
                w.set_bamboo_with_offset(23, y, 1, -0.20, -0.20);
            }
            cfg.goal = BlockPos3i::new(29, base_y + 1, 0);
        }
        ArenaId::LadderSpeedAscentDescent => {
            // Ascend 8-block ladder tower, cross bridge, descend 6-block ladder!
            w.fill_box(-2, base_y, -3, 4, base_y, 3, cell_solid());
            w.fill_box(5, base_y + 1, -2, 5, base_y + 8, 2, cell_solid());
            for ly in (base_y + 1)..=(base_y + 8) {
                w.set_cell(4, ly, 0, cell_ladder(HorizDir::West));
            }
            w.fill_box(5, base_y + 8, -2, 12, base_y + 8, 2, cell_solid());
            // Descent ladder on East face of x=12
            w.fill_box(12, base_y + 2, -2, 12, base_y + 8, 2, cell_solid());
            for ly in (base_y + 3)..=(base_y + 8) {
                w.set_cell(13, ly, 0, cell_ladder(HorizDir::East));
            }
            w.fill_box(13, base_y + 2, -3, 20, base_y + 2, 3, cell_solid());
            cfg.goal = BlockPos3i::new(18, base_y + 3, 0);
            cfg.max_ticks = 480;
        }
    }

    (w, cfg)
}

fn place_tree(w: &mut SlabWorld, x: i32, base_y: i32, z: i32) {
    for y in base_y..=(base_y + 4) {
        w.set_cell(x, y, z, cell_solid());
    }
    for dx in -1..=1 {
        for dz in -1..=1 {
            if dx == 0 && dz == 0 { continue; }
            w.set_cell(x + dx, base_y + 3, z + dz, cell_solid());
        }
    }
}

fn place_dense_forest_tree(w: &mut SlabWorld, x: i32, base_y: i32, z: i32, seed: u64) {
    // Trunk + realistic asymmetric hanging y+2 canopy + occasional trunk-adjacent 1-block root shelf
    let h = 4 + (seed & 1) as i32;
    for y in base_y..=(base_y + h) {
        w.set_cell(x, y, z, cell_solid());
    }
    let canopy_y = base_y + 2 + ((seed >> 1) & 1) as i32;
    for dx in -2i32..=2 {
        for dz in -2i32..=2 {
            if dx == 0 && dz == 0 {
                continue;
            }
            let manhattan = dx.abs() + dz.abs();
            if manhattan <= 3 {
                w.set_cell(x + dx, canopy_y + 1, z + dz, cell_solid());
                if manhattan <= 2 && (((seed >> ((dx + 2) as u32)) ^ (dz as u64)) & 1) == 0 {
                    w.set_cell(x + dx, canopy_y, z + dz, cell_solid());
                }
            }
        }
    }
    if ((seed >> 3) & 3) == 0 {
        let rx = if (seed & 16) != 0 { 1 } else { -1 };
        w.set_cell(x + rx, base_y, z, cell_solid());
    }
}

/// Generates a deterministic procedural Minecraft terrain world (10 biomes + turnaround starts)
/// for multi-core stress testing and validation.
pub fn build_procedural_world(seed: u64, preset: MovementPreset) -> (SlabWorld, SimConfig) {
    let mut rng = SplitMix64::new(seed ^ 0x5EED_CAFE);
    let mut w = SlabWorld::new(0, 255, true);
    let base_y = 64;
    let biome = rng.next_u32_bounded(10);
    let dist_x = 32 + rng.next_u32_bounded(40) as i32;
    let goal_z = rng.next_u32_bounded(17) as i32 - 8;

    let freq1 = 0.08 + rng.next_f64() * 0.08;
    let freq2 = 0.13 + rng.next_f64() * 0.09;
    let amp = match biome {
        0 => 1.8, // dense oak/birch forest
        1 => 4.5, // alpine mountain ridges
        2 => 2.2, // snowy taiga + snow layers + berry bushes
        3 => 1.2, // river crossing
        4 => 1.8, // bamboo thicket
        5 => 2.5, // mixed ruins / slabs / cobwebs / head-hitter arches
        6 => 0.9, // taiga village street (0.9375 dirt paths + fences + stairs)
        7 => 1.0, // swamp marsh (water pools + lily pads + vines + low canopies)
        8 => 1.6, // soul sand + honey + slime flats
        _ => 2.8, // overhangs & switchbacks
    };
    let phase1 = rng.next_f64() * std::f64::consts::TAU;
    let phase2 = rng.next_f64() * std::f64::consts::TAU;

    let mut surface_grid = [[base_y; 33]; 90];
    for ix in 0..90i32 {
        let x = ix - 6;
        for iz in 0..33i32 {
            let z = iz - 16;
            let raw_h = ((x as f64 * freq1 + phase1).sin() + (z as f64 * freq2 + phase2).cos()) * 0.5 * amp;
            let h = base_y + raw_h.round() as i32;
            surface_grid[ix as usize][iz as usize] = h;
            w.fill_box(x, h - 3, z, x, h, z, cell_solid());
        }
    }

    // Biome-specific natural features
    match biome {
        0 => {
            // Dense oak/birch forest with asymmetric hanging leaf canopies
            for idx in 0..22u64 {
                let tx = 4 + rng.next_u32_bounded((dist_x - 6).max(4) as u32) as i32;
                let tz = rng.next_u32_bounded(21) as i32 - 10;
                let ty = surface_grid[(tx + 6) as usize][(tz + 16) as usize];
                place_dense_forest_tree(&mut w, tx, ty + 1, tz, seed ^ idx);
            }
        }
        2 => {
            // Snowy Taiga: 1–6 snow layers + spruce trees + sweet berry bushes
            for x in 2..(dist_x + 2) {
                for z in -10i32..=10 {
                    if rng.next_f32() < 0.55 {
                        let y = surface_grid[(x + 6) as usize][(z + 16) as usize];
                        let layers = 1 + rng.next_u32_bounded(5) as u8;
                        w.set_cell(x, y + 1, z, cell_snow_layers(layers));
                    }
                }
            }
            for idx in 0..10u64 {
                let tx = 5 + rng.next_u32_bounded((dist_x - 8).max(4) as u32) as i32;
                let tz = rng.next_u32_bounded(17) as i32 - 8;
                let ty = surface_grid[(tx + 6) as usize][(tz + 16) as usize];
                if (idx & 1) == 0 {
                    place_dense_forest_tree(&mut w, tx, ty + 1, tz, seed ^ (idx * 7));
                } else {
                    w.set_cell(tx, ty + 1, tz, cell_sweet_berry());
                }
            }
        }
        3 => {
            // Deep swimmable river band across the middle
            let rx0 = dist_x / 3;
            let rx1 = (dist_x * 2) / 3;
            for x in rx0..=rx1 {
                for z in -14i32..=14 {
                    let y = base_y;
                    w.fill_box(x, y - 4, z, x, y - 4, z, cell_solid());
                    w.fill_box(x, y - 3, z, x, y, z, cell_water());
                    w.fill_box(x, y + 1, z, x, y + 5, z, cell_air());
                    surface_grid[(x + 6) as usize][(z + 16) as usize] = y;
                }
            }
        }
        4 => {
            // Shifted bamboo grove
            for _ in 0..35 {
                let bx = 5 + rng.next_u32_bounded((dist_x - 8).max(4) as u32) as i32;
                let bz = rng.next_u32_bounded(19) as i32 - 9;
                let by = surface_grid[(bx + 6) as usize][(bz + 16) as usize];
                for oy in 1..=5 {
                    w.set_cell(bx, by + oy, bz, cell_bamboo());
                }
            }
        }
        5 => {
            // Slabs, occasional cobwebs, and low head-hitter roof spans
            for _ in 0..10 {
                let cx = 6 + rng.next_u32_bounded((dist_x - 10).max(4) as u32) as i32;
                let cz = rng.next_u32_bounded(15) as i32 - 7;
                let cy = surface_grid[(cx + 6) as usize][(cz + 16) as usize];
                if rng.next_bool() {
                    w.set_cell(cx, cy + 1, cz, cell_cobweb());
                } else {
                    w.fill_box(cx, cy + 3, cz - 1, cx + 3, cy + 3, cz + 1, cell_solid());
                }
            }
        }
        6 => {
            // Taiga Village Street: 0.9375 dirt_path road + full curbs + connected fences + stairs!
            let dirt_path = cell_block_height(0.9375);
            for x in 2..(dist_x + 2) {
                for z in -2i32..=2 {
                    let y = surface_grid[(x + 6) as usize][(z + 16) as usize];
                    w.set_cell(x, y, z, dirt_path);
                }
            }
            for fx in (8..(dist_x - 4)).step_by(9) {
                let side = if ((fx as u64 ^ seed) & 1) == 0 { 1 } else { -1 };
                for dz in 0..=2 {
                    let z = side * (1 + dz);
                    let y = surface_grid[(fx + 6) as usize][(z + 16) as usize];
                    w.set_cell(fx, y + 1, z, cell_fence());
                }
                let sy = surface_grid[(fx + 8) as usize][16];
                w.set_cell(fx + 2, sy + 1, 0, cell_stair_bottom(HorizDir::East));
            }
        }
        7 => {
            // Swamp Marsh: shallow water pools + lily pads + hanging vines + low canopies
            for x in 8..(dist_x - 4) {
                if (x % 9) < 4 {
                    for z in -5i32..=5 {
                        let y = base_y;
                        w.fill_box(x, y - 2, z, x, y - 2, z, cell_solid());
                        w.fill_box(x, y - 1, z, x, y, z, cell_water());
                        w.fill_box(x, y + 1, z, x, y + 4, z, cell_air());
                        surface_grid[(x + 6) as usize][(z + 16) as usize] = y;
                        if (x + z) % 2 == 0 {
                            w.set_cell(x, y + 1, z, cell_lily_pad());
                        }
                    }
                }
            }
            for idx in 0..10u64 {
                let tx = 6 + rng.next_u32_bounded((dist_x - 10).max(4) as u32) as i32;
                let tz = rng.next_u32_bounded(15) as i32 - 7;
                let ty = surface_grid[(tx + 6) as usize][(tz + 16) as usize];
                if !w.is_water(tx, ty, tz) {
                    place_dense_forest_tree(&mut w, tx, ty + 1, tz, seed ^ idx);
                    w.set_cell(tx + 1, ty + 2, tz, cell_vine(false));
                }
            }
        }
        8 => {
            // Soul Sand (0.875) + Honey + Slime flats with clear bypass lanes
            let soul_sand = FLAG_SAMPLED | FLAG_LOADED | FLAG_PENALTY_LOW | 112;
            for _ in 0..14 {
                let bx = 6 + rng.next_u32_bounded((dist_x - 10).max(4) as u32) as i32;
                let bz = rng.next_u32_bounded(13) as i32 - 6;
                let by = surface_grid[(bx + 6) as usize][(bz + 16) as usize];
                let block = match rng.next_u32_bounded(3) {
                    0 => soul_sand,
                    1 => cell_honey(),
                    _ => cell_slime(),
                };
                w.set_cell(bx, by, bz, block);
            }
        }
        9 => {
            // Overhangs & terraced ledges
            for _ in 0..8 {
                let ox = 7 + rng.next_u32_bounded((dist_x - 12).max(4) as u32) as i32;
                let oz = rng.next_u32_bounded(13) as i32 - 6;
                let oy = surface_grid[(ox + 6) as usize][(oz + 16) as usize];
                w.fill_box(ox, oy + 3, oz - 1, ox + 2, oy + 4, oz + 1, cell_solid());
            }
        }
        _ => {
            // Alpine boulders & occasional lava puddle off-center
            for _ in 0..8 {
                let bx = 6 + rng.next_u32_bounded((dist_x - 10).max(4) as u32) as i32;
                let bz = rng.next_u32_bounded(15) as i32 - 7;
                let by = surface_grid[(bx + 6) as usize][(bz + 16) as usize];
                w.set_cell(bx, by, bz, cell_hazard());
            }
        }
    }

    // Ensure clean standable start & goal pads
    let sy = surface_grid[6][16];
    w.fill_box(-1, sy, -1, 1, sy, 1, cell_solid());
    w.fill_box(-1, sy + 1, -1, 1, sy + 4, 1, cell_air());
    let gy = surface_grid[(dist_x + 6) as usize][(goal_z + 16) as usize];
    w.fill_box(dist_x - 1, gy, goal_z - 1, dist_x + 1, gy, goal_z + 1, cell_solid());
    w.fill_box(dist_x - 1, gy + 1, goal_z - 1, dist_x + 1, gy + 4, goal_z + 1, cell_air());

    // 35% of runs start facing away (110-180 deg turnaround stress)!
    let init_yaw = if (seed % 20) < 7 {
        let sign = if (seed & 1) == 0 { 1.0 } else { -1.0 };
        -90.0 + sign * (110.0 + rng.next_f32() * 70.0)
    } else {
        -90.0 + (rng.next_f32() - 0.5) * 40.0
    };

    let cfg = SimConfig {
        name: format!("proc_b{}_s{}", biome, seed),
        preset,
        start: BlockPos3i::new(0, sy + 1, 0),
        goal: BlockPos3i::new(dist_x, gy + 1, goal_z),
        initial_yaw: init_yaw,
        max_ticks: 560,
        cam_frames_per_tick: 3,
        sensitivity: 0.5,
        seed,
        expect_water: biome == 3 || biome == 7,
        forbid_damage: false,
        dynamic_wall_tick: None,
        dynamic_wall_pos: None,
        record_telemetry: false,
        forced_solver: None,
        perturbations: Vec::new(),
    };
    (w, cfg)
}
