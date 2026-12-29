//! Bit-packed 32-bit voxel flags, exact block constructors, and the `VoxelWorld` abstraction.
//!
//! Packed encoding highlights:
//! - Bit 31 (`FLAG_TOP_HALF_ONLY`) encodes `shape.min(Y) >= 0.49` so top slabs / upside-down stairs
//!   at `y + 2` grant valid 2.0m clearance over bottom slabs (`y + 0.5`).
//! - Explicit `FLAG_SNOW_LAYER` + exact 1–8 layer snow collision heights.
//! - Parameterized `max_step_height` everywhere (supports 1-block auto-step perks seamlessly).
//! - Deterministic per-cell bamboo XZ random offsets (`±0.25m`) for exact 0.60m hitbox gap checks.
//! - `has_head_hitter_ceiling` and `is_sprint_swimmable` (0.60m crawl hitbox) queries.

pub mod probe;
pub mod slab_world;

pub use slab_world::SlabWorld;

pub const HEIGHT_MASK: u32 = 0xFF;
pub const FLAG_LOADED: u32 = 1 << 8;
pub const FLAG_STAIR_OR_SLAB: u32 = 1 << 9;
pub const FLAG_WATER: u32 = 1 << 10;
pub const FLAG_HAZARD: u32 = 1 << 11;
pub const FLAG_CLIMBABLE: u32 = 1 << 12;
pub const FLAG_VINE: u32 = 1 << 13;
pub const FLAG_PENALTY_HIGH: u32 = 1 << 14;
pub const FLAG_PENALTY_LOW: u32 = 1 << 15;
pub const FLAG_BOTTOM_STAIR: u32 = 1 << 16;
pub const BITS_DIR_SHIFT: u32 = 17;
pub const BITS_DIR_MASK: u32 = 0x3 << BITS_DIR_SHIFT; // 0=N(-Z), 1=S(+Z), 2=W(-X), 3=E(+X)
pub const FLAG_SCAFFOLDING: u32 = 1 << 19;
pub const FLAG_UNSTANDABLE: u32 = 1 << 20;
pub const FLAG_NO_JUMP: u32 = 1 << 21;
pub const FLAG_BAMBOO: u32 = 1 << 22;
pub const FLAG_ICE: u32 = 1 << 23;
pub const FLAG_SOFT_LAND: u32 = 1 << 24;
pub const FLAG_BUBBLE_UP: u32 = 1 << 25;
pub const FLAG_PENALTY_EXTREME: u32 = 1 << 26;
pub const FLAG_SNOW_LAYER: u32 = 1 << 27;
pub const FLAG_LADDER: u32 = 1 << 28;
pub const FLAG_LILY_PAD: u32 = 1 << 29;
pub const FLAG_SAMPLED: u32 = 1 << 30;
/// Set when collision shape starts at `min_y >= 0.49` (top slab, upside-down stair, top trapdoor).
pub const FLAG_TOP_HALF_ONLY: u32 = 1 << 31;

pub const INV_QUANTIZE: f64 = 1.0 / 128.0;
pub const DEFAULT_STEP_HEIGHT: f32 = 0.605;

/// Cardinal horizontal direction encoding matching Minecraft North/South/West/East.
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum HorizDir {
    North = 0, // -Z
    South = 1, // +Z
    West = 2,  // -X
    East = 3,  // +X
}

impl HorizDir {
    #[inline(always)]
    pub const fn to_dx_dz(self) -> (i32, i32) {
        match self {
            Self::North => (0, -1),
            Self::South => (0, 1),
            Self::West => (-1, 0),
            Self::East => (1, 0),
        }
    }

    #[inline(always)]
    pub const fn from_ord(ord: u32) -> Self {
        match ord & 3 {
            0 => Self::North,
            1 => Self::South,
            2 => Self::West,
            _ => Self::East,
        }
    }
}

#[inline(always)]
pub const fn quantize_height(h: f64) -> u32 {
    let clamped = if h < 0.0 {
        0.0
    } else if h > 1.5 {
        1.5
    } else {
        h
    };
    let q = (clamped * 128.0 + 0.5) as u32;
    if q > HEIGHT_MASK { HEIGHT_MASK } else { q }
}

// --- Canonical packed cell constructors ---

#[inline(always)]
pub const fn cell_unloaded() -> u32 {
    FLAG_SAMPLED
}

#[inline(always)]
pub const fn cell_air() -> u32 {
    FLAG_SAMPLED | FLAG_LOADED
}

#[inline(always)]
pub const fn cell_solid() -> u32 {
    FLAG_SAMPLED | FLAG_LOADED | 128
}

#[inline(always)]
pub const fn cell_block_height(h: f64) -> u32 {
    FLAG_SAMPLED | FLAG_LOADED | quantize_height(h)
}

#[inline(always)]
pub const fn cell_slab_bottom() -> u32 {
    FLAG_SAMPLED | FLAG_LOADED | FLAG_STAIR_OR_SLAB | 64
}

#[inline(always)]
pub const fn cell_slab_top() -> u32 {
    FLAG_SAMPLED | FLAG_LOADED | FLAG_STAIR_OR_SLAB | FLAG_TOP_HALF_ONLY | 128
}

/// Bottom stair ascending in `ascend_dir` (e.g. `East` means walking `+X` steps up onto it).
#[inline(always)]
pub const fn cell_stair_bottom(ascend_dir: HorizDir) -> u32 {
    FLAG_SAMPLED
        | FLAG_LOADED
        | FLAG_STAIR_OR_SLAB
        | FLAG_BOTTOM_STAIR
        | ((ascend_dir as u32) << BITS_DIR_SHIFT)
        | 128
}

#[inline(always)]
pub const fn cell_stair_top(facing_dir: HorizDir) -> u32 {
    FLAG_SAMPLED
        | FLAG_LOADED
        | FLAG_STAIR_OR_SLAB
        | FLAG_TOP_HALF_ONLY
        | ((facing_dir as u32) << BITS_DIR_SHIFT)
        | 128
}

#[inline(always)]
pub const fn cell_water() -> u32 {
    FLAG_SAMPLED | FLAG_LOADED | FLAG_WATER
}

#[inline(always)]
pub const fn cell_bubble_up() -> u32 {
    FLAG_SAMPLED | FLAG_LOADED | FLAG_WATER | FLAG_BUBBLE_UP
}

#[inline(always)]
pub const fn cell_hazard() -> u32 {
    FLAG_SAMPLED | FLAG_LOADED | FLAG_HAZARD | 128
}

#[inline(always)]
pub const fn cell_lava() -> u32 {
    FLAG_SAMPLED | FLAG_LOADED | FLAG_HAZARD
}

#[inline(always)]
pub const fn cell_powder_snow() -> u32 {
    FLAG_SAMPLED | FLAG_LOADED | FLAG_HAZARD | FLAG_SNOW_LAYER
}

/// Exact vanilla Minecraft `SnowLayerBlock` collision heights for `layers` in `1..=8`:
/// - `1` layer: empty collision (`0.0`)
/// - `2..=7` layers: `(layers - 1) * 0.125` (`0.125, 0.25, 0.375, 0.50, 0.625, 0.75`)
/// - `8` layers: full block collision (`1.0`, `qh = 128`; visual & solid snow block)
#[inline(always)]
pub const fn cell_snow_layers(layers: u8) -> u32 {
    let qh: u32 = match layers {
        0 | 1 => 0,
        2 => 16,  // 0.125
        3 => 32,  // 0.250
        4 => 48,  // 0.375
        5 => 64,  // 0.500
        6 => 80,  // 0.625
        7 => 96,  // 0.750
        _ => 128, // 1.000
    };
    FLAG_SAMPLED | FLAG_LOADED | FLAG_SNOW_LAYER | qh
}

/// Ladder facing `facing_dir` (the direction away from its backing wall; backing wall is opposite).
#[inline(always)]
pub const fn cell_ladder(facing_dir: HorizDir) -> u32 {
    FLAG_SAMPLED
        | FLAG_LOADED
        | FLAG_CLIMBABLE
        | FLAG_LADDER
        | ((facing_dir as u32) << BITS_DIR_SHIFT)
}

#[inline(always)]
pub const fn cell_vine(has_solid_backing: bool) -> u32 {
    let base = FLAG_SAMPLED | FLAG_LOADED | FLAG_VINE;
    if has_solid_backing {
        base | FLAG_CLIMBABLE
    } else {
        base
    }
}

#[inline(always)]
pub const fn cell_scaffolding() -> u32 {
    FLAG_SAMPLED | FLAG_LOADED | FLAG_CLIMBABLE | FLAG_SCAFFOLDING | FLAG_SOFT_LAND
}

#[inline(always)]
pub const fn cell_bamboo() -> u32 {
    FLAG_SAMPLED | FLAG_LOADED | FLAG_UNSTANDABLE | FLAG_BAMBOO | 128
}

#[inline(always)]
pub const fn cell_lily_pad() -> u32 {
    // 1.5 / 16 = 0.09375 -> 12 / 128
    FLAG_SAMPLED | FLAG_LOADED | FLAG_LILY_PAD | 12
}

#[inline(always)]
pub const fn cell_ice() -> u32 {
    FLAG_SAMPLED | FLAG_LOADED | FLAG_ICE | 128
}

#[inline(always)]
pub const fn cell_cobweb() -> u32 {
    FLAG_SAMPLED
        | FLAG_LOADED
        | FLAG_PENALTY_EXTREME
        | FLAG_PENALTY_HIGH
        | FLAG_NO_JUMP
        | FLAG_SOFT_LAND
}

#[inline(always)]
pub const fn cell_sweet_berry() -> u32 {
    FLAG_SAMPLED | FLAG_LOADED | FLAG_PENALTY_HIGH | FLAG_NO_JUMP
}

#[inline(always)]
pub const fn cell_honey() -> u32 {
    FLAG_SAMPLED | FLAG_LOADED | FLAG_PENALTY_LOW | FLAG_NO_JUMP | FLAG_SOFT_LAND | 128
}

#[inline(always)]
pub const fn cell_slime() -> u32 {
    FLAG_SAMPLED | FLAG_LOADED | FLAG_PENALTY_LOW | FLAG_SOFT_LAND | 128
}

#[inline(always)]
pub const fn cell_hay() -> u32 {
    FLAG_SAMPLED | FLAG_LOADED | FLAG_SOFT_LAND | 128
}

#[inline(always)]
pub const fn cell_fence() -> u32 {
    FLAG_SAMPLED | FLAG_LOADED | 192 // 1.50
}

// --- Inline cell word decoders ---

#[inline(always)]
pub const fn cell_is_loaded(cell: u32) -> bool {
    (cell & FLAG_LOADED) != 0
}

#[inline(always)]
pub const fn cell_height(cell: u32) -> f64 {
    (cell & HEIGHT_MASK) as f64 * INV_QUANTIZE
}

#[inline(always)]
pub const fn cell_min_y(cell: u32) -> f64 {
    if (cell & FLAG_TOP_HALF_ONLY) != 0 {
        0.5
    } else {
        0.0
    }
}

#[inline(always)]
pub const fn cell_is_hazard(cell: u32) -> bool {
    (cell & FLAG_HAZARD) != 0
}

#[inline(always)]
pub const fn cell_is_passable(cell: u32) -> bool {
    (cell & (FLAG_LOADED | FLAG_HAZARD)) == FLAG_LOADED && (cell & HEIGHT_MASK) <= 1
}

#[inline(always)]
pub const fn cell_is_fence(cell: u32) -> bool {
    (cell & FLAG_LOADED) != 0 && (cell & HEIGHT_MASK) > 160
}

/// True if cell `(x, y, z)` does not intersect a vertical body segment ending at `head_top_y`.
/// Crucially allows passing beneath `FLAG_TOP_HALF_ONLY` ceilings (top slabs, upside-down stairs)
/// when `head_top_y <= y + 0.50`!
#[inline(always)]
pub fn cell_clears_head(cell: u32, cell_y: i32, head_top_y: f64) -> bool {
    if (cell & (FLAG_LOADED | FLAG_HAZARD)) != FLAG_LOADED {
        return false;
    }
    if (cell & HEIGHT_MASK) <= 1 {
        return true;
    }
    if (cell & FLAG_TOP_HALF_ONLY) != 0 && (cell & FLAG_WATER) == 0 {
        return head_top_y <= cell_y as f64 + 0.50;
    }
    false
}

/// Pure, thread-safe voxel world view implemented by `SlabWorld`, FFI views, and `SimWorld`.
pub trait VoxelWorld: Sync {
    /// Returns the bit-packed 32-bit voxel word for `(x, y, z)`.
    fn sample_cell(&self, x: i32, y: i32, z: i32) -> u32;

    /// Returns Minecraft's deterministic per-block XZ bamboo stalk center offset in `[-0.25, +0.25]`.
    #[inline(always)]
    fn bamboo_offset_xz(&self, _x: i32, _y: i32, _z: i32) -> (f32, f32) {
        (0.0, 0.0)
    }

    #[inline(always)]
    fn is_loaded(&self, x: i32, y: i32, z: i32) -> bool {
        cell_is_loaded(self.sample_cell(x, y, z))
    }

    #[inline(always)]
    fn collision_height(&self, x: i32, y: i32, z: i32) -> f64 {
        let c = self.sample_cell(x, y, z);
        if cell_is_loaded(c) { cell_height(c) } else { 0.0 }
    }

    #[inline(always)]
    fn is_passable(&self, x: i32, y: i32, z: i32) -> bool {
        cell_is_passable(self.sample_cell(x, y, z))
    }

    #[inline(always)]
    fn is_passable_or_climbable(&self, x: i32, y: i32, z: i32) -> bool {
        let c = self.sample_cell(x, y, z);
        (c & (FLAG_LOADED | FLAG_HAZARD)) == FLAG_LOADED
            && ((c & HEIGHT_MASK) <= 1 || (c & FLAG_CLIMBABLE) != 0)
    }

    #[inline(always)]
    fn is_solid_support(&self, x: i32, y: i32, z: i32) -> bool {
        let c = self.sample_cell(x, y, z);
        (c & (FLAG_LOADED | FLAG_HAZARD)) == FLAG_LOADED && (c & HEIGHT_MASK) > 1
    }

    #[inline(always)]
    fn is_fence_or_tall_barrier(&self, x: i32, y: i32, z: i32) -> bool {
        cell_is_fence(self.sample_cell(x, y, z))
    }

    #[inline(always)]
    fn is_stair_or_slab(&self, x: i32, y: i32, z: i32) -> bool {
        (self.sample_cell(x, y, z) & FLAG_STAIR_OR_SLAB) != 0
    }

    #[inline(always)]
    fn is_water(&self, x: i32, y: i32, z: i32) -> bool {
        (self.sample_cell(x, y, z) & FLAG_WATER) != 0
    }

    #[inline(always)]
    fn is_hazard(&self, x: i32, y: i32, z: i32) -> bool {
        cell_is_hazard(self.sample_cell(x, y, z))
    }

    #[inline(always)]
    fn is_climbable(&self, x: i32, y: i32, z: i32) -> bool {
        (self.sample_cell(x, y, z) & FLAG_CLIMBABLE) != 0
    }

    #[inline(always)]
    fn is_vine(&self, x: i32, y: i32, z: i32) -> bool {
        (self.sample_cell(x, y, z) & FLAG_VINE) != 0
    }

    #[inline(always)]
    fn is_scaffolding(&self, x: i32, y: i32, z: i32) -> bool {
        (self.sample_cell(x, y, z) & FLAG_SCAFFOLDING) != 0
    }

    #[inline(always)]
    fn is_bamboo(&self, x: i32, y: i32, z: i32) -> bool {
        (self.sample_cell(x, y, z) & FLAG_BAMBOO) != 0
    }

    #[inline(always)]
    fn is_ladder(&self, x: i32, y: i32, z: i32) -> bool {
        (self.sample_cell(x, y, z) & FLAG_LADDER) != 0
    }

    #[inline(always)]
    fn is_lily_pad(&self, x: i32, y: i32, z: i32) -> bool {
        (self.sample_cell(x, y, z) & FLAG_LILY_PAD) != 0
    }

    #[inline(always)]
    fn is_snow_layer(&self, x: i32, y: i32, z: i32) -> bool {
        (self.sample_cell(x, y, z) & FLAG_SNOW_LAYER) != 0
    }

    #[inline(always)]
    fn is_ice(&self, x: i32, y: i32, z: i32) -> bool {
        (self.sample_cell(x, y, z) & FLAG_ICE) != 0
    }

    #[inline(always)]
    fn is_soft_landing(&self, x: i32, y: i32, z: i32) -> bool {
        (self.sample_cell(x, y, z) & (FLAG_SOFT_LAND | FLAG_WATER)) != 0
    }

    #[inline(always)]
    fn is_upward_bubble_column(&self, x: i32, y: i32, z: i32) -> bool {
        (self.sample_cell(x, y, z) & FLAG_BUBBLE_UP) != 0
    }

    /// Backing wall vector `(dx, dz)` from ladder cell toward the block it is mounted on.
    #[inline(always)]
    fn ladder_wall_dir(&self, x: i32, y: i32, z: i32) -> (i32, i32) {
        let c = self.sample_cell(x, y, z);
        if (c & FLAG_LADDER) == 0 {
            return (0, 0);
        }
        let dir_ord = (c >> BITS_DIR_SHIFT) & 3;
        match dir_ord {
            0 => (0, 1),  // facing North (-Z) -> backing wall is South (+Z)
            1 => (0, -1), // facing South (+Z) -> backing wall is North (-Z)
            2 => (1, 0),  // facing West (-X) -> backing wall is East (+X)
            _ => (-1, 0), // facing East (+X) -> backing wall is West (-X)
        }
    }

    #[inline(always)]
    fn can_step_up_stair(&self, from_x: i32, from_z: i32, sx: i32, sy: i32, sz: i32) -> bool {
        let c = self.sample_cell(sx, sy, sz);
        if (c & FLAG_BOTTOM_STAIR) == 0 {
            return false;
        }
        let (fdx, fdz) = HorizDir::from_ord(c >> BITS_DIR_SHIFT).to_dx_dz();
        let dx = sx - from_x;
        let dz = sz - from_z;
        dx * fdx + dz * fdz > 0
    }

    #[inline(always)]
    fn is_low_floor_obstacle(&self, x: i32, y: i32, z: i32) -> bool {
        let c = self.sample_cell(x, y, z);
        (c & (FLAG_LOADED | FLAG_HAZARD)) == FLAG_LOADED && (c & HEIGHT_MASK) <= 16
    }

    #[inline(always)]
    fn is_low_obstacle_jump_clear(&self, x: i32, y: i32, z: i32) -> bool {
        let c = self.sample_cell(x, y, z);
        (c & (FLAG_LOADED | FLAG_HAZARD | FLAG_VINE | FLAG_PENALTY_HIGH | FLAG_NO_JUMP)) == FLAG_LOADED
            && (c & HEIGHT_MASK) <= 16
            && !self.is_fence_or_tall_barrier(x, y - 1, z)
    }

    #[inline(always)]
    fn can_jump_from(&self, x: i32, y: i32, z: i32) -> bool {
        let c0 = self.sample_cell(x, y, z);
        if (c0 & (FLAG_WATER | FLAG_VINE | FLAG_PENALTY_HIGH | FLAG_NO_JUMP)) != 0 {
            return false;
        }
        let c1 = self.sample_cell(x, y + 1, z);
        if (c1 & (FLAG_PENALTY_HIGH | FLAG_NO_JUMP | FLAG_VINE)) != 0 {
            return false;
        }
        let cm1 = self.sample_cell(x, y - 1, z);
        (cm1 & FLAG_NO_JUMP) == 0
    }

    #[inline(always)]
    fn is_air_clear_for_jump(&self, x: i32, y: i32, z: i32) -> bool {
        let c = self.sample_cell(x, y, z);
        (c & (FLAG_LOADED | FLAG_HAZARD | FLAG_WATER | FLAG_VINE | FLAG_PENALTY_HIGH | FLAG_NO_JUMP))
            == FLAG_LOADED
            && (c & HEIGHT_MASK) <= 1
    }

    #[inline(always)]
    fn traversal_penalty(&self, x: i32, y: i32, z: i32) -> f32 {
        let w0 = self.sample_cell(x, y, z);
        let w1 = self.sample_cell(x, y + 1, z);
        let wm1 = self.sample_cell(x, y - 1, z);
        let mut pen = 0.0_f32;
        if (w0 & FLAG_PENALTY_EXTREME) != 0 {
            pen += 14.0;
        } else if (w0 & FLAG_PENALTY_HIGH) != 0 {
            pen += 6.0;
        }
        if (w1 & FLAG_PENALTY_EXTREME) != 0 {
            pen += 14.0;
        } else if (w1 & FLAG_PENALTY_HIGH) != 0 {
            pen += 6.0;
        }
        if (wm1 & FLAG_PENALTY_LOW) != 0 {
            pen += 1.2;
        }
        pen
    }

    #[inline(always)]
    fn cell_move_penalty(&self, x: i32, y: i32, z: i32) -> f32 {
        let w0 = self.sample_cell(x, y, z);
        let w1 = self.sample_cell(x, y + 1, z);
        let mut pen = self.traversal_penalty(x, y, z);
        if ((w0 | w1) & FLAG_VINE) != 0 {
            pen += 3.0;
        }
        pen
    }

    /// Exact feet surface Y when standing in canonical cell `(x, y, z)`, or `f64::NAN` if not standable.
    ///
    /// Canonical cell mapping:
    /// - Low surfaces `[0.05..0.65]` (slabs, carpets, lily pads, snow 2..6 layers) belong to cell `y`.
    /// - High surfaces `(0.65..1.05]` (7-layer snow, full blocks, top slabs, stairs) belong to cell `y + 1`.
    /// - Respects `FLAG_TOP_HALF_ONLY` at `y + 2` (so bottom slab `y+0.5` under top slab `y+2.5` is standable!).
    fn standing_surface_y(&self, x: i32, y: i32, z: i32) -> f64 {
        let cell = self.sample_cell(x, y, z);
        if (cell & (FLAG_LOADED | FLAG_HAZARD)) != FLAG_LOADED {
            return f64::NAN;
        }
        let qh = cell & HEIGHT_MASK;
        if qh <= 1 {
            if (cell & FLAG_WATER) != 0 {
                return f64::NAN;
            }
            let below = self.sample_cell(x, y - 1, z);
            if (below & FLAG_SCAFFOLDING) != 0 && (below & (FLAG_LOADED | FLAG_HAZARD)) == FLAG_LOADED
            {
                let above = self.sample_cell(x, y + 1, z);
                if (above & (FLAG_LOADED | FLAG_HAZARD | FLAG_WATER)) != FLAG_LOADED
                    || (above & HEIGHT_MASK) > 1
                {
                    return f64::NAN;
                }
                return y as f64;
            }
            if (below & (FLAG_LOADED | FLAG_HAZARD | FLAG_UNSTANDABLE)) != FLAG_LOADED {
                return f64::NAN;
            }
            let below_q = below & HEIGHT_MASK;
            if below_q <= 83 || below_q > 134 {
                return f64::NAN;
            }
            let surf = (y - 1) as f64 + below_q as f64 * INV_QUANTIZE;
            let above = self.sample_cell(x, y + 1, z);
            if (above & FLAG_WATER) != 0 || !cell_clears_head(above, y + 1, surf + 1.80) {
                return f64::NAN;
            }
            return surf;
        }
        if (7..=83).contains(&qh) && (cell & FLAG_UNSTANDABLE) == 0 && (cell & FLAG_TOP_HALF_ONLY) == 0
        {
            if self.is_fence_or_tall_barrier(x, y - 1, z) {
                return f64::NAN;
            }
            let surf = y as f64 + qh as f64 * INV_QUANTIZE;
            let above = self.sample_cell(x, y + 1, z);
            if (above & FLAG_WATER) != 0 || !cell_clears_head(above, y + 1, surf + 1.80) {
                return f64::NAN;
            }
            if surf + 1.80 > (y + 2) as f64 + 0.001 {
                let head2 = self.sample_cell(x, y + 2, z);
                if (head2 & FLAG_WATER) != 0 || !cell_clears_head(head2, y + 2, surf + 1.80) {
                    return f64::NAN;
                }
            }
            return surf;
        }
        f64::NAN
    }

    #[inline(always)]
    fn is_standable(&self, x: i32, y: i32, z: i32) -> bool {
        !self.standing_surface_y(x, y, z).is_nan()
    }

    /// Checks headroom clearance across `from` and `to` columns respecting `FLAG_TOP_HALF_ONLY` ceilings.
    fn has_vertical_clearance(
        &self,
        from_x: i32,
        from_z: i32,
        from_surf: f64,
        to_x: i32,
        to_z: i32,
        to_surf: f64,
    ) -> bool {
        let head_top = from_surf.max(to_surf) + 1.7999;
        let top_y = head_top.floor() as i32;
        let from_start = from_surf.floor() as i32 + 1;
        for cy in from_start..=top_y {
            if !cell_clears_head(self.sample_cell(from_x, cy, from_z), cy, head_top) {
                return false;
            }
        }
        let to_start = to_surf.floor() as i32 + 1;
        for cy in to_start..=top_y {
            if !cell_clears_head(self.sample_cell(to_x, cy, to_z), cy, head_top) {
                return false;
            }
        }
        true
    }

    /// Returns true if cell `(x, y, z)` has a solid 2-block head-hitter ceiling directly above
    /// (`ceiling_bottom - stand_surf` in `[1.82, 2.25]`), enabling 8.8–10.1 b/s head-hitter boosts!
    #[inline]
    fn has_head_hitter_ceiling(&self, x: i32, _y: i32, z: i32, stand_surf: f64) -> bool {
        if stand_surf.is_nan() {
            return false;
        }
        let ceil_y = (stand_surf + 1.80).floor() as i32 + 1;
        let c = self.sample_cell(x, ceil_y, z);
        if !cell_is_loaded(c) || cell_is_hazard(c) || (c & FLAG_WATER) != 0 {
            return false;
        }
        if (c & HEIGHT_MASK) <= 1 {
            // Also check ceil_y - 1 for top-half slab ceiling at +2.5 over bottom slab at +0.5
            let cm1 = self.sample_cell(x, ceil_y - 1, z);
            if (cm1 & FLAG_TOP_HALF_ONLY) != 0 {
                let gap = ((ceil_y - 1) as f64 + 0.5) - stand_surf;
                return (1.82..=2.25).contains(&gap);
            }
            return false;
        }
        let ceil_bottom = ceil_y as f64 + cell_min_y(c);
        let gap = ceil_bottom - stand_surf;
        (1.82..=2.25).contains(&gap)
    }

    /// True only for a multi-block head-hitter ceiling span (at least 2 consecutive cells along
    /// travel direction and passable head-space ahead), NOT an isolated tree leaf next to a trunk!
    #[inline]
    fn is_head_hitter_corridor(
        &self,
        cx: i32,
        cy: i32,
        cz: i32,
        nx: i32,
        ny: i32,
        nz: i32,
        to_surf: f64,
    ) -> bool {
        if to_surf.is_nan() || !self.has_head_hitter_ceiling(nx, ny, nz, to_surf) {
            return false;
        }
        let dx = (nx - cx).signum();
        let dz = (nz - cz).signum();
        if dx == 0 && dz == 0 {
            return false;
        }
        if !self.is_passable(nx + dx, ny + 1, nz + dz) {
            return false;
        }
        let from_surf = self.standing_surface_y(cx, cy, cz);
        let prev_hh = !from_surf.is_nan() && self.has_head_hitter_ceiling(cx, cy, cz, from_surf);
        let next_hh = self.has_head_hitter_ceiling(nx + dx, ny, nz + dz, to_surf);
        prev_hh || next_hh
    }

    #[inline(always)]
    fn is_flyable(&self, x: i32, y: i32, z: i32) -> bool {
        self.is_passable(x, y, z)
            && self.is_passable(x, y + 1, z)
            && !self.is_fence_or_tall_barrier(x, y - 1, z)
    }

    #[inline(always)]
    fn is_swimmable(&self, x: i32, y: i32, z: i32) -> bool {
        let c = self.sample_cell(x, y, z);
        (c & (FLAG_LOADED | FLAG_WATER | FLAG_HAZARD)) == (FLAG_LOADED | FLAG_WATER)
            && (c & HEIGHT_MASK) <= 1
            && self.is_passable(x, y + 1, z)
            && !self.is_fence_or_tall_barrier(x, y - 1, z)
    }

    /// True if cell `(x, y, z)` can be traversed in Minecraft 1.13+ horizontal sprint-swim pose
    /// (`0.60m` height — fits cleanly in 1-block-tall underwater tunnels and submerged swim lanes!).
    #[inline(always)]
    fn is_sprint_swimmable(&self, x: i32, y: i32, z: i32) -> bool {
        let c = self.sample_cell(x, y, z);
        (c & (FLAG_LOADED | FLAG_WATER | FLAG_HAZARD)) == (FLAG_LOADED | FLAG_WATER)
            && (c & HEIGHT_MASK) <= 1
            && !self.is_fence_or_tall_barrier(x, y - 1, z)
    }

    #[inline(always)]
    fn is_surface_water(&self, x: i32, y: i32, z: i32) -> bool {
        self.is_swimmable(x, y, z) && !self.is_water(x, y + 1, z)
    }

    #[inline(always)]
    fn is_submerged_water(&self, x: i32, y: i32, z: i32) -> bool {
        self.is_water(x, y, z) && self.is_water(x, y + 1, z)
    }

    fn can_swim_diag_corner(&self, cx: i32, cz: i32, min_col_y: i32, max_col_y: i32) -> bool {
        if self.is_fence_or_tall_barrier(cx, min_col_y - 1, cz) {
            return false;
        }
        for cy in min_col_y..=(max_col_y + 1) {
            if !self.is_passable(cx, cy, cz) {
                return false;
            }
        }
        true
    }

    /// Checks whether the horizontal corridor between two adjacent bamboo/solid flanks at `(x, y, z)`
    /// leaves `>= 0.62m` actual clearance accounting for deterministic bamboo XZ offsets!
    fn bamboo_corridor_width_ok(&self, x: i32, y: i32, z: i32) -> bool {
        const BAMBOO_HALF: f32 = 0.09375; // 3/32 stalk collision half-width
        const MIN_GAP: f32 = 0.64; // 0.60 player width + 0.04 margin

        // Check X-pinch: solid/bamboo at x-1 and x+1
        let lx_b = self.is_bamboo(x - 1, y, z) || self.is_bamboo(x - 1, y + 1, z);
        let rx_b = self.is_bamboo(x + 1, y, z) || self.is_bamboo(x + 1, y + 1, z);
        if lx_b || rx_b {
            let left_edge = if lx_b {
                let (ox, _) = self.bamboo_offset_xz(x - 1, y, z);
                -0.5 + ox + BAMBOO_HALF
            } else if !self.is_passable(x - 1, y + 1, z) || self.collision_height(x - 1, y, z) > 0.605 {
                0.0
            } else {
                -10.0
            };
            let right_edge = if rx_b {
                let (ox, _) = self.bamboo_offset_xz(x + 1, y, z);
                1.5 + ox - BAMBOO_HALF
            } else if !self.is_passable(x + 1, y + 1, z) || self.collision_height(x + 1, y, z) > 0.605 {
                1.0
            } else {
                10.0
            };
            if right_edge - left_edge < MIN_GAP {
                return false;
            }
        }

        // Check Z-pinch: solid/bamboo at z-1 and z+1
        let lz_b = self.is_bamboo(x, y, z - 1) || self.is_bamboo(x, y + 1, z - 1);
        let rz_b = self.is_bamboo(x, y, z + 1) || self.is_bamboo(x, y + 1, z + 1);
        if lz_b || rz_b {
            let back_edge = if lz_b {
                let (_, oz) = self.bamboo_offset_xz(x, y, z - 1);
                -0.5 + oz + BAMBOO_HALF
            } else if !self.is_passable(x, y + 1, z - 1) || self.collision_height(x, y, z - 1) > 0.605 {
                0.0
            } else {
                -10.0
            };
            let front_edge = if rz_b {
                let (_, oz) = self.bamboo_offset_xz(x, y, z + 1);
                1.5 + oz - BAMBOO_HALF
            } else if !self.is_passable(x, y + 1, z + 1) || self.collision_height(x, y, z + 1) > 0.605 {
                1.0
            } else {
                10.0
            };
            if front_edge - back_edge < MIN_GAP {
                return false;
            }
        }
        true
    }

    /// Diagonal movement corner check parameterized by `max_step_height` (supports 1-block talisman & 6-layer snow!).
    fn can_move_diag(&self, x: i32, y: i32, z: i32, dx: i32, dz: i32, max_step_height: f32) -> bool {
        let origin = self.sample_cell(x, y, z);
        let origin_pen = origin & (FLAG_PENALTY_HIGH | FLAG_NO_JUMP);
        let forbid_pen = if origin_pen == 0 {
            FLAG_PENALTY_HIGH | FLAG_NO_JUMP
        } else {
            0
        };
        let forbid_water = if (origin & FLAG_WATER) == 0 {
            FLAG_WATER
        } else {
            0
        };
        let corner_mask = FLAG_LOADED | FLAG_HAZARD | FLAG_VINE | forbid_pen | forbid_water;
        // Allow low corner collision up to `min(max_step_height, 0.78)` for normal stepping (fixes 6-layer snow 0.625 with step boost!)
        let max_corner_q = quantize_height((max_step_height as f64).min(0.65));

        let c1 = self.sample_cell(x + dx, y, z);
        if (c1 & corner_mask) != FLAG_LOADED || (c1 & HEIGHT_MASK) > max_corner_q {
            return false;
        }
        let c2 = self.sample_cell(x, y, z + dz);
        if (c2 & corner_mask) != FLAG_LOADED || (c2 & HEIGHT_MASK) > max_corner_q {
            return false;
        }
        let h1 = self.sample_cell(x + dx, y + 1, z);
        let h2 = self.sample_cell(x, y + 1, z + dz);
        if !cell_is_passable(h1)
            || (h1 & (FLAG_VINE | forbid_pen)) != 0
            || !cell_is_passable(h2)
            || (h2 & (FLAG_VINE | forbid_pen)) != 0
        {
            return false;
        }
        let f1 = self.sample_cell(x + dx, y - 1, z);
        let f2 = self.sample_cell(x, y - 1, z + dz);
        if cell_is_fence(f1)
            || cell_is_hazard(f1)
            || cell_is_fence(f2)
            || cell_is_hazard(f2)
        {
            return false;
        }
        let corner_raised = (c1 & HEIGHT_MASK) > 25 || (c2 & HEIGHT_MASK) > 25;
        if (origin & HEIGHT_MASK) > 25 || corner_raised {
            let need_top = y as f64
                + ((origin & HEIGHT_MASK)
                    .max(c1 & HEIGHT_MASK)
                    .max(c2 & HEIGHT_MASK) as f64)
                    * INV_QUANTIZE
                + 1.7999;
            if !cell_clears_head(self.sample_cell(x + dx, y + 2, z), y + 2, need_top)
                || !cell_clears_head(self.sample_cell(x, y + 2, z + dz), y + 2, need_top)
            {
                return false;
            }
            if corner_raised
                && (!cell_clears_head(self.sample_cell(x, y + 2, z), y + 2, need_top)
                    || !cell_clears_head(
                        self.sample_cell(x + dx, y + 2, z + dz),
                        y + 2,
                        need_top,
                    ))
            {
                return false;
            }
        }
        true
    }

    #[inline]
    fn tall_wall_count(&self, x: i32, y: i32, z: i32) -> i32 {
        let mut count = 0;
        if !self.is_passable(x + 1, y + 1, z) || self.is_fence_or_tall_barrier(x + 1, y - 1, z) {
            count += 1;
        }
        if !self.is_passable(x - 1, y + 1, z) || self.is_fence_or_tall_barrier(x - 1, y - 1, z) {
            count += 1;
        }
        if !self.is_passable(x, y + 1, z + 1) || self.is_fence_or_tall_barrier(x, y - 1, z + 1) {
            count += 1;
        }
        if !self.is_passable(x, y + 1, z - 1) || self.is_fence_or_tall_barrier(x, y - 1, z - 1) {
            count += 1;
        }
        count
    }

    #[inline]
    fn climbable_col_mask(&self, x: i32, y: i32, z: i32) -> u8 {
        let mut m = if self.is_climbable(x, y, z) { 1 } else { 0 };
        if self.is_climbable(x, y + 1, z) {
            m |= 2;
        }
        if self.is_climbable(x, y - 1, z) {
            m |= 4;
        }
        m
    }
}
