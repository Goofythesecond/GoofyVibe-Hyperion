//! Core math, coordinate packing, branchless heuristics, fast RNG & noise primitives.
//! Zero external dependencies; designed for LLVM auto-vectorization and zero-GC hot loops.

#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Default)]
pub struct BlockPos3i {
    pub x: i32,
    pub y: i32,
    pub z: i32,
}

impl BlockPos3i {
    #[inline(always)]
    pub const fn new(x: i32, y: i32, z: i32) -> Self {
        Self { x, y, z }
    }

    #[inline(always)]
    pub const fn offset(self, dx: i32, dy: i32, dz: i32) -> Self {
        Self {
            x: self.x + dx,
            y: self.y + dy,
            z: self.z + dz,
        }
    }

    #[inline(always)]
    pub const fn pack(self) -> u64 {
        pack_pos(self.x, self.y, self.z)
    }

    #[inline(always)]
    pub const fn unpack(key: u64) -> Self {
        let (x, y, z) = unpack_pos(key);
        Self { x, y, z }
    }

    #[inline(always)]
    pub fn dist_xz(self, other: Self) -> f64 {
        let dx = (self.x - other.x) as f64;
        let dz = (self.z - other.z) as f64;
        (dx * dx + dz * dz).sqrt()
    }

    #[inline(always)]
    pub fn dist_3d(self, other: Self) -> f64 {
        let dx = (self.x - other.x) as f64;
        let dy = (self.y - other.y) as f64;
        let dz = (self.z - other.z) as f64;
        (dx * dx + dy * dy + dz * dz).sqrt()
    }
}

#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, Default)]
pub struct Vec3 {
    pub x: f64,
    pub y: f64,
    pub z: f64,
}

impl Vec3 {
    pub const ZERO: Self = Self { x: 0.0, y: 0.0, z: 0.0 };

    #[inline(always)]
    pub const fn new(x: f64, y: f64, z: f64) -> Self {
        Self { x, y, z }
    }

    #[inline(always)]
    pub fn horiz_len_sq(self) -> f64 {
        self.x * self.x + self.z * self.z
    }

    #[inline(always)]
    pub fn horiz_len(self) -> f64 {
        self.horiz_len_sq().sqrt()
    }
}

/// Packs `(x, y, z)` into 64 bits: 26-bit signed X, 26-bit signed Z, 12-bit signed Y.
/// Supports XZ in [-33,554,432 .. +33,554,431] and Y in [-2048 .. +2047].
#[inline(always)]
pub const fn pack_pos(x: i32, y: i32, z: i32) -> u64 {
    (((x as u64) & 0x3FF_FFFF) << 38)
        | (((z as u64) & 0x3FF_FFFF) << 12)
        | ((y as u64) & 0xFFF)
}

#[inline(always)]
pub const fn unpack_x(key: u64) -> i32 {
    ((key as i64) >> 38) as i32
}

#[inline(always)]
pub const fn unpack_y(key: u64) -> i32 {
    (((key as i64) << 52) >> 52) as i32
}

#[inline(always)]
pub const fn unpack_z(key: u64) -> i32 {
    (((key as i64) << 26) >> 38) as i32
}

#[inline(always)]
pub const fn unpack_pos(key: u64) -> (i32, i32, i32) {
    (unpack_x(key), unpack_y(key), unpack_z(key))
}

#[inline(always)]
pub const fn pack_section_key(cx: i32, sy: i32, cz: i32) -> u64 {
    (((cx as u64) & 0x3F_FFFF) << 42)
        | (((cz as u64) & 0x3F_FFFF) << 20)
        | ((sy as u64) & 0xF_FFFF)
}

#[inline(always)]
pub const fn unpack_section_key(key: u64) -> (i32, i32, i32) {
    let cx = ((key as i64) >> 42) as i32;
    let cz = (((key as i64) << 22) >> 42) as i32;
    let sy = (((key as i64) << 44) >> 44) as i32;
    (cx, sy, cz)
}

/// Fast bijective 64-bit integer mixer (SplitMix64 finalizer).
#[inline(always)]
pub const fn mix64(mut h: u64) -> u64 {
    h ^= h >> 30;
    h = h.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    h ^= h >> 27;
    h = h.wrapping_mul(0x94D0_49BB_1331_11EB);
    h ^ (h >> 31)
}

/// Exact zero-sqrt 8-way octile distance on XZ grid (branchless).
#[inline(always)]
pub fn octile_xz(dx: i32, dz: i32) -> f32 {
    let adx = dx.abs();
    let adz = dz.abs();
    let max = adx.max(adz) as f32;
    let min = adx.min(adz) as f32;
    max + 0.414_213_56_f32 * min
}

/// Fast zero-sqrt 26-connected 3D octile distance (branchless).
#[inline(always)]
pub fn octile_3d(dx: i32, dy: i32, dz: i32) -> f32 {
    let ax = dx.abs();
    let ay = dy.abs();
    let az = dz.abs();
    let max = ax.max(ay.max(az));
    let min = ax.min(ay.min(az));
    let mid = (ax + ay + az) - max - min;
    max as f32 + 0.414_213_56_f32 * mid as f32 + 0.317_837_25_f32 * min as f32
}

/// Wraps angle in degrees to `[-180, 180)`.
#[inline(always)]
pub fn wrap_degrees_f32(deg: f32) -> f32 {
    let mut r = deg % 360.0;
    if r >= 180.0 {
        r -= 360.0;
    }
    if r < -180.0 {
        r += 360.0;
    }
    r
}

#[inline(always)]
pub fn wrap_degrees_f64(deg: f64) -> f64 {
    let mut r = deg % 360.0;
    if r >= 180.0 {
        r -= 360.0;
    }
    if r < -180.0 {
        r += 360.0;
    }
    r
}

#[inline(always)]
pub fn clamp_f32(v: f32, lo: f32, hi: f32) -> f32 {
    if v < lo {
        lo
    } else if v > hi {
        hi
    } else {
        v
    }
}

#[inline(always)]
pub fn clamp_f64(v: f64, lo: f64, hi: f64) -> f64 {
    if v < lo {
        lo
    } else if v > hi {
        hi
    } else {
        v
    }
}

#[inline(always)]
pub fn lerp_f64(t: f64, a: f64, b: f64) -> f64 {
    a + t * (b - a)
}

#[inline(always)]
pub fn smoothstep(edge0: f64, edge1: f64, x: f64) -> f64 {
    let denom = edge1 - edge0;
    if denom.abs() < 1e-12 {
        return if x >= edge1 { 1.0 } else { 0.0 };
    }
    let t = clamp_f64((x - edge0) / denom, 0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Minecraft yaw convention: `yaw = atan2(-dx, dz)` in degrees (`+Z` is 0 deg, `-X` is +90 deg).
#[inline(always)]
pub fn mc_yaw_deg(dx: f64, dz: f64) -> f32 {
    (-dx).atan2(dz).to_degrees() as f32
}

/// Unit forward XZ vector for a Minecraft yaw angle in degrees.
#[inline(always)]
pub fn mc_yaw_forward(yaw_deg: f32) -> (f64, f64) {
    let rad = (yaw_deg as f64).to_radians();
    (-rad.sin(), rad.cos())
}

/// Smooth 8-block bilinear XZ value noise tie-breaker in `[0, strength * 0.035]`.
/// Continuous across adjacent voxels so human route variety never creates block-to-block zig-zags.
#[inline]
pub fn tie_jitter(seed: u64, x: i32, _y: i32, z: i32, strength: f32) -> f32 {
    if strength <= 0.0 {
        return 0.0;
    }
    let cx = x.div_euclid(8);
    let cz = z.div_euclid(8);
    let fx = (x - cx * 8) as f32 * 0.125;
    let fz = (z - cz * 8) as f32 * 0.125;
    let ux = fx * fx * (3.0 - 2.0 * fx);
    let uz = fz * fz * (3.0 - 2.0 * fz);
    let n00 = grid_corner_noise(seed, cx, cz);
    let n10 = grid_corner_noise(seed, cx + 1, cz);
    let n01 = grid_corner_noise(seed, cx, cz + 1);
    let n11 = grid_corner_noise(seed, cx + 1, cz + 1);
    let nx0 = n00 + (n10 - n00) * ux;
    let nx1 = n01 + (n11 - n01) * ux;
    let n = nx0 + (nx1 - nx0) * uz;
    n * strength.min(1.0) * 0.035
}

#[inline(always)]
fn grid_corner_noise(seed: u64, cx: i32, cz: i32) -> f32 {
    let h = mix64(
        seed ^ (cx as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)
            ^ (cz as u64).wrapping_mul(0x94D0_49BB_1331_11EB),
    );
    ((h >> 40) as u32) as f32 * (1.0 / 16_777_216.0_f32)
}

#[inline(always)]
pub const fn dir_offset(seed: u64) -> usize {
    (seed & 7) as usize
}

/// Fast deterministic SplitMix64 PRNG (zero allocation, full statistical quality).
#[derive(Copy, Clone, Debug)]
pub struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    #[inline(always)]
    pub const fn new(seed: u64) -> Self {
        Self {
            state: if seed == 0 { 0x9E37_79B9_7F4A_7C15 } else { seed },
        }
    }

    #[inline(always)]
    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        mix64(self.state)
    }

    #[inline(always)]
    pub fn next_f64(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) * (1.0 / 9_007_199_254_740_992.0)
    }

    #[inline(always)]
    pub fn next_f32(&mut self) -> f32 {
        ((self.next_u64() >> 40) as f32) * (1.0 / 16_777_216.0)
    }

    #[inline(always)]
    pub fn next_u32_bounded(&mut self, bound: u32) -> u32 {
        if bound <= 1 {
            return 0;
        }
        ((self.next_u64() >> 32) as u32) % bound
    }

    #[inline(always)]
    pub fn next_bool(&mut self) -> bool {
        (self.next_u64() & 1) != 0
    }

    #[inline(always)]
    pub fn next_range(&mut self, lo: f64, hi: f64) -> f64 {
        lo + self.next_f64() * (hi - lo)
    }

    /// Standard Box-Muller Gaussian N(0, 1).
    #[inline]
    pub fn next_gaussian(&mut self) -> f64 {
        let u1 = self.next_f64().max(1e-12);
        let u2 = self.next_f64();
        (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()
    }

    /// Clamped log-normal sample around `median` with log-space sigma.
    #[inline]
    pub fn next_log_normal(&mut self, median: f64, sigma: f64, lo: f64, hi: f64) -> f64 {
        let val = median * (sigma * self.next_gaussian()).exp();
        clamp_f64(val, lo, hi)
    }
}

/// 8-way horizontal neighbor offsets: 4 cardinals then 4 diagonals.
pub const DX_8: [i32; 8] = [1, -1, 0, 0, 1, 1, -1, -1];
pub const DZ_8: [i32; 8] = [0, 0, 1, -1, 1, -1, 1, -1];

/// Computes exact vanilla Minecraft jump height from jump_strength + jump_boost_power & gravity.
pub fn compute_max_jump_height(jump_vy: f64, gravity: f64) -> f32 {
    if !jump_vy.is_finite() || !gravity.is_finite() || gravity <= 0.0 {
        return 1.25;
    }
    let mut vy = jump_vy;
    let mut h = 0.0;
    for _ in 0..200 {
        if vy <= 0.0 {
            break;
        }
        h += vy;
        vy = (vy - gravity) * 0.98;
    }
    clamp_f32((h - 0.002) as f32, 0.0, 6.25)
}

/// Inverse of `compute_max_jump_height`: finds exact initial jump `vy` for target height.
pub fn jump_vy_for_height(max_height: f64) -> f64 {
    if max_height <= 1.30 {
        return 0.42;
    }
    let mut lo = 0.42_f64;
    let mut hi = 1.60_f64;
    for _ in 0..28 {
        let mid = 0.5 * (lo + hi);
        let mut v = mid;
        let mut h = 0.0;
        for _ in 0..120 {
            if v <= 0.0 {
                break;
            }
            h += v;
            v = (v - 0.08) * 0.98;
        }
        if h < max_height {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    0.5 * (lo + hi)
}
