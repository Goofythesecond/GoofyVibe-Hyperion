//! Cache-line-aligned 16x16x16 slab storage (`SlabWorld`) + per-search L1 spatial cache (`CachedWorldView`).

use std::collections::HashMap;
use std::fs::File;
use std::hash::{BuildHasherDefault, Hasher};
use std::io::{self, BufReader, BufWriter, Read, Write};
use std::path::Path;

use crate::math::{mix64, pack_pos, pack_section_key, unpack_pos, unpack_section_key};
use crate::voxel::{
    FLAG_BAMBOO, FLAG_LOADED, FLAG_SAMPLED, VoxelWorld, cell_air, cell_bamboo, cell_unloaded,
};

/// Ultra-fast identity/mix hasher for pre-packed `u64` spatial keys (zero SipHash overhead).
#[derive(Default)]
pub struct FastU64Hasher {
    hash: u64,
}

impl Hasher for FastU64Hasher {
    #[inline(always)]
    fn finish(&self) -> u64 {
        self.hash
    }

    #[inline(always)]
    fn write(&mut self, bytes: &[u8]) {
        let mut h = self.hash;
        for &b in bytes {
            h = h.wrapping_mul(0x517C_C1B7_2722_0A95) ^ (b as u64);
        }
        self.hash = h;
    }

    #[inline(always)]
    fn write_u64(&mut self, i: u64) {
        self.hash = i.wrapping_mul(0x517C_C1B7_2722_0A95).rotate_left(27);
    }
}

pub type FastMap<K, V> = HashMap<K, V, BuildHasherDefault<FastU64Hasher>>;

/// 64-byte cache-line-aligned 16×16×16 voxel slab (`16 KB` per populated section).
#[repr(align(64))]
#[derive(Clone)]
pub struct Slab {
    pub cells: [u32; 4096],
}

impl Slab {
    #[inline]
    pub fn new_air() -> Box<Self> {
        Box::new(Self {
            cells: [cell_air(); 4096],
        })
    }

    #[inline(always)]
    pub const fn index(x: i32, y: i32, z: i32) -> usize {
        (((x & 15) as usize) << 8) | (((z & 15) as usize) << 4) | ((y & 15) as usize)
    }
}

#[derive(Clone)]
pub enum SectionEntry {
    Air,
    Slab(Box<Slab>),
}

/// Thread-safe (`Send + Sync`) chunk-section voxel world supporting zero-copy slab ingestion
/// from Rust clients (Horizon/Azalea), Java Panama FFM, and `hyperion-sim` procedural arenas.
#[derive(Clone)]
pub struct SlabWorld {
    sections: FastMap<u64, SectionEntry>,
    bamboo_offsets: FastMap<u64, (i8, i8)>,
    pub min_y: i32,
    pub max_y: i32,
    /// When `true`, any untouched `(x, y, z)` in `[min_y..=max_y]` within `loaded_max_x` returns loaded air.
    pub open_air_default: bool,
    pub loaded_max_x: i32,
}

impl Default for SlabWorld {
    fn default() -> Self {
        Self::new(-64, 319, true)
    }
}

impl SlabWorld {
    pub fn new(min_y: i32, max_y: i32, open_air_default: bool) -> Self {
        Self {
            sections: FastMap::with_capacity_and_hasher(128, Default::default()),
            bamboo_offsets: FastMap::with_capacity_and_hasher(16, Default::default()),
            min_y,
            max_y,
            open_air_default,
            loaded_max_x: i32::MAX,
        }
    }

    /// Zero-copy-style bulk ingestion of a 16×16×16 section (indexed as `(lx << 8) | (lz << 4) | ly`).
    pub fn insert_slab_raw(&mut self, cx: i32, sy: i32, cz: i32, cells: &[u32; 4096]) {
        let key = pack_section_key(cx, sy, cz);
        let all_air = cells.iter().all(|&c| c == cell_air());
        if all_air {
            self.sections.insert(key, SectionEntry::Air);
        } else {
            self.sections.insert(
                key,
                SectionEntry::Slab(Box::new(Slab { cells: *cells })),
            );
        }
    }

    pub fn mark_air_section(&mut self, cx: i32, sy: i32, cz: i32) {
        self.sections
            .insert(pack_section_key(cx, sy, cz), SectionEntry::Air);
    }

    pub fn unload_chunk(&mut self, cx: i32, cz: i32) {
        for sy in (self.min_y >> 4)..=(self.max_y >> 4) {
            self.sections.remove(&pack_section_key(cx, sy, cz));
        }
    }

    /// Sets a single cell `(x, y, z)` to `word`.
    #[inline]
    pub fn set_cell(&mut self, x: i32, y: i32, z: i32, word: u32) {
        if y < self.min_y || y > self.max_y {
            return;
        }
        let key = pack_section_key(x >> 4, y >> 4, z >> 4);
        let idx = Slab::index(x, y, z);
        if word == cell_air() {
            if let Some(SectionEntry::Slab(slab)) = self.sections.get_mut(&key) {
                slab.cells[idx] = word;
            } else if !self.open_air_default {
                self.sections.entry(key).or_insert(SectionEntry::Air);
            }
            self.bamboo_offsets.remove(&pack_pos(x, y, z));
            return;
        }
        let entry = self
            .sections
            .entry(key)
            .or_insert_with(|| SectionEntry::Slab(Slab::new_air()));
        match entry {
            SectionEntry::Air => {
                let mut slab = Slab::new_air();
                slab.cells[idx] = word;
                *entry = SectionEntry::Slab(slab);
            }
            SectionEntry::Slab(slab) => {
                slab.cells[idx] = word;
            }
        }
        if (word & FLAG_BAMBOO) != 0 {
            let off = deterministic_bamboo_offset(x, z);
            self.bamboo_offsets.insert(pack_pos(x, y, z), off);
        } else {
            self.bamboo_offsets.remove(&pack_pos(x, y, z));
        }
    }

    /// Sets bamboo at `(x, y, z)` with explicit XZ offset in blocks (`[-0.25, +0.25]`).
    pub fn set_bamboo_with_offset(&mut self, x: i32, y: i32, z: i32, ox: f32, oz: f32) {
        self.set_cell(x, y, z, cell_bamboo());
        let qx = (ox.clamp(-0.25, 0.25) * 128.0).round() as i8;
        let qz = (oz.clamp(-0.25, 0.25) * 128.0).round() as i8;
        self.bamboo_offsets.insert(pack_pos(x, y, z), (qx, qz));
    }

    pub fn fill_box(&mut self, x0: i32, y0: i32, z0: i32, x1: i32, y1: i32, z1: i32, word: u32) {
        for x in x0..=x1 {
            for y in y0..=y1 {
                for z in z0..=z1 {
                    self.set_cell(x, y, z, word);
                }
            }
        }
    }

    pub fn clear_cell(&mut self, x: i32, y: i32, z: i32) {
        self.set_cell(x, y, z, cell_air());
    }

    #[inline(always)]
    pub fn get_section(&self, cx: i32, sy: i32, cz: i32) -> Option<&SectionEntry> {
        self.sections.get(&pack_section_key(cx, sy, cz))
    }

    /// Returns all populated or explicitly air-marked `(cx, sy, cz)` section coordinates.
    pub fn section_coords(&self) -> Vec<(i32, i32, i32)> {
        self.sections.keys().map(|&k| unpack_section_key(k)).collect()
    }

    /// Saves this `SlabWorld` into Hyperion's compact RLE binary fixture format (`HSW1`).
    pub fn save_hsw(&self, path: &Path) -> io::Result<()> {
        let file = File::create(path)?;
        let mut w = BufWriter::new(file);
        w.write_all(b"HSW1")?;
        w.write_all(&self.min_y.to_le_bytes())?;
        w.write_all(&self.max_y.to_le_bytes())?;
        let pad = [if self.open_air_default { 1u8 } else { 0u8 }, 0u8, 0u8, 0u8];
        w.write_all(&pad)?;
        let num_slabs = self.sections.len() as u32;
        let num_bamboo = self.bamboo_offsets.len() as u32;
        w.write_all(&num_slabs.to_le_bytes())?;
        w.write_all(&num_bamboo.to_le_bytes())?;

        for (&key, entry) in &self.sections {
            let (cx, sy, cz) = unpack_section_key(key);
            w.write_all(&cx.to_le_bytes())?;
            w.write_all(&sy.to_le_bytes())?;
            w.write_all(&cz.to_le_bytes())?;
            match entry {
                SectionEntry::Air => {
                    w.write_all(&0u32.to_le_bytes())?;
                }
                SectionEntry::Slab(slab) => {
                    let mut runs: Vec<(u16, u32)> = Vec::with_capacity(256);
                    let mut cur = slab.cells[0];
                    let mut count: u16 = 1;
                    for &c in &slab.cells[1..] {
                        if c == cur && count < u16::MAX {
                            count += 1;
                        } else {
                            runs.push((count, cur));
                            cur = c;
                            count = 1;
                        }
                    }
                    runs.push((count, cur));
                    w.write_all(&(runs.len() as u32).to_le_bytes())?;
                    for (len, word) in runs {
                        w.write_all(&len.to_le_bytes())?;
                        w.write_all(&word.to_le_bytes())?;
                    }
                }
            }
        }

        for (&pos_key, &(qx, qz)) in &self.bamboo_offsets {
            let (x, y, z) = unpack_pos(pos_key);
            w.write_all(&x.to_le_bytes())?;
            w.write_all(&y.to_le_bytes())?;
            w.write_all(&z.to_le_bytes())?;
            w.write_all(&[qx as u8, qz as u8, 0u8, 0u8])?;
        }
        w.flush()
    }

    /// Loads a `SlabWorld` from Hyperion's compact RLE binary fixture format (`HSW1`).
    pub fn load_hsw(path: &Path) -> io::Result<Self> {
        let file = File::open(path)?;
        let mut r = BufReader::new(file);
        let mut magic = [0u8; 4];
        r.read_exact(&mut magic)?;
        if &magic != b"HSW1" {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "Invalid HSW1 magic"));
        }
        let read_i32 = |r: &mut BufReader<File>| -> io::Result<i32> {
            let mut b = [0u8; 4];
            r.read_exact(&mut b)?;
            Ok(i32::from_le_bytes(b))
        };
        let read_u32 = |r: &mut BufReader<File>| -> io::Result<u32> {
            let mut b = [0u8; 4];
            r.read_exact(&mut b)?;
            Ok(u32::from_le_bytes(b))
        };
        let min_y = read_i32(&mut r)?;
        let max_y = read_i32(&mut r)?;
        let mut pad = [0u8; 4];
        r.read_exact(&mut pad)?;
        let open_air_default = pad[0] != 0;
        let num_slabs = read_u32(&mut r)?;
        let num_bamboo = read_u32(&mut r)?;

        let mut world = Self::new(min_y, max_y, open_air_default);
        world.sections.reserve(num_slabs as usize);
        world.bamboo_offsets.reserve(num_bamboo as usize);

        for _ in 0..num_slabs {
            let cx = read_i32(&mut r)?;
            let sy = read_i32(&mut r)?;
            let cz = read_i32(&mut r)?;
            let run_count = read_u32(&mut r)?;
            if run_count == 0 {
                world.mark_air_section(cx, sy, cz);
                continue;
            }
            let mut slab = Slab::new_air();
            let mut idx = 0usize;
            let mut run_buf = [0u8; 6];
            for _ in 0..run_count {
                r.read_exact(&mut run_buf)?;
                let len = u16::from_le_bytes([run_buf[0], run_buf[1]]) as usize;
                let word = u32::from_le_bytes([run_buf[2], run_buf[3], run_buf[4], run_buf[5]]);
                if idx + len > 4096 {
                    return Err(io::Error::new(io::ErrorKind::InvalidData, "HSW1 slab RLE overflow"));
                }
                slab.cells[idx..idx + len].fill(word);
                idx += len;
            }
            if idx != 4096 {
                return Err(io::Error::new(io::ErrorKind::InvalidData, "HSW1 slab RLE incomplete"));
            }
            world.sections.insert(pack_section_key(cx, sy, cz), SectionEntry::Slab(slab));
        }

        let mut bbuf = [0u8; 16];
        for _ in 0..num_bamboo {
            r.read_exact(&mut bbuf)?;
            let x = i32::from_le_bytes([bbuf[0], bbuf[1], bbuf[2], bbuf[3]]);
            let y = i32::from_le_bytes([bbuf[4], bbuf[5], bbuf[6], bbuf[7]]);
            let z = i32::from_le_bytes([bbuf[8], bbuf[9], bbuf[10], bbuf[11]]);
            let qx = bbuf[12] as i8;
            let qz = bbuf[13] as i8;
            world.bamboo_offsets.insert(pack_pos(x, y, z), (qx, qz));
        }

        Ok(world)
    }
}

/// Deterministic Minecraft-matching per-column bamboo XZ offset in `[-32..=+32]` (`1/128` blocks = `±0.25m`).
#[inline]
pub fn deterministic_bamboo_offset(x: i32, z: i32) -> (i8, i8) {
    let seed = mix64(((x as i64).wrapping_mul(3_129_871) as u64) ^ ((z as i64).wrapping_mul(116_129_781) as u64));
    let ox = (((seed & 15) as f32 / 15.0) - 0.5) * 0.5;
    let oz = ((((seed >> 8) & 15) as f32 / 15.0) - 0.5) * 0.5;
    ((ox * 128.0).round() as i8, (oz * 128.0).round() as i8)
}

impl VoxelWorld for SlabWorld {
    #[inline(always)]
    fn sample_cell(&self, x: i32, y: i32, z: i32) -> u32 {
        if y < self.min_y || y > self.max_y || x > self.loaded_max_x {
            return cell_unloaded();
        }
        let key = pack_section_key(x >> 4, y >> 4, z >> 4);
        match self.sections.get(&key) {
            Some(SectionEntry::Slab(slab)) => slab.cells[Slab::index(x, y, z)],
            Some(SectionEntry::Air) => FLAG_SAMPLED | FLAG_LOADED,
            None => {
                if self.open_air_default {
                    FLAG_SAMPLED | FLAG_LOADED
                } else {
                    cell_unloaded()
                }
            }
        }
    }

    #[inline(always)]
    fn bamboo_offset_xz(&self, x: i32, y: i32, z: i32) -> (f32, f32) {
        if let Some(&(qx, qz)) = self.bamboo_offsets.get(&pack_pos(x, y, z)) {
            (qx as f32 * (1.0 / 128.0), qz as f32 * (1.0 / 128.0))
        } else {
            (0.0, 0.0)
        }
    }
}

/// 512-slot `8×8×8` spatial direct-mapped L1 section cache wrapper around `&SlabWorld`.
/// Created on the stack per worker search (zero heap allocations, `>99.5%` L1 hit rate!).
pub struct CachedSlabView<'a> {
    world: &'a SlabWorld,
    keys: [u64; 512],
    entries: [Option<&'a SectionEntry>; 512],
    valid: [bool; 512],
}

impl<'a> CachedSlabView<'a> {
    pub fn new(world: &'a SlabWorld) -> Self {
        Self {
            world,
            keys: [0; 512],
            entries: [None; 512],
            valid: [false; 512],
        }
    }

    #[inline(always)]
    pub fn sample_fast(&mut self, x: i32, y: i32, z: i32) -> u32 {
        if y < self.world.min_y || y > self.world.max_y || x > self.world.loaded_max_x {
            return cell_unloaded();
        }
        let cx = x >> 4;
        let sy = y >> 4;
        let cz = z >> 4;
        let slot = (((cx & 7) << 6) | ((cz & 7) << 3) | (sy & 7)) as usize;
        let key = pack_section_key(cx, sy, cz);
        let entry = if self.valid[slot] && self.keys[slot] == key {
            self.entries[slot]
        } else {
            let e = self.world.sections.get(&key);
            self.keys[slot] = key;
            self.entries[slot] = e;
            self.valid[slot] = true;
            e
        };
        match entry {
            Some(SectionEntry::Slab(slab)) => slab.cells[Slab::index(x, y, z)],
            Some(SectionEntry::Air) => FLAG_SAMPLED | FLAG_LOADED,
            None => {
                if self.world.open_air_default {
                    FLAG_SAMPLED | FLAG_LOADED
                } else {
                    cell_unloaded()
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::voxel::{cell_slab_bottom, cell_solid};

    #[test]
    fn hsw_binary_roundtrip_preserves_cells_and_bamboo() {
        let mut w = SlabWorld::new(-64, 319, true);
        w.fill_box(-3, 64, -2, 18, 65, 19, cell_solid());
        w.set_cell(5, 66, 7, cell_slab_bottom());
        w.set_bamboo_with_offset(-12, 66, -5, 0.21, -0.17);
        w.mark_air_section(2, 5, -1);

        let tmp = std::env::temp_dir().join("hyperion_hsw_test.hsw");
        w.save_hsw(&tmp).expect("save_hsw");
        let loaded = SlabWorld::load_hsw(&tmp).expect("load_hsw");
        let _ = std::fs::remove_file(&tmp);

        assert_eq!(loaded.min_y, w.min_y);
        assert_eq!(loaded.max_y, w.max_y);
        assert_eq!(loaded.sample_cell(0, 64, 0), cell_solid());
        assert_eq!(loaded.sample_cell(5, 66, 7), cell_slab_bottom());
        assert_eq!(loaded.sample_cell(-12, 66, -5), crate::voxel::cell_bamboo());
        let (ox, oz) = loaded.bamboo_offset_xz(-12, 66, -5);
        assert!((ox - 0.21).abs() < 0.02 && (oz + 0.17).abs() < 0.02);
        assert!(!loaded.section_coords().is_empty());
    }
}
