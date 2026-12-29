#!/usr/bin/env python3
"""
Extracts real Minecraft 26.3 (`DataVersion 5023`) Anvil `.mca` chunks into Hyperion's
compact binary `HSW1` (`SlabWorld`) fixture (`build/real_overworld.hsw`).
"""

import argparse
import glob
import struct
import zlib
from pathlib import Path

HEIGHT_MASK = 0xFF
FLAG_LOADED = 1 << 8
FLAG_STAIR_OR_SLAB = 1 << 9
FLAG_WATER = 1 << 10
FLAG_HAZARD = 1 << 11
FLAG_CLIMBABLE = 1 << 12
FLAG_VINE = 1 << 13
FLAG_PENALTY_HIGH = 1 << 14
FLAG_PENALTY_LOW = 1 << 15
FLAG_BOTTOM_STAIR = 1 << 16
BITS_DIR_SHIFT = 17
FLAG_SCAFFOLDING = 1 << 19
FLAG_UNSTANDABLE = 1 << 20
FLAG_NO_JUMP = 1 << 21
FLAG_BAMBOO = 1 << 22
FLAG_ICE = 1 << 23
FLAG_SOFT_LAND = 1 << 24
FLAG_BUBBLE_UP = 1 << 25
FLAG_PENALTY_EXTREME = 1 << 26
FLAG_SNOW_LAYER = 1 << 27
FLAG_LADDER = 1 << 28
FLAG_LILY_PAD = 1 << 29
FLAG_SAMPLED = 1 << 30
FLAG_TOP_HALF_ONLY = 1 << 31

CELL_AIR = FLAG_SAMPLED | FLAG_LOADED
CELL_SOLID = FLAG_SAMPLED | FLAG_LOADED | 128

DIR_ORD = {"north": 0, "south": 1, "west": 2, "east": 3}

AIR_NAMES = {
    "air", "cave_air", "void_air", "short_grass", "tall_grass", "fern", "large_fern",
    "leaf_litter", "bush", "firefly_bush", "dead_bush", "sugar_cane", "brown_mushroom",
    "red_mushroom", "dandelion", "poppy", "cornflower", "rose_bush", "lilac", "peony",
    "oxeye_daisy", "azure_bluet", "lily_of_the_valley", "wildflowers", "pink_petals",
    "sunflower", "allium", "blue_orchid", "torchflower", "pitcher_plant",
    "torch", "wall_torch", "soul_torch", "redstone_torch", "hanging_roots",
    "glow_lichen", "lever", "redstone_wire", "structure_void", "light",
    "crimson_fungus", "warped_fungus", "crimson_roots", "warped_roots", "nether_sprouts",
    "spore_blossom", "small_dripleaf", "big_dripleaf_stem", "wheat", "carrots",
    "potatoes", "beetroots", "melon_stem", "pumpkin_stem", "sweet_berry_bush_ignored",
}

WATER_ONLY_NAMES = {"water", "kelp", "kelp_plant", "seagrass", "tall_seagrass"}


def mix64(h: int) -> int:
    h &= 0xFFFFFFFFFFFFFFFF
    h ^= h >> 30
    h = (h * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
    h ^= h >> 27
    h = (h * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
    return h ^ (h >> 31)


def bamboo_offset(x: int, z: int) -> tuple[int, int]:
    s = mix64(((x * 3129871) & 0xFFFFFFFFFFFFFFFF) ^ ((z * 116129781) & 0xFFFFFFFFFFFFFFFF))
    ox = (((s & 15) / 15.0) - 0.5) * 0.5
    oz = ((((s >> 8) & 15) / 15.0) - 0.5) * 0.5
    return int(round(ox * 128.0)), int(round(oz * 128.0))


def read_nbt(buf: bytes) -> dict:
    def read_str(p: int) -> tuple[str, int]:
        l = struct.unpack_from(">H", buf, p)[0]
        p += 2
        return buf[p : p + l].decode("utf-8", "replace"), p + l

    def read_payload(tag: int, p: int):
        if tag == 1:
            return struct.unpack_from(">b", buf, p)[0], p + 1
        if tag == 2:
            return struct.unpack_from(">h", buf, p)[0], p + 2
        if tag == 3:
            return struct.unpack_from(">i", buf, p)[0], p + 4
        if tag == 4:
            return struct.unpack_from(">q", buf, p)[0], p + 8
        if tag == 5:
            return struct.unpack_from(">f", buf, p)[0], p + 4
        if tag == 6:
            return struct.unpack_from(">d", buf, p)[0], p + 8
        if tag == 7:
            n = struct.unpack_from(">i", buf, p)[0]
            p += 4
            return buf[p : p + n], p + n
        if tag == 8:
            return read_str(p)
        if tag == 9:
            et = buf[p]
            n = struct.unpack_from(">i", buf, p + 1)[0]
            p += 5
            out = []
            for _ in range(max(0, n)):
                v, p = read_payload(et, p)
                out.append(v)
            return out, p
        if tag == 10:
            d = {}
            while True:
                t = buf[p]
                p += 1
                if t == 0:
                    break
                name, p = read_str(p)
                v, p = read_payload(t, p)
                d[name] = v
            return d, p
        if tag == 11:
            n = struct.unpack_from(">i", buf, p)[0]
            p += 4
            return list(struct.unpack_from(f">{n}i", buf, p)), p + 4 * n
        if tag == 12:
            n = struct.unpack_from(">i", buf, p)[0]
            p += 4
            return list(struct.unpack_from(f">{n}q", buf, p)), p + 8 * n
        raise ValueError(f"Unknown NBT tag {tag}")

    t = buf[0]
    _, pos = read_str(1)
    val, _ = read_payload(t, pos)
    return val


def encode_palette_entry(ent) -> int:
    if isinstance(ent, str):
        raw_name = ent
        props = {}
    elif isinstance(ent, dict):
        raw_name = ent.get("") or ent.get("id") or ent.get("Name") or "minecraft:air"
        props = ent.get("properties") or ent.get("Properties") or {}
    else:
        return CELL_AIR

    name = raw_name.split(":", 1)[-1]
    waterlogged = props.get("waterlogged") == "true"

    if (
        name in AIR_NAMES
        or name.endswith("_tulip")
        or name.endswith("_sapling")
        or name.endswith("_sign")
        or name.endswith("_hanging_sign")
        or name.endswith("_banner")
        or name.endswith("_button")
        or name.endswith("_pressure_plate")
        or "rail" in name
        or "tripwire" in name
    ):
        return (CELL_AIR | FLAG_WATER) if waterlogged else CELL_AIR

    if name in WATER_ONLY_NAMES:
        return CELL_AIR | FLAG_WATER

    if name == "bubble_column":
        if props.get("drag") == "true":
            return CELL_AIR | FLAG_HAZARD
        return CELL_AIR | FLAG_WATER | FLAG_BUBBLE_UP

    if name == "lava":
        return CELL_AIR | FLAG_HAZARD
    if name in {"fire", "soul_fire", "wither_rose", "cactus"}:
        return CELL_AIR | FLAG_HAZARD
    if name == "magma_block":
        return CELL_SOLID | FLAG_HAZARD
    if name == "powder_snow":
        return CELL_AIR | FLAG_HAZARD | FLAG_SNOW_LAYER
    if name == "pointed_dripstone":
        return CELL_SOLID | FLAG_HAZARD | FLAG_UNSTANDABLE
    if name in {"campfire", "soul_campfire"}:
        base = CELL_AIR | 56
        if props.get("lit", "true") == "true":
            base |= FLAG_HAZARD
        return base | (FLAG_WATER if waterlogged else 0)

    if name == "cobweb":
        return CELL_AIR | FLAG_PENALTY_EXTREME | FLAG_PENALTY_HIGH | FLAG_NO_JUMP | FLAG_SOFT_LAND
    if name == "sweet_berry_bush":
        return CELL_AIR | FLAG_PENALTY_HIGH | FLAG_NO_JUMP
    if name == "honey_block":
        return CELL_SOLID | FLAG_PENALTY_LOW | FLAG_NO_JUMP | FLAG_SOFT_LAND
    if name == "soul_sand":
        return CELL_AIR | FLAG_PENALTY_LOW | 112
    if name in {"dirt_path", "farmland"}:
        return CELL_AIR | 120
    if name == "slime_block":
        return CELL_SOLID | FLAG_PENALTY_LOW | FLAG_SOFT_LAND
    if name == "hay_block":
        return CELL_SOLID | FLAG_SOFT_LAND
    if name.endswith("_bed"):
        return CELL_AIR | FLAG_SOFT_LAND | 72
    if name in {"ice", "packed_ice", "blue_ice", "frosted_ice"}:
        return CELL_SOLID | FLAG_ICE
    if name == "snow":
        layers = int(props.get("layers", 1))
        qh = 0 if layers <= 1 else min(8, layers - 1) * 16
        return CELL_AIR | FLAG_SNOW_LAYER | qh

    if name.endswith("_slab"):
        stype = props.get("type", "bottom")
        wbit = FLAG_WATER if waterlogged else 0
        if stype == "top":
            return CELL_AIR | FLAG_STAIR_OR_SLAB | FLAG_TOP_HALF_ONLY | 128 | wbit
        if stype == "double":
            return CELL_AIR | FLAG_STAIR_OR_SLAB | 128 | wbit
        return CELL_AIR | FLAG_STAIR_OR_SLAB | 64 | wbit

    if name.endswith("_stairs"):
        d = DIR_ORD.get(props.get("facing", "north"), 0)
        wbit = FLAG_WATER if waterlogged else 0
        half_flag = FLAG_TOP_HALF_ONLY if props.get("half") == "top" else FLAG_BOTTOM_STAIR
        return CELL_AIR | FLAG_STAIR_OR_SLAB | (d << BITS_DIR_SHIFT) | 128 | half_flag | wbit

    if name.endswith("_fence") or name.endswith("_wall"):
        return CELL_AIR | 192 | (FLAG_WATER if waterlogged else 0)
    if name.endswith("_fence_gate"):
        if props.get("open") == "true":
            return (CELL_AIR | FLAG_WATER) if waterlogged else CELL_AIR
        return CELL_AIR | 192 | (FLAG_WATER if waterlogged else 0)
    if name.endswith("_door"):
        if props.get("open") == "true":
            return (CELL_AIR | FLAG_WATER) if waterlogged else CELL_AIR
        return CELL_SOLID | FLAG_UNSTANDABLE | (FLAG_WATER if waterlogged else 0)
    if name.endswith("_trapdoor"):
        if props.get("open") == "true":
            return (CELL_AIR | FLAG_WATER) if waterlogged else CELL_AIR
        if props.get("half") == "top":
            return CELL_SOLID | FLAG_TOP_HALF_ONLY | (FLAG_WATER if waterlogged else 0)
        return CELL_AIR | 24 | (FLAG_WATER if waterlogged else 0)

    if name == "ladder":
        d = DIR_ORD.get(props.get("facing", "north"), 0)
        return CELL_AIR | FLAG_CLIMBABLE | FLAG_LADDER | (d << BITS_DIR_SHIFT) | (FLAG_WATER if waterlogged else 0)
    if name in {"vine", "weeping_vines", "weeping_vines_plant", "twisting_vines", "twisting_vines_plant", "cave_vines", "cave_vines_plant"}:
        return CELL_AIR | FLAG_VINE | FLAG_CLIMBABLE
    if name == "scaffolding":
        return CELL_SOLID | FLAG_CLIMBABLE | FLAG_SCAFFOLDING | FLAG_SOFT_LAND | (FLAG_WATER if waterlogged else 0)
    if name == "lily_pad":
        return CELL_AIR | FLAG_LILY_PAD | 12
    if name == "bamboo":
        return CELL_SOLID | FLAG_UNSTANDABLE | FLAG_BAMBOO

    if name == "moss_carpet" or name.endswith("_carpet"):
        return CELL_AIR | 8
    if name in {"chest", "trapped_chest", "ender_chest"}:
        return CELL_AIR | 112 | (FLAG_WATER if waterlogged else 0)
    if name == "stonecutter":
        return CELL_AIR | 64 | (FLAG_WATER if waterlogged else 0)
    if (
        name in {"iron_bars", "chain", "lantern", "soul_lantern", "flower_pot", "cauldron", "composter", "hopper", "brewing_stand", "end_rod", "lightning_rod", "bell", "grindstone", "anvil", "chipped_anvil", "damaged_anvil", "lectern"}
        or name.endswith("_pane")
    ):
        return CELL_SOLID | FLAG_UNSTANDABLE | (FLAG_WATER if waterlogged else 0)

    return CELL_SOLID | (FLAG_WATER if waterlogged else 0)


def extract_world(
    save_dir: Path,
    out_path: Path,
    cx_min: int,
    cx_max: int,
    cz_min: int,
    cz_max: int,
    sy_min: int,
    sy_max: int,
):
    region_dir = save_dir / "dimensions" / "minecraft" / "overworld" / "region"
    mca_files = sorted(region_dir.glob("*.mca"))
    slabs = []
    bamboo_entries = []
    chunks_ok = 0
    chunks_skipped = 0

    for mca in mca_files:
        raw = mca.read_bytes()
        if len(raw) < 4096:
            continue
        for i in range(1024):
            loc = struct.unpack_from(">I", raw, i * 4)[0]
            off = (loc >> 8) * 4096
            cnt = loc & 0xFF
            if off == 0 or cnt == 0 or off + 5 > len(raw):
                continue
            length = struct.unpack_from(">I", raw, off)[0]
            if length <= 1 or off + 4 + length > len(raw) or raw[off + 4] != 2:
                continue
            try:
                root = read_nbt(zlib.decompress(raw[off + 5 : off + 4 + length]))
            except Exception:
                chunks_skipped += 1
                continue
            if root.get("Status") != "minecraft:full":
                continue
            cx = int(root["xPos"])
            cz = int(root["zPos"])
            if not (cx_min <= cx <= cx_max and cz_min <= cz <= cz_max):
                continue
            chunks_ok += 1
            base_x = cx << 4
            base_z = cz << 4

            for sec in root.get("sections", []):
                sy = int(sec.get("Y", -999))
                if not (sy_min <= sy <= sy_max):
                    continue
                bs = sec.get("block_states")
                if not isinstance(bs, dict):
                    continue
                pal = bs.get("palette", [])
                if not pal:
                    continue
                pal_words = [encode_palette_entry(ent) for ent in pal]
                data = bs.get("data", [])

                if len(pal_words) == 1 or not data:
                    w0 = pal_words[0]
                    if w0 == CELL_AIR:
                        slabs.append((cx, sy, cz, []))
                    else:
                        slabs.append((cx, sy, cz, [(4096, w0)]))
                    continue

                bits = max(4, (len(pal_words) - 1).bit_length())
                per_long = 64 // bits
                mask = (1 << bits) - 1
                cells = [CELL_AIR] * 4096
                base_y = sy << 4

                for ly in range(16):
                    wy = base_y + ly
                    y_off = ly << 8
                    for lz in range(16):
                        wz = base_z + lz
                        yz_off = y_off | (lz << 4)
                        xz_slab = lz << 4
                        for lx in range(16):
                            anvil_idx = yz_off | lx
                            li = anvil_idx // per_long
                            if li >= len(data):
                                continue
                            bi = (anvil_idx % per_long) * bits
                            pidx = ((data[li] & 0xFFFFFFFFFFFFFFFF) >> bi) & mask
                            word = pal_words[pidx] if pidx < len(pal_words) else CELL_AIR
                            cells[(lx << 8) | xz_slab | ly] = word
                            if word & FLAG_BAMBOO:
                                qx, qz = bamboo_offset(base_x + lx, wz)
                                bamboo_entries.append((base_x + lx, wy, wz, qx, qz))

                if all(c == CELL_AIR for c in cells):
                    slabs.append((cx, sy, cz, []))
                else:
                    runs = []
                    cur = cells[0]
                    run_len = 1
                    for c in cells[1:]:
                        if c == cur:
                            run_len += 1
                        else:
                            runs.append((run_len, cur))
                            cur = c
                            run_len = 1
                    runs.append((run_len, cur))
                    slabs.append((cx, sy, cz, runs))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("wb") as f:
        f.write(b"HSW1")
        f.write(struct.pack("<iiBBBBII", -64, 319, 1, 0, 0, 0, len(slabs), len(bamboo_entries)))
        for cx, sy, cz, runs in slabs:
            f.write(struct.pack("<iiiI", cx, sy, cz, len(runs)))
            for rlen, word in runs:
                f.write(struct.pack("<HI", rlen, word))
        for x, y, z, qx, qz in bamboo_entries:
            f.write(struct.pack("<iiibbH", x, y, z, qx, qz, 0))

    size_kb = out_path.stat().st_size / 1024.0
    print(
        f"[extract_mc_world] chunks={chunks_ok} (skipped={chunks_skipped}) slabs={len(slabs)} "
        f"bamboo={len(bamboo_entries)} size={size_kb:.1f} KB -> {out_path}"
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--save", type=Path, default=Path("fabric-mod/run/saves/New World"))
    ap.add_argument("--out", type=Path, default=Path("build/real_overworld.hsw"))
    ap.add_argument("--cx-min", type=int, default=-16)
    ap.add_argument("--cx-max", type=int, default=16)
    ap.add_argument("--cz-min", type=int, default=-16)
    ap.add_argument("--cz-max", type=int, default=16)
    ap.add_argument("--sy-min", type=int, default=2)
    ap.add_argument("--sy-max", type=int, default=9)
    args = ap.parse_args()
    extract_world(
        args.save,
        args.out,
        args.cx_min,
        args.cx_max,
        args.cz_min,
        args.cz_max,
        args.sy_min,
        args.sy_max,
    )


if __name__ == "__main__":
    main()
