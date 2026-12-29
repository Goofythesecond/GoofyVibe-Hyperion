package com.hyperion.fabric;

import it.unimi.dsi.fastutil.longs.LongOpenHashSet;
import it.unimi.dsi.fastutil.objects.Reference2IntOpenHashMap;
import net.minecraft.client.multiplayer.ClientLevel;
import net.minecraft.core.BlockPos;
import net.minecraft.core.Direction;
import net.minecraft.tags.BlockTags;
import net.minecraft.tags.FluidTags;
import net.minecraft.world.level.block.*;
import net.minecraft.world.level.block.piston.MovingPistonBlock;
import net.minecraft.world.level.block.state.BlockState;
import net.minecraft.world.level.block.state.properties.Half;
import net.minecraft.world.level.block.state.properties.SlabType;
import net.minecraft.world.level.chunk.LevelChunk;
import net.minecraft.world.level.chunk.LevelChunkSection;
import net.minecraft.world.level.chunk.status.ChunkStatus;
import net.minecraft.world.level.material.FluidState;
import net.minecraft.world.phys.AABB;
import net.minecraft.world.phys.Vec3;
import net.minecraft.world.phys.shapes.VoxelShape;

import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.lang.ref.WeakReference;
import java.util.List;

/**
 * High-speed chunk section encoder syncing live {@link ClientLevel} blocks into Hyperion's
 * 64-byte aligned native {@code SlabWorld} using exact 32-bit flags matching {@code voxel/mod.rs}.
 */
public final class FabricSlabSync {

    // EXACT 32-bit bit layout from `crates/hyperion-core/src/voxel/mod.rs`:
    public static final int HEIGHT_MASK          = 0xFF;
    public static final int FLAG_LOADED          = 1 << 8;
    public static final int FLAG_STAIR_OR_SLAB   = 1 << 9;
    public static final int FLAG_WATER           = 1 << 10;
    public static final int FLAG_HAZARD          = 1 << 11;
    public static final int FLAG_CLIMBABLE       = 1 << 12;
    public static final int FLAG_VINE            = 1 << 13;
    public static final int FLAG_PENALTY_HIGH    = 1 << 14;
    public static final int FLAG_PENALTY_LOW     = 1 << 15;
    public static final int FLAG_BOTTOM_STAIR    = 1 << 16;
    public static final int BITS_DIR_SHIFT       = 17;
    public static final int FLAG_SCAFFOLDING     = 1 << 19;
    public static final int FLAG_UNSTANDABLE     = 1 << 20;
    public static final int FLAG_NO_JUMP         = 1 << 21;
    public static final int FLAG_BAMBOO          = 1 << 22;
    public static final int FLAG_ICE             = 1 << 23;
    public static final int FLAG_SOFT_LAND       = 1 << 24;
    public static final int FLAG_BUBBLE_UP       = 1 << 25;
    public static final int FLAG_PENALTY_EXTREME = 1 << 26;
    public static final int FLAG_SNOW_LAYER      = 1 << 27;
    public static final int FLAG_LADDER          = 1 << 28;
    public static final int FLAG_LILY_PAD        = 1 << 29;
    public static final int FLAG_SAMPLED         = 1 << 30;
    public static final int FLAG_TOP_HALF_ONLY   = 1 << 31;

    private static WeakReference<ClientLevel> cachedLevelRef = new WeakReference<>(null);
    private static final Reference2IntOpenHashMap<BlockState> STATE_WORD_CACHE = new Reference2IntOpenHashMap<>(512);
    private static final LongOpenHashSet SYNCED_CHUNKS = new LongOpenHashSet(128);
    private static final int[] SCRATCH_RAW = new int[4096];
    private static final BlockPos.MutableBlockPos SCRATCH_POS = new BlockPos.MutableBlockPos();
    static {
        STATE_WORD_CACHE.defaultReturnValue(0);
    }

    private FabricSlabSync() {}

    public static void resetSyncedCache() {
        SYNCED_CHUNKS.clear();
    }

    private static void resetIfLevelChanged(ClientLevel level) {
        if (cachedLevelRef.get() != level) {
            STATE_WORD_CACHE.clear();
            SYNCED_CHUNKS.clear();
            cachedLevelRef = new WeakReference<>(level);
        }
    }

    private static long packChunkKey(int cx, int cz) {
        return (((long) cx) << 32) | (cz & 0xFFFFFFFFL);
    }

    /** Syncs loaded chunks covering the path corridor from {@code start} to {@code goal} with margin. */
    public static void syncCorridor(
        ClientLevel level,
        HyperionNative nativeLib,
        MemorySegment world,
        BlockPos start,
        BlockPos goal,
        MemorySegment slabBuf4096
    ) {
        resetIfLevelChanged(level);
        int cxMin = Math.min(start.getX() >> 4, goal.getX() >> 4) - 1;
        int cxMax = Math.max(start.getX() >> 4, goal.getX() >> 4) + 1;
        int czMin = Math.min(start.getZ() >> 4, goal.getZ() >> 4) - 1;
        int czMax = Math.max(start.getZ() >> 4, goal.getZ() >> 4) + 1;
        // Safety cap on extremely far coordinates
        int pcx = start.getX() >> 4;
        int pcz = start.getZ() >> 4;
        cxMin = Math.max(cxMin, pcx - 8);
        cxMax = Math.min(cxMax, pcx + 8);
        czMin = Math.max(czMin, pcz - 8);
        czMax = Math.min(czMax, pcz + 8);

        int minSy = (Math.min(start.getY(), goal.getY()) - 20) >> 4;
        int maxSy = (Math.max(start.getY(), goal.getY()) + 20) >> 4;
        syncChunkRect(level, nativeLib, world, cxMin, cxMax, czMin, czMax, minSy, maxSy, false, slabBuf4096);
    }

    /** Syncs chunks within {@code blockRadius} around {@code center} for wander validation + routing. */
    public static void syncRadius(
        ClientLevel level,
        HyperionNative nativeLib,
        MemorySegment world,
        BlockPos center,
        int blockRadius,
        MemorySegment slabBuf4096
    ) {
        resetIfLevelChanged(level);
        int pcx = center.getX() >> 4;
        int pcz = center.getZ() >> 4;
        int cr = Math.min(7, (blockRadius >> 4) + 2);
        int minSy = (center.getY() - 24) >> 4;
        int maxSy = (center.getY() + 24) >> 4;
        syncChunkRect(level, nativeLib, world, pcx - cr, pcx + cr, pcz - cr, pcz + cr, minSy, maxSy, false, slabBuf4096);
    }

    /** Refreshes a ±2 chunk window centered on the player during execution (force-refreshing ±1 only when requested). */
    public static void syncAroundPlayer(
        ClientLevel level,
        HyperionNative nativeLib,
        MemorySegment world,
        BlockPos center,
        MemorySegment slabBuf4096,
        boolean forceRefreshNear
    ) {
        resetIfLevelChanged(level);
        int pcx = center.getX() >> 4;
        int pcz = center.getZ() >> 4;
        int minSy = (center.getY() - 20) >> 4;
        int maxSy = (center.getY() + 20) >> 4;
        if (forceRefreshNear) {
            syncChunkRect(level, nativeLib, world, pcx - 1, pcx + 1, pcz - 1, pcz + 1, minSy, maxSy, true, slabBuf4096);
        } else {
            syncChunkRect(level, nativeLib, world, pcx - 2, pcx + 2, pcz - 2, pcz + 2, minSy, maxSy, false, slabBuf4096);
        }
    }

    public static void syncSingleChunk(
        ClientLevel level,
        HyperionNative nativeLib,
        MemorySegment world,
        LevelChunk chunk,
        int centerY,
        MemorySegment slabBuf4096
    ) {
        if (chunk == null) return;
        resetIfLevelChanged(level);
        int cx = chunk.getPos().x();
        int cz = chunk.getPos().z();
        int minSy = (centerY - 24) >> 4;
        int maxSy = (centerY + 24) >> 4;
        pushChunkSections(level, nativeLib, world, chunk, cx, cz, minSy, maxSy, slabBuf4096);
        SYNCED_CHUNKS.add(packChunkKey(cx, cz));
    }

    public static void syncCell(
        ClientLevel level,
        HyperionNative nativeLib,
        MemorySegment world,
        BlockPos pos
    ) {
        BlockState state = level.getBlockState(pos);
        int word = encodeBlockState(level, state, pos);
        nativeLib.worldSetCell(world, pos.getX(), pos.getY(), pos.getZ(), word);
        if ((word & FLAG_BAMBOO) != 0) {
            Vec3 off = state.getOffset(pos);
            nativeLib.worldSetBambooOffset(world, pos.getX(), pos.getY(), pos.getZ(), (float) off.x, (float) off.z);
        }
    }

    private static void syncChunkRect(
        ClientLevel level,
        HyperionNative nativeLib,
        MemorySegment world,
        int cxMin, int cxMax, int czMin, int czMax,
        int minSy, int maxSy,
        boolean force,
        MemorySegment slabBuf4096
    ) {
        var chunkSrc = level.getChunkSource();
        for (int cx = cxMin; cx <= cxMax; cx++) {
            for (int cz = czMin; cz <= czMax; cz++) {
                long key = packChunkKey(cx, cz);
                if (!force && SYNCED_CHUNKS.contains(key)) {
                    continue;
                }
                LevelChunk chunk = chunkSrc.getChunk(cx, cz, ChunkStatus.FULL, false);
                if (chunk != null) {
                    pushChunkSections(level, nativeLib, world, chunk, cx, cz, minSy, maxSy, slabBuf4096);
                    SYNCED_CHUNKS.add(key);
                }
            }
        }
    }

    private static void pushChunkSections(
        ClientLevel level,
        HyperionNative nativeLib,
        MemorySegment world,
        LevelChunk chunk,
        int cx,
        int cz,
        int minSectionYFilter,
        int maxSectionYFilter,
        MemorySegment slabBuf4096
    ) {
        int baseX = cx << 4;
        int baseZ = cz << 4;
        int minSectionY = level.getMinY() >> 4;
        LevelChunkSection[] sections = chunk.getSections();
        BlockPos.MutableBlockPos cursor = SCRATCH_POS;
        int[] raw = SCRATCH_RAW;

        for (int sIdx = 0; sIdx < sections.length; sIdx++) {
            int sy = minSectionY + sIdx;
            if (sy < minSectionYFilter || sy > maxSectionYFilter) {
                continue;
            }
            LevelChunkSection sec = sections[sIdx];
            if (sec == null || sec.hasOnlyAir()) {
                continue;
            }
            int baseY = sy << 4;
            for (int lx = 0; lx < 16; lx++) {
                int wx = baseX + lx;
                int xOff = lx << 8;
                for (int lz = 0; lz < 16; lz++) {
                    int wz = baseZ + lz;
                    int xzOff = xOff | (lz << 4);
                    for (int ly = 0; ly < 16; ly++) {
                        BlockState bs = sec.getBlockState(lx, ly, lz);
                        if (bs.isAir()) {
                            raw[xzOff | ly] = FLAG_SAMPLED | FLAG_LOADED;
                            continue;
                        }
                        cursor.set(wx, baseY + ly, wz);
                        int word = encodeBlockState(level, bs, cursor);
                        raw[xzOff | ly] = word;
                        if ((word & FLAG_BAMBOO) != 0) {
                            Vec3 off = bs.getOffset(cursor);
                            nativeLib.worldSetBambooOffset(world, wx, baseY + ly, wz, (float) off.x, (float) off.z);
                        }
                    }
                }
            }
            MemorySegment.copy(raw, 0, slabBuf4096, ValueLayout.JAVA_INT, 0, 4096);
            nativeLib.worldPushSlab(world, cx, sy, cz, slabBuf4096);
        }
    }

    public static int encodeBlockState(ClientLevel level, BlockState state, BlockPos pos) {
        if (state == null || state.isAir()) {
            return FLAG_SAMPLED | FLAG_LOADED;
        }
        // Position-dependent non-full shapes aren't safe to cache globally without shape check,
        // but common full blocks / slabs / stairs / fluids / snow layers cache cleanly!
        int cached = STATE_WORD_CACHE.getInt(state);
        if (cached != 0 && (cached & FLAG_VINE) == 0 && (cached & FLAG_BAMBOO) == 0) {
            return cached;
        }

        if (state.is(Blocks.WATER)) {
            int w = FLAG_SAMPLED | FLAG_LOADED | FLAG_WATER;
            STATE_WORD_CACHE.put(state, w);
            return w;
        }
        if (state.is(Blocks.LAVA)) {
            int w = FLAG_SAMPLED | FLAG_LOADED | FLAG_HAZARD;
            STATE_WORD_CACHE.put(state, w);
            return w;
        }

        Block block = state.getBlock();
        int bits = FLAG_SAMPLED | FLAG_LOADED;

        FluidState fluid = state.getFluidState();
        if (!fluid.isEmpty()) {
            if (fluid.is(FluidTags.WATER)) bits |= FLAG_WATER;
            if (fluid.is(FluidTags.LAVA)) bits |= FLAG_HAZARD;
        }

        if (state.is(Blocks.FIRE)
            || state.is(Blocks.SOUL_FIRE)
            || state.is(Blocks.CACTUS)
            || state.is(Blocks.MAGMA_BLOCK)
            || state.is(Blocks.WITHER_ROSE)
            || state.is(Blocks.POWDER_SNOW)
            || state.is(Blocks.POINTED_DRIPSTONE)
            || state.is(Blocks.LAVA_CAULDRON)
            || state.is(Blocks.NETHER_PORTAL)
            || state.is(Blocks.END_PORTAL)
            || state.is(Blocks.END_GATEWAY)
            || ((state.is(Blocks.CAMPFIRE) || state.is(Blocks.SOUL_CAMPFIRE)) && state.getValue(CampfireBlock.LIT))
            || (state.is(Blocks.BUBBLE_COLUMN) && state.getValue(BubbleColumnBlock.DRAG_DOWN))) {
            bits |= FLAG_HAZARD;
        }
        if (state.is(Blocks.BUBBLE_COLUMN) && !state.getValue(BubbleColumnBlock.DRAG_DOWN)) {
            bits |= FLAG_BUBBLE_UP;
        }
        if (state.is(Blocks.ICE) || state.is(Blocks.PACKED_ICE) || state.is(Blocks.BLUE_ICE) || state.is(Blocks.FROSTED_ICE)) {
            bits |= FLAG_ICE;
        }
        if (state.is(Blocks.SLIME_BLOCK) || state.is(Blocks.HAY_BLOCK) || block instanceof BedBlock) {
            bits |= FLAG_SOFT_LAND;
        }
        if (state.is(Blocks.COBWEB)) {
            bits |= FLAG_PENALTY_EXTREME | FLAG_PENALTY_HIGH | FLAG_NO_JUMP | FLAG_SOFT_LAND;
        } else if (state.is(Blocks.SWEET_BERRY_BUSH)) {
            bits |= FLAG_PENALTY_HIGH | FLAG_NO_JUMP;
        } else if (state.is(Blocks.HONEY_BLOCK) || state.is(Blocks.SOUL_SAND)) {
            bits |= FLAG_PENALTY_LOW;
            if (state.is(Blocks.HONEY_BLOCK)) bits |= FLAG_NO_JUMP | FLAG_SOFT_LAND;
        }

        // Exact SnowLayerBlock (1..8 layers) encoding matching hyperion-core::voxel::cell_snow_layers
        if (block instanceof SnowLayerBlock) {
            int layers = state.getValue(SnowLayerBlock.LAYERS);
            int qh = (layers <= 1) ? 0 : Math.min(8, layers - 1) * 16;
            int w = FLAG_SAMPLED | FLAG_LOADED | FLAG_SNOW_LAYER | qh;
            STATE_WORD_CACHE.put(state, w);
            return w;
        }

        // Slabs & Stairs including bit 31 FLAG_TOP_HALF_ONLY!
        if (block instanceof SlabBlock) {
            bits |= FLAG_STAIR_OR_SLAB;
            SlabType st = state.getValue(SlabBlock.TYPE);
            if (st == SlabType.TOP) {
                bits |= FLAG_TOP_HALF_ONLY | 128;
                STATE_WORD_CACHE.put(state, bits);
                return bits;
            } else if (st == SlabType.DOUBLE) {
                bits |= 128;
                STATE_WORD_CACHE.put(state, bits);
                return bits;
            } else {
                bits |= 64;
                STATE_WORD_CACHE.put(state, bits);
                return bits;
            }
        } else if (block instanceof StairBlock) {
            bits |= FLAG_STAIR_OR_SLAB | (dirOrd(state.getValue(StairBlock.FACING)) << BITS_DIR_SHIFT) | 128;
            if (state.getValue(StairBlock.HALF) == Half.BOTTOM) {
                bits |= FLAG_BOTTOM_STAIR;
            } else {
                bits |= FLAG_TOP_HALF_ONLY;
            }
            STATE_WORD_CACHE.put(state, bits);
            return bits;
        }

        if (block instanceof DoorBlock && state.getValue(DoorBlock.OPEN)) {
            STATE_WORD_CACHE.put(state, bits);
            return bits;
        }
        if (block instanceof TrapDoorBlock && state.getValue(TrapDoorBlock.OPEN)) {
            STATE_WORD_CACHE.put(state, bits);
            return bits;
        }
        if (block instanceof LadderBlock) {
            bits |= FLAG_CLIMBABLE | FLAG_LADDER | (dirOrd(state.getValue(LadderBlock.FACING)) << BITS_DIR_SHIFT);
            STATE_WORD_CACHE.put(state, bits);
            return bits;
        }
        if (block instanceof VineBlock) {
            bits |= FLAG_VINE | FLAG_CLIMBABLE;
            return bits;
        }
        if (state.is(Blocks.WEEPING_VINES) || state.is(Blocks.WEEPING_VINES_PLANT)
            || state.is(Blocks.TWISTING_VINES) || state.is(Blocks.TWISTING_VINES_PLANT)
            || state.is(Blocks.CAVE_VINES) || state.is(Blocks.CAVE_VINES_PLANT)) {
            bits |= FLAG_CLIMBABLE | FLAG_VINE;
            STATE_WORD_CACHE.put(state, bits);
            return bits;
        }
        if (state.is(Blocks.SCAFFOLDING)) {
            bits |= FLAG_CLIMBABLE | FLAG_SCAFFOLDING | 128;
            STATE_WORD_CACHE.put(state, bits);
            return bits;
        }
        if (state.is(BlockTags.CLIMBABLE)) {
            bits |= FLAG_CLIMBABLE;
            STATE_WORD_CACHE.put(state, bits);
            return bits;
        }
        if (state.is(Blocks.LILY_PAD)) {
            bits |= FLAG_LILY_PAD;
        }
        if (state.is(Blocks.BAMBOO)) {
            bits |= FLAG_UNSTANDABLE | FLAG_BAMBOO | 128;
            return bits;
        }
        if (block instanceof AbstractCauldronBlock
            || state.is(Blocks.COMPOSTER)
            || state.is(Blocks.HOPPER)
            || block instanceof IronBarsBlock
            || (block instanceof DoorBlock && !state.getValue(DoorBlock.OPEN))
            || block instanceof ChainBlock
            || block instanceof LightningRodBlock
            || state.is(Blocks.END_ROD)
            || state.is(Blocks.POINTED_DRIPSTONE)
            || block instanceof FlowerPotBlock
            || block instanceof LanternBlock
            || state.is(Blocks.BIG_DRIPLEAF)
            || state.is(Blocks.COCOA)
            || block instanceof CandleBlock
            || state.is(Blocks.BREWING_STAND)
            || block instanceof SkullBlock
            || block instanceof CakeBlock) {
            bits |= FLAG_UNSTANDABLE;
        }

        if (block instanceof MovingPistonBlock || block instanceof ShulkerBoxBlock || state.isCollisionShapeFullBlock(level, pos)) {
            bits |= 128;
        } else {
            VoxelShape shape = state.getCollisionShape(level, pos);
            if (!shape.isEmpty()) {
                double maxY = Math.max(0.0, Math.min(1.5, shape.max(Direction.Axis.Y)));
                double minY = shape.min(Direction.Axis.Y);
                if (minY >= 0.49) {
                    bits |= FLAG_TOP_HALF_ONLY;
                }
                int qh = Math.max(1, Math.min(HEIGHT_MASK, (int) Math.round(maxY * 128.0)));
                bits |= qh;
                if (qh > 77 && (bits & (FLAG_UNSTANDABLE | FLAG_STAIR_OR_SLAB | FLAG_CLIMBABLE | FLAG_WATER | FLAG_TOP_HALF_ONLY)) == 0) {
                    if (!holdsBodyTopFace(shape, maxY)) {
                        bits |= FLAG_UNSTANDABLE;
                    }
                }
            }
        }

        if ((bits & FLAG_VINE) == 0 && (bits & FLAG_BAMBOO) == 0) {
            STATE_WORD_CACHE.put(state, bits);
        }
        return bits;
    }

    private static boolean holdsBodyTopFace(VoxelShape shape, double topH) {
        List<AABB> boxes = shape.toAabbs();
        if (boxes.isEmpty()) return false;
        double minTop = topH - 0.06;
        for (AABB b : boxes) {
            if (b.maxY >= minTop && b.minX <= 0.25 && b.maxX >= 0.75 && b.minZ <= 0.25 && b.maxZ >= 0.75) {
                return true;
            }
        }
        return false;
    }

    private static int dirOrd(Direction dir) {
        return switch (dir) {
            case NORTH -> 0;
            case SOUTH -> 1;
            case WEST -> 2;
            case EAST -> 3;
            default -> 0;
        };
    }
}
