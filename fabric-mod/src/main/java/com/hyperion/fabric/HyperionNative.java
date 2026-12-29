package com.hyperion.fabric;

import java.io.IOException;
import java.io.InputStream;
import java.lang.foreign.*;
import java.lang.invoke.MethodHandle;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardCopyOption;
import java.util.Locale;

/**
 * Zero-JNI Java 25 Panama Foreign Function & Memory (FFM) bindings for Hyperion.
 * Automatically extracts the bundled Linux `.so` or Windows `.dll` from mod resources.
 */
public final class HyperionNative implements AutoCloseable {

    public static final int EXPECTED_ABI_VERSION = 1;

    public static final StructLayout PLAYER_SNAPSHOT_LAYOUT = MemoryLayout.structLayout(
        ValueLayout.JAVA_DOUBLE.withName("x"),
        ValueLayout.JAVA_DOUBLE.withName("y"),
        ValueLayout.JAVA_DOUBLE.withName("z"),
        ValueLayout.JAVA_DOUBLE.withName("vx"),
        ValueLayout.JAVA_DOUBLE.withName("vy"),
        ValueLayout.JAVA_DOUBLE.withName("vz"),
        ValueLayout.JAVA_FLOAT.withName("yaw"),
        ValueLayout.JAVA_FLOAT.withName("pitch"),
        ValueLayout.JAVA_BOOLEAN.withName("on_ground"),
        ValueLayout.JAVA_BOOLEAN.withName("horizontal_collision"),
        ValueLayout.JAVA_BOOLEAN.withName("in_water"),
        ValueLayout.JAVA_BOOLEAN.withName("under_water"),
        ValueLayout.JAVA_BOOLEAN.withName("is_swimming_pose"),
        ValueLayout.JAVA_BOOLEAN.withName("flying"),
        ValueLayout.JAVA_BOOLEAN.withName("may_fly"),
        ValueLayout.JAVA_BOOLEAN.withName("sprinting"),
        ValueLayout.JAVA_BOOLEAN.withName("using_item"),
        ValueLayout.JAVA_BOOLEAN.withName("on_climbable"),
        MemoryLayout.paddingLayout(2),
        ValueLayout.JAVA_INT.withName("food_level"),
        ValueLayout.JAVA_INT.withName("air_supply"),
        ValueLayout.JAVA_FLOAT.withName("max_jump_height"),
        ValueLayout.JAVA_FLOAT.withName("move_speed_scale"),
        ValueLayout.JAVA_FLOAT.withName("native_step_height"),
        ValueLayout.JAVA_BOOLEAN.withName("can_breathe_underwater"),
        MemoryLayout.paddingLayout(3),
        ValueLayout.JAVA_FLOAT.withName("water_speed_scale"),
        ValueLayout.JAVA_FLOAT.withName("safe_fall_distance"),
        MemoryLayout.paddingLayout(4)
    );

    public static final StructLayout MOVEMENT_INPUT_LAYOUT = MemoryLayout.structLayout(
        ValueLayout.JAVA_BOOLEAN.withName("forward"),
        ValueLayout.JAVA_BOOLEAN.withName("backward"),
        ValueLayout.JAVA_BOOLEAN.withName("left"),
        ValueLayout.JAVA_BOOLEAN.withName("right"),
        ValueLayout.JAVA_BOOLEAN.withName("jump"),
        ValueLayout.JAVA_BOOLEAN.withName("sneak"),
        ValueLayout.JAVA_BOOLEAN.withName("sprint")
    );

    public static final StructLayout QUANTIZED_TURN_LAYOUT = MemoryLayout.structLayout(
        ValueLayout.JAVA_INT.withName("yaw_steps"),
        ValueLayout.JAVA_INT.withName("pitch_steps"),
        ValueLayout.JAVA_DOUBLE.withName("sens_factor"),
        ValueLayout.JAVA_DOUBLE.withName("applied_dyaw_deg"),
        ValueLayout.JAVA_DOUBLE.withName("applied_dpitch_deg")
    );

    public static final StructLayout AIM_STEP_LAYOUT = MemoryLayout.structLayout(
        ValueLayout.JAVA_FLOAT.withName("yaw"),
        ValueLayout.JAVA_FLOAT.withName("pitch"),
        ValueLayout.JAVA_FLOAT.withName("target_yaw"),
        ValueLayout.JAVA_FLOAT.withName("target_pitch"),
        QUANTIZED_TURN_LAYOUT.withName("turn"),
        ValueLayout.JAVA_FLOAT.withName("yaw_vel_deg_per_sec"),
        MemoryLayout.paddingLayout(4)
    );

    public static final StructLayout DEBUG_SNAPSHOT_LAYOUT = MemoryLayout.structLayout(
        ValueLayout.JAVA_INT.withName("state"),
        ValueLayout.JAVA_INT.withName("cursor_index"),
        ValueLayout.JAVA_INT.withName("target_index"),
        ValueLayout.JAVA_INT.withName("route_len"),
        ValueLayout.JAVA_INT.withName("active_kind"),
        ValueLayout.JAVA_INT.withName("speed_regime"),
        ValueLayout.JAVA_INT.withName("ticks_executing"),
        ValueLayout.JAVA_INT.withName("replans"),
        ValueLayout.JAVA_INT.withName("elastic_rejoins"),
        ValueLayout.JAVA_INT.withName("key_mask"),
        ValueLayout.JAVA_INT.withName("sj_block_mask"),
        ValueLayout.JAVA_INT.withName("flags"),
        ValueLayout.JAVA_FLOAT.withName("target_x"),
        ValueLayout.JAVA_FLOAT.withName("target_y"),
        ValueLayout.JAVA_FLOAT.withName("target_z"),
        ValueLayout.JAVA_FLOAT.withName("dist_goal_xz"),
        ValueLayout.JAVA_FLOAT.withName("runway_dist"),
        ValueLayout.JAVA_FLOAT.withName("min_sj_runway"),
        ValueLayout.JAVA_FLOAT.withName("near_turn_deg"),
        ValueLayout.JAVA_FLOAT.withName("upcoming_turn_deg"),
        ValueLayout.JAVA_FLOAT.withName("rel_yaw_deg"),
        ValueLayout.JAVA_FLOAT.withName("lateral_avoid_bias"),
        ValueLayout.JAVA_FLOAT.withName("move_speed_scale"),
        ValueLayout.JAVA_FLOAT.withName("max_step_height"),
        ValueLayout.JAVA_LONG.withName("last_solve_nanos"),
        ValueLayout.JAVA_LONG.withName("last_tick_nanos")
    );

    public static final String[] SJ_BLOCK_NAMES = {
        "CFG_OFF", "HIGH_SPD", "JUMP_BST", "NO_SPRINT", "LILY_PAD",
        "LOW_SPD", "REL_YAW", "STRAFE", "KIND", "STEEP_CLB",
        "UP_GAP", "CLIFF_DRP", "TALISMAN", "WALL_DZ", "GAP_JMP",
        "DROP_GRD", "CANOPY", "LOW_CEIL", "OBSTACLE", "LAND_BLK",
        "LAT_BIAS", "RUNWAY", "TURN_SHRP", "GOAL_CLS", "AIRBORNE"
    };

    public record DebugSnapshot(
        int state,
        int cursorIndex,
        int targetIndex,
        int routeLen,
        int activeKind,
        int speedRegime,
        int ticksExecuting,
        int replans,
        int elasticRejoins,
        int keyMask,
        int sjBlockMask,
        int flags,
        float targetX,
        float targetY,
        float targetZ,
        float distGoalXz,
        float runwayDist,
        float minSjRunway,
        float nearTurnDeg,
        float upcomingTurnDeg,
        float relYawDeg,
        float lateralAvoidBias,
        float moveSpeedScale,
        float maxStepHeight,
        long lastSolveNanos,
        long lastTickNanos
    ) {
        public boolean doOpenSj() { return (flags & (1 << 0)) != 0; }
        public boolean doHeadHitter() { return (flags & (1 << 1)) != 0; }
        public boolean gapJump() { return (flags & (1 << 2)) != 0; }
        public boolean headHitterRunway() { return (flags & (1 << 3)) != 0; }
        public boolean unplannedDropGuard() { return (flags & (1 << 4)) != 0; }
        public boolean canopyBlocked() { return (flags & (1 << 5)) != 0; }
        public boolean lowCeilingAhead() { return (flags & (1 << 6)) != 0; }
        public boolean imminentObstacle() { return (flags & (1 << 7)) != 0; }
        public boolean jumpLandingBlocked() { return (flags & (1 << 8)) != 0; }
        public boolean stuck() { return (flags & (1 << 9)) != 0; }
        public boolean offRoute() { return (flags & (1 << 10)) != 0; }
        public boolean horizCollision() { return (flags & (1 << 11)) != 0; }
        public boolean onGround() { return (flags & (1 << 12)) != 0; }
        public boolean sprinting() { return (flags & (1 << 13)) != 0; }
        public boolean isPartial() { return (flags & (1 << 14)) != 0; }

        public String formatSjBlockers() {
            if (sjBlockMask == 0) return "NONE";
            StringBuilder sb = new StringBuilder();
            for (int i = 0; i < SJ_BLOCK_NAMES.length; i++) {
                if ((sjBlockMask & (1 << i)) != 0) {
                    if (!sb.isEmpty()) sb.append(',');
                    sb.append(SJ_BLOCK_NAMES[i]);
                }
            }
            return sb.toString();
        }

        public String formatKeys() {
            if (keyMask == 0) return "NONE";
            StringBuilder sb = new StringBuilder();
            if ((keyMask & 1) != 0) sb.append('W');
            if ((keyMask & 2) != 0) { if (!sb.isEmpty()) sb.append('+'); sb.append('S'); }
            if ((keyMask & 4) != 0) { if (!sb.isEmpty()) sb.append('+'); sb.append('A'); }
            if ((keyMask & 8) != 0) { if (!sb.isEmpty()) sb.append('+'); sb.append('D'); }
            if ((keyMask & 16) != 0) { if (!sb.isEmpty()) sb.append('+'); sb.append("CTRL"); }
            if ((keyMask & 32) != 0) { if (!sb.isEmpty()) sb.append('+'); sb.append("JMP"); }
            if ((keyMask & 64) != 0) { if (!sb.isEmpty()) sb.append('+'); sb.append("SNK"); }
            return sb.toString();
        }
    }

    public record MovementInput(
        boolean forward,
        boolean backward,
        boolean left,
        boolean right,
        boolean jump,
        boolean sneak,
        boolean sprint,
        int execState
    ) {}

    public record AimStep(
        float yaw,
        float pitch,
        float targetYaw,
        float targetPitch,
        int yawSteps,
        int pitchSteps,
        double sensFactor,
        double appliedDyawDeg,
        double appliedDpitchDeg,
        float yawVelDegPerSec
    ) {}

    private final Arena libArena;
    private final MethodHandle fnVersionAbi;
    private final MethodHandle fnWorldNew;
    private final MethodHandle fnWorldFree;
    private final MethodHandle fnWorldClear;
    private final MethodHandle fnWorldPushSlab;
    private final MethodHandle fnWorldSetCell;
    private final MethodHandle fnWorldSetBambooOffset;
    private final MethodHandle fnExecNew;
    private final MethodHandle fnExecFree;
    private final MethodHandle fnExecSetStepTalisman;
    private final MethodHandle fnExecSetHeatness;
    private final MethodHandle fnExecSetGoalRadius;
    private final MethodHandle fnExecGetRouteInfo;
    private final MethodHandle fnExecLastSolveNanos;
    private final MethodHandle fnExecGetDebug;
    private final MethodHandle fnExecStart;
    private final MethodHandle fnExecNotifyBlock;
    private final MethodHandle fnExecTick;
    private final MethodHandle fnExecStepCamera;

    public static HyperionNative loadBundled() {
        String os = System.getProperty("os.name", "").toLowerCase(Locale.ROOT);
        boolean isWin = os.contains("win");
        String resourcePath = isWin
            ? "/natives/windows-x86_64/hyperion_ffi.dll"
            : "/natives/linux-x86_64/libhyperion_ffi.so";
        String suffix = isWin ? ".dll" : ".so";

        try (InputStream in = HyperionNative.class.getResourceAsStream(resourcePath)) {
            if (in == null) {
                throw new IllegalStateException("Missing bundled native library in mod jar: " + resourcePath);
            }
            Path tmp = Files.createTempFile("hyperion_ffi_", suffix);
            tmp.toFile().deleteOnExit();
            Files.copy(in, tmp, StandardCopyOption.REPLACE_EXISTING);
            return new HyperionNative(tmp);
        } catch (IOException e) {
            throw new RuntimeException("Failed to extract Hyperion native library from mod jar", e);
        }
    }

    public HyperionNative(Path libraryPath) {
        this.libArena = Arena.ofShared();
        SymbolLookup lib = SymbolLookup.libraryLookup(libraryPath, libArena);
        Linker linker = Linker.nativeLinker();

        this.fnVersionAbi = downcall(linker, lib, "hyperion_version_abi",
            FunctionDescriptor.of(ValueLayout.JAVA_INT));
        this.fnWorldNew = downcall(linker, lib, "hyperion_world_new",
            FunctionDescriptor.of(ValueLayout.ADDRESS));
        this.fnWorldFree = downcall(linker, lib, "hyperion_world_free",
            FunctionDescriptor.ofVoid(ValueLayout.ADDRESS));
        this.fnWorldClear = downcall(linker, lib, "hyperion_world_clear",
            FunctionDescriptor.ofVoid(ValueLayout.ADDRESS));
        this.fnWorldPushSlab = downcall(linker, lib, "hyperion_world_push_slab",
            FunctionDescriptor.ofVoid(ValueLayout.ADDRESS, ValueLayout.JAVA_INT, ValueLayout.JAVA_INT, ValueLayout.JAVA_INT, ValueLayout.ADDRESS));
        this.fnWorldSetCell = downcall(linker, lib, "hyperion_world_set_cell",
            FunctionDescriptor.ofVoid(ValueLayout.ADDRESS, ValueLayout.JAVA_INT, ValueLayout.JAVA_INT, ValueLayout.JAVA_INT, ValueLayout.JAVA_INT));
        this.fnWorldSetBambooOffset = downcall(linker, lib, "hyperion_world_set_bamboo_offset",
            FunctionDescriptor.ofVoid(ValueLayout.ADDRESS, ValueLayout.JAVA_INT, ValueLayout.JAVA_INT, ValueLayout.JAVA_INT, ValueLayout.JAVA_FLOAT, ValueLayout.JAVA_FLOAT));
        this.fnExecNew = downcall(linker, lib, "hyperion_exec_new",
            FunctionDescriptor.of(ValueLayout.ADDRESS, ValueLayout.ADDRESS, ValueLayout.JAVA_LONG));
        this.fnExecFree = downcall(linker, lib, "hyperion_exec_free",
            FunctionDescriptor.ofVoid(ValueLayout.ADDRESS));
        this.fnExecSetStepTalisman = downcall(linker, lib, "hyperion_exec_set_step_talisman",
            FunctionDescriptor.ofVoid(ValueLayout.ADDRESS, ValueLayout.JAVA_FLOAT));
        this.fnExecSetHeatness = downcall(linker, lib, "hyperion_exec_set_heatness",
            FunctionDescriptor.ofVoid(ValueLayout.ADDRESS, ValueLayout.JAVA_FLOAT));
        this.fnExecSetGoalRadius = downcall(linker, lib, "hyperion_exec_set_goal_radius",
            FunctionDescriptor.ofVoid(ValueLayout.ADDRESS, ValueLayout.JAVA_FLOAT));
        this.fnExecGetRouteInfo = downcall(linker, lib, "hyperion_exec_get_route_info",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.ADDRESS, ValueLayout.ADDRESS, ValueLayout.ADDRESS, ValueLayout.JAVA_INT));
        this.fnExecLastSolveNanos = downcall(linker, lib, "hyperion_exec_last_solve_nanos",
            FunctionDescriptor.of(ValueLayout.JAVA_LONG, ValueLayout.ADDRESS));
        this.fnExecGetDebug = downcall(linker, lib, "hyperion_exec_get_debug",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.ADDRESS));
        this.fnExecStart = downcall(linker, lib, "hyperion_exec_start",
            FunctionDescriptor.of(ValueLayout.JAVA_INT, ValueLayout.ADDRESS, ValueLayout.ADDRESS, ValueLayout.JAVA_INT, ValueLayout.JAVA_INT, ValueLayout.JAVA_INT, ValueLayout.ADDRESS));
        this.fnExecNotifyBlock = downcall(linker, lib, "hyperion_exec_notify_block",
            FunctionDescriptor.ofVoid(ValueLayout.ADDRESS, ValueLayout.JAVA_INT, ValueLayout.JAVA_INT, ValueLayout.JAVA_INT, ValueLayout.JAVA_BYTE));
        this.fnExecTick = downcall(linker, lib, "hyperion_exec_tick",
            FunctionDescriptor.of(MOVEMENT_INPUT_LAYOUT, ValueLayout.ADDRESS, ValueLayout.ADDRESS, ValueLayout.ADDRESS, ValueLayout.ADDRESS));
        this.fnExecStepCamera = downcall(linker, lib, "hyperion_exec_step_camera",
            FunctionDescriptor.of(AIM_STEP_LAYOUT, ValueLayout.ADDRESS, ValueLayout.ADDRESS,
                ValueLayout.JAVA_DOUBLE, ValueLayout.JAVA_DOUBLE, ValueLayout.JAVA_DOUBLE,
                ValueLayout.JAVA_DOUBLE, ValueLayout.JAVA_DOUBLE, ValueLayout.JAVA_BYTE, ValueLayout.ADDRESS));

        int abi = versionAbi();
        if (abi != EXPECTED_ABI_VERSION) {
            throw new IllegalStateException("Hyperion ABI mismatch: expected " + EXPECTED_ABI_VERSION + ", got " + abi);
        }
    }

    private static MethodHandle downcall(Linker linker, SymbolLookup lib, String name, FunctionDescriptor desc) {
        return linker.downcallHandle(lib.findOrThrow(name), desc);
    }

    public int versionAbi() {
        try {
            return (int) fnVersionAbi.invokeExact();
        } catch (Throwable t) {
            throw new RuntimeException(t);
        }
    }

    public MemorySegment worldNew() {
        try {
            return (MemorySegment) fnWorldNew.invokeExact();
        } catch (Throwable t) {
            throw new RuntimeException(t);
        }
    }

    public void worldFree(MemorySegment world) {
        try {
            fnWorldFree.invokeExact(world);
        } catch (Throwable t) {
            throw new RuntimeException(t);
        }
    }

    public void worldClear(MemorySegment world) {
        try {
            fnWorldClear.invokeExact(world);
        } catch (Throwable t) {
            throw new RuntimeException(t);
        }
    }

    public void worldPushSlab(MemorySegment world, int sx, int sy, int sz, MemorySegment cells4096NativeBuf) {
        try {
            fnWorldPushSlab.invokeExact(world, sx, sy, sz, cells4096NativeBuf);
        } catch (Throwable t) {
            throw new RuntimeException(t);
        }
    }

    public void worldSetCell(MemorySegment world, int x, int y, int z, int packedCell) {
        try {
            fnWorldSetCell.invokeExact(world, x, y, z, packedCell);
        } catch (Throwable t) {
            throw new RuntimeException(t);
        }
    }

    public void worldSetBambooOffset(MemorySegment world, int x, int y, int z, float ox, float oz) {
        try {
            fnWorldSetBambooOffset.invokeExact(world, x, y, z, ox, oz);
        } catch (Throwable t) {
            throw new RuntimeException(t);
        }
    }

    public MemorySegment execNew(long seed) {
        try {
            return (MemorySegment) fnExecNew.invokeExact(MemorySegment.NULL, seed);
        } catch (Throwable t) {
            throw new RuntimeException(t);
        }
    }

    public void execFree(MemorySegment exec) {
        try {
            fnExecFree.invokeExact(exec);
        } catch (Throwable t) {
            throw new RuntimeException(t);
        }
    }

    public void execSetStepTalisman(MemorySegment exec, float overrideStepHeight) {
        try {
            fnExecSetStepTalisman.invokeExact(exec, overrideStepHeight);
        } catch (Throwable t) {
            throw new RuntimeException(t);
        }
    }

    public void execSetHeatness(MemorySegment exec, float heatness) {
        try {
            fnExecSetHeatness.invokeExact(exec, heatness);
        } catch (Throwable t) {
            throw new RuntimeException(t);
        }
    }

    public void execSetGoalRadius(MemorySegment exec, float radius) {
        try {
            fnExecSetGoalRadius.invokeExact(exec, radius);
        } catch (Throwable t) {
            throw new RuntimeException(t);
        }
    }

    public int execGetRouteInfo(MemorySegment exec, MemorySegment outCursor, MemorySegment outTotal, MemorySegment outXyzk, int maxNodes) {
        try {
            return (int) fnExecGetRouteInfo.invokeExact(exec, outCursor, outTotal, outXyzk, maxNodes);
        } catch (Throwable t) {
            throw new RuntimeException(t);
        }
    }

    public long execLastSolveNanos(MemorySegment exec) {
        try {
            return (long) fnExecLastSolveNanos.invokeExact(exec);
        } catch (Throwable t) {
            throw new RuntimeException(t);
        }
    }

    public DebugSnapshot execGetDebug(MemorySegment exec, MemorySegment outBuf) {
        try {
            int rc = (int) fnExecGetDebug.invokeExact(exec, outBuf);
            if (rc != 0) return null;
            return new DebugSnapshot(
                outBuf.get(ValueLayout.JAVA_INT, 0),
                outBuf.get(ValueLayout.JAVA_INT, 4),
                outBuf.get(ValueLayout.JAVA_INT, 8),
                outBuf.get(ValueLayout.JAVA_INT, 12),
                outBuf.get(ValueLayout.JAVA_INT, 16),
                outBuf.get(ValueLayout.JAVA_INT, 20),
                outBuf.get(ValueLayout.JAVA_INT, 24),
                outBuf.get(ValueLayout.JAVA_INT, 28),
                outBuf.get(ValueLayout.JAVA_INT, 32),
                outBuf.get(ValueLayout.JAVA_INT, 36),
                outBuf.get(ValueLayout.JAVA_INT, 40),
                outBuf.get(ValueLayout.JAVA_INT, 44),
                outBuf.get(ValueLayout.JAVA_FLOAT, 48),
                outBuf.get(ValueLayout.JAVA_FLOAT, 52),
                outBuf.get(ValueLayout.JAVA_FLOAT, 56),
                outBuf.get(ValueLayout.JAVA_FLOAT, 60),
                outBuf.get(ValueLayout.JAVA_FLOAT, 64),
                outBuf.get(ValueLayout.JAVA_FLOAT, 68),
                outBuf.get(ValueLayout.JAVA_FLOAT, 72),
                outBuf.get(ValueLayout.JAVA_FLOAT, 76),
                outBuf.get(ValueLayout.JAVA_FLOAT, 80),
                outBuf.get(ValueLayout.JAVA_FLOAT, 84),
                outBuf.get(ValueLayout.JAVA_FLOAT, 88),
                outBuf.get(ValueLayout.JAVA_FLOAT, 92),
                outBuf.get(ValueLayout.JAVA_LONG, 96),
                outBuf.get(ValueLayout.JAVA_LONG, 104)
            );
        } catch (Throwable t) {
            throw new RuntimeException(t);
        }
    }

    public boolean execStart(MemorySegment exec, MemorySegment playerSnapshot, int gx, int gy, int gz, MemorySegment world) {
        try {
            int ok = (int) fnExecStart.invokeExact(exec, playerSnapshot, gx, gy, gz, world);
            return ok != 0;
        } catch (Throwable t) {
            throw new RuntimeException(t);
        }
    }

    public void execNotifyBlock(MemorySegment exec, int x, int y, int z, boolean becameSolid) {
        try {
            fnExecNotifyBlock.invokeExact(exec, x, y, z, (byte) (becameSolid ? 1 : 0));
        } catch (Throwable t) {
            throw new RuntimeException(t);
        }
    }

    public MovementInput execTick(MemorySegment exec, MemorySegment playerSnapshot, MemorySegment world, SegmentAllocator scratchArena) {
        try {
            MemorySegment outState = scratchArena.allocate(ValueLayout.JAVA_BYTE);
            MemorySegment res = (MemorySegment) fnExecTick.invokeExact(
                scratchArena, exec, playerSnapshot, world, outState);
            return new MovementInput(
                res.get(ValueLayout.JAVA_BOOLEAN, 0),
                res.get(ValueLayout.JAVA_BOOLEAN, 1),
                res.get(ValueLayout.JAVA_BOOLEAN, 2),
                res.get(ValueLayout.JAVA_BOOLEAN, 3),
                res.get(ValueLayout.JAVA_BOOLEAN, 4),
                res.get(ValueLayout.JAVA_BOOLEAN, 5),
                res.get(ValueLayout.JAVA_BOOLEAN, 6),
                Byte.toUnsignedInt(outState.get(ValueLayout.JAVA_BYTE, 0))
            );
        } catch (Throwable t) {
            throw new RuntimeException(t);
        }
    }

    public AimStep execStepCamera(
        MemorySegment exec,
        MemorySegment playerSnapshot,
        double rx, double ry, double rz,
        double dtSec, double sensitivity, boolean scoping,
        MemorySegment world,
        SegmentAllocator scratchArena
    ) {
        try {
            MemorySegment res = (MemorySegment) fnExecStepCamera.invokeExact(
                scratchArena, exec, playerSnapshot,
                rx, ry, rz, dtSec, sensitivity, (byte) (scoping ? 1 : 0), world);
            return new AimStep(
                res.get(ValueLayout.JAVA_FLOAT, 0),
                res.get(ValueLayout.JAVA_FLOAT, 4),
                res.get(ValueLayout.JAVA_FLOAT, 8),
                res.get(ValueLayout.JAVA_FLOAT, 12),
                res.get(ValueLayout.JAVA_INT, 16),
                res.get(ValueLayout.JAVA_INT, 20),
                res.get(ValueLayout.JAVA_DOUBLE, 24),
                res.get(ValueLayout.JAVA_DOUBLE, 32),
                res.get(ValueLayout.JAVA_DOUBLE, 40),
                res.get(ValueLayout.JAVA_FLOAT, 48)
            );
        } catch (Throwable t) {
            throw new RuntimeException(t);
        }
    }

    public static void writePlayerSnapshot(
        MemorySegment dst,
        double x, double y, double z,
        double vx, double vy, double vz,
        float yaw, float pitch,
        boolean onGround, boolean horizCol, boolean inWater, boolean underWater, boolean isSwimmingPose,
        boolean flying, boolean mayFly, boolean sprinting, boolean usingItem, boolean onClimbable,
        int foodLevel, int airSupply,
        float maxJumpHeight, float moveSpeedScale, float nativeStepHeight,
        boolean canBreatheUnderwater, float waterSpeedScale, float safeFallDistance
    ) {
        dst.set(ValueLayout.JAVA_DOUBLE, 0, x);
        dst.set(ValueLayout.JAVA_DOUBLE, 8, y);
        dst.set(ValueLayout.JAVA_DOUBLE, 16, z);
        dst.set(ValueLayout.JAVA_DOUBLE, 24, vx);
        dst.set(ValueLayout.JAVA_DOUBLE, 32, vy);
        dst.set(ValueLayout.JAVA_DOUBLE, 40, vz);
        dst.set(ValueLayout.JAVA_FLOAT, 48, yaw);
        dst.set(ValueLayout.JAVA_FLOAT, 52, pitch);
        dst.set(ValueLayout.JAVA_BOOLEAN, 56, onGround);
        dst.set(ValueLayout.JAVA_BOOLEAN, 57, horizCol);
        dst.set(ValueLayout.JAVA_BOOLEAN, 58, inWater);
        dst.set(ValueLayout.JAVA_BOOLEAN, 59, underWater);
        dst.set(ValueLayout.JAVA_BOOLEAN, 60, isSwimmingPose);
        dst.set(ValueLayout.JAVA_BOOLEAN, 61, flying);
        dst.set(ValueLayout.JAVA_BOOLEAN, 62, mayFly);
        dst.set(ValueLayout.JAVA_BOOLEAN, 63, sprinting);
        dst.set(ValueLayout.JAVA_BOOLEAN, 64, usingItem);
        dst.set(ValueLayout.JAVA_BOOLEAN, 65, onClimbable);
        dst.set(ValueLayout.JAVA_INT, 68, foodLevel);
        dst.set(ValueLayout.JAVA_INT, 72, airSupply);
        dst.set(ValueLayout.JAVA_FLOAT, 76, maxJumpHeight);
        dst.set(ValueLayout.JAVA_FLOAT, 80, moveSpeedScale);
        dst.set(ValueLayout.JAVA_FLOAT, 84, nativeStepHeight);
        dst.set(ValueLayout.JAVA_BOOLEAN, 88, canBreatheUnderwater);
        dst.set(ValueLayout.JAVA_FLOAT, 92, waterSpeedScale);
        dst.set(ValueLayout.JAVA_FLOAT, 96, safeFallDistance);
    }

    @Override
    public void close() {
        libArena.close();
    }
}
