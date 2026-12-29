package com.hyperion.fabric;

import net.minecraft.client.Minecraft;
import net.minecraft.client.gui.screens.ChatScreen;
import net.minecraft.client.multiplayer.ClientLevel;
import net.minecraft.client.player.LocalPlayer;
import net.minecraft.core.BlockPos;
import net.minecraft.core.particles.ParticleTypes;
import net.minecraft.network.chat.Component;
import net.minecraft.tags.BlockTags;
import net.minecraft.util.Mth;
import net.minecraft.world.effect.MobEffects;
import net.minecraft.world.entity.ai.attributes.Attributes;
import net.minecraft.world.level.block.Blocks;
import net.minecraft.world.level.block.state.BlockState;
import net.minecraft.world.level.chunk.LevelChunk;
import net.minecraft.world.level.chunk.status.ChunkStatus;
import net.minecraft.world.level.levelgen.Heightmap;
import net.minecraft.world.phys.Vec3;

import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.lang.ref.WeakReference;
import java.util.Locale;
import java.util.concurrent.ThreadLocalRandom;

/**
 * Live Minecraft 26.3 Fabric executor driving real {@link LocalPlayer} keyboard inputs & GCD mouse turns
 * from the compiled Rust Hyperion core via Java 25 Panama FFM.
 */
public final class HyperionClientController {

    public static final HyperionClientController INSTANCE = new HyperionClientController();

    private HyperionNative nativeLib;
    private Arena persistArena;
    private MemorySegment worldPtr;
    private MemorySegment execPtr;
    private MemorySegment snapBuf;
    private MemorySegment slabBuf4096;
    private MemorySegment cursorOut;
    private MemorySegment totalOut;
    private MemorySegment nodesXyzkBuf;
    private MemorySegment debugOutBuf;

    private static final int MAX_RENDER_NODES = 160;
    private final float[] cachedNodesXyzk = new float[MAX_RENDER_NODES * 4];
    private volatile int cachedNodeCount;
    private volatile HyperionNative.DebugSnapshot lastDebug;
    private final HyperionDebugRecorder recorder = new HyperionDebugRecorder();
    private WeakReference<ClientLevel> syncedLevelRef = new WeakReference<>(null);
    private volatile String lastRunSummary = "none";

    private volatile boolean running;
    private volatile BlockPos activeGoal;
    private float talismanOverride = -1.0f; // <= 0 uses native Attributes.STEP_HEIGHT automatically
    private float heatness = 0.50f;
    private volatile float goalRadius = 2.0f;
    private volatile float activeRouteRadius = 2.0f;
    private long lastFrameNanos;
    private boolean resetFrameClock = true;
    private boolean aimReady;
    private int tickCount;
    private int jumpCount;
    private int bonkCount;
    private boolean prevJumpDown;
    private int lastSyncedChunkX = Integer.MIN_VALUE;
    private int lastSyncedChunkZ = Integer.MIN_VALUE;
    private long lastCalcNanos;
    private long lastSyncNanos;
    private int lastPlanNodes;

    private volatile boolean wanderMode;
    private int wanderRadius = 40;
    private int wanderPauseTicks;
    private int wanderFailStreak;

    private HyperionClientController() {}

    public synchronized void ensureInitialized() {
        if (nativeLib != null) return;
        nativeLib = HyperionNative.loadBundled();
        persistArena = Arena.ofShared();
        worldPtr = nativeLib.worldNew();
        execPtr = nativeLib.execNew(ThreadLocalRandom.current().nextLong());
        snapBuf = persistArena.allocate(HyperionNative.PLAYER_SNAPSHOT_LAYOUT);
        slabBuf4096 = persistArena.allocate(ValueLayout.JAVA_INT, 4096);
        cursorOut = persistArena.allocate(ValueLayout.JAVA_INT);
        totalOut = persistArena.allocate(ValueLayout.JAVA_INT);
        nodesXyzkBuf = persistArena.allocate(ValueLayout.JAVA_FLOAT, MAX_RENDER_NODES * 4);
        debugOutBuf = persistArena.allocate(HyperionNative.DEBUG_SNAPSHOT_LAYOUT);
    }

    public boolean isRunning() {
        return running;
    }

    public boolean isWanderMode() {
        return wanderMode;
    }

    public BlockPos getActiveGoal() {
        return activeGoal;
    }

    public float[] getCachedNodesXyzk() {
        return cachedNodesXyzk;
    }

    public int getCachedNodeCount() {
        return cachedNodeCount;
    }

    public HyperionNative.DebugSnapshot getLastDebug() {
        return lastDebug;
    }

    public int getJumpCount() {
        return jumpCount;
    }

    public int getBonkCount() {
        return bonkCount;
    }

    public long getLastCalcNanos() {
        return lastCalcNanos;
    }

    public long getLastSyncNanos() {
        return lastSyncNanos;
    }

    public String getLastRunSummary() {
        return lastRunSummary;
    }

    private void ensureLevelSyncedCache(ClientLevel level) {
        if (syncedLevelRef.get() != level) {
            nativeLib.worldClear(worldPtr);
            FabricSlabSync.resetSyncedCache();
            syncedLevelRef = new WeakReference<>(level);
            lastSyncedChunkX = Integer.MIN_VALUE;
            lastSyncedChunkZ = Integer.MIN_VALUE;
        }
    }

    public synchronized void forceResync() {
        if (nativeLib != null && worldPtr != null) {
            nativeLib.worldClear(worldPtr);
        }
        FabricSlabSync.resetSyncedCache();
        syncedLevelRef.clear();
        lastSyncedChunkX = Integer.MIN_VALUE;
        lastSyncedChunkZ = Integer.MIN_VALUE;
        Minecraft mc = Minecraft.getInstance();
        if (mc.level != null && mc.player != null && nativeLib != null && worldPtr != null) {
            syncedLevelRef = new WeakReference<>(mc.level);
            FabricSlabSync.syncAroundPlayer(mc.level, nativeLib, worldPtr, mc.player.blockPosition(), slabBuf4096, true);
            lastSyncedChunkX = mc.player.blockPosition().getX() >> 4;
            lastSyncedChunkZ = mc.player.blockPosition().getZ() >> 4;
        }
    }

    public void dumpDebugToChat() {
        HyperionNative.DebugSnapshot dbg = lastDebug;
        if (dbg == null) {
            chat("No debug snapshot captured yet (start a route first).");
            return;
        }
        chat(String.format(Locale.ROOT,
            "State=%d | Node=%d/%d | Kind=%s | Regime=%s(%.2fx) | Keys=%s | RelYaw=%.1f° | Rwy=%.1f/%.1fm | Turn=%.0f°/%.0f° | SJ=%s | Blk=%s",
            dbg.state(), dbg.cursorIndex(), dbg.routeLen(),
            HyperionDebugRenderer.moveKindName(dbg.activeKind()),
            HyperionDebugRenderer.regimeName(dbg.speedRegime()), dbg.moveSpeedScale(),
            dbg.formatKeys(), dbg.relYawDeg(), dbg.runwayDist(), dbg.minSjRunway(),
            dbg.nearTurnDeg(), dbg.upcomingTurnDeg(),
            dbg.doHeadHitter() ? "HH" : (dbg.doOpenSj() ? "OPEN" : "OFF"),
            dbg.formatSjBlockers()
        ));
    }

    public synchronized void gotoPos(BlockPos goal) {
        gotoPos(goal, -1.0f);
    }

    public synchronized void gotoPos(BlockPos goal, float radiusOverride) {
        wanderMode = false;
        wanderPauseTicks = 0;
        startRouteInternal(goal, true, false, radiusOverride);
    }

    public synchronized void startWander(int radius) {
        Minecraft mc = Minecraft.getInstance();
        LocalPlayer player = mc.player;
        ClientLevel level = mc.level;
        if (player == null || level == null) {
            chat("Join a world first!");
            return;
        }
        try {
            ensureInitialized();
        } catch (Throwable t) {
            chat("Failed to load native Hyperion library: " + t.getMessage());
            t.printStackTrace();
            return;
        }
        wanderRadius = Mth.clamp(radius, 12, 120);
        wanderMode = true;
        wanderPauseTicks = 0;
        wanderFailStreak = 0;
        running = false;
        activeGoal = null;
        chat("Wander mode ON (radius=" + wanderRadius + " blocks). Picking random target...");
        pickAndRouteRandomPoint(player, level);
    }

    private synchronized boolean startRouteInternal(BlockPos goal, boolean clearWorld, boolean fromWander, float radiusOverride) {
        Minecraft mc = Minecraft.getInstance();
        LocalPlayer player = mc.player;
        ClientLevel level = mc.level;
        if (player == null || level == null) {
            chat("Join a world first!");
            return false;
        }
        try {
            ensureInitialized();
        } catch (Throwable t) {
            chat("Failed to load native Hyperion library: " + t.getMessage());
            t.printStackTrace();
            return false;
        }

        releaseKeys(mc);
        BlockPos start = player.blockPosition();
        long t0 = System.nanoTime();
        ensureLevelSyncedCache(level);
        if (clearWorld) {
            FabricSlabSync.syncCorridor(level, nativeLib, worldPtr, start, goal, slabBuf4096);
            lastSyncNanos = System.nanoTime() - t0;
        }
        lastSyncedChunkX = start.getX() >> 4;
        lastSyncedChunkZ = start.getZ() >> 4;

        activeRouteRadius = radiusOverride >= 0.0f ? Mth.clamp(radiusOverride, 0.0f, 12.0f) : goalRadius;
        nativeLib.execSetStepTalisman(execPtr, talismanOverride);
        nativeLib.execSetHeatness(execPtr, heatness);
        nativeLib.execSetGoalRadius(execPtr, activeRouteRadius);
        writeSnapshot(player, start);

        boolean ok = nativeLib.execStart(execPtr, snapBuf, goal.getX(), goal.getY(), goal.getZ(), worldPtr);
        lastCalcNanos = nativeLib.execLastSolveNanos(execPtr);
        if (!ok) {
            running = false;
            activeGoal = null;
            if (!fromWander) {
                chat(String.format("No safe route found to (%d, %d, %d) [calc=%.2fms].",
                    goal.getX(), goal.getY(), goal.getZ(), lastCalcNanos / 1_000_000.0));
            }
            return false;
        }

        refreshDebugAndNodes();
        lastPlanNodes = totalOut.get(ValueLayout.JAVA_INT, 0);
        if (fromWander && wanderRadius <= 40 && lastDebug != null && lastDebug.isPartial()) {
            running = false;
            activeGoal = null;
            cachedNodeCount = 0;
            return false;
        }
        activeGoal = goal;
        running = true;
        aimReady = false;
        resetFrameClock = true;
        tickCount = 0;
        jumpCount = 0;
        bonkCount = 0;
        prevJumpDown = false;
        recorder.begin(goal, lastPlanNodes, lastCalcNanos, lastSyncNanos);
        chat(String.format(
            "%sRouting to (%d, %d, %d) r=%.1f | calc=%.2fms (sync=%.2fms, %d nodes) [talisman=%s, heat=%.2f]",
            fromWander ? "[Wander] " : "",
            goal.getX(), goal.getY(), goal.getZ(),
            activeRouteRadius,
            lastCalcNanos / 1_000_000.0,
            lastSyncNanos / 1_000_000.0,
            lastPlanNodes,
            talismanOverride > 0.1f ? String.format("%.2f", talismanOverride) : "auto",
            heatness
        ));
        return true;
    }

    private void refreshDebugAndNodes() {
        int written = nativeLib.execGetRouteInfo(execPtr, cursorOut, totalOut, nodesXyzkBuf, MAX_RENDER_NODES);
        for (int i = 0; i < written * 4; i++) {
            cachedNodesXyzk[i] = nodesXyzkBuf.get(ValueLayout.JAVA_FLOAT, (long) i * 4L);
        }
        cachedNodeCount = written;
        lastDebug = nativeLib.execGetDebug(execPtr, debugOutBuf);
    }

    public synchronized void stop(String reason) {
        boolean wasRunning = running;
        boolean wasActive = running || wanderMode;
        running = false;
        wanderMode = false;
        wanderPauseTicks = 0;
        activeGoal = null;
        aimReady = false;
        cachedNodeCount = 0;
        Minecraft mc = Minecraft.getInstance();
        releaseKeys(mc);
        if (wasRunning) {
            lastRunSummary = recorder.finish("stopped:" + (reason != null ? reason : ""), jumpCount);
            chat("Run summary: " + lastRunSummary);
        }
        if (wasActive && reason != null && !reason.isEmpty()) {
            chat("Stopped: " + reason);
        }
    }

    public synchronized void applyTestSpeed(float mult) {
        Minecraft mc = Minecraft.getInstance();
        LocalPlayer p = mc.player;
        if (p == null) {
            chat("Join a world first!");
            return;
        }
        float clamped = Mth.clamp(mult, 0.5f, 6.0f);
        double base = 0.1 * clamped;
        runServerCmd(p, String.format(Locale.ROOT, "attribute @s minecraft:movement_speed base set %.5f", base));
        try {
            var attr = p.getAttribute(Attributes.MOVEMENT_SPEED);
            if (attr != null) attr.setBaseValue(base);
        } catch (Throwable ignored) {}
        chat(String.format("Test speed set to %.2fx (%.0f%%)", clamped, clamped * 100.0f));
    }

    public synchronized void applyTestJump(int level) {
        Minecraft mc = Minecraft.getInstance();
        LocalPlayer p = mc.player;
        if (p == null) {
            chat("Join a world first!");
            return;
        }
        int clamped = Mth.clamp(level, 0, 6);
        if (clamped == 0) {
            runServerCmd(p, "effect clear @s minecraft:jump_boost");
            runServerCmd(p, "attribute @s minecraft:safe_fall_distance base set 3.0");
            chat("Test Jump Boost cleared (safe fall = 3.0)");
        } else {
            double safeFall = 3.0 + clamped * 2.5;
            runServerCmd(p, "effect give @s minecraft:jump_boost 9999 " + (clamped - 1) + " true");
            runServerCmd(p, String.format(Locale.ROOT, "attribute @s minecraft:safe_fall_distance base set %.1f", safeFall));
            chat(String.format("Test Jump Boost %d enabled (safe fall = %.1f)", clamped, safeFall));
        }
    }

    public synchronized void applyTestStep(float height) {
        Minecraft mc = Minecraft.getInstance();
        LocalPlayer p = mc.player;
        if (p == null) {
            chat("Join a world first!");
            return;
        }
        float clamped = Mth.clamp(height, 0.6f, 3.0f);
        this.talismanOverride = -1.0f;
        if (nativeLib != null && execPtr != null) {
            nativeLib.execSetStepTalisman(execPtr, -1.0f);
        }
        runServerCmd(p, String.format(Locale.ROOT, "attribute @s minecraft:step_height base set %.4f", clamped));
        try {
            var attr = p.getAttribute(Attributes.STEP_HEIGHT);
            if (attr != null) attr.setBaseValue(clamped);
        } catch (Throwable ignored) {}
        chat(String.format("Test native step height set to %.4f (talisman=auto)", clamped));
    }

    public synchronized void applyTestSwim(boolean on) {
        Minecraft mc = Minecraft.getInstance();
        LocalPlayer p = mc.player;
        if (p == null) {
            chat("Join a world first!");
            return;
        }
        if (on) {
            runServerCmd(p, "effect give @s minecraft:dolphins_grace 9999 0 true");
            runServerCmd(p, "effect give @s minecraft:water_breathing 9999 0 true");
            chat("Test swim buffs ON (Dolphin's Grace + Water Breathing)");
        } else {
            runServerCmd(p, "effect clear @s minecraft:dolphins_grace");
            runServerCmd(p, "effect clear @s minecraft:water_breathing");
            chat("Test swim buffs OFF");
        }
    }

    public synchronized void applyTestFeed() {
        Minecraft mc = Minecraft.getInstance();
        LocalPlayer p = mc.player;
        if (p == null) {
            chat("Join a world first!");
            return;
        }
        runServerCmd(p, "effect give @s minecraft:saturation 2 10 true");
        chat("Test saturation applied (food & saturation restored)");
    }

    public synchronized void applyTestPreset(String name) {
        applyTestFeed();
        switch (name.toLowerCase(Locale.ROOT)) {
            case "vanilla", "reset" -> {
                applyTestSpeed(1.0f);
                applyTestJump(0);
                applyTestStep(0.6f);
                applyTestSwim(false);
                setHeatness(0.50f);
                chat("Applied preset: vanilla");
            }
            case "speed2" -> {
                applyTestSpeed(1.4f);
                applyTestJump(0);
                applyTestStep(0.6f);
                chat("Applied preset: speed2 (140%)");
            }
            case "talisman" -> {
                applyTestSpeed(1.0f);
                applyTestJump(0);
                applyTestStep(1.0625f);
                chat("Applied preset: talisman (1-block auto-step)");
            }
            case "galatea" -> {
                applyTestSpeed(4.0f);
                applyTestJump(4);
                applyTestStep(1.0625f);
                chat("Applied preset: galatea (400% + Jump IV + 1-block step)");
            }
            case "mach5" -> {
                applyTestSpeed(5.0f);
                applyTestJump(5);
                applyTestStep(1.0625f);
                chat("Applied preset: mach5 (500% + Jump V + 1-block step)");
            }
            default -> chat("Unknown preset: " + name);
        }
    }

    private static void runServerCmd(LocalPlayer player, String cmd) {
        if (player.connection != null) {
            player.connection.sendCommand(cmd);
        }
    }

    public synchronized void setTalismanOverride(float overrideHeight) {
        this.talismanOverride = overrideHeight;
        if (nativeLib != null && execPtr != null) {
            nativeLib.execSetStepTalisman(execPtr, overrideHeight);
        }
    }

    public float getGoalRadius() {
        return goalRadius;
    }

    public float getActiveRouteRadius() {
        return activeRouteRadius;
    }

    public synchronized void setGoalRadius(float r) {
        this.goalRadius = Mth.clamp(r, 0.0f, 12.0f);
        if (!running) {
            this.activeRouteRadius = this.goalRadius;
        }
        if (nativeLib != null && execPtr != null) {
            nativeLib.execSetGoalRadius(execPtr, this.goalRadius);
            if (running) {
                this.activeRouteRadius = this.goalRadius;
            }
        }
    }

    public synchronized void setHeatness(float h) {
        this.heatness = Mth.clamp(h, 0.0f, 1.0f);
        if (nativeLib != null && execPtr != null) {
            nativeLib.execSetHeatness(execPtr, this.heatness);
        }
    }

    public String statusString() {
        double calcMs = lastCalcNanos / 1_000_000.0;
        if (!running || activeGoal == null) {
            return String.format("Idle | wander=%s(%dm) | r=%.1f | calc=%.2fms | talisman=%s | heat=%.2f",
                wanderMode ? "ON" : "off", wanderRadius, goalRadius, calcMs,
                talismanOverride > 0.1f ? String.format("%.2f", talismanOverride) : "auto", heatness);
        }
        nativeLib.execGetRouteInfo(execPtr, cursorOut, totalOut, nodesXyzkBuf, 1);
        int cur = cursorOut.get(ValueLayout.JAVA_INT, 0);
        int tot = totalOut.get(ValueLayout.JAVA_INT, 0);
        return String.format("Running%s -> (%d,%d,%d) r=%.1f | node %d/%d | ticks=%d | calc=%.2fms",
            wanderMode ? " [Wander]" : "",
            activeGoal.getX(), activeGoal.getY(), activeGoal.getZ(), activeRouteRadius, cur, tot, tickCount, calcMs);
    }

    public void onChunkLoaded(ClientLevel level, LevelChunk chunk) {
        if (!running || nativeLib == null || worldPtr == null || chunk == null) return;
        Minecraft mc = Minecraft.getInstance();
        int py = mc.player != null ? mc.player.blockPosition().getY() : 64;
        FabricSlabSync.syncSingleChunk(level, nativeLib, worldPtr, chunk, py, slabBuf4096);
    }

    public void onBlockChanged(ClientLevel level, BlockPos pos) {
        if (!running || nativeLib == null || worldPtr == null || execPtr == null || pos == null) return;
        FabricSlabSync.syncCell(level, nativeLib, worldPtr, pos);
        boolean solid = !level.getBlockState(pos).isAir();
        nativeLib.execNotifyBlock(execPtr, pos.getX(), pos.getY(), pos.getZ(), solid);
    }

    public void onClientTick(Minecraft mc) {
        LocalPlayer player = mc.player;
        ClientLevel level = mc.level;
        if (!running) {
            if (!wanderMode) return;
            if (player == null || level == null || !player.isAlive()) {
                stop("Disconnected or dead");
                return;
            }
            if (mc.isPaused() || (mc.gui.screen() != null && !(mc.gui.screen() instanceof ChatScreen))) {
                return;
            }
            if (wanderPauseTicks > 0) {
                wanderPauseTicks--;
                return;
            }
            pickAndRouteRandomPoint(player, level);
            return;
        }
        if (player == null || level == null || !player.isAlive()) {
            stop("Disconnected or dead");
            return;
        }
        if (mc.isPaused() || (mc.gui.screen() != null && !(mc.gui.screen() instanceof ChatScreen))) {
            releaseKeys(mc);
            resetFrameClock = true;
            return;
        }

        tickCount++;
        BlockPos pPos = player.blockPosition();
        int pcx = pPos.getX() >> 4;
        int pcz = pPos.getZ() >> 4;
        if (pcx != lastSyncedChunkX || pcz != lastSyncedChunkZ) {
            FabricSlabSync.syncAroundPlayer(level, nativeLib, worldPtr, pPos, slabBuf4096, false);
            lastSyncedChunkX = pcx;
            lastSyncedChunkZ = pcz;
        }

        writeSnapshot(player, pPos);
        HyperionNative.MovementInput inp;
        try (Arena scratch = Arena.ofConfined()) {
            inp = nativeLib.execTick(execPtr, snapBuf, worldPtr, scratch);
        }

        if (player.horizontalCollision && player.onGround()) {
            bonkCount++;
        }
        if (inp.jump() && !prevJumpDown) {
            jumpCount++;
        }
        prevJumpDown = inp.jump();

        refreshDebugAndNodes();
        recorder.recordTick(player, lastDebug);

        int st = inp.execState();
        if (st == 2) { // Arrived
            running = false;
            aimReady = false;
            cachedNodeCount = 0;
            releaseKeys(mc);
            lastRunSummary = recorder.finish("arrived", jumpCount);
            chat(String.format("Arrived at (%d, %d, %d) in %d ticks (%.1fs, %d jumps, calc %.2fms) | %s",
                activeGoal.getX(), activeGoal.getY(), activeGoal.getZ(),
                tickCount, tickCount / 20.0, jumpCount, lastCalcNanos / 1_000_000.0, lastRunSummary));
            activeGoal = null;
            if (wanderMode) {
                wanderPauseTicks = ThreadLocalRandom.current().nextInt(10, 22);
            }
            return;
        } else if (st == 3 || st == 4) { // Stuck / Stopped
            lastRunSummary = recorder.finish(st == 3 ? "stuck" : "stopped", jumpCount);
            if (wanderMode && st == 3) {
                releaseKeys(mc);
                running = false;
                aimReady = false;
                cachedNodeCount = 0;
                activeGoal = null;
                wanderPauseTicks = 12;
                chat("[Wander] Leg blocked (" + lastRunSummary + "), picking a new random destination...");
            } else {
                stop(st == 3 ? "Stuck / blocked" : "Route stopped");
            }
            return;
        }

        var opts = mc.options;
        opts.keyUp.setDown(inp.forward());
        opts.keyDown.setDown(inp.backward());
        opts.keyLeft.setDown(inp.left());
        opts.keyRight.setDown(inp.right());
        opts.keyJump.setDown(inp.jump());
        opts.keyShift.setDown(inp.sneak());
        opts.keySprint.setDown(inp.sprint());
        aimReady = true;

        // Soft ambient END_ROD wisp motes along elevated path & checkpoint in CLEAN mode
        if (HyperionDebugRenderer.getMode() == HyperionDebugRenderer.VisualMode.CLEAN && tickCount % 3 == 0) {
            emitAmbientWispParticles(level);
        }

        // Subtle fallback breadcrumbs only when HUD/Gizmos are toggled OFF
        if (!HyperionDebugRenderer.isEnabled() && tickCount % 4 == 0) {
            renderLiveParticlesAndHud(player, level);
        }
    }

    private void emitAmbientWispParticles(ClientLevel level) {
        int cnt = cachedNodeCount;
        if (cnt > 2) {
            var rng = ThreadLocalRandom.current();
            int samples = Math.min(2, cnt - 1);
            for (int k = 0; k < samples; k++) {
                int idx = 1 + rng.nextInt(Math.min(cnt - 1, 14));
                int o = idx * 4;
                double px = cachedNodesXyzk[o] + (rng.nextDouble() - 0.5) * 0.25;
                double py = cachedNodesXyzk[o + 1] + 0.68 + rng.nextDouble() * 0.24;
                double pz = cachedNodesXyzk[o + 2] + (rng.nextDouble() - 0.5) * 0.25;
                level.addParticle(ParticleTypes.END_ROD, px, py, pz, 0.0, 0.008, 0.0);
            }
        }
        BlockPos goal = activeGoal;
        if (goal != null && tickCount % 6 == 0) {
            var rng = ThreadLocalRandom.current();
            double gx = goal.getX() + 0.5 + (rng.nextDouble() - 0.5) * 0.38;
            double gy = goal.getY() + 1.05 + rng.nextDouble() * 0.45;
            double gz = goal.getZ() + 0.5 + (rng.nextDouble() - 0.5) * 0.38;
            level.addParticle(ParticleTypes.END_ROD, gx, gy, gz, 0.0, 0.012, 0.0);
        }
    }

    public void onRenderFrame() {
        if (!running || !aimReady || nativeLib == null) return;
        Minecraft mc = Minecraft.getInstance();
        LocalPlayer player = mc.player;
        ClientLevel level = mc.level;
        if (player == null || level == null || !player.isAlive()
            || mc.isPaused() || (mc.gui.screen() != null && !(mc.gui.screen() instanceof ChatScreen))) {
            resetFrameClock = true;
            return;
        }

        long now = System.nanoTime();
        double dt;
        if (resetFrameClock) {
            resetFrameClock = false;
            dt = 1.0 / 60.0;
        } else {
            dt = (now - lastFrameNanos) / 1_000_000_000.0;
        }
        lastFrameNanos = now;
        if (dt <= 0.0 || dt > 0.1) dt = 1.0 / 60.0;

        float pt = mc.getDeltaTracker().getGameTimeDeltaPartialTick(true);
        double rx = Mth.lerp(pt, player.xo, player.getX());
        double ry = Mth.lerp(pt, player.yo, player.getY());
        double rz = Mth.lerp(pt, player.zo, player.getZ());

        writeSnapshot(player, player.blockPosition());
        double sens = mc.options.sensitivity().get();
        boolean scoping = mc.options.getCameraType().isFirstPerson() && player.isScoping();

        HyperionNative.AimStep aim;
        try (Arena scratch = Arena.ofConfined()) {
            aim = nativeLib.execStepCamera(execPtr, snapBuf, rx, ry, rz, dt, sens, scoping, worldPtr, scratch);
        }
        if (aim.yawSteps() != 0 || aim.pitchSteps() != 0) {
            player.turn(aim.yawSteps() * aim.sensFactor(), aim.pitchSteps() * aim.sensFactor());
        }
    }

    private void renderLiveParticlesAndHud(LocalPlayer player, ClientLevel level) {
        int written = nativeLib.execGetRouteInfo(execPtr, cursorOut, totalOut, nodesXyzkBuf, 28);
        int cur = cursorOut.get(ValueLayout.JAVA_INT, 0);
        int tot = totalOut.get(ValueLayout.JAVA_INT, 0);
        for (int i = 0; i < written; i++) {
            float x = nodesXyzkBuf.get(ValueLayout.JAVA_FLOAT, (long) (i * 4) * 4L);
            float y = nodesXyzkBuf.get(ValueLayout.JAVA_FLOAT, (long) (i * 4 + 1) * 4L) + 0.18f;
            float z = nodesXyzkBuf.get(ValueLayout.JAVA_FLOAT, (long) (i * 4 + 2) * 4L);
            level.addParticle(
                i == 0 ? ParticleTypes.ELECTRIC_SPARK : ParticleTypes.END_ROD,
                x, y, z, 0.0, 0.01, 0.0
            );
        }
        if (activeGoal != null) {
            double dist = Math.hypot(activeGoal.getX() + 0.5 - player.getX(), activeGoal.getZ() + 0.5 - player.getZ());
            double bps = Math.hypot(player.getX() - player.xo, player.getZ() - player.zo) * 20.0;
            player.sendOverlayMessage(Component.literal(String.format(
                "§bHyperion%s §7| §f%.1fm §7| §a%d/%d §7| §e%.1f b/s §7| §d%.2fms",
                wanderMode ? " [W]" : "",
                dist, cur, tot, bps,
                lastCalcNanos / 1_000_000.0
            )));
        }
    }

    private void pickAndRouteRandomPoint(LocalPlayer player, ClientLevel level) {
        BlockPos center = player.blockPosition();
        long t0 = System.nanoTime();
        ensureLevelSyncedCache(level);
        FabricSlabSync.syncRadius(level, nativeLib, worldPtr, center, wanderRadius + 16, slabBuf4096);
        lastSyncNanos = System.nanoTime() - t0;

        var rng = ThreadLocalRandom.current();
        double minDist = Math.min(12, Math.max(6, wanderRadius / 2));
        for (int attempt = 0; attempt < 16; attempt++) {
            double angle = rng.nextDouble() * Math.PI * 2.0;
            double dist = minDist + rng.nextDouble() * Math.max(4.0, wanderRadius - minDist);
            int bx = center.getX() + (int) Math.round(Math.cos(angle) * dist);
            int bz = center.getZ() + (int) Math.round(Math.sin(angle) * dist);
            if (level.getChunkSource().getChunk(bx >> 4, bz >> 4, ChunkStatus.FULL, false) == null) {
                continue;
            }
            BlockPos cand = findSafeStandPos(level, bx, bz, center.getY());
            if (cand == null) continue;
            if (startRouteInternal(cand, false, true, -1.0f)) {
                wanderFailStreak = 0;
                return;
            }
        }
        wanderFailStreak++;
        if (wanderFailStreak >= 5) {
            stop("Wander could not find a safe reachable target");
        } else {
            wanderPauseTicks = 20;
        }
    }

    private static BlockPos findSafeStandPos(ClientLevel level, int bx, int bz, int refY) {
        int topY = level.getHeight(Heightmap.Types.MOTION_BLOCKING_NO_LEAVES, bx, bz);
        if (Math.abs(topY - refY) <= 10 && isSafeStandCell(level, bx, topY, bz)) {
            return new BlockPos(bx, topY, bz);
        }
        for (int offset = 0; offset <= 12; offset++) {
            for (int sign = -1; sign <= 1; sign += 2) {
                if (offset == 0 && sign == 1) continue;
                int y = refY + offset * sign;
                if (isSafeStandCell(level, bx, y, bz)) {
                    return new BlockPos(bx, y, bz);
                }
            }
        }
        return null;
    }

    private static boolean isSafeStandCell(ClientLevel level, int bx, int y, int bz) {
        if (y <= level.getMinY() + 1 || y >= level.getMaxY() - 2) return false;
        BlockPos gPos = new BlockPos(bx, y - 1, bz);
        BlockState ground = level.getBlockState(gPos);
        if (ground.getCollisionShape(level, gPos).isEmpty() || !ground.getFluidState().isEmpty()) return false;
        if (ground.is(BlockTags.LEAVES) || ground.is(BlockTags.LOGS)) return false;
        if (ground.is(Blocks.MAGMA_BLOCK)
            || ground.is(Blocks.CACTUS)
            || ground.is(Blocks.CAMPFIRE)
            || ground.is(Blocks.SOUL_CAMPFIRE)
            || ground.is(Blocks.POWDER_SNOW)
            || ground.is(Blocks.SWEET_BERRY_BUSH)
            || ground.is(Blocks.FIRE)
            || ground.is(Blocks.SOUL_FIRE)
            || ground.is(Blocks.LAVA)
            || ground.is(Blocks.WATER)) {
            return false;
        }
        BlockPos fPos = new BlockPos(bx, y, bz);
        BlockPos hPos = new BlockPos(bx, y + 1, bz);
        BlockState feet = level.getBlockState(fPos);
        BlockState head = level.getBlockState(hPos);
        return feet.getCollisionShape(level, fPos).isEmpty()
            && feet.getFluidState().isEmpty()
            && head.getCollisionShape(level, hPos).isEmpty()
            && head.getFluidState().isEmpty();
    }

    private void writeSnapshot(LocalPlayer p, BlockPos bp) {
        Vec3 vel = p.getDeltaMovement();
        float maxJump = computeJumpHeight(p);
        float speedScale = computeMoveSpeedScale(p);
        float stepH = 0.605f;
        try {
            double s = p.getAttributeValue(Attributes.STEP_HEIGHT);
            if (Double.isFinite(s) && s > 0.1) stepH = (float) s;
        } catch (Throwable ignored) {}
        boolean breatheWater = p.hasEffect(MobEffects.WATER_BREATHING) || p.hasEffect(MobEffects.CONDUIT_POWER);
        float waterScale = computeWaterSpeedScale(p);
        float safeFall = computeSafeFall(p);

        HyperionNative.writePlayerSnapshot(
            snapBuf,
            p.getX(), p.getY(), p.getZ(),
            vel.x, vel.y, vel.z,
            p.getYRot(), p.getXRot(),
            p.onGround(), p.horizontalCollision, p.isInWater(), p.isUnderWater(), p.isSwimming(),
            p.getAbilities().flying, p.getAbilities().mayfly, p.isSprinting(), p.isUsingItem(), p.onClimbable(),
            p.getFoodData().getFoodLevel(), p.getAirSupply(),
            maxJump, speedScale, stepH,
            breatheWater, waterScale, safeFall
        );
    }

    private static float computeJumpHeight(LocalPlayer player) {
        try {
            double vy = player.getAttributeValue(Attributes.JUMP_STRENGTH) + player.getJumpBoostPower();
            double grav = player.getAttributeValue(Attributes.GRAVITY);
            if (!Double.isFinite(vy) || !Double.isFinite(grav) || grav <= 0.0) return 1.25f;
            double h = 0.0;
            for (int t = 0; t < 200 && vy > 0.0; t++) {
                h += vy;
                vy = (vy - grav) * 0.98;
            }
            return Mth.clamp((float) (h - 0.002), 0.5f, 6.25f);
        } catch (Throwable ignored) {
            return 1.25f;
        }
    }

    private static float computeMoveSpeedScale(LocalPlayer player) {
        try {
            double spd = player.getAttributeValue(Attributes.MOVEMENT_SPEED);
            if (!Double.isFinite(spd) || spd <= 0.0) return 1.0f;
            if (player.isSprinting()) spd /= 1.3;
            return Mth.clamp((float) (spd / 0.10), 0.5f, 6.0f);
        } catch (Throwable ignored) {
            return 1.0f;
        }
    }

    private static float computeWaterSpeedScale(LocalPlayer player) {
        try {
            float mult = 1.0f + (float) Math.max(0.0, player.getAttributeValue(Attributes.WATER_MOVEMENT_EFFICIENCY)) * 0.9f;
            if (player.hasEffect(MobEffects.DOLPHINS_GRACE)) mult *= 1.85f;
            return Mth.clamp(mult, 1.0f, 4.0f);
        } catch (Throwable ignored) {
            return 1.0f;
        }
    }

    private static float computeSafeFall(LocalPlayer player) {
        try {
            if (player.hasEffect(MobEffects.SLOW_FALLING)) return 64.0f;
            double s = player.getAttributeValue(Attributes.SAFE_FALL_DISTANCE);
            return Double.isFinite(s) && s > 0.0 ? Mth.clamp((float) s, 3.0f, 24.0f) : 3.0f;
        } catch (Throwable ignored) {
            return 3.0f;
        }
    }

    private static void releaseKeys(Minecraft mc) {
        if (mc == null || mc.options == null) return;
        mc.options.keyUp.setDown(false);
        mc.options.keyDown.setDown(false);
        mc.options.keyLeft.setDown(false);
        mc.options.keyRight.setDown(false);
        mc.options.keyJump.setDown(false);
        mc.options.keyShift.setDown(false);
        mc.options.keySprint.setDown(false);
    }

    public static void chat(String msg) {
        Minecraft mc = Minecraft.getInstance();
        if (mc.player != null) {
            mc.player.sendSystemMessage(Component.literal("§b[Hyperion] §f" + msg));
        }
    }
}
