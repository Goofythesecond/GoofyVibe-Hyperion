package com.hyperion.fabric;

import net.minecraft.client.Minecraft;
import net.minecraft.client.player.LocalPlayer;
import net.minecraft.core.BlockPos;

import java.io.BufferedWriter;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardCopyOption;
import java.util.Locale;

/**
 * Lightweight 20 Hz flight recorder writing {@code hyperion-debug/latest-run.jsonl}
 * and summarizing sprint-jump blockers at the end of every route.
 */
public final class HyperionDebugRecorder {

    private BufferedWriter writer;
    private Path tracePath;

    private final int[] sjBlockerCounts = new int[HyperionNative.SJ_BLOCK_NAMES.length];
    private double speedSumBps;
    private int totalTicks;
    private int groundTicks;
    private int sjActiveTicks;
    private int hhActiveTicks;
    private int bonkTicks;
    private long maxTickNanos;

    public void begin(BlockPos goal, int routeNodes, long calcNanos, long syncNanos) {
        closeQuietly();
        for (int i = 0; i < sjBlockerCounts.length; i++) {
            sjBlockerCounts[i] = 0;
        }
        speedSumBps = 0.0;
        totalTicks = 0;
        groundTicks = 0;
        sjActiveTicks = 0;
        hhActiveTicks = 0;
        bonkTicks = 0;
        maxTickNanos = 0;

        try {
            Path dir = Minecraft.getInstance().gameDirectory.toPath().resolve("hyperion-debug");
            Files.createDirectories(dir);
            tracePath = dir.resolve("latest-run.jsonl");
            if (Files.exists(tracePath) && Files.size(tracePath) > 0) {
                Files.move(tracePath, dir.resolve("prev-run.jsonl"), StandardCopyOption.REPLACE_EXISTING);
            }
            writer = Files.newBufferedWriter(tracePath);
            writer.write(String.format(Locale.ROOT,
                "{\"type\":\"start\",\"goal\":[%d,%d,%d],\"nodes\":%d,\"calc_ns\":%d,\"sync_ns\":%d}%n",
                goal.getX(), goal.getY(), goal.getZ(), routeNodes, calcNanos, syncNanos));
        } catch (IOException e) {
            writer = null;
        }
    }

    public void recordTick(LocalPlayer p, HyperionNative.DebugSnapshot dbg) {
        if (dbg == null) return;
        double bps = Math.hypot(p.getX() - p.xo, p.getZ() - p.zo) * 20.0;
        totalTicks++;
        speedSumBps += bps;
        if (p.onGround()) {
            groundTicks++;
        }
        if (p.horizontalCollision && p.onGround()) {
            bonkTicks++;
        }
        if (dbg.doOpenSj()) {
            sjActiveTicks++;
        }
        if (dbg.doHeadHitter()) {
            hhActiveTicks++;
        }
        if (dbg.lastTickNanos() > maxTickNanos) {
            maxTickNanos = dbg.lastTickNanos();
        }

        int mask = dbg.sjBlockMask();
        if (p.onGround() && (mask & (1 << 24)) == 0) {
            for (int i = 0; i < 24 && i < sjBlockerCounts.length; i++) {
                if ((mask & (1 << i)) != 0) {
                    sjBlockerCounts[i]++;
                }
            }
        }

        if (writer != null) {
            try {
                writer.write(String.format(Locale.ROOT,
                    "{\"t\":%d,\"x\":%.3f,\"y\":%.3f,\"z\":%.3f,\"bps\":%.2f,\"yaw\":%.1f,\"pitch\":%.1f,"
                        + "\"g\":%d,\"hc\":%d,\"st\":%d,\"cur\":%d,\"tot\":%d,\"kind\":%d,\"reg\":%d,"
                        + "\"keys\":%d,\"sj_blk\":%d,\"flags\":%d,\"tx\":%.2f,\"ty\":%.2f,\"tz\":%.2f,"
                        + "\"rwy\":%.2f,\"min_rwy\":%.2f,\"nt\":%.1f,\"ut\":%.1f,\"ry\":%.1f,"
                        + "\"food\":%d,\"step\":%.2f,\"tick_ns\":%d}%n",
                    dbg.ticksExecuting(), p.getX(), p.getY(), p.getZ(), bps, p.getYRot(), p.getXRot(),
                    p.onGround() ? 1 : 0, p.horizontalCollision ? 1 : 0, dbg.state(),
                    dbg.cursorIndex(), dbg.routeLen(), dbg.activeKind(), dbg.speedRegime(),
                    dbg.keyMask(), mask, dbg.flags(),
                    dbg.targetX(), dbg.targetY(), dbg.targetZ(),
                    dbg.runwayDist(), dbg.minSjRunway(), dbg.nearTurnDeg(), dbg.upcomingTurnDeg(),
                    dbg.relYawDeg(), p.getFoodData().getFoodLevel(), dbg.maxStepHeight(), dbg.lastTickNanos()
                ));
                if (totalTicks % 10 == 0) {
                    writer.flush();
                }
            } catch (IOException ignored) {
                closeQuietly();
            }
        }
    }

    public String finish(String outcome, int jumpCount) {
        double avgBps = totalTicks > 0 ? speedSumBps / totalTicks : 0.0;
        double sjPct = groundTicks > 0 ? (100.0 * sjActiveTicks / groundTicks) : 0.0;
        String topBlockers = topBlockersString(3);

        if (writer != null) {
            try {
                writer.write(String.format(Locale.ROOT,
                    "{\"type\":\"end\",\"outcome\":\"%s\",\"ticks\":%d,\"jumps\":%d,\"bonks\":%d,"
                        + "\"avg_bps\":%.2f,\"sj_pct\":%.1f,\"hh_ticks\":%d,\"max_tick_ns\":%d,\"top_blk\":\"%s\"}%n",
                    outcome, totalTicks, jumpCount, bonkTicks, avgBps, sjPct, hhActiveTicks, maxTickNanos, topBlockers
                ));
            } catch (IOException ignored) {}
        }
        closeQuietly();

        return String.format(Locale.ROOT,
            "avg %.2f b/s | SJ %.0f%% (HH %dt) | %d jumps | %d bonks | topBlk: %s",
            avgBps, sjPct, hhActiveTicks, jumpCount, bonkTicks, topBlockers);
    }

    private String topBlockersString(int limit) {
        int[] used = new int[3];
        StringBuilder sb = new StringBuilder();
        for (int k = 0; k < limit; k++) {
            int bestIdx = -1;
            int bestCnt = 0;
            for (int i = 0; i < 24 && i < sjBlockerCounts.length; i++) {
                boolean already = false;
                for (int u = 0; u < k; u++) {
                    if (used[u] == i) { already = true; break; }
                }
                if (!already && sjBlockerCounts[i] > bestCnt) {
                    bestCnt = sjBlockerCounts[i];
                    bestIdx = i;
                }
            }
            if (bestIdx < 0) break;
            used[k] = bestIdx;
            if (!sb.isEmpty()) sb.append(", ");
            sb.append(HyperionNative.SJ_BLOCK_NAMES[bestIdx]).append('(').append(bestCnt).append(')');
        }
        return sb.isEmpty() ? "NONE" : sb.toString();
    }

    private void closeQuietly() {
        if (writer != null) {
            try {
                writer.close();
            } catch (IOException ignored) {}
            writer = null;
        }
    }
}
