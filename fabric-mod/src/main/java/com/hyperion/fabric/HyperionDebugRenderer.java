package com.hyperion.fabric;

import net.minecraft.client.DeltaTracker;
import net.minecraft.client.Minecraft;
import net.minecraft.client.gui.GuiGraphicsExtractor;
import net.minecraft.client.player.LocalPlayer;
import net.minecraft.core.BlockPos;
import net.minecraft.gizmos.GizmoStyle;
import net.minecraft.gizmos.Gizmos;
import net.minecraft.gizmos.TextGizmo;
import net.minecraft.util.Mth;
import net.minecraft.world.phys.AABB;
import net.minecraft.world.phys.Vec3;

import java.util.ArrayList;
import java.util.List;
import java.util.Locale;

/**
 * Elevated flowing ambient wisps, rotating 3D diamond checkpoint & clean corner pill for Hyperion
 * (plus full technical diagnostics when switched to {@link VisualMode#VERBOSE}).
 */
public final class HyperionDebugRenderer {

    public enum VisualMode {
        OFF,
        CLEAN,
        VERBOSE
    }

    private static volatile VisualMode mode = VisualMode.CLEAN;

    private static final double WISP_FLOW_SPEED = 2.35;
    private static final double WISP_SPACING = 1.35;
    private static final double MAX_PATH_VIS_DIST = 38.0;

    private static final int[] MOVE_KIND_CORE_COLORS = {
        0xFFF8E7, // 0 Walk (warm ivory)
        0xFFF8E7, // 1 Step (warm ivory)
        0xFFF5CC, // 2 Jump (warm cream)
        0xFFF8E7, // 3 Drop (warm ivory)
        0xEFFBFF, // 4 Swim (moonlight white)
        0xF6F0FF, // 5 Fly (soft pearl)
        0xF6F0FF  // 6 Climb (soft pearl)
    };

    private static final int[] MOVE_KIND_AURA_COLORS = {
        0xF5C770, // 0 Walk (honey gold)
        0xF5C770, // 1 Step (honey gold)
        0xFFD466, // 2 Jump (sunlit amber)
        0xF5C770, // 3 Drop (honey gold)
        0xBFE8FF, // 4 Swim (soft sky pearl)
        0xDECFFF, // 5 Fly (soft lavender)
        0xDECFFF  // 6 Climb (soft lavender)
    };

    private static final String[] MOVE_KIND_NAMES = {
        "Walk", "Step", "Jump", "Drop", "Swim", "Fly", "Climb"
    };

    private static final String[] REGIME_NAMES = {
        "Vanilla", "Speed2", "HighSpd"
    };

    private record SampledPoint(Vec3 pos, Vec3 tangent, int moveKind, double arcDist) {}

    private HyperionDebugRenderer() {}

    public static VisualMode getMode() {
        return mode;
    }

    public static void setMode(VisualMode next) {
        mode = next != null ? next : VisualMode.CLEAN;
    }

    public static boolean isEnabled() {
        return mode != VisualMode.OFF;
    }

    public static void setEnabled(boolean value) {
        mode = value ? VisualMode.CLEAN : VisualMode.OFF;
    }

    public static String moveKindName(int kind) {
        return kind >= 0 && kind < MOVE_KIND_NAMES.length ? MOVE_KIND_NAMES[kind] : ("K" + kind);
    }

    public static String regimeName(int regime) {
        return regime >= 0 && regime < REGIME_NAMES.length ? REGIME_NAMES[regime] : ("R" + regime);
    }

    public static void emitGizmos() {
        VisualMode m = mode;
        if (m == VisualMode.OFF) return;
        HyperionClientController ctl = HyperionClientController.INSTANCE;
        if (!ctl.isRunning()) return;

        Minecraft mc = Minecraft.getInstance();
        LocalPlayer player = mc.player;
        if (player == null) return;

        float pt = mc.getDeltaTracker().getGameTimeDeltaPartialTick(true);
        double rx = Mth.lerp(pt, player.xo, player.getX());
        double ry = Mth.lerp(pt, player.yo, player.getY());
        double rz = Mth.lerp(pt, player.zo, player.getZ());
        double timeSec = (System.nanoTime() & 0xFFFF_FFFF_FFFFL) * 1e-9;

        // 1. Build elevated Catmull-Rom control points starting above player feet
        float[] rawNodes = ctl.getCachedNodesXyzk();
        int count = ctl.getCachedNodeCount();
        List<Vec3> ctrlPts = new ArrayList<>(count + 1);
        List<Integer> ctrlKinds = new ArrayList<>(count + 1);
        ctrlPts.add(new Vec3(rx, ry + 0.68, rz));
        ctrlKinds.add(0);

        double lastNodeY = ry;
        for (int i = 0; i < count; i++) {
            int o = i * 4;
            double nx = rawNodes[o];
            double ny = rawNodes[o + 1];
            double nz = rawNodes[o + 2];
            int kind = Math.round(rawNodes[o + 3]);
            lastNodeY = ny;
            if (i == 0 && (nx - rx) * (nx - rx) + (nz - rz) * (nz - rz) < 0.45 * 0.45) {
                continue;
            }
            ctrlPts.add(new Vec3(nx, ny + elevationForKind(kind), nz));
            ctrlKinds.add(kind);
        }

        // 2. Resample smooth elevated curve uniformly + draw whisper-faint filament & flowing ambient wisps
        List<SampledPoint> curve = sampleUniformCurve(ctrlPts, ctrlKinds, 0.25, MAX_PATH_VIS_DIST);
        int spCount = curve.size();
        if (spCount >= 2) {
            double totalArc = curve.get(spCount - 1).arcDist();

            // Whisper-faint gossamer air-current filament for instant curve & elevation clarity
            for (int i = 0; i + 1 < spCount; i++) {
                SampledPoint a = curve.get(i);
                SampledPoint b = curve.get(i + 1);
                double midS = 0.5 * (a.arcDist() + b.arcDist());
                double fade = smoothstep(1.6, 3.0, midS) * (1.0 - smoothstep(24.0, 36.0, midS));
                if (fade <= 0.02) continue;
                int coreRgb = coreColorForKind(b.moveKind());
                int alpha = (int) Math.round(18 + 20 * fade);
                Gizmos.line(a.pos(), b.pos(), withAlpha(coreRgb, alpha), 1.05f);
            }

            // Flowing elevated ambient wisps
            double scroll = timeSec * WISP_FLOW_SPEED;
            long baseBlockIdx = (long) Math.floor(scroll / WISP_SPACING);
            double phase = scroll - baseBlockIdx * WISP_SPACING;
            int maxWisps = (int) Math.ceil(Math.min(totalArc, 36.0) / WISP_SPACING);

            for (int k = 0; k <= maxWisps; k++) {
                double s = phase + k * WISP_SPACING;
                if (s < 1.3 || s > totalArc - 0.6 || s > 36.0) {
                    continue;
                }
                long wispId = baseBlockIdx - k;
                SampledPoint sp = evalAtArc(curve, s);
                Vec3 tan = sp.tangent();
                double perpLen = Math.hypot(tan.x, tan.z);
                double px = perpLen > 1e-4 ? -tan.z / perpLen : 1.0;
                double pz = perpLen > 1e-4 ? tan.x / perpLen : 0.0;

                double idSeed = (wispId & 0xFFFFL) * 1.0;
                double floatY = 0.11 * Math.sin(timeSec * 2.4 + idSeed * 1.7);
                double driftLat = 0.08 * Math.cos(timeSec * 1.8 + idSeed * 2.3);
                double breath = 0.72 + 0.28 * Math.sin(timeSec * 2.9 + idSeed * 1.1);
                double distFade = smoothstep(1.3, 2.8, s) * (1.0 - smoothstep(24.0, 36.0, s));
                if (distFade <= 0.03) continue;

                Vec3 wispPos = new Vec3(
                    sp.pos().x + px * driftLat,
                    sp.pos().y + floatY,
                    sp.pos().z + pz * driftLat
                );

                int coreRgb = coreColorForKind(sp.moveKind());
                int auraRgb = auraColorForKind(sp.moveKind());
                int haloAlpha = (int) Math.round((52 + 30 * breath) * distFade);
                int coreAlpha = (int) Math.round((205 + 40 * breath) * distFade);

                Gizmos.point(wispPos, withAlpha(auraRgb, haloAlpha), 7.6f);
                Gizmos.point(wispPos, withAlpha(coreRgb, coreAlpha), 3.3f);

                // Delicate 2-segment curved tail trailing behind the wisp + subtle trailing sparkle
                if (s > 1.8) {
                    SampledPoint t1p = evalAtArc(curve, Math.max(0.0, s - 0.26));
                    SampledPoint t2p = evalAtArc(curve, Math.max(0.0, s - 0.52));
                    Vec3 tail1 = new Vec3(
                        t1p.pos().x + px * driftLat * 0.65,
                        t1p.pos().y + floatY * 0.70,
                        t1p.pos().z + pz * driftLat * 0.65
                    );
                    Vec3 tail2 = new Vec3(
                        t2p.pos().x + px * driftLat * 0.30,
                        t2p.pos().y + floatY * 0.35,
                        t2p.pos().z + pz * driftLat * 0.30
                    );
                    int t1Alpha = (int) Math.round(95 * breath * distFade);
                    int t2Alpha = (int) Math.round(32 * breath * distFade);
                    Gizmos.line(wispPos, tail1, withAlpha(auraRgb, t1Alpha), 1.45f);
                    Gizmos.line(tail1, tail2, withAlpha(auraRgb, t2Alpha), 0.85f);
                    Gizmos.point(tail2, withAlpha(coreRgb, (int) Math.round(75 * distFade)), 2.0f);
                }
            }
        }

        // 3. Neat Checkpoint at Goal: subtle warm-gold perimeter ring + floating rotating 3D octahedron
        BlockPos goal = ctl.getActiveGoal();
        if (goal != null) {
            double gy = (count > 0 ? lastNodeY : goal.getY()) + 0.06;
            Vec3 center = new Vec3(goal.getX() + 0.5, gy, goal.getZ() + 0.5);
            float r = Math.max(0.55f, ctl.getActiveRouteRadius());

            // Subtle warm-gold perimeter ring & 4 neat cardinal tick marks
            Gizmos.circle(center, r, GizmoStyle.strokeAndFill(0x96F5C770, 1.7f, 0x0EF5C770));
            double tickLen = 0.22;
            for (int c = 0; c < 4; c++) {
                double ang = c * (Math.PI * 0.5);
                double ca = Math.cos(ang);
                double sa = Math.sin(ang);
                Vec3 pIn = new Vec3(center.x + ca * Math.max(0.15, r - tickLen), gy + 0.005, center.z + sa * Math.max(0.15, r - tickLen));
                Vec3 pOut = new Vec3(center.x + ca * (r + 0.03), gy + 0.005, center.z + sa * (r + 0.03));
                Gizmos.line(pIn, pOut, 0xBBFFF6DC, 1.6f);
            }

            // Floating rotating 3D octahedron emblem
            double bobY = 1.38 + 0.07 * Math.sin(timeSec * 2.0);
            Vec3 diamondCenter = center.add(0.0, bobY, 0.0);
            Vec3 apexTop = diamondCenter.add(0.0, 0.34, 0.0);
            Vec3 apexBot = diamondCenter.add(0.0, -0.34, 0.0);
            double spin = timeSec * 0.78;
            double eqR = 0.23;
            Vec3[] eq = new Vec3[4];
            for (int i = 0; i < 4; i++) {
                double a = spin + i * (Math.PI * 0.5);
                eq[i] = diamondCenter.add(Math.cos(a) * eqR, 0.0, Math.sin(a) * eqR);
            }
            for (int i = 0; i < 4; i++) {
                Vec3 nxt = eq[(i + 1) & 3];
                Gizmos.line(apexTop, eq[i], 0xE8FFF6DC, 1.75f);
                Gizmos.line(apexBot, eq[i], 0xCCF5C770, 1.65f);
                Gizmos.line(eq[i], nxt, 0xB8F5C770, 1.35f);
            }
            Gizmos.point(diamondCenter, 0xF0FFF8E7, 4.5f);

            // 2 slow-orbiting companion wisps around checkpoint crystal
            double orbitAngle = -timeSec * 1.15;
            for (int j = 0; j < 2; j++) {
                double oa = orbitAngle + j * Math.PI;
                double oy = j == 0 ? 0.08 * Math.sin(timeSec * 2.2) : -0.08 * Math.sin(timeSec * 2.2);
                Vec3 orb = diamondCenter.add(Math.cos(oa) * 0.44, oy, Math.sin(oa) * 0.44);
                Gizmos.point(orb, 0x66F5C770, 5.8f);
                Gizmos.point(orb, 0xEBFFF8E7, 2.6f);
            }

            // Understated distance readout only when farther than 4.5m
            double dist = Math.hypot(center.x - rx, center.z - rz);
            if (dist > 4.5) {
                String label = String.format(Locale.ROOT, "%.0fm", dist);
                Gizmos.billboardText(
                    label,
                    apexTop.add(0.0, 0.52, 0.0),
                    TextGizmo.Style.forColorAndCentered(0xE6FFF6DF).withScale(0.26f)
                );
            }
        }

        // 4. Verbose-only raw physics vectors
        if (m == VisualMode.VERBOSE) {
            HyperionNative.DebugSnapshot dbg = ctl.getLastDebug();
            if (dbg != null) {
                Vec3 targetVec = new Vec3(dbg.targetX(), dbg.targetY() + 0.35, dbg.targetZ());
                Gizmos.arrow(new Vec3(rx, ry + 0.45, rz), targetVec, 0xFFFFEA00, 2.5f).setAlwaysOnTop();
                Gizmos.cuboid(
                    new AABB(
                        dbg.targetX() - 0.14, dbg.targetY(), dbg.targetZ() - 0.14,
                        dbg.targetX() + 0.14, dbg.targetY() + 0.28, dbg.targetZ() + 0.14
                    ),
                    GizmoStyle.stroke(0xFFFFEA00, 1.8f)
                ).setAlwaysOnTop();
            }
            Vec3 vel = player.getDeltaMovement();
            if (vel.horizontalDistance() > 0.025) {
                Gizmos.arrow(
                    new Vec3(rx, ry + 0.22, rz),
                    new Vec3(rx + vel.x * 6.0, ry + 0.22, rz + vel.z * 6.0),
                    0xFF00FF88,
                    2.2f
                );
            }
        }
    }

    public static void renderHud(GuiGraphicsExtractor gfx, DeltaTracker deltaTracker) {
        VisualMode m = mode;
        if (m == VisualMode.OFF) return;
        Minecraft mc = Minecraft.getInstance();
        LocalPlayer player = mc.player;
        if (player == null) return;

        HyperionClientController ctl = HyperionClientController.INSTANCE;
        HyperionNative.DebugSnapshot dbg = ctl.getLastDebug();
        boolean running = ctl.isRunning();
        if (!running && dbg == null) return;

        if (!running) {
            if (m == VisualMode.CLEAN) {
                return;
            }
            String idleLine = String.format(Locale.ROOT,
                "§bHYPERION §7IDLE | calc=%.2fms | sync=%.2fms | %s",
                ctl.getLastCalcNanos() / 1_000_000.0,
                ctl.getLastSyncNanos() / 1_000_000.0,
                ctl.getLastRunSummary());
            int w = Math.min(440, mc.font.width(idleLine) + 16);
            gfx.fill(8, 8, 8 + w, 24, 0xB80B101A);
            gfx.fill(8, 8, 10, 24, 0xFF38BDF8);
            gfx.text(mc.font, idleLine, 14, 12, 0xFFE6EDF3);
            return;
        }

        if (dbg == null) return;
        BlockPos goal = ctl.getActiveGoal();
        double bps = Math.hypot(player.getX() - player.xo, player.getZ() - player.zo) * 20.0;
        int food = player.getFoodData().getFoodLevel();
        boolean hungry = food <= 6 && !player.getAbilities().mayfly;

        if (m == VisualMode.CLEAN) {
            String title = "Hyperion";
            StringBuilder details = new StringBuilder(64);
            details.append(String.format(Locale.ROOT, " · %.0fm · %.1f b/s", dbg.distGoalXz(), bps));
            if (ctl.isWanderMode()) {
                details.append(" · Wander");
            }
            if (hungry) {
                details.append(" · Low food");
            }
            String rest = details.toString();

            int titleW = mc.font.width(title);
            int restW = mc.font.width(rest);
            int x0 = 10;
            int y0 = 10;
            int boxW = titleW + restW + 16;
            int x1 = x0 + boxW;
            int y1 = y0 + 16;

            // Subtle warm translucent pill + thin warm-gold accent hair
            gfx.fill(x0, y0, x1, y1, 0x5A14120F);
            gfx.fill(x0, y0, x0 + 1, y1, 0xD8F5C770);
            gfx.text(mc.font, title, x0 + 7, y0 + 4, 0xFFF5C770);
            gfx.text(mc.font, rest, x0 + 7 + titleW, y0 + 4, hungry ? 0xFFFCA5A5 : 0xFFEAE6DC);
            return;
        }

        // VERBOSE technical HUD
        String l1 = String.format(Locale.ROOT,
            "§bHYPERION%s%s §f-> (%s) r=%.1f §7| §e%.1fm §7| node §a%d/%d §7| §f%dt",
            ctl.isWanderMode() ? " [WANDER]" : "",
            dbg.isPartial() ? " §e[PARTIAL]" : "",
            goal != null ? (goal.getX() + "," + goal.getY() + "," + goal.getZ()) : "?",
            ctl.getActiveRouteRadius(),
            dbg.distGoalXz(), dbg.cursorIndex(), dbg.routeLen(), dbg.ticksExecuting()
        );
        String l2 = String.format(Locale.ROOT,
            "§7Spd: §a%.2f b/s §7(%s %.2fx) | Step: §f%.2f §7| Calc: §d%.2fms §7| Tick: §f%.3fms §7| Sync: §f%.1fms",
            bps, regimeName(dbg.speedRegime()), dbg.moveSpeedScale(), dbg.maxStepHeight(),
            dbg.lastSolveNanos() / 1_000_000.0,
            dbg.lastTickNanos() / 1_000_000.0,
            ctl.getLastSyncNanos() / 1_000_000.0
        );
        String l3 = String.format(Locale.ROOT,
            "§7Kind: §b%s §7| Keys: §f%s §7| RelYaw: §f%.1f° §7| Rwy: §f%.1f/%.1fm §7| Turn: §f%.0f°/%.0f°",
            moveKindName(dbg.activeKind()), dbg.formatKeys(),
            dbg.relYawDeg(), dbg.runwayDist(), dbg.minSjRunway(),
            dbg.nearTurnDeg(), dbg.upcomingTurnDeg()
        );

        String sjStatus;
        if (dbg.doHeadHitter()) {
            sjStatus = "§aHEAD-HITTER ACTIVE";
        } else if (dbg.doOpenSj()) {
            sjStatus = "§aOPEN SJ ACTIVE";
        } else if (dbg.sjBlockMask() == 0) {
            sjStatus = "§eREADY (dwell)";
        } else {
            sjStatus = "§cBLK: " + dbg.formatSjBlockers();
        }
        String l4 = "§7SprintJump: " + sjStatus;
        String l5 = String.format(Locale.ROOT,
            "§7Replans: §f%d §7| Rejoins: §f%d §7| Jumps: §f%d §7| Bonks: §c%d §7| Flags: §f%s%s%s%s%s",
            dbg.replans(), dbg.elasticRejoins(), ctl.getJumpCount(), ctl.getBonkCount(),
            dbg.gapJump() ? "GAP " : "",
            dbg.headHitterRunway() ? "HH " : "",
            dbg.canopyBlocked() ? "CANOPY " : "",
            dbg.unplannedDropGuard() ? "DROP " : "",
            hungry ? String.format(Locale.ROOT, "§cHUNGRY(%d! /hyperion test feed)", food) : ""
        );

        int maxW = Math.max(
            Math.max(mc.font.width(l1), mc.font.width(l2)),
            Math.max(Math.max(mc.font.width(l3), mc.font.width(l4)), mc.font.width(l5))
        );
        int boxW = Math.max(320, maxW + 14);
        gfx.fill(6, 6, 6 + boxW, 66, 0xAA0C1018);
        gfx.fill(6, 6, 8, 66, 0xFF38BDF8);
        gfx.text(mc.font, l1, 12, 10, 0xFFFFFFFF);
        gfx.text(mc.font, l2, 12, 21, 0xFFD0D7DE);
        gfx.text(mc.font, l3, 12, 32, 0xFFD0D7DE);
        gfx.text(mc.font, l4, 12, 43, 0xFFFFFFFF);
        gfx.text(mc.font, l5, 12, 54, 0xFFD0D7DE);
    }

    private static Vec3 catmullRom(Vec3 p0, Vec3 p1, Vec3 p2, Vec3 p3, float t) {
        double t2 = t * t;
        double t3 = t2 * t;
        double x = 0.5 * ((2.0 * p1.x)
            + (-p0.x + p2.x) * t
            + (2.0 * p0.x - 5.0 * p1.x + 4.0 * p2.x - p3.x) * t2
            + (-p0.x + 3.0 * p1.x - 3.0 * p2.x + p3.x) * t3);
        double y = 0.5 * ((2.0 * p1.y)
            + (-p0.y + p2.y) * t
            + (2.0 * p0.y - 5.0 * p1.y + 4.0 * p2.y - p3.y) * t2
            + (-p0.y + 3.0 * p1.y - 3.0 * p2.y + p3.y) * t3);
        double z = 0.5 * ((2.0 * p1.z)
            + (-p0.z + p2.z) * t
            + (2.0 * p0.z - 5.0 * p1.z + 4.0 * p2.z - p3.z) * t2
            + (-p0.z + 3.0 * p1.z - 3.0 * p2.z + p3.z) * t3);
        return new Vec3(x, y, z);
    }

    private static double elevationForKind(int moveKind) {
        return switch (moveKind) {
            case 2 -> 1.05;      // Jump arc gracefully cleared over blocks
            case 4, 6 -> 0.52;   // Swim / Climb
            default -> 0.68;     // Walk / Step / Drop elevated smoothly above grass
        };
    }

    private static int coreColorForKind(int moveKind) {
        return moveKind >= 0 && moveKind < MOVE_KIND_CORE_COLORS.length
            ? MOVE_KIND_CORE_COLORS[moveKind]
            : MOVE_KIND_CORE_COLORS[0];
    }

    private static int auraColorForKind(int moveKind) {
        return moveKind >= 0 && moveKind < MOVE_KIND_AURA_COLORS.length
            ? MOVE_KIND_AURA_COLORS[moveKind]
            : MOVE_KIND_AURA_COLORS[0];
    }

    private static List<SampledPoint> sampleUniformCurve(
        List<Vec3> ctrlPts,
        List<Integer> ctrlKinds,
        double stepDist,
        double maxArc
    ) {
        int cn = ctrlPts.size();
        if (cn < 2) return List.of();

        List<Vec3> rawPos = new ArrayList<>(cn * 6);
        List<Integer> rawKinds = new ArrayList<>(cn * 6);
        List<Double> rawArc = new ArrayList<>(cn * 6);
        rawPos.add(ctrlPts.get(0));
        rawKinds.add(ctrlKinds.get(0));
        rawArc.add(0.0);
        double totalRawArc = 0.0;

        final int subSteps = 6;
        for (int i = 0; i + 1 < cn && totalRawArc < maxArc + 1.0; i++) {
            Vec3 p0 = ctrlPts.get(Math.max(0, i - 1));
            Vec3 p1 = ctrlPts.get(i);
            Vec3 p2 = ctrlPts.get(i + 1);
            Vec3 p3 = ctrlPts.get(Math.min(cn - 1, i + 2));
            int spanKind = ctrlKinds.get(i + 1);
            boolean steepY = Math.abs(p2.y - p1.y) > 0.65 || spanKind == 2 || spanKind == 3 || spanKind == 6;

            for (int s = 1; s <= subSteps; s++) {
                float t = (float) s / subSteps;
                Vec3 pt = catmullRom(p0, p1, p2, p3, t);
                if (steepY) {
                    pt = new Vec3(pt.x, Mth.lerp(t, p1.y, p2.y), pt.z);
                }
                Vec3 prev = rawPos.get(rawPos.size() - 1);
                totalRawArc += prev.distanceTo(pt);
                rawPos.add(pt);
                rawKinds.add(spanKind);
                rawArc.add(totalRawArc);
            }
        }

        double usableArc = Math.min(totalRawArc, maxArc);
        if (usableArc < 0.05) return List.of();

        int nUniform = (int) Math.floor(usableArc / stepDist) + 1;
        List<SampledPoint> out = new ArrayList<>(nUniform + 1);
        int rawIdx = 0;
        for (int u = 0; u < nUniform; u++) {
            double s = Math.min(u * stepDist, usableArc);
            while (rawIdx + 2 < rawArc.size() && rawArc.get(rawIdx + 1) < s) {
                rawIdx++;
            }
            double s0 = rawArc.get(rawIdx);
            double s1 = rawArc.get(rawIdx + 1);
            double seg = s1 - s0;
            double f = seg > 1e-6 ? Mth.clamp((s - s0) / seg, 0.0, 1.0) : 0.0;
            Vec3 a = rawPos.get(rawIdx);
            Vec3 b = rawPos.get(rawIdx + 1);
            Vec3 pos = new Vec3(Mth.lerp(f, a.x, b.x), Mth.lerp(f, a.y, b.y), Mth.lerp(f, a.z, b.z));
            Vec3 diff = b.subtract(a);
            double dlen = diff.length();
            Vec3 tan = dlen > 1e-5 ? diff.scale(1.0 / dlen) : new Vec3(0.0, 0.0, 1.0);
            out.add(new SampledPoint(pos, tan, rawKinds.get(rawIdx + 1), s));
        }
        return out;
    }

    private static SampledPoint evalAtArc(List<SampledPoint> curve, double s) {
        int n = curve.size();
        if (n == 1 || s <= curve.get(0).arcDist()) {
            return curve.get(0);
        }
        if (s >= curve.get(n - 1).arcDist()) {
            return curve.get(n - 1);
        }
        int lo = 0;
        int hi = n - 1;
        while (lo + 1 < hi) {
            int mid = (lo + hi) >>> 1;
            if (curve.get(mid).arcDist() <= s) {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        SampledPoint a = curve.get(lo);
        SampledPoint b = curve.get(lo + 1);
        double seg = b.arcDist() - a.arcDist();
        double t = seg > 1e-6 ? Mth.clamp((s - a.arcDist()) / seg, 0.0, 1.0) : 0.0;
        Vec3 pos = new Vec3(Mth.lerp(t, a.pos().x, b.pos().x), Mth.lerp(t, a.pos().y, b.pos().y), Mth.lerp(t, a.pos().z, b.pos().z));
        return new SampledPoint(pos, b.tangent(), b.moveKind(), s);
    }

    private static double smoothstep(double edge0, double edge1, double x) {
        double t = Mth.clamp((x - edge0) / (edge1 - edge0), 0.0, 1.0);
        return t * t * (3.0 - 2.0 * t);
    }

    private static int withAlpha(int rgb, int alpha) {
        int a = Mth.clamp(alpha, 0, 255);
        return (a << 24) | (rgb & 0x00FFFFFF);
    }
}
