package com.hyperion.fabric;

import com.mojang.brigadier.arguments.FloatArgumentType;
import com.mojang.brigadier.arguments.IntegerArgumentType;
import net.fabricmc.api.ClientModInitializer;
import net.fabricmc.fabric.api.client.command.v2.ClientCommands;
import net.fabricmc.fabric.api.client.command.v2.ClientCommandRegistrationCallback;
import net.fabricmc.fabric.api.client.event.lifecycle.v1.ClientChunkEvents;
import net.fabricmc.fabric.api.client.event.lifecycle.v1.ClientTickEvents;
import net.fabricmc.fabric.api.client.networking.v1.ClientPlayConnectionEvents;
import net.fabricmc.fabric.api.client.rendering.v1.hud.HudElementRegistry;
import net.minecraft.core.BlockPos;
import net.minecraft.resources.Identifier;

/**
 * Hyperion Pathfinder Fabric 26.3 Client Entrypoint.
 * Commands:
 *   /hyperion goto <x> <y> <z> [radius]
 *   /hyperion here <dx> <dy> <dz> [radius]
 *   /hyperion radius [blocks]
 *   /hyperion wander [radius]
 *   /hyperion visuals <clean|verbose|off>
 *   /hyperion talisman <on|off|height>
 *   /hyperion heat <0.0..1.0>
 *   /hyperion status
 *   /hyperion stop
 *   /hyperion test <speed|jump|step|swim|feed|preset>
 *   /hyperion debug <on|verbose|off|dump|resync>
 */
public final class HyperionFabricClient implements ClientModInitializer {

    @Override
    public void onInitializeClient() {
        ClientTickEvents.START_CLIENT_TICK.register(mc -> HyperionClientController.INSTANCE.onClientTick(mc));
        ClientPlayConnectionEvents.DISCONNECT.register((handler, client) -> {
            HyperionClientController.INSTANCE.stop("Disconnected");
            HyperionClientController.INSTANCE.forceResync();
        });
        ClientChunkEvents.CHUNK_LOAD.register((level, chunk) ->
            HyperionClientController.INSTANCE.onChunkLoaded(level, chunk));
        HudElementRegistry.addLast(
            Identifier.fromNamespaceAndPath("hyperion", "debug_hud"),
            HyperionDebugRenderer::renderHud
        );

        ClientCommandRegistrationCallback.EVENT.register((dispatcher, registryAccess) ->
            dispatcher.register(ClientCommands.literal("hyperion")
                .then(ClientCommands.literal("goto")
                    .then(ClientCommands.argument("x", IntegerArgumentType.integer())
                        .then(ClientCommands.argument("y", IntegerArgumentType.integer())
                            .then(ClientCommands.argument("z", IntegerArgumentType.integer())
                                .executes(ctx -> {
                                    int x = IntegerArgumentType.getInteger(ctx, "x");
                                    int y = IntegerArgumentType.getInteger(ctx, "y");
                                    int z = IntegerArgumentType.getInteger(ctx, "z");
                                    HyperionClientController.INSTANCE.gotoPos(new BlockPos(x, y, z));
                                    return 1;
                                })
                                .then(ClientCommands.argument("radius", FloatArgumentType.floatArg(0.0f, 12.0f))
                                    .executes(ctx -> {
                                        int x = IntegerArgumentType.getInteger(ctx, "x");
                                        int y = IntegerArgumentType.getInteger(ctx, "y");
                                        int z = IntegerArgumentType.getInteger(ctx, "z");
                                        float r = FloatArgumentType.getFloat(ctx, "radius");
                                        HyperionClientController.INSTANCE.gotoPos(new BlockPos(x, y, z), r);
                                        return 1;
                                    }))))))
                .then(ClientCommands.literal("here")
                    .then(ClientCommands.argument("dx", IntegerArgumentType.integer())
                        .then(ClientCommands.argument("dy", IntegerArgumentType.integer())
                            .then(ClientCommands.argument("dz", IntegerArgumentType.integer())
                                .executes(ctx -> {
                                    var p = ctx.getSource().getPlayer();
                                    if (p == null) return 0;
                                    int dx = IntegerArgumentType.getInteger(ctx, "dx");
                                    int dy = IntegerArgumentType.getInteger(ctx, "dy");
                                    int dz = IntegerArgumentType.getInteger(ctx, "dz");
                                    BlockPos target = p.blockPosition().offset(dx, dy, dz);
                                    HyperionClientController.INSTANCE.gotoPos(target);
                                    return 1;
                                })
                                .then(ClientCommands.argument("radius", FloatArgumentType.floatArg(0.0f, 12.0f))
                                    .executes(ctx -> {
                                        var p = ctx.getSource().getPlayer();
                                        if (p == null) return 0;
                                        int dx = IntegerArgumentType.getInteger(ctx, "dx");
                                        int dy = IntegerArgumentType.getInteger(ctx, "dy");
                                        int dz = IntegerArgumentType.getInteger(ctx, "dz");
                                        float r = FloatArgumentType.getFloat(ctx, "radius");
                                        BlockPos target = p.blockPosition().offset(dx, dy, dz);
                                        HyperionClientController.INSTANCE.gotoPos(target, r);
                                        return 1;
                                    }))))))
                .then(ClientCommands.literal("radius")
                    .executes(ctx -> {
                        HyperionClientController.chat(String.format("Default arrival radius: %.1f blocks", HyperionClientController.INSTANCE.getGoalRadius()));
                        return 1;
                    })
                    .then(ClientCommands.argument("blocks", FloatArgumentType.floatArg(0.0f, 12.0f))
                        .executes(ctx -> {
                            float r = FloatArgumentType.getFloat(ctx, "blocks");
                            HyperionClientController.INSTANCE.setGoalRadius(r);
                            HyperionClientController.chat(String.format("Default arrival radius set to %.1f blocks", r));
                            return 1;
                        })))
                .then(ClientCommands.literal("visuals")
                    .then(ClientCommands.literal("clean")
                        .executes(ctx -> {
                            HyperionDebugRenderer.setMode(HyperionDebugRenderer.VisualMode.CLEAN);
                            HyperionClientController.chat("Visuals set to CLEAN (ambient wisps + checkpoint)");
                            return 1;
                        }))
                    .then(ClientCommands.literal("verbose")
                        .executes(ctx -> {
                            HyperionDebugRenderer.setMode(HyperionDebugRenderer.VisualMode.VERBOSE);
                            HyperionClientController.chat("Visuals set to VERBOSE (full debug telemetry)");
                            return 1;
                        }))
                    .then(ClientCommands.literal("off")
                        .executes(ctx -> {
                            HyperionDebugRenderer.setMode(HyperionDebugRenderer.VisualMode.OFF);
                            HyperionClientController.chat("Visuals OFF");
                            return 1;
                        })))
                .then(ClientCommands.literal("stop")
                    .executes(ctx -> {
                        HyperionClientController.INSTANCE.stop("User command");
                        return 1;
                    }))
                .then(ClientCommands.literal("talisman")
                    .then(ClientCommands.literal("on")
                        .executes(ctx -> {
                            HyperionClientController.INSTANCE.setTalismanOverride(1.0625f);
                            HyperionClientController.chat("1-block Step Talisman forced ON (1.0625)");
                            return 1;
                        }))
                    .then(ClientCommands.literal("off")
                        .executes(ctx -> {
                            HyperionClientController.INSTANCE.setTalismanOverride(-1.0f);
                            HyperionClientController.chat("Step Talisman set to AUTO (reads native STEP_HEIGHT)");
                            return 1;
                        }))
                    .then(ClientCommands.argument("height", FloatArgumentType.floatArg(0.1f, 3.0f))
                        .executes(ctx -> {
                            float h = FloatArgumentType.getFloat(ctx, "height");
                            HyperionClientController.INSTANCE.setTalismanOverride(h);
                            HyperionClientController.chat("Step height override set to " + h);
                            return 1;
                        })))
                .then(ClientCommands.literal("heat")
                    .then(ClientCommands.argument("value", FloatArgumentType.floatArg(0.0f, 1.0f))
                        .executes(ctx -> {
                            float v = FloatArgumentType.getFloat(ctx, "value");
                            HyperionClientController.INSTANCE.setHeatness(v);
                            HyperionClientController.chat(String.format("Human heatness set to %.2f", v));
                            return 1;
                        })))
                .then(ClientCommands.literal("status")
                    .executes(ctx -> {
                        HyperionClientController.chat(HyperionClientController.INSTANCE.statusString());
                        return 1;
                    }))
                .then(ClientCommands.literal("wander")
                    .executes(ctx -> {
                        HyperionClientController.INSTANCE.startWander(40);
                        return 1;
                    })
                    .then(ClientCommands.argument("radius", IntegerArgumentType.integer(12, 120))
                        .executes(ctx -> {
                            int r = IntegerArgumentType.getInteger(ctx, "radius");
                            HyperionClientController.INSTANCE.startWander(r);
                            return 1;
                        })))
                .then(ClientCommands.literal("test")
                    .then(ClientCommands.literal("speed")
                        .then(ClientCommands.argument("mult", FloatArgumentType.floatArg(0.5f, 6.0f))
                            .executes(ctx -> {
                                float m = FloatArgumentType.getFloat(ctx, "mult");
                                HyperionClientController.INSTANCE.applyTestSpeed(m);
                                return 1;
                            })))
                    .then(ClientCommands.literal("jump")
                        .then(ClientCommands.argument("level", IntegerArgumentType.integer(0, 6))
                            .executes(ctx -> {
                                int lvl = IntegerArgumentType.getInteger(ctx, "level");
                                HyperionClientController.INSTANCE.applyTestJump(lvl);
                                return 1;
                            })))
                    .then(ClientCommands.literal("step")
                        .then(ClientCommands.argument("height", FloatArgumentType.floatArg(0.6f, 3.0f))
                            .executes(ctx -> {
                                float h = FloatArgumentType.getFloat(ctx, "height");
                                HyperionClientController.INSTANCE.applyTestStep(h);
                                return 1;
                            })))
                    .then(ClientCommands.literal("swim")
                        .then(ClientCommands.literal("on")
                            .executes(ctx -> {
                                HyperionClientController.INSTANCE.applyTestSwim(true);
                                return 1;
                            }))
                        .then(ClientCommands.literal("off")
                            .executes(ctx -> {
                                HyperionClientController.INSTANCE.applyTestSwim(false);
                                return 1;
                            })))
                    .then(ClientCommands.literal("feed")
                        .executes(ctx -> {
                            HyperionClientController.INSTANCE.applyTestFeed();
                            return 1;
                        }))
                    .then(ClientCommands.literal("preset")
                        .then(ClientCommands.literal("vanilla")
                            .executes(ctx -> { HyperionClientController.INSTANCE.applyTestPreset("vanilla"); return 1; }))
                        .then(ClientCommands.literal("reset")
                            .executes(ctx -> { HyperionClientController.INSTANCE.applyTestPreset("reset"); return 1; }))
                        .then(ClientCommands.literal("speed2")
                            .executes(ctx -> { HyperionClientController.INSTANCE.applyTestPreset("speed2"); return 1; }))
                        .then(ClientCommands.literal("talisman")
                            .executes(ctx -> { HyperionClientController.INSTANCE.applyTestPreset("talisman"); return 1; }))
                        .then(ClientCommands.literal("galatea")
                            .executes(ctx -> { HyperionClientController.INSTANCE.applyTestPreset("galatea"); return 1; }))
                        .then(ClientCommands.literal("mach5")
                            .executes(ctx -> { HyperionClientController.INSTANCE.applyTestPreset("mach5"); return 1; }))))
                .then(ClientCommands.literal("debug")
                    .executes(ctx -> {
                        boolean next = !HyperionDebugRenderer.isEnabled();
                        HyperionDebugRenderer.setEnabled(next);
                        HyperionClientController.chat("Visuals " + (next ? "ON (CLEAN)" : "OFF"));
                        return 1;
                    })
                    .then(ClientCommands.literal("on")
                        .executes(ctx -> {
                            HyperionDebugRenderer.setEnabled(true);
                            HyperionClientController.chat("Visuals set to CLEAN");
                            return 1;
                        }))
                    .then(ClientCommands.literal("verbose")
                        .executes(ctx -> {
                            HyperionDebugRenderer.setMode(HyperionDebugRenderer.VisualMode.VERBOSE);
                            HyperionClientController.chat("Visuals set to VERBOSE (full debug telemetry)");
                            return 1;
                        }))
                    .then(ClientCommands.literal("off")
                        .executes(ctx -> {
                            HyperionDebugRenderer.setEnabled(false);
                            HyperionClientController.chat("Visuals OFF");
                            return 1;
                        }))
                    .then(ClientCommands.literal("dump")
                        .executes(ctx -> {
                            HyperionClientController.INSTANCE.dumpDebugToChat();
                            return 1;
                        }))
                    .then(ClientCommands.literal("resync")
                        .executes(ctx -> {
                            HyperionClientController.INSTANCE.forceResync();
                            HyperionClientController.chat("World slab cache cleared & nearby chunks resynced.");
                            return 1;
                        })))
            )
        );
    }
}
