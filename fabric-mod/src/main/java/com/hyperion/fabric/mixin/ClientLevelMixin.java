package com.hyperion.fabric.mixin;

import com.hyperion.fabric.HyperionClientController;
import net.minecraft.client.multiplayer.ClientLevel;
import net.minecraft.core.BlockPos;
import net.minecraft.world.level.block.state.BlockState;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.Inject;
import org.spongepowered.asm.mixin.injection.callback.CallbackInfo;

@Mixin(ClientLevel.class)
public abstract class ClientLevelMixin {

    @Inject(method = "setServerVerifiedBlockState", at = @At("RETURN"))
    private void hyperion$onServerBlockUpdate(BlockPos pos, BlockState state, int flags, CallbackInfo ci) {
        HyperionClientController.INSTANCE.onBlockChanged((ClientLevel) (Object) this, pos);
    }
}
