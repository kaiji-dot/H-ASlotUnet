import torch
import torch.nn as nn
import torch.nn.functional as F

from .slot_attention_block import ConvBlock, SlotAttentionBlock, _gn

class UpsampleBlock(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.up = nn.Sequential(
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
            nn.GroupNorm(_gn(out_ch), out_ch),
            nn.SiLU(inplace=True),
        )

    def forward(self, x):
        return self.up(x)

class SlotDecoderBlock(nn.Module):
    def __init__(self, feat_ch, slot_ch, num_slots, gamma_init=0.1, agg='sigmoid'):
        super().__init__()
        assert agg in ('sigmoid', 'mean', 'readout', 'last'), f"unknown agg: {agg}"
        self.num_slots = num_slots
        self.agg = agg
        if agg in ('sigmoid', 'readout'):
            self.selector = nn.Conv2d(feat_ch, num_slots, 1, bias=False)
            nn.init.zeros_(self.selector.weight)
        else:
            self.selector = None
        if agg == 'readout':
            self.readout = nn.ModuleList([
                nn.Conv2d(slot_ch, feat_ch, 1, bias=False) for _ in range(num_slots)
            ])
            self.slot_proj = nn.Identity()
        else:
            self.slot_proj = (nn.Conv2d(slot_ch, feat_ch, 1, bias=False)
                              if slot_ch != feat_ch else nn.Identity())
        self.fuse = nn.Sequential(
            nn.Conv2d(feat_ch, feat_ch, 3, padding=1, groups=feat_ch, bias=False),
            nn.GroupNorm(_gn(feat_ch), feat_ch),
            nn.SiLU(inplace=True),
            nn.Conv2d(feat_ch, feat_ch, 1, bias=False),
            nn.GroupNorm(_gn(feat_ch), feat_ch),
        )
        self.gamma = nn.Parameter(torch.ones(1) * gamma_init)

    def forward(self, x, slots):
        B, C, H, W = x.shape
        if slots.shape[-2:] != (H, W):
            slots = F.interpolate(
                slots.view(B * self.num_slots, -1, slots.size(-2), slots.size(-1)),
                size=(H, W), mode='bilinear', align_corners=False
            ).view(B, self.num_slots, -1, H, W)

        if self.agg == 'sigmoid':
            alpha = torch.sigmoid(self.selector(x))
            aggregated = (alpha.unsqueeze(2) * slots).sum(dim=1)
        elif self.agg == 'readout':
            alpha = torch.sigmoid(self.selector(x))
            aggregated = sum(
                alpha[:, k:k + 1] * self.readout[k](slots[:, k])
                for k in range(self.num_slots)
            )
        elif self.agg == 'last':
            aggregated = slots[:, -1]
        else:
            aggregated = slots.mean(dim=1)
        aggregated = self.slot_proj(aggregated)
        return x + self.gamma * self.fuse(aggregated)

class DecSlotUNet_B(nn.Module):
    def __init__(self, t_in=10, t_out=10, base_ch=64, bottom_ch=None,
                 num_slots=10, slot_iters=3, slot_heads=4,
                 init_op_gamma=0.0, init_residual_gamma=0.5, dropout=0.0,
                 shared_slot_ops=False, temporal_refiner=False,
                 temporal_gru_layers=1, dec_agg='sigmoid'):
        super().__init__()
        if bottom_ch is None:
            bottom_ch = base_ch * 8
        assert bottom_ch == base_ch * 8
        self.t_out = t_out

        self.enc1 = ConvBlock(t_in, base_ch)
        self.enc2 = ConvBlock(base_ch, base_ch * 2, downsample=True)
        self.enc3 = ConvBlock(base_ch * 2, base_ch * 4, downsample=True)
        self.slot32 = SlotAttentionBlock(
            base_ch * 4, num_slots, slot_iters, slot_heads,
            init_op_gamma=0.0, init_residual_gamma=0.0, use_selector=False,
            shared_slot_ops=shared_slot_ops, temporal_refiner=temporal_refiner, return_slots_only=True,
            temporal_gru_layers=temporal_gru_layers)
        self.enc4 = ConvBlock(base_ch * 4, bottom_ch, downsample=True)
        self.slot16 = SlotAttentionBlock(
            bottom_ch, num_slots, slot_iters, slot_heads,
            init_op_gamma=0.0, init_residual_gamma=0.0, use_selector=False,
            shared_slot_ops=shared_slot_ops, temporal_refiner=temporal_refiner, return_slots_only=True,
            temporal_gru_layers=temporal_gru_layers)

        self.dropout = nn.Dropout2d(dropout) if dropout > 0 else None

        self.dec2 = SlotDecoderBlock(bottom_ch, bottom_ch, num_slots, agg=dec_agg)
        self.up2 = UpsampleBlock(bottom_ch, base_ch * 4)
        self.fuse2 = ConvBlock(base_ch * 8, base_ch * 4)

        self.dec1 = SlotDecoderBlock(base_ch * 4, base_ch * 4, num_slots, agg=dec_agg)
        self.up1 = UpsampleBlock(base_ch * 4, base_ch * 2)
        self.fuse1 = ConvBlock(base_ch * 4, base_ch * 2)

        self.dec0 = ConvBlock(base_ch * 2, base_ch * 2)
        self.up0 = UpsampleBlock(base_ch * 2, base_ch)
        self.fuse0 = ConvBlock(base_ch * 2, base_ch)

        self.head = nn.Conv2d(base_ch, t_out, 3, padding=1)

    def forward(self, x):
        if x.dim() == 5:
            x = x[:, :, 0]

        e1 = self.enc1(x)
        e2 = self.enc2(e1)
        e3 = self.enc3(e2)
        slots32 = self.slot32.forward_slots(e3, x)
        e4 = self.enc4(e3)
        slots16 = self.slot16.forward_slots(e4, x)

        d2 = self.dec2(e4, slots16)
        if self.dropout is not None:
            d2 = self.dropout(d2)
        d2 = self.up2(d2)
        d2 = self.fuse2(torch.cat([d2, e3], dim=1))

        d1 = self.dec1(d2, slots32)
        if self.dropout is not None:
            d1 = self.dropout(d1)
        d1 = self.up1(d1)
        d1 = self.fuse1(torch.cat([d1, e2], dim=1))

        d0 = self.dec0(d1)
        if self.dropout is not None:
            d0 = self.dropout(d0)
        d0 = self.up0(d0)
        d0 = self.fuse0(torch.cat([d0, e1], dim=1))

        return self.head(d0)

class DecSlotUNet_B_NoSlot32(nn.Module):
    def __init__(self, t_in=10, t_out=10, base_ch=64, bottom_ch=None,
                 num_slots=10, slot_iters=3, slot_heads=4,
                 init_op_gamma=0.0, init_residual_gamma=0.5, dropout=0.0,
                 shared_slot_ops=False):
        super().__init__()
        if bottom_ch is None:
            bottom_ch = base_ch * 8
        assert bottom_ch == base_ch * 8
        self.t_out = t_out

        self.enc1 = ConvBlock(t_in, base_ch)
        self.enc2 = ConvBlock(base_ch, base_ch * 2, downsample=True)
        self.enc3 = ConvBlock(base_ch * 2, base_ch * 4, downsample=True)
        self.enc4 = ConvBlock(base_ch * 4, bottom_ch, downsample=True)
        self.slot16 = SlotAttentionBlock(
            bottom_ch, num_slots, slot_iters, slot_heads,
            init_op_gamma=0.0, init_residual_gamma=0.0, use_selector=False,
            shared_slot_ops=shared_slot_ops, return_slots_only=True)

        self.dropout = nn.Dropout2d(dropout) if dropout > 0 else None

        self.dec2 = SlotDecoderBlock(bottom_ch, bottom_ch, num_slots)
        self.up2 = UpsampleBlock(bottom_ch, base_ch * 4)
        self.fuse2 = ConvBlock(base_ch * 8, base_ch * 4)

        self.dec1 = ConvBlock(base_ch * 4, base_ch * 4)
        self.up1 = UpsampleBlock(base_ch * 4, base_ch * 2)
        self.fuse1 = ConvBlock(base_ch * 4, base_ch * 2)

        self.dec0 = ConvBlock(base_ch * 2, base_ch * 2)
        self.up0 = UpsampleBlock(base_ch * 2, base_ch)
        self.fuse0 = ConvBlock(base_ch * 2, base_ch)

        self.head = nn.Conv2d(base_ch, t_out, 3, padding=1)

    def forward(self, x):
        if x.dim() == 5:
            x = x[:, :, 0]

        e1 = self.enc1(x)
        e2 = self.enc2(e1)
        e3 = self.enc3(e2)
        e4 = self.enc4(e3)
        slots16 = self.slot16.forward_slots(e4, x)

        d2 = self.dec2(e4, slots16)
        if self.dropout is not None:
            d2 = self.dropout(d2)
        d2 = self.up2(d2)
        d2 = self.fuse2(torch.cat([d2, e3], dim=1))

        d1 = self.dec1(d2)
        if self.dropout is not None:
            d1 = self.dropout(d1)
        d1 = self.up1(d1)
        d1 = self.fuse1(torch.cat([d1, e2], dim=1))

        d0 = self.dec0(d1)
        if self.dropout is not None:
            d0 = self.dropout(d0)
        d0 = self.up0(d0)
        d0 = self.fuse0(torch.cat([d0, e1], dim=1))

        return self.head(d0)

class DecSlotUNet_B_NoSlot(nn.Module):
    def __init__(self, t_in=10, t_out=10, base_ch=64, bottom_ch=None, dropout=0.0, **_kwargs):
        super().__init__()
        if bottom_ch is None:
            bottom_ch = base_ch * 8
        assert bottom_ch == base_ch * 8
        self.t_out = t_out

        self.enc1 = ConvBlock(t_in, base_ch)
        self.enc2 = ConvBlock(base_ch, base_ch * 2, downsample=True)
        self.enc3 = ConvBlock(base_ch * 2, base_ch * 4, downsample=True)
        self.enc4 = ConvBlock(base_ch * 4, bottom_ch, downsample=True)

        self.dropout = nn.Dropout2d(dropout) if dropout > 0 else None

        self.up2 = UpsampleBlock(bottom_ch, base_ch * 4)
        self.fuse2 = ConvBlock(base_ch * 8, base_ch * 4)

        self.up1 = UpsampleBlock(base_ch * 4, base_ch * 2)
        self.fuse1 = ConvBlock(base_ch * 4, base_ch * 2)

        self.dec0 = ConvBlock(base_ch * 2, base_ch * 2)
        self.up0 = UpsampleBlock(base_ch * 2, base_ch)
        self.fuse0 = ConvBlock(base_ch * 2, base_ch)

        self.head = nn.Conv2d(base_ch, t_out, 3, padding=1)

    def forward(self, x):
        if x.dim() == 5:
            x = x[:, :, 0]

        e1 = self.enc1(x)
        e2 = self.enc2(e1)
        e3 = self.enc3(e2)
        e4 = self.enc4(e3)

        d2 = e4
        if self.dropout is not None:
            d2 = self.dropout(d2)
        d2 = self.up2(d2)
        d2 = self.fuse2(torch.cat([d2, e3], dim=1))

        d1 = d2
        if self.dropout is not None:
            d1 = self.dropout(d1)
        d1 = self.up1(d1)
        d1 = self.fuse1(torch.cat([d1, e2], dim=1))

        d0 = self.dec0(d1)
        if self.dropout is not None:
            d0 = self.dropout(d0)
        d0 = self.up0(d0)
        d0 = self.fuse0(torch.cat([d0, e1], dim=1))

        return self.head(d0)

class DecSlotUNet_B_NoDecAgg(nn.Module):
    def __init__(self, t_in=10, t_out=10, base_ch=64, bottom_ch=None,
                 num_slots=10, slot_iters=3, slot_heads=4,
                 init_op_gamma=0.0, init_residual_gamma=0.5, dropout=0.0,
                 temporal_refiner=False):
        super().__init__()
        if bottom_ch is None:
            bottom_ch = base_ch * 8
        assert bottom_ch == base_ch * 8
        self.t_out = t_out

        self.enc1 = ConvBlock(t_in, base_ch)
        self.enc2 = ConvBlock(base_ch, base_ch * 2, downsample=True)
        self.enc3 = ConvBlock(base_ch * 2, base_ch * 4, downsample=True)
        self.slot32 = SlotAttentionBlock(
            base_ch * 4, num_slots, slot_iters, slot_heads,
            init_op_gamma=0.0, init_residual_gamma=0.0, use_selector=False,
            temporal_refiner=temporal_refiner, return_slots_only=True)
        self.enc4 = ConvBlock(base_ch * 4, bottom_ch, downsample=True)
        self.slot16 = SlotAttentionBlock(
            bottom_ch, num_slots, slot_iters, slot_heads,
            init_op_gamma=0.0, init_residual_gamma=0.0, use_selector=False,
            temporal_refiner=temporal_refiner, return_slots_only=True)

        self.dropout = nn.Dropout2d(dropout) if dropout > 0 else None

        self.up2 = UpsampleBlock(bottom_ch, base_ch * 4)
        self.fuse2 = ConvBlock(base_ch * 8, base_ch * 4)

        self.up1 = UpsampleBlock(base_ch * 4, base_ch * 2)
        self.fuse1 = ConvBlock(base_ch * 4, base_ch * 2)

        self.dec0 = ConvBlock(base_ch * 2, base_ch * 2)
        self.up0 = UpsampleBlock(base_ch * 2, base_ch)
        self.fuse0 = ConvBlock(base_ch * 2, base_ch)

        self.head = nn.Conv2d(base_ch, t_out, 3, padding=1)

    def forward(self, x):
        if x.dim() == 5:
            x = x[:, :, 0]

        e1 = self.enc1(x)
        e2 = self.enc2(e1)
        e3 = self.enc3(e2)
        _slots32 = self.slot32.forward_slots(e3, x)
        e4 = self.enc4(e3)
        _slots16 = self.slot16.forward_slots(e4, x)

        d2 = e4
        if self.dropout is not None:
            d2 = self.dropout(d2)
        d2 = self.up2(d2)
        d2 = self.fuse2(torch.cat([d2, e3], dim=1))

        d1 = d2
        if self.dropout is not None:
            d1 = self.dropout(d1)
        d1 = self.up1(d1)
        d1 = self.fuse1(torch.cat([d1, e2], dim=1))

        d0 = self.dec0(d1)
        if self.dropout is not None:
            d0 = self.dropout(d0)
        d0 = self.up0(d0)
        d0 = self.fuse0(torch.cat([d0, e1], dim=1))

        return self.head(d0)

class DecSlotUNet_B_DeepDecAgg(nn.Module):
    def __init__(self, t_in=10, t_out=10, base_ch=64, bottom_ch=None,
                 num_slots=10, slot_iters=3, slot_heads=4,
                 init_op_gamma=0.0, init_residual_gamma=0.5, dropout=0.0,
                 shared_slot_ops=False):
        super().__init__()
        if bottom_ch is None:
            bottom_ch = base_ch * 8
        assert bottom_ch == base_ch * 8
        self.t_out = t_out

        self.enc1 = ConvBlock(t_in, base_ch)
        self.enc2 = ConvBlock(base_ch, base_ch * 2, downsample=True)
        self.enc3 = ConvBlock(base_ch * 2, base_ch * 4, downsample=True)
        self.slot32 = SlotAttentionBlock(
            base_ch * 4, num_slots, slot_iters, slot_heads,
            init_op_gamma=0.0, init_residual_gamma=0.0, use_selector=False,
            shared_slot_ops=shared_slot_ops, return_slots_only=True)
        self.enc4 = ConvBlock(base_ch * 4, bottom_ch, downsample=True)
        self.slot16 = SlotAttentionBlock(
            bottom_ch, num_slots, slot_iters, slot_heads,
            init_op_gamma=0.0, init_residual_gamma=0.0, use_selector=False,
            shared_slot_ops=shared_slot_ops, return_slots_only=True)

        self.dropout = nn.Dropout2d(dropout) if dropout > 0 else None

        self.dec2 = SlotDecoderBlock(bottom_ch, bottom_ch, num_slots)
        self.up2 = UpsampleBlock(bottom_ch, base_ch * 4)
        self.fuse2 = ConvBlock(base_ch * 8, base_ch * 4)

        self.dec1 = SlotDecoderBlock(base_ch * 4, base_ch * 4, num_slots)
        self.up1 = UpsampleBlock(base_ch * 4, base_ch * 2)
        self.fuse1 = ConvBlock(base_ch * 4, base_ch * 2)

        self.dec0 = SlotDecoderBlock(base_ch * 2, base_ch * 4, num_slots)
        self.up0 = UpsampleBlock(base_ch * 2, base_ch)
        self.fuse0 = ConvBlock(base_ch * 2, base_ch)

        self.dec_head = SlotDecoderBlock(base_ch, base_ch * 4, num_slots)

        self.head = nn.Conv2d(base_ch, t_out, 3, padding=1)

    def forward(self, x):
        if x.dim() == 5:
            x = x[:, :, 0]

        e1 = self.enc1(x)
        e2 = self.enc2(e1)
        e3 = self.enc3(e2)
        slots32 = self.slot32.forward_slots(e3, x)
        e4 = self.enc4(e3)
        slots16 = self.slot16.forward_slots(e4, x)

        d2 = self.dec2(e4, slots16)
        if self.dropout is not None:
            d2 = self.dropout(d2)
        d2 = self.up2(d2)
        d2 = self.fuse2(torch.cat([d2, e3], dim=1))

        d1 = self.dec1(d2, slots32)
        if self.dropout is not None:
            d1 = self.dropout(d1)
        d1 = self.up1(d1)
        d1 = self.fuse1(torch.cat([d1, e2], dim=1))

        d0 = self.dec0(d1, slots32)
        if self.dropout is not None:
            d0 = self.dropout(d0)
        d0 = self.up0(d0)
        d0 = self.fuse0(torch.cat([d0, e1], dim=1))

        d0 = self.dec_head(d0, slots32)
        if self.dropout is not None:
            d0 = self.dropout(d0)

        return self.head(d0)

class DecSlotUNet_B_Slot16DeepDecAgg(nn.Module):
    def __init__(self, t_in=10, t_out=10, base_ch=64, bottom_ch=None,
                 num_slots=10, slot_iters=3, slot_heads=4,
                 init_op_gamma=0.0, init_residual_gamma=0.5, dropout=0.0,
                 shared_slot_ops=False):
        super().__init__()
        if bottom_ch is None:
            bottom_ch = base_ch * 8
        assert bottom_ch == base_ch * 8
        self.t_out = t_out

        self.enc1 = ConvBlock(t_in, base_ch)
        self.enc2 = ConvBlock(base_ch, base_ch * 2, downsample=True)
        self.enc3 = ConvBlock(base_ch * 2, base_ch * 4, downsample=True)
        self.enc4 = ConvBlock(base_ch * 4, bottom_ch, downsample=True)
        self.slot16 = SlotAttentionBlock(
            bottom_ch, num_slots, slot_iters, slot_heads,
            init_op_gamma=0.0, init_residual_gamma=0.0, use_selector=False,
            shared_slot_ops=shared_slot_ops, return_slots_only=True)

        self.dropout = nn.Dropout2d(dropout) if dropout > 0 else None

        self.dec2 = SlotDecoderBlock(bottom_ch, bottom_ch, num_slots)
        self.up2 = UpsampleBlock(bottom_ch, base_ch * 4)
        self.fuse2 = ConvBlock(base_ch * 8, base_ch * 4)

        self.dec1 = SlotDecoderBlock(base_ch * 4, bottom_ch, num_slots)
        self.up1 = UpsampleBlock(base_ch * 4, base_ch * 2)
        self.fuse1 = ConvBlock(base_ch * 4, base_ch * 2)

        self.dec0 = SlotDecoderBlock(base_ch * 2, bottom_ch, num_slots)
        self.up0 = UpsampleBlock(base_ch * 2, base_ch)
        self.fuse0 = ConvBlock(base_ch * 2, base_ch)

        self.dec_head = SlotDecoderBlock(base_ch, bottom_ch, num_slots)

        self.head = nn.Conv2d(base_ch, t_out, 3, padding=1)

    def forward(self, x):
        if x.dim() == 5:
            x = x[:, :, 0]

        e1 = self.enc1(x)
        e2 = self.enc2(e1)
        e3 = self.enc3(e2)
        e4 = self.enc4(e3)
        slots16 = self.slot16.forward_slots(e4, x)

        d2 = self.dec2(e4, slots16)
        if self.dropout is not None:
            d2 = self.dropout(d2)
        d2 = self.up2(d2)
        d2 = self.fuse2(torch.cat([d2, e3], dim=1))

        d1 = self.dec1(d2, slots16)
        if self.dropout is not None:
            d1 = self.dropout(d1)
        d1 = self.up1(d1)
        d1 = self.fuse1(torch.cat([d1, e2], dim=1))

        d0 = self.dec0(d1, slots16)
        if self.dropout is not None:
            d0 = self.dropout(d0)
        d0 = self.up0(d0)
        d0 = self.fuse0(torch.cat([d0, e1], dim=1))

        d0 = self.dec_head(d0, slots16)
        if self.dropout is not None:
            d0 = self.dropout(d0)

        return self.head(d0)

class DecSlotUNet_B_DecAgg64(nn.Module):
    def __init__(self, t_in=10, t_out=10, base_ch=64, bottom_ch=None,
                 num_slots=10, slot_iters=3, slot_heads=4,
                 init_op_gamma=0.0, init_residual_gamma=0.5, dropout=0.0,
                 shared_slot_ops=False):
        super().__init__()
        if bottom_ch is None:
            bottom_ch = base_ch * 8
        assert bottom_ch == base_ch * 8
        self.t_out = t_out

        self.enc1 = ConvBlock(t_in, base_ch)
        self.enc2 = ConvBlock(base_ch, base_ch * 2, downsample=True)
        self.enc3 = ConvBlock(base_ch * 2, base_ch * 4, downsample=True)
        self.slot32 = SlotAttentionBlock(
            base_ch * 4, num_slots, slot_iters, slot_heads,
            init_op_gamma=0.0, init_residual_gamma=0.0, use_selector=False,
            shared_slot_ops=shared_slot_ops, return_slots_only=True)
        self.enc4 = ConvBlock(base_ch * 4, bottom_ch, downsample=True)
        self.slot16 = SlotAttentionBlock(
            bottom_ch, num_slots, slot_iters, slot_heads,
            init_op_gamma=0.0, init_residual_gamma=0.0, use_selector=False,
            shared_slot_ops=shared_slot_ops, return_slots_only=True)

        self.dropout = nn.Dropout2d(dropout) if dropout > 0 else None

        self.dec2 = SlotDecoderBlock(bottom_ch, bottom_ch, num_slots)
        self.up2 = UpsampleBlock(bottom_ch, base_ch * 4)
        self.fuse2 = ConvBlock(base_ch * 8, base_ch * 4)

        self.dec1 = SlotDecoderBlock(base_ch * 4, base_ch * 4, num_slots)
        self.up1 = UpsampleBlock(base_ch * 4, base_ch * 2)
        self.fuse1 = ConvBlock(base_ch * 4, base_ch * 2)

        self.dec0 = SlotDecoderBlock(base_ch * 2, base_ch * 4, num_slots)
        self.up0 = UpsampleBlock(base_ch * 2, base_ch)
        self.fuse0 = ConvBlock(base_ch * 2, base_ch)

        self.head = nn.Conv2d(base_ch, t_out, 3, padding=1)

    def forward(self, x):
        if x.dim() == 5:
            x = x[:, :, 0]

        e1 = self.enc1(x)
        e2 = self.enc2(e1)
        e3 = self.enc3(e2)
        slots32 = self.slot32.forward_slots(e3, x)
        e4 = self.enc4(e3)
        slots16 = self.slot16.forward_slots(e4, x)

        d2 = self.dec2(e4, slots16)
        if self.dropout is not None:
            d2 = self.dropout(d2)
        d2 = self.up2(d2)
        d2 = self.fuse2(torch.cat([d2, e3], dim=1))

        d1 = self.dec1(d2, slots32)
        if self.dropout is not None:
            d1 = self.dropout(d1)
        d1 = self.up1(d1)
        d1 = self.fuse1(torch.cat([d1, e2], dim=1))

        d0 = self.dec0(d1, slots32)
        if self.dropout is not None:
            d0 = self.dropout(d0)
        d0 = self.up0(d0)
        d0 = self.fuse0(torch.cat([d0, e1], dim=1))

        return self.head(d0)

class DecSlotUNet_B_EncAgg(nn.Module):
    """w/o decoder aggregation, done properly: slots are injected at the
    encoder side (SlotAttentionBlock.forward: base + op_gamma * aggregated),
    decoder is the plain U-Net decoder. Slot parameters receive gradients,
    unlike DecSlotUNet_B_NoDecAgg where the slot branch is dead code."""

    def __init__(self, t_in=10, t_out=10, base_ch=64, bottom_ch=None,
                 num_slots=10, slot_iters=3, slot_heads=4,
                 init_op_gamma=0.0, init_residual_gamma=0.5, dropout=0.0,
                 shared_slot_ops=False):
        super().__init__()
        if bottom_ch is None:
            bottom_ch = base_ch * 8
        assert bottom_ch == base_ch * 8
        self.t_out = t_out

        self.enc1 = ConvBlock(t_in, base_ch)
        self.enc2 = ConvBlock(base_ch, base_ch * 2, downsample=True)
        self.enc3 = ConvBlock(base_ch * 2, base_ch * 4, downsample=True)
        self.slot32 = SlotAttentionBlock(
            base_ch * 4, num_slots, slot_iters, slot_heads,
            init_op_gamma=init_op_gamma, init_residual_gamma=init_residual_gamma,
            use_selector=True, shared_slot_ops=shared_slot_ops)
        self.enc4 = ConvBlock(base_ch * 4, bottom_ch, downsample=True)
        self.slot16 = SlotAttentionBlock(
            bottom_ch, num_slots, slot_iters, slot_heads,
            init_op_gamma=init_op_gamma, init_residual_gamma=init_residual_gamma,
            use_selector=True, shared_slot_ops=shared_slot_ops)

        self.dropout = nn.Dropout2d(dropout) if dropout > 0 else None

        self.up2 = UpsampleBlock(bottom_ch, base_ch * 4)
        self.fuse2 = ConvBlock(base_ch * 8, base_ch * 4)

        self.up1 = UpsampleBlock(base_ch * 4, base_ch * 2)
        self.fuse1 = ConvBlock(base_ch * 4, base_ch * 2)

        self.dec0 = ConvBlock(base_ch * 2, base_ch * 2)
        self.up0 = UpsampleBlock(base_ch * 2, base_ch)
        self.fuse0 = ConvBlock(base_ch * 2, base_ch)

        self.head = nn.Conv2d(base_ch, t_out, 3, padding=1)

    def forward(self, x):
        if x.dim() == 5:
            x = x[:, :, 0]

        e1 = self.enc1(x)
        e2 = self.enc2(e1)
        e3 = self.enc3(e2)
        e3 = self.slot32(e3, x)
        e4 = self.enc4(e3)
        e4 = self.slot16(e4, x)

        d2 = e4
        if self.dropout is not None:
            d2 = self.dropout(d2)
        d2 = self.up2(d2)
        d2 = self.fuse2(torch.cat([d2, e3], dim=1))

        d1 = d2
        if self.dropout is not None:
            d1 = self.dropout(d1)
        d1 = self.up1(d1)
        d1 = self.fuse1(torch.cat([d1, e2], dim=1))

        d0 = self.dec0(d1)
        if self.dropout is not None:
            d0 = self.dropout(d0)
        d0 = self.up0(d0)
        d0 = self.fuse0(torch.cat([d0, e1], dim=1))

        return self.head(d0)
