import torch
import torch.nn as nn
import torch.nn.functional as F

def _gn(ch, max_g=8):
    g = min(max_g, ch)
    while g > 1 and ch % g != 0:
        g -= 1
    return max(g, 1)

class ConvBlock(nn.Module):
    """Paper Fig. 1: Conv-BN-ReLU x2, downsampling by MaxPool (not stride conv)."""
    def __init__(self, in_ch, out_ch, downsample=False):
        super().__init__()
        layers = [
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        ]
        if downsample:
            layers.append(nn.MaxPool2d(2))
        self.conv = nn.Sequential(*layers)

    def forward(self, x):
        return self.conv(x)

class SlotToBaseRefiner(nn.Module):
    def __init__(self, ch, num_slots, num_heads, num_iters, gamma_init=0.1):
        super().__init__()
        assert ch % num_heads == 0, f"ch={ch} must be divisible by num_heads={num_heads}"
        self.ch = ch
        self.num_slots = num_slots
        self.num_iters = num_iters
        self.num_heads = num_heads
        self.dim_head = ch // num_heads
        self.scale = self.dim_head ** -0.5

        self.q_proj = nn.Linear(ch, ch, bias=False)
        self.k_proj = nn.Conv2d(ch, ch, 1, bias=False)
        self.v_proj = nn.Conv2d(ch, ch, 1, bias=False)
        self.gru = nn.GRUCell(ch, ch)
        self.norm = nn.LayerNorm(ch)
        self.mlp = nn.Sequential(
            nn.Linear(ch, ch),
            nn.ReLU(inplace=True),
            nn.Linear(ch, ch, bias=False),
        )
        nn.init.zeros_(self.mlp[-1].weight)
        self.gamma = nn.Parameter(torch.ones(1) * gamma_init)

    def _spatial_update(self, slots, base):
        B, K, C, H, W = slots.shape
        k = (self.k_proj(base)
             .view(B, C, H * W)
             .permute(0, 2, 1)
             .view(B, H * W, self.num_heads, self.dim_head))
        v = (self.v_proj(base)
             .view(B, C, H * W)
             .permute(0, 2, 1)
             .view(B, H * W, self.num_heads, self.dim_head))

        for _ in range(self.num_iters):
            q = self.q_proj(slots.mean(dim=[3, 4])).view(B, K, self.num_heads, self.dim_head)
            attn = torch.einsum('bkhd,bnhd->bhkn', q, k) * self.scale
            attn = F.softmax(attn, dim=2)
            weighted = torch.einsum('bhkn,bnhd->bkhd', attn, v).permute(0, 2, 1, 3)
            attn_sum = attn.sum(dim=-1, keepdim=True)
            update = (weighted / (attn_sum + 1e-8)).permute(0, 2, 1, 3).reshape(B, K, C)
            q_vec = q.permute(0, 2, 1, 3).reshape(B * K, C)
            new_q = self.gru(update.reshape(B * K, C), q_vec).view(B, K, C)
            new_q = new_q + self.mlp(self.norm(new_q))
            slots = slots + self.gamma * (new_q.view(B, K, C, 1, 1) - slots)
        return slots

    def forward(self, slots, base):
        return self._spatial_update(slots, base)

class SlotToBaseTemporalRefiner(SlotToBaseRefiner):
    def __init__(self, ch, num_slots, num_heads, num_iters, gamma_init=0.1, gru_layers=1):
        super().__init__(ch, num_slots, num_heads, num_iters, gamma_init=gamma_init)
        self.temporal_gru = nn.GRU(ch, ch, num_layers=gru_layers, batch_first=True)

    def forward(self, slots, base):
        B, K, C, H, W = slots.shape
        slots = self._spatial_update(slots, base)
        v = slots.view(B * K, C, H * W).mean(dim=2).view(B, K, C)
        v_mix = self.temporal_gru(v)[0]
        v_mix = v_mix.view(B, K, C, 1, 1).expand(-1, -1, -1, H, W)
        return slots + self.gamma * (v_mix - slots)

class SlotAttentionBlock(nn.Module):
    def __init__(self, ch, num_slots, num_iters, num_heads,
                 init_op_gamma=0.0, init_residual_gamma=0.5,
                 use_selector=True, shared_slot_ops=False,
                 temporal_refiner=False, return_slots_only=False,
                 temporal_gru_layers=1):
        super().__init__()
        self.ch = ch
        self.num_slots = num_slots
        self.use_selector = use_selector
        self.shared_slot_ops = shared_slot_ops
        self.return_slots_only = return_slots_only

        if shared_slot_ops:
            self.slot_ops = nn.Sequential(
                nn.Conv2d(ch, ch, 3, padding=1, groups=ch, bias=False),
                nn.GroupNorm(_gn(ch), ch),
                nn.SiLU(inplace=True),
                nn.Conv2d(ch, ch, 1, bias=False),
            )
        else:
            self.slot_ops = nn.ModuleList([
                nn.Sequential(
                    nn.Conv2d(ch, ch, 3, padding=1, groups=ch, bias=False),
                    nn.GroupNorm(_gn(ch), ch),
                    nn.SiLU(inplace=True),
                    nn.Conv2d(ch, ch, 1, bias=False),
                ) for _ in range(num_slots)
            ])

        refiner_cls = SlotToBaseTemporalRefiner if temporal_refiner else SlotToBaseRefiner
        if num_iters > 0:
            if temporal_refiner:
                self.refiner = refiner_cls(ch, num_slots, num_heads, num_iters,
                                           gru_layers=temporal_gru_layers)
            else:
                self.refiner = refiner_cls(ch, num_slots, num_heads, num_iters)
        else:
            self.refiner = None

        if return_slots_only:
            self.selector = None
            self.op_gamma = None
            self.residual_gamma = None
        else:
            if use_selector:
                self.selector = nn.Conv2d(ch, num_slots, 1, bias=False)
                nn.init.zeros_(self.selector.weight)
            else:
                self.selector = None
            self.op_gamma = nn.Parameter(torch.ones(1) * init_op_gamma)
            self.residual_gamma = nn.Parameter(torch.ones(ch, 1, 1) * init_residual_gamma)

    def _make_slots(self, base, raw_temporal):
        B, C, H, W = base.shape
        raw = F.interpolate(raw_temporal, size=(H, W), mode='bilinear', align_corners=False)

        base_exp = base.unsqueeze(1).expand(-1, self.num_slots, -1, -1, -1)
        cond = raw.unsqueeze(2).expand(-1, -1, C, -1, -1)
        if self.shared_slot_ops:
            inputs = (base_exp + cond).view(B * self.num_slots, C, H, W)
            slots = self.slot_ops(inputs).view(B, self.num_slots, C, H, W)
        else:
            slots = torch.stack([
                self.slot_ops[k](base_exp[:, k] + cond[:, k])
                for k in range(self.num_slots)
            ], dim=1)

        if self.refiner is not None:
            slots = self.refiner(slots, base)
        return slots

    def forward_slots(self, base, raw_temporal):
        return self._make_slots(base, raw_temporal)

    def forward(self, base, raw_temporal):
        if self.return_slots_only:
            raise RuntimeError(
                "This SlotAttentionBlock is configured to return slots only. "
                "Use forward_slots() instead of forward()."
            )
        slots = self._make_slots(base, raw_temporal)

        if self.use_selector:
            alpha = torch.sigmoid(self.selector(base))
            aggregated = (alpha.unsqueeze(2) * slots).sum(dim=1)
        else:
            aggregated = slots.mean(dim=1)

        return base + self.op_gamma * aggregated + self.residual_gamma * base

class PlainUpBlock(nn.Module):
    def __init__(self, in_ch, skip_ch, out_ch, gamma_init=1.0):
        super().__init__()
        self.up = nn.Sequential(
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
            nn.GroupNorm(_gn(out_ch), out_ch),
            nn.SiLU(inplace=True),
        )
        self.refine1 = nn.Sequential(
            nn.Conv2d(out_ch + skip_ch, out_ch, 3, padding=1, bias=False),
            nn.GroupNorm(_gn(out_ch), out_ch),
            nn.SiLU(inplace=True),
        )
        self.refine2 = nn.Sequential(
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.GroupNorm(_gn(out_ch), out_ch),
            nn.SiLU(inplace=True),
        )
        self.beta = nn.Parameter(torch.zeros(1))
        self.block_gamma = nn.Parameter(torch.ones(out_ch, 1, 1) * gamma_init)

    def forward(self, x, skip):
        x = self.up(x)
        x = torch.cat([x, skip], dim=1)
        x = self.refine1(x)
        identity = x
        x = identity + self.beta * self.refine2(identity)
        return x * self.block_gamma

class SlotAttentionUNet(nn.Module):
    def __init__(self, t_in=10, t_out=10, base_ch=64, bottom_ch=None,
                 num_slots=10, slot_iters=3, slot_heads=4,
                 init_op_gamma=0.0, init_residual_gamma=0.5, dropout=0.0,
                 use_selector=True):
        super().__init__()
        if bottom_ch is None:
            bottom_ch = base_ch * 8
        assert bottom_ch == base_ch * 8, (
            f"SlotAttentionUNet currently expects bottom_ch == base_ch*8, "
            f"got {bottom_ch} vs {base_ch * 8}."
        )
        self.t_out = t_out

        self.enc1 = ConvBlock(t_in, base_ch)
        self.enc2 = ConvBlock(base_ch, base_ch * 2, downsample=True)
        self.enc3 = ConvBlock(base_ch * 2, base_ch * 4, downsample=True)
        self.slot32 = SlotAttentionBlock(
            base_ch * 4, num_slots, slot_iters, slot_heads,
            init_op_gamma=init_op_gamma, init_residual_gamma=init_residual_gamma,
            use_selector=use_selector)
        self.enc4 = ConvBlock(base_ch * 4, base_ch * 8, downsample=True)
        self.slot16 = SlotAttentionBlock(
            base_ch * 8, num_slots, slot_iters, slot_heads,
            init_op_gamma=init_op_gamma, init_residual_gamma=init_residual_gamma,
            use_selector=use_selector)

        self.dropout = nn.Dropout2d(dropout) if dropout > 0 else None

        self.up2 = PlainUpBlock(bottom_ch, base_ch * 4, base_ch * 4, gamma_init=1.0)
        self.up1 = PlainUpBlock(base_ch * 4, base_ch * 2, base_ch * 2, gamma_init=1.0)
        self.up0 = PlainUpBlock(base_ch * 2, base_ch, base_ch, gamma_init=1.5)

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

        if self.dropout is not None:
            e4 = self.dropout(e4)

        d2 = self.up2(e4, e3)
        d1 = self.up1(d2, e2)
        d0 = self.up0(d1, e1)

        out = self.head(d0)
        return out
