import os
import argparse
import random
import time

import numpy as np
import torch
import torch.nn as nn

from models.dec_slot_attention import DecSlotUNet_B
from data.sevir_loader import create_sevir20_train_val_test_dataloaders
from eval import evaluate

THRESHOLDS = [16 / 255, 74 / 255, 133 / 255, 160 / 255, 181 / 255]
METRIC = 'perframe6'  # selection metric: 6-threshold per-frame macro CSI (paper protocol)

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

class WeightedReconLoss(nn.Module):
    pass

    def __init__(self, mse_w=1.0, mae_w=1.0, late_frame_weight=1.5):
        super().__init__()
        self.mse_w, self.mae_w = mse_w, mae_w
        self.late_frame_weight = late_frame_weight

    def forward(self, pred, target):
        if pred.dim() == 5:
            pred = pred[:, :, 0] if pred.size(2) == 1 else pred.mean(dim=2)
        if target.dim() == 5:
            target = target[:, :, 0] if target.size(2) == 1 else target.mean(dim=2)

        w = torch.zeros_like(target)
        w = torch.where(target < THRESHOLDS[0], 1.0, w)
        w = torch.where((target >= THRESHOLDS[0]) & (target < THRESHOLDS[1]), 2.0, w)
        w = torch.where((target >= THRESHOLDS[1]) & (target < THRESHOLDS[2]), 5.0, w)
        w = torch.where((target >= THRESHOLDS[2]) & (target < THRESHOLDS[3]), 10.0, w)
        w = torch.where((target >= THRESHOLDS[3]) & (target < THRESHOLDS[4]), 20.0, w)
        w = torch.where(target >= THRESHOLDS[4], 50.0, w)

        b, t = target.shape[0], target.shape[1]
        fw = torch.linspace(1.0, self.late_frame_weight, t,
                            device=target.device).view(1, t, 1, 1)
        cw = w * fw
        mse = ((pred - target) ** 2 * cw).mean()
        mae = (torch.abs(pred - target) * cw).mean()
        return self.mse_w * mse + self.mae_w * mae

@torch.no_grad()
def macro_csi(model, loader, device):
    csi, _, _ = evaluate(model, loader, device)
    return float(csi.mean())

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data_dir', default=None, help='SEVIR 20km dataset root')
    ap.add_argument('--save_dir', default='./checkpoints')
    ap.add_argument('--epochs', type=int, default=50)
    ap.add_argument('--batch_size', type=int, default=4)
    ap.add_argument('--lr', type=float, default=1e-3)
    ap.add_argument('--weight_decay', type=float, default=1e-4)
    ap.add_argument('--seed', type=int, default=2026)
    ap.add_argument('--dec_agg', choices=['sigmoid', 'mean', 'readout', 'last'], default='sigmoid',
                    help='slot aggregation in decoder: sigmoid gating (full model) or fixed equal-weight mean (ablation)')
    ap.add_argument('--resume', default=None, help='path to last.pt to resume from')
    ap.add_argument('--shared_slot_ops', action='store_true',
                    help='share one depthwise-separable mapping across all history frames '
                         '(ablation: default is per-frame independent parameters)')
    ap.add_argument('--enc_slot_inject', action='store_true',
                    help='w/o decoder aggregation done properly: inject slots at the encoder '
                         'side (DecSlotUNet_B_EncAgg), plain U-Net decoder')
    ap.add_argument('--noslot', action='store_true',
                    help='backbone: DecSlotUNet_B_NoSlot (plain U-Net, no slot branch)')
    ap.add_argument('--nodecagg', action='store_true',
                    help='w/o aggregation: DecSlotUNet_B_NoDecAgg (slots computed but not used)')
    args = ap.parse_args()

    set_seed(args.seed)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    os.makedirs(args.save_dir, exist_ok=True)

    train_loader, val_loader, _ = create_sevir20_train_val_test_dataloaders(
        train_years=[2017, 2018], test_year=2019,
        batch_train=args.batch_size, batch_val=8, batch_test=8,
        num_workers=4, base_dir=args.data_dir)

    if args.noslot:
        from models.dec_slot_attention import DecSlotUNet_B_NoSlot
        model = DecSlotUNet_B_NoSlot(t_in=10, t_out=10, base_ch=64, bottom_ch=512).to(device)
    elif args.nodecagg:
        from models.dec_slot_attention import DecSlotUNet_B_NoDecAgg
        model = DecSlotUNet_B_NoDecAgg(t_in=10, t_out=10, base_ch=64, bottom_ch=512).to(device)
    elif args.enc_slot_inject:
        from models.dec_slot_attention import DecSlotUNet_B_EncAgg
        model = DecSlotUNet_B_EncAgg(t_in=10, t_out=10, base_ch=64, bottom_ch=512,
                                     shared_slot_ops=args.shared_slot_ops).to(device)
    else:
        model = DecSlotUNet_B(t_in=10, t_out=10, base_ch=64, bottom_ch=512,
                              dec_agg=args.dec_agg,
                              shared_slot_ops=args.shared_slot_ops).to(device)
    criterion = WeightedReconLoss().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    print(f'config: dec_agg={args.dec_agg} shared_slot_ops={args.shared_slot_ops} '
          f'enc_slot_inject={args.enc_slot_inject} nodecagg={args.nodecagg} '
          f'lr={args.lr} batch={args.batch_size} '
          f'epochs={args.epochs} wd={args.weight_decay} seed={args.seed}', flush=True)

    start_ep = 1
    best = 0.0
    if args.resume and os.path.exists(args.resume):
        ckpt = torch.load(args.resume, map_location=device)
        model.load_state_dict(ckpt['model_state_dict'])
        opt.load_state_dict(ckpt['optimizer_state_dict'])
        random.setstate(ckpt['rng_py'])
        np.random.set_state(ckpt['rng_np'])
        torch.set_rng_state(ckpt['rng_torch'].cpu())
        torch.cuda.set_rng_state_all([s.cpu() for s in ckpt['rng_cuda']])
        start_ep = ckpt['ep'] + 1
        best = ckpt['best']
        if ckpt.get('metric') != METRIC:
            best = 0.0
            print(f'metric changed to {METRIC}, resetting best', flush=True)
        print(f'resumed from {args.resume}: ep={ckpt["ep"]} best={best:.4f}', flush=True)

    for ep in range(start_ep, args.epochs + 1):
        model.train()
        t0 = time.time()
        tl = 0.0
        nb = 0
        for x, y in train_loader:
            x = x.to(device, non_blocking=True).float()
            y = y.to(device, non_blocking=True).float()
            loss = criterion(model(x), y)
            opt.zero_grad()
            loss.backward()
            opt.step()
            tl += loss.item()
            nb += 1
        csi = macro_csi(model, val_loader, device)
        msg = f'ep{ep} train_loss {tl / max(nb, 1):.4f} val_macro_csi {csi:.4f} ({time.time() - t0:.0f}s)'
        print(msg, flush=True)
        if csi > best:
            best = csi
            torch.save({'model_state_dict': model.state_dict(), 'ep': ep, 'val_macro_csi': csi,
                        'metric': METRIC},
                       os.path.join(args.save_dir, 'best.pt'))
        torch.save({'model_state_dict': model.state_dict(),
                    'optimizer_state_dict': opt.state_dict(),
                    'ep': ep, 'best': best, 'metric': METRIC,
                    'rng_py': random.getstate(), 'rng_np': np.random.get_state(),
                    'rng_torch': torch.get_rng_state(),
                    'rng_cuda': torch.cuda.get_rng_state_all()},
                   os.path.join(args.save_dir, 'last.pt'))
    print(f'done. best val macro CSI {best:.4f}')

if __name__ == '__main__':
    main()
