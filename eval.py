import os
import argparse

import numpy as np
import torch

from models.dec_slot_attention import DecSlotUNet_B
from data.sevir_loader import create_sevir20_train_val_test_dataloaders

CSI_THRESHOLDS = [16 / 255, 74 / 255, 133 / 255, 160 / 255, 181 / 255, 219 / 255]
B_THRESHOLDS = CSI_THRESHOLDS[:5]

def _to_frames(t):
    if t.dim() == 5:
        return t[:, :, 0] if t.size(2) == 1 else t.mean(dim=2)
    return t

def compute_bmse_bmae_bins(pred, target):
    """Paper Eqs. (22),(23): per intensity bin, accumulate squared/absolute
    error and pixel counts; each bin's mean error contributes equally."""
    bin_idx = torch.zeros_like(target, dtype=torch.long)
    for i in range(len(B_THRESHOLDS)):
        bin_idx = torch.where(target >= B_THRESHOLDS[i],
                              torch.full_like(bin_idx, i + 1), bin_idx)
    sse = torch.zeros(len(B_THRESHOLDS) + 1)
    sae = torch.zeros(len(B_THRESHOLDS) + 1)
    cnt = torch.zeros(len(B_THRESHOLDS) + 1)
    err2 = (pred - target) ** 2
    err1 = torch.abs(pred - target)
    flat_idx = bin_idx.reshape(-1)
    sse.scatter_add_(0, flat_idx, err2.reshape(-1).cpu())
    sae.scatter_add_(0, flat_idx, err1.reshape(-1).cpu())
    cnt.scatter_add_(0, flat_idx, torch.ones_like(flat_idx, dtype=torch.float32))
    return sse, sae, cnt

def load_model(ckpt_path, device, dec_agg='sigmoid', shared_slot_ops=False,
               enc_slot_inject=False):
    if enc_slot_inject:
        from models.dec_slot_attention import DecSlotUNet_B_EncAgg
        model = DecSlotUNet_B_EncAgg(t_in=10, t_out=10, base_ch=64,
                                     bottom_ch=512, shared_slot_ops=shared_slot_ops).to(device)
    else:
        model = DecSlotUNet_B(t_in=10, t_out=10, base_ch=64, bottom_ch=512,
                              dec_agg=dec_agg, shared_slot_ops=shared_slot_ops).to(device)
    ck = torch.load(ckpt_path, map_location=device, weights_only=False)
    missing, unexpected = model.load_state_dict(ck.get('model_state_dict', ck.get('model', ck)),
                                                strict=False)
    # legacy checkpoints carry unused op_gamma/residual_gamma on slots-only blocks
    assert not missing and all('gamma' in k for k in unexpected), (missing, unexpected)
    model.eval()
    return model

@torch.no_grad()
def evaluate(model, loader, device):
    """Per-frame macro CSI (paper protocol): accumulate TP/FN/FP per output
    frame, compute per-frame CSI, average over frames, report per threshold."""
    n_frames = None
    h = ms = fa = None
    sse = sae = cnt = None
    for x, y in loader:
        x = x.to(device).float()
        y = y.to(device).float()
        pred = _to_frames(model(x))
        gt = _to_frames(y)
        if h is None:
            n_frames = gt.size(1)
            h = np.zeros((n_frames, len(CSI_THRESHOLDS)))
            ms = np.zeros_like(h)
            fa = np.zeros_like(h)
        for t in range(gt.size(1)):
            for j, thr in enumerate(CSI_THRESHOLDS):
                g = gt[:, t] >= thr
                p = pred[:, t] >= thr
                h[t, j] += (g & p).sum().item()
                ms[t, j] += (g & ~p).sum().item()
                fa[t, j] += (~g & p).sum().item()
        b_sse, b_sae, b_cnt = compute_bmse_bmae_bins(pred, gt)
        if sse is None:
            sse, sae, cnt = b_sse, b_sae, b_cnt
        else:
            sse += b_sse; sae += b_sae; cnt += b_cnt
    csi = (h / np.maximum(h + ms + fa, 1)).mean(axis=0)
    n_bins = len(B_THRESHOLDS) + 1
    bin_mse = sse / np.maximum(cnt, 1)
    bin_mae = sae / np.maximum(cnt, 1)
    brmse = np.sqrt(bin_mse.sum() / n_bins) * 255
    bmae = bin_mae.sum() / n_bins * 255
    return csi, brmse, bmae

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--data_dir', default=None)
    ap.add_argument('--batch_size', type=int, default=8)
    ap.add_argument('--dec_agg', choices=['sigmoid', 'mean', 'readout', 'last'], default='sigmoid')
    ap.add_argument('--shared_slot_ops', action='store_true')
    ap.add_argument('--enc_slot_inject', action='store_true')
    args = ap.parse_args()

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    _, _, test_loader = create_sevir20_train_val_test_dataloaders(
        train_years=[2017, 2018], test_year=2019,
        batch_train=8, batch_val=8, batch_test=args.batch_size,
        num_workers=4, base_dir=args.data_dir)

    model = load_model(args.ckpt, device, dec_agg=args.dec_agg,
                       shared_slot_ops=args.shared_slot_ops,
                       enc_slot_inject=args.enc_slot_inject)
    csi, brmse, bmae = evaluate(model, test_loader, device)
    print('H-ASlotUNet (SEVIR test, per-frame macro)')
    print('CSI 16/74/133/160/181/219:',
          ' '.join(f'{v:.4f}' for v in csi), f'| avg {csi.mean():.4f}')
    print(f'bRMSE {brmse:.2f} | bMAE {bmae:.2f}')

if __name__ == '__main__':
    main()
