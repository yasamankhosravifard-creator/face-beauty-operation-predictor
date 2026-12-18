#!/usr/bin/env python3
"""Stage 1: train a conditional residual mapper using only fresh paired raw W+.
Run directly in PyCharm. No decoder, images, predictor, or test split are loaded.
"""
import csv
import json
import random
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

REPO = Path('/home/system3/yasi/psp project/psp modified/pixel2style2pixel-master')
CACHE_DIR = REPO / 'training/training_mapper/12 different ops/fresh_paired_wplus_2256_v1'
OUTPUT_DIR = REPO / 'training/training_mapper/12 different ops/mapper_stage1_latent_only'
SEED = 42
BATCH_SIZE = 32
EPOCHS = 150
PATIENCE = 18
LR = 1e-4
WEIGHT_DECAY = 1e-4
LAMBDA_DELTA = 0.001  # penalizes the predicted delta in normalized W+ units
HIDDEN_DIM = 256
OP_EMB_DIM = 128
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
OP_NAMES = ['rejuvenation', 'forehead botox', 'smile line botox',
            'jaw reshaping', 'cheek filler', 'blepharoplasty',
            'rhinoplasty', 'face lift', 'chin filler', 'face slimming',
            'lip filler', 'under eye filler']


def load_cache(split):
    path = CACHE_DIR / f'paired_wplus_{split}.pt'
    if not path.is_file():
        raise FileNotFoundError(path)
    d = torch.load(path, map_location='cpu', weights_only=False)  # trusted local cache only
    a, b, y = (d[k].detach().float().cpu() for k in ('w_before', 'w_after', 'labels'))
    if a.ndim != 3 or a.shape[1:] != (18, 512) or b.shape != a.shape or y.shape != (len(a), 12):
        raise ValueError(f'{split}: unexpected cache shapes: {a.shape}, {b.shape}, {y.shape}')
    if not all(torch.isfinite(t).all() for t in (a, b, y)):
        raise ValueError(f'{split}: nonfinite values')
    if not torch.all((y == 0) | (y == 1)):
        raise ValueError(f'{split}: labels not binary')
    ids = np.asarray(d['dataset_indices'], dtype=np.int64)
    if len(ids) != len(a) or len(np.unique(ids)) != len(ids):
        raise ValueError(f'{split}: invalid dataset indices')
    return a, b, y, ids


class ConditionalResidualMapper(nn.Module):
    """Per-style residual model with global face context and explicit label conditioning."""
    def __init__(self, hidden=HIDDEN_DIM, op_emb=OP_EMB_DIM):
        super().__init__()
        self.operation_net = nn.Sequential(nn.Linear(12, op_emb), nn.GELU(),
                                           nn.Linear(op_emb, op_emb), nn.GELU())
        self.style_embed = nn.Embedding(18, 32)
        self.context_net = nn.Sequential(nn.Linear(512, 128), nn.GELU())
        self.net = nn.Sequential(nn.Linear(512 + 32 + 128 + op_emb, hidden),
                                 nn.GELU(), nn.Linear(hidden, hidden), nn.GELU(),
                                 nn.Linear(hidden, 512))
        # Identity initial state, without preventing gradients from reaching operation_net.
        nn.init.normal_(self.net[-1].weight, std=1e-4)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, w_normalized, operations):
        batch = w_normalized.size(0)
        op = self.operation_net(operations).unsqueeze(1).expand(-1, 18, -1)
        positions = self.style_embed(torch.arange(18, device=w_normalized.device))
        positions = positions.unsqueeze(0).expand(batch, -1, -1)
        context = self.context_net(w_normalized.mean(dim=1)).unsqueeze(1).expand(-1, 18, -1)
        delta = self.net(torch.cat([w_normalized, positions, context, op], dim=-1))
        return delta


def mean_mse(pred, target):
    return float((pred - target).square().mean().item())


@torch.no_grad()
def evaluate(model, loader, mean, scale):
    model.eval()
    total, loss_sum, reg_sum = 0, 0.0, 0.0
    preds, targets, before, ops = [], [], [], []
    for xb, xa, y in loader:
        xb, xa, y = xb.to(DEVICE), xa.to(DEVICE), y.to(DEVICE)
        delta_norm = model((xb - mean) / scale, y)
        pred = xb + delta_norm * scale
        n = len(xb)
        loss_sum += float((pred - xa).square().mean().item()) * n
        reg_sum += float(delta_norm.square().mean().item()) * n
        total += n
        preds.append(pred.cpu())
        targets.append(xa.cpu())
        before.append(xb.cpu())
        ops.append(y.cpu())
    return (loss_sum / total, reg_sum / total,
            torch.cat(preds), torch.cat(targets), torch.cat(before), torch.cat(ops))


def main():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    train_b, train_a, train_y, train_ids = load_cache('train')
    val_b, val_a, val_y, val_ids = load_cache('val')
    if set(train_ids).intersection(set(val_ids)):
        raise ValueError('Train and validation indices overlap')
    print('Device:', DEVICE, '| train:', len(train_b), '| val:', len(val_b))
    print('Test cache is NEVER opened by this script.')
    # Normalization computed exclusively from the training before latents.
    mean = train_b.mean(dim=(0, 1), keepdim=True).to(DEVICE)
    scale = train_b.std(dim=(0, 1), keepdim=True).clamp_min(0.05).to(DEVICE)
    train_loader = DataLoader(TensorDataset(train_b, train_a, train_y),
                              batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(TensorDataset(val_b, val_a, val_y),
                            batch_size=BATCH_SIZE, shuffle=False)
    model = ConditionalResidualMapper().to(DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=6)
    best = float('inf')
    bad_epochs = 0
    history = []
    ckpt_path = OUTPUT_DIR / 'best_mapper.pt'
    for epoch in range(1, EPOCHS + 1):
        model.train()
        running, count = 0.0, 0
        for xb, xa, y in train_loader:
            xb, xa, y = xb.to(DEVICE), xa.to(DEVICE), y.to(DEVICE)
            delta_norm = model((xb - mean) / scale, y)
            pred = xb + delta_norm * scale
            loss = (pred - xa).square().mean() + LAMBDA_DELTA * delta_norm.square().mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            running += loss.item() * len(xb)
            count += len(xb)
        val_mse, val_reg, *_ = evaluate(model, val_loader, mean, scale)
        scheduler.step(val_mse)
        history.append({'epoch': epoch, 'train_objective': running / count,
                        'val_latent_mse': val_mse, 'val_normalized_delta_sq': val_reg,
                        'lr': optimizer.param_groups[0]['lr']})
        print(f'Epoch {epoch:03d} | train objective {running/count:.6f} | '
              f'val latent MSE {val_mse:.6f} | delta² {val_reg:.6f}')
        if val_mse < best - 1e-7:
            best, bad_epochs = val_mse, 0
            torch.save({'model': model.state_dict(), 'mean': mean.cpu(),
                        'scale': scale.cpu(), 'epoch': epoch,
                        'val_mse': val_mse, 'seed': SEED,
                        'model_config': {'hidden': HIDDEN_DIM, 'op_emb': OP_EMB_DIM},
                        'operation_names': OP_NAMES}, ckpt_path)
        else:
            bad_epochs += 1
            if bad_epochs >= PATIENCE:
                print('Early stopping at epoch', epoch)
                break
    with (OUTPUT_DIR / 'training_history.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(history[0]))
        writer.writeheader()
        writer.writerows(history)

    saved = torch.load(ckpt_path, map_location='cpu', weights_only=False)
    model.load_state_dict(saved['model'])
    val_mse, _, pred, target, before, labels = evaluate(model, val_loader, mean, scale)
    identity_mse = mean_mse(before, target)
    global_delta = (train_a - train_b).mean(dim=0, keepdim=True)
    global_mse = mean_mse(before + global_delta, target)

    # Train-only ridge-fitted additive label baseline; no validation fitting.
    design = torch.cat([torch.ones(len(train_y), 1), train_y], dim=1).double()
    deltas = (train_a - train_b).reshape(len(train_b), -1).double()
    ridge = 1.0 * torch.eye(design.shape[1], dtype=torch.float64)
    ridge[0, 0] = 0.0
    coeff = torch.linalg.solve(design.T @ design + ridge, design.T @ deltas)
    val_design = torch.cat([torch.ones(len(val_y), 1), val_y], dim=1).double()
    label_baseline_delta = (val_design @ coeff).float().reshape_as(before)
    label_baseline_mse = mean_mse(before + label_baseline_delta, target)

    # The same face must react to different operation inputs; report magnitude, not success by itself.
    model.eval()
    with torch.no_grad():
        x = (val_b[:min(64, len(val_b))].to(DEVICE) - mean) / scale
        true_y = val_y[:len(x)].to(DEVICE)
        zero_y = torch.zeros_like(true_y)
        actual_delta = model(x, true_y)
        zero_delta = model(x, zero_y)
        sensitivity = float(((actual_delta - zero_delta) * scale).square().mean().sqrt().item())
        single_op_sensitivity = {}
        for i, name in enumerate(OP_NAMES):
            one = torch.zeros_like(true_y)
            one[:, i] = 1
            one_delta = model(x, one)
            single_op_sensitivity[name] = float(((one_delta - model(x, zero_y)) * scale).square().mean().sqrt().item())
        # On validation, shuffled labels should generally harm a genuinely conditional model.
        perm = torch.randperm(len(val_y), generator=torch.Generator().manual_seed(SEED))
        shuffled = val_y[perm]
        shuffled_pred = []
        for start in range(0, len(val_b), BATCH_SIZE):
            xb = val_b[start:start+BATCH_SIZE].to(DEVICE)
            yy = shuffled[start:start+BATCH_SIZE].to(DEVICE)
            shuffled_pred.append((xb + model((xb - mean)/scale, yy)*scale).cpu())
        shuffled_mse = mean_mse(torch.cat(shuffled_pred), val_a)

    summary = {
        'best_epoch': saved['epoch'], 'train_size': len(train_b), 'val_size': len(val_b),
        'test_cache_opened': False, 'best_validation_latent_mse': val_mse,
        'identity_baseline_mse': identity_mse,
        'global_mean_delta_baseline_mse': global_mse,
        'additive_label_baseline_mse': label_baseline_mse,
        'shuffled_label_validation_mse': shuffled_mse,
        'condition_true_vs_zero_rms_in_raw_wplus': sensitivity,
        'per_operation_zero_to_one_rms_in_raw_wplus': single_op_sensitivity,
        'note': 'Nonzero sensitivity does not establish semantic operation-specific changes. '
                'Use validation visuals and later image-based losses before making such claims.'
    }
    (OUTPUT_DIR / 'summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    print('\nRESULTS\n' + json.dumps(summary, indent=2))
    print('Saved checkpoint:', ckpt_path)
    print('Saved history:', OUTPUT_DIR / 'training_history.csv')
    print('Saved summary:', OUTPUT_DIR / 'summary.json')


if __name__ == '__main__':
    main()
