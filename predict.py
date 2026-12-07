"""
AROMA2 OCTA image-quality classifier: predict on new data and (optionally)
compute metrics against your own labels.

Data layout (see dataset/README.md):

    dataset/
      images/
        <scan_id>/            one folder per OCTA scan
          Superficial.png     the 3 en-face slabs of that scan
          Deep.png
          Retina.png
        <scan_id>/
          ...
      labels.csv              optional: scan_id,label[,center][,device]

Run (from the repository root):

    python predict.py
    python predict.py --images_dir dataset/images --labels_csv dataset/labels.csv \
                      --out_dir results --device cpu

Outputs in --out_dir:
    predictions.csv   one row per scan: ensemble P(poor), predicted class,
                      per-fold P(poor), and your label if given
    metrics.csv       only if labels are given: overall + per-group metrics
                      with bootstrap 95% CIs
    skipped_scans.csv scans that could not be predicted, with the reason
    run_info.json     versions and settings used

How a scan is classified (model_config.json):
    each of the 3 layer images -> softmax (2 classes)
    -> per-class MAX over the 3 images (layer fusion), for each fold model
    -> MEAN over the 5 fold models (ensemble)
    -> ARGMAX = predicted class (0 = not poor, 1 = poor)
With max fusion the two class scores do not sum to 1, so P(poor) must not be
thresholded at 0.5; the prediction is the argmax.
"""
import argparse
import datetime
import json
import platform
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torchvision.transforms as tvtr
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from sklearn.metrics import (accuracy_score, average_precision_score,
                             balanced_accuracy_score, cohen_kappa_score,
                             confusion_matrix, f1_score, matthews_corrcoef,
                             roc_auc_score)

from mirage_wrapper import miragecls_factory
from mutils.transforms import MinMaxNormChannel, NaiveNormChannel

ID_COLUMNS    = ('scan_id', 'ID')
LABEL_COLUMNS = ('label', 'Global quality')
AUTO_GROUPS   = ('center', 'device')


# ─────────────────────────────────────────────────────────────────────────────
# Arguments
# ─────────────────────────────────────────────────────────────────────────────
def get_args():
    p = argparse.ArgumentParser(
        description='Predict OCTA image quality (poor vs not poor) with the '
                    'AROMA2 5-fold ensemble.',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument('--images_dir', default='dataset/images',
                   help='Folder with one sub-folder per scan (3 layer images each).')
    p.add_argument('--labels_csv', default='dataset/labels.csv',
                   help='Optional labels CSV (scan_id,label[,center][,device]). '
                        'Ignored if the file does not exist.')
    p.add_argument('--weights_dir', default='__weights/AROMA2_release',
                   help='Folder with fold_1.pth ... fold_5.pth and model_config.json.')
    p.add_argument('--config', default='',
                   help='model_config.json (default: <weights_dir>/model_config.json).')
    p.add_argument('--mirage_weights', default='__weights/MIRAGE-Base.pth',
                   help='Pretrained MIRAGE-Base file (defines the architecture; '
                        'its weights are replaced by the fine-tuned ones).')
    p.add_argument('--out_dir', default='results')
    p.add_argument('--group_col', nargs='*', default=None,
                   help='Label-CSV column(s) for per-group metrics. Default: '
                        'any of "center", "device" present in the CSV.')
    p.add_argument('--device', default='auto', choices=['auto', 'cuda', 'cpu'])
    p.add_argument('--batch_size', type=int, default=16)
    p.add_argument('--num_workers', type=int, default=4)
    p.add_argument('--n_bootstrap', type=int, default=2000,
                   help='Bootstrap resamples for 95%% CIs (0 = no CIs).')
    p.add_argument('--allow_incomplete', action='store_true',
                   help='Also predict scans that do not have exactly the expected '
                        'number of layer images (default: skip them).')
    return p.parse_args()


# ─────────────────────────────────────────────────────────────────────────────
# Data
# ─────────────────────────────────────────────────────────────────────────────
def build_transform(cfg):
    """Exact test-time transform used during training/evaluation."""
    size = int(cfg['preprocessing']['input_size'])
    return tvtr.Compose([
        tvtr.Resize(size=(size, size), interpolation=tvtr.InterpolationMode.BILINEAR),
        tvtr.Grayscale(num_output_channels=1),
        tvtr.ToTensor(),
        tvtr.ConvertImageDtype(torch.float32),
        MinMaxNormChannel(),
        NaiveNormChannel(),
        MinMaxNormChannel(),
    ])


def collect_scans(images_dir, cfg, allow_incomplete):
    """Returns (list of (scan_id, [image paths])), list of skipped dicts)."""
    exts     = {e.lower() for e in cfg['input']['extensions']}
    expected = int(cfg['input']['images_per_scan'])
    scans, skipped = [], []
    for d in sorted(Path(images_dir).iterdir()):
        if not d.is_dir() or d.name.startswith('.'):
            continue
        imgs = sorted(f for f in d.iterdir()
                      if f.is_file() and f.suffix.lower() in exts
                      and not f.name.startswith('.'))
        if not imgs:
            skipped.append({'scan_id': d.name, 'reason': 'no images'})
            continue
        if len(imgs) != expected:
            reason = f'{len(imgs)} images (expected {expected})'
            if not allow_incomplete:
                skipped.append({'scan_id': d.name, 'reason': reason})
                continue
            warnings.warn(f'{d.name}: {reason}; predicted anyway (--allow_incomplete)')
        scans.append((d.name, imgs))
    return scans, skipped


class LayerImageDataset(Dataset):
    """One sample per layer image; returns (tensor, scan_id)."""
    def __init__(self, scans, transform):
        self.samples = [(str(p), sid) for sid, paths in scans for p in paths]
        self.transform = transform

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, sid = self.samples[idx]
        img = Image.open(path).convert('L')
        return self.transform(img), sid


def parse_label(v):
    """Poor -> 1; Good / Sufficient -> 0; also accepts 0/1. Else None."""
    if pd.isna(v):
        return None
    s = str(v).strip().lower()
    if s in ('poor', '1', '1.0'):
        return 1
    if s in ('good', 'sufficient', '0', '0.0', 'not poor', 'not_poor'):
        return 0
    return None


def load_labels(path):
    df = pd.read_csv(path, dtype=str)
    id_col  = next((c for c in ID_COLUMNS if c in df.columns), None)
    lab_col = next((c for c in LABEL_COLUMNS if c in df.columns), None)
    if id_col is None or lab_col is None:
        sys.exit(f'[ERROR] {path} needs a scan id column {ID_COLUMNS} and a '
                 f'label column {LABEL_COLUMNS}; found {list(df.columns)}')
    df = df.rename(columns={id_col: 'scan_id', lab_col: 'label_raw'})
    df['scan_id'] = df['scan_id'].astype(str).str.strip()
    df['label']   = df['label_raw'].map(parse_label)
    bad = df[df['label'].isna()]
    if len(bad):
        print(f'[WARN] {len(bad)} rows with an unrecognised label are ignored '
              f'(allowed: Poor / Good / Sufficient / 0 / 1), e.g. '
              f'{bad["label_raw"].unique()[:5].tolist()}')
    df = df[df['label'].notna()].copy()
    df['label'] = df['label'].astype(int)
    dup = df['scan_id'].duplicated(keep=False)
    if dup.any():
        sys.exit(f'[ERROR] duplicated scan_id in {path}: '
                 f'{df.loc[dup, "scan_id"].unique()[:5].tolist()}')
    return df


# ─────────────────────────────────────────────────────────────────────────────
# Model
# ─────────────────────────────────────────────────────────────────────────────
def build_model(cfg, mirage_weights, device):
    if not Path(mirage_weights).is_file():
        sys.exit(f'[ERROR] MIRAGE-Base pretrained file not found: {mirage_weights}\n'
                 f'        Download MIRAGE-Base.pth (see README) into __weights/.')
    bb = cfg['backbone']
    return miragecls_factory[bb['pool']](
        input_size=int(cfg['preprocessing']['input_size']),
        patch_size=int(bb['patch_size']),
        num_classes=int(cfg['classes']['num_classes']),
        modalities=bb['modalities'],
        weights=str(mirage_weights),
        device=str(device),
    )


def load_fold_weights(model, path):
    try:
        ckpt = torch.load(path, map_location='cpu', weights_only=True)
    except Exception:
        # full training checkpoints also store an argparse Namespace
        ckpt = torch.load(path, map_location='cpu', weights_only=False)
    state = ckpt['model'] if isinstance(ckpt, dict) and 'model' in ckpt else ckpt
    model.load_state_dict(state, strict=True)


@torch.no_grad()
def predict_fold(model, loader, device, fuse):
    """Returns {scan_id: fused class-probability vector} for one fold model."""
    model.eval()
    per_scan = {}
    for images, sids in loader:
        images = images.to(device, non_blocking=True)
        with torch.amp.autocast('cuda', enabled=(device.type == 'cuda')):
            logits = model(images)
        probs = nn.Softmax(dim=1)(logits.float()).cpu().numpy()
        for i, sid in enumerate(sids):
            per_scan.setdefault(sid, []).append(probs[i])
    return {sid: fuse(np.stack(p), axis=0) for sid, p in per_scan.items()}


# ─────────────────────────────────────────────────────────────────────────────
# Metrics
# ─────────────────────────────────────────────────────────────────────────────
def point_metrics(y, probs):
    """Same definitions as the paper / training evaluation."""
    pred = probs.argmax(axis=1)
    m = {
        'n_scans': int(len(y)),
        'n_poor': int((y == 1).sum()),
        'n_not_poor': int((y == 0).sum()),
        'balanced_accuracy': balanced_accuracy_score(y, pred),
        'mcc': matthews_corrcoef(y, pred),
        'accuracy': accuracy_score(y, pred),
        'f1_weighted': f1_score(y, pred, average='weighted', zero_division=0),
    }
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    m['sensitivity_poor'] = tp / (tp + fn) if (tp + fn) else float('nan')
    m['specificity']      = tn / (tn + fp) if (tn + fp) else float('nan')
    m.update({'tp': int(tp), 'fn': int(fn), 'tn': int(tn), 'fp': int(fp)})
    if len(np.unique(y)) == 2:
        onehot = np.eye(2)[y]
        # weighted one-vs-rest AUROC over both class scores (as in the paper)
        m['auroc'] = roc_auc_score(onehot, probs, multi_class='ovr', average='weighted')
        m['ap']    = average_precision_score(onehot, probs, average='weighted')
        m['kappa'] = cohen_kappa_score(y, pred)
    else:
        m['auroc'] = m['ap'] = m['kappa'] = float('nan')
    return m


def bootstrap_ci(y, probs, n_boot, seed=0):
    keys = ('balanced_accuracy', 'mcc', 'auroc', 'sensitivity_poor', 'specificity')
    if n_boot <= 0 or len(np.unique(y)) < 2:
        return {}
    rng = np.random.default_rng(seed)
    vals = {k: [] for k in keys}
    n = len(y)
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        if len(np.unique(y[idx])) < 2:
            continue
        m = point_metrics(y[idx], probs[idx])
        for k in keys:
            vals[k].append(m[k])
    out = {}
    for k in keys:
        v = np.array(vals[k], dtype=float)
        v = v[~np.isnan(v)]
        if len(v):
            out[f'{k}_ci_low'], out[f'{k}_ci_high'] = np.percentile(v, [2.5, 97.5])
    return out


def metrics_row(group, value, y, probs, n_boot):
    row = {'group': group, 'value': value}
    row.update(point_metrics(y, probs))
    row.update(bootstrap_ci(y, probs, n_boot))
    return row


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────
def main():
    args = get_args()
    weights_dir = Path(args.weights_dir)
    cfg_path = Path(args.config) if args.config else weights_dir / 'model_config.json'
    cfg = json.loads(cfg_path.read_text())

    device = torch.device('cuda' if (args.device in ('auto', 'cuda')
                                     and torch.cuda.is_available()) else 'cpu')
    if args.device == 'cuda' and device.type != 'cuda':
        print('[WARN] CUDA requested but not available; using CPU.')
    print(f'Device      : {device}')
    print(f'Config      : {cfg_path}')

    fold_files = [weights_dir / w for w in cfg['inference']['ensemble']['weights']]
    missing = [str(f) for f in fold_files if not f.is_file()]
    if missing:
        sys.exit(f'[ERROR] missing fold weights: {missing}')

    fusion = cfg['inference']['layer_fusion']['method']
    fuse = {'max': np.max, 'mean': np.mean}[fusion]

    # ── Data ─────────────────────────────────────────────────────────────────
    if not Path(args.images_dir).is_dir():
        sys.exit(f'[ERROR] images_dir not found: {args.images_dir}')
    scans, skipped = collect_scans(args.images_dir, cfg, args.allow_incomplete)
    print(f'Images dir  : {args.images_dir}')
    print(f'Scans       : {len(scans)} to predict, {len(skipped)} skipped')
    if not scans:
        sys.exit('[ERROR] no scans to predict.')
    n_images = {sid: len(p) for sid, p in scans}

    loader = DataLoader(LayerImageDataset(scans, build_transform(cfg)),
                        batch_size=args.batch_size, shuffle=False,
                        num_workers=args.num_workers,
                        pin_memory=(device.type == 'cuda'))

    # ── Ensemble inference ───────────────────────────────────────────────────
    print('Building model ...')
    model = build_model(cfg, args.mirage_weights, device)
    model.to(device)
    fold_probs = []                       # list over folds of {sid: probs}
    for k, f in enumerate(fold_files, start=1):
        load_fold_weights(model, f)
        fold_probs.append(predict_fold(model, loader, device, fuse))
        print(f'  fold {k}/{len(fold_files)} done ({f.name})')
    del model
    if device.type == 'cuda':
        torch.cuda.empty_cache()

    sids = [sid for sid, _ in scans]
    ens = {sid: np.mean([fp[sid] for fp in fold_probs], axis=0) for sid in sids}

    names = cfg['classes']['index_to_name']
    rows = []
    for sid in sids:
        p = ens[sid]
        pred = int(np.argmax(p))
        row = {'scan_id': sid, 'n_images': n_images[sid],
               'prob_not_poor': float(p[0]), 'prob_poor': float(p[1]),
               'pred': pred, 'pred_name': names[str(pred)]}
        for k, fp in enumerate(fold_probs, start=1):
            row[f'prob_poor_fold{k}'] = float(fp[sid][1])
        rows.append(row)
    pred_df = pd.DataFrame(rows)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # ── Labels + metrics (optional) ──────────────────────────────────────────
    labels_path = Path(args.labels_csv) if args.labels_csv else None
    if labels_path and labels_path.is_file():
        lab = load_labels(labels_path)
        extra = [c for c in lab.columns if c not in ('scan_id', 'label', 'label_raw')]
        pred_df = pred_df.merge(lab[['scan_id', 'label'] + extra], on='scan_id', how='left')
        pred_df['correct'] = np.where(pred_df['label'].notna(),
                                      (pred_df['pred'] == pred_df['label']).astype(float),
                                      np.nan)
        no_image = sorted(set(lab['scan_id']) - set(sids)
                          - {s['scan_id'] for s in skipped})
        for sid in no_image:
            skipped.append({'scan_id': sid, 'reason': 'in labels_csv but no image folder'})
        no_label = int(pred_df['label'].isna().sum())

        ev = pred_df[pred_df['label'].notna()].copy()
        ev['label'] = ev['label'].astype(int)
        print(f'Labels      : {labels_path}  ({len(ev)} scans with label and images; '
              f'{no_label} predicted scans without label; '
              f'{len(no_image)} labelled scans without images)')

        groups = args.group_col
        if groups is None:
            groups = [c for c in AUTO_GROUPS if c in ev.columns]
        for g in groups:
            if g not in ev.columns:
                sys.exit(f'[ERROR] --group_col {g} not in {labels_path}')

        y_all = ev['label'].to_numpy()
        P_all = ev[['prob_not_poor', 'prob_poor']].to_numpy()
        mrows = [metrics_row('all', 'all', y_all, P_all, args.n_bootstrap)]
        for g in groups:
            for val, sub in ev.groupby(ev[g].fillna('NA')):
                mrows.append(metrics_row(g, val, sub['label'].to_numpy(),
                                         sub[['prob_not_poor', 'prob_poor']].to_numpy(),
                                         args.n_bootstrap))
        met = pd.DataFrame(mrows)
        met.to_csv(out_dir / 'metrics.csv', index=False)

        print('\n' + '=' * 60)
        print(' RESULTS (poor vs not poor)')
        print('=' * 60)
        show = ['group', 'value', 'n_scans', 'n_poor', 'balanced_accuracy',
                'mcc', 'auroc', 'sensitivity_poor', 'specificity']
        with pd.option_context('display.width', 200, 'display.max_columns', 20,
                               'display.float_format', '{:.3f}'.format):
            print(met[show].to_string(index=False))
        m0 = mrows[0]
        if 'balanced_accuracy_ci_low' in m0:
            print(f"\nOverall 95% CI: BA [{m0['balanced_accuracy_ci_low']:.3f}, "
                  f"{m0['balanced_accuracy_ci_high']:.3f}]  MCC [{m0['mcc_ci_low']:.3f}, "
                  f"{m0['mcc_ci_high']:.3f}]  AUROC [{m0['auroc_ci_low']:.3f}, "
                  f"{m0['auroc_ci_high']:.3f}]")
    else:
        print('Labels      : none (predictions only)')

    pred_df.to_csv(out_dir / 'predictions.csv', index=False)
    pd.DataFrame(skipped, columns=['scan_id', 'reason']).to_csv(
        out_dir / 'skipped_scans.csv', index=False)

    info = {
        'date': datetime.datetime.now().isoformat(timespec='seconds'),
        'model': cfg.get('name'), 'model_version': cfg.get('version'),
        'weights': [f.name for f in fold_files], 'fusion': fusion,
        'ensemble': cfg['inference']['ensemble']['method'],
        'decision': cfg['inference']['decision']['method'],
        'images_dir': str(args.images_dir),
        'labels_csv': str(labels_path) if labels_path and labels_path.is_file() else None,
        'n_predicted': len(sids), 'n_skipped': len(skipped),
        'device': str(device), 'python': platform.python_version(),
        'torch': torch.__version__,
    }
    (out_dir / 'run_info.json').write_text(json.dumps(info, indent=2))
    print(f'\nWrote {out_dir}/predictions.csv'
          + (f', {out_dir}/metrics.csv' if (out_dir / "metrics.csv").exists()
             and labels_path and labels_path.is_file() else '')
          + f', {out_dir}/skipped_scans.csv, {out_dir}/run_info.json')


if __name__ == '__main__':
    main()
