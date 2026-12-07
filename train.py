"""
Fine-tune the AROMA2 OCTA image-quality classifier (poor vs not poor) on your
own data, with the same recipe as the released model.

Data: the same layout as predict.py (see dataset/README.md)

    dataset/images/<scan_id>/{Superficial,Deep,Retina}.png
    dataset/labels.csv        scan_id,label[,center][,device]   (label required)

What it does:
    1. optional held-out test set (--test_csv list of scan_ids, or a stratified
       --test_size fraction; --test_size 0 = no test set)
    2. k-fold cross-validation on the remaining scans, split at scan level
       (all images of a scan in the same fold), stratified by label (and by
       --strat_col, default "center" if present); one model per fold
    3. writes the k models in the format predict.py reads:
           <out_dir>/fold_1.pth ... fold_k.pth, model_config.json
    4. if there is a test set: evaluates the k-model ensemble on it
           <out_dir>/test_predictions.csv, test_metrics.csv

Starting point:
    default         MIRAGE-Base (how the released AROMA2 model was trained)
    --init_from DIR start fold k from DIR/fold_k.pth, e.g. the released
                    AROMA2 weights, to adapt the AROMA2 model to your data

Usage (needs a CUDA GPU):
    python train.py --out_dir __weights/my_model
    python train.py --out_dir __weights/my_model --init_from __weights/AROMA2_release
    python predict.py --weights_dir __weights/my_model --images_dir ... --labels_csv ...
"""
import argparse
import datetime
import json
import sys
import time
from copy import deepcopy
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.model_selection import StratifiedGroupKFold, StratifiedShuffleSplit
from timm.loss import LabelSmoothingCrossEntropy
from torch.utils.data import DataLoader, Dataset, Subset

from fm_cls_config import fm_config_factory
from mutils.classification import EarlyStopping, evaluate, train_1_epoch
from mutils.misc import fix_seeds
from predict import (LayerImageDataset, build_transform, collect_scans,
                     load_fold_weights, load_labels, metrics_row, predict_fold)

NUM_CLASSES = 2
INPUT_SIZE  = 512
EXTENSIONS  = ['.png', '.jpg', '.jpeg', '.tif', '.tiff']


def get_args():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--images_dir', default='dataset/images')
    p.add_argument('--labels_csv', default='dataset/labels.csv')
    p.add_argument('--out_dir', default='__weights/my_model',
                   help='Where fold_k.pth, model_config.json and logs are written.')
    p.add_argument('--mirage_weights', default='__weights/MIRAGE-Base.pth')
    p.add_argument('--init_from', default='',
                   help='Folder with fold_k.pth to start from (e.g. '
                        '__weights/AROMA2_release). Default: MIRAGE-Base.')
    p.add_argument('--test_csv', default='',
                   help='CSV whose scan_id column lists the test scans.')
    p.add_argument('--test_size', type=float, default=0.15,
                   help='Fraction of scans held out for testing if --test_csv '
                        'is not given (0 = no test set).')
    p.add_argument('--strat_col', default='auto',
                   help='labels.csv column to stratify splits by, besides the '
                        'label ("auto" = center if present; "none" = label only).')
    p.add_argument('--k_folds', type=int, default=5)
    p.add_argument('--fusion', default='max', choices=['max', 'mean'],
                   help='How the 3 layer predictions of a scan are combined.')
    p.add_argument('--epochs', type=int, default=1000,
                   help='Maximum epochs (also the length of the cosine schedule).')
    p.add_argument('--patience', type=int, default=40,
                   help='Early stopping: epochs without validation improvement.')
    p.add_argument('--early_start_from', type=int, default=20,
                   help='Early stopping is not counted before this epoch.')
    p.add_argument('--batch_size', type=int, default=None,
                   help='Default: chosen from the data size (8 to 64).')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--num_workers', type=int, default=8)
    p.add_argument('--allow_incomplete', action='store_true',
                   help='Also use scans that do not have exactly 3 images.')
    p.add_argument('--n_bootstrap', type=int, default=2000)
    return p.parse_args()


class TrainDataset(Dataset):
    """One sample per layer image: (image, label, scan_id)."""
    def __init__(self, samples, transform):
        self.samples, self.transform = samples, transform

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label, sid = self.samples[idx]
        return self.transform(Image.open(path).convert('L')), label, sid


def model_namespace(args):
    """Settings read by fm_cls_config / mutils (same values as the AROMA2 run).
    lr (1e-5) and weight decay (0.01) are set by fm_cls_config."""
    return argparse.Namespace(
        weights=args.mirage_weights, data_set='AROMA_2', num_classes=NUM_CLASSES,
        pool='global', input_size=INPUT_SIZE, linear_probing=False,
        affine=True, fill=None, accum_iter=1,
        warmup_epochs=10, min_lr=1e-8, epochs=args.epochs,
        smoothing=0.1, fusion_strategy=args.fusion,
        batch_size=args.batch_size, num_workers=args.num_workers,
    )


def make_model_config(args, n_train_val, n_test):
    return {
        'name': 'AROMA2 OCTA image-quality classifier (fine-tuned with train.py)',
        'version': 'custom',
        'task': 'Binary scan-level OCTA image-quality classification: poor vs not poor',
        'backbone': {'architecture': 'MIRAGE-Base', 'config_key': 'mirage-base',
                     'pretrained_weights': 'MIRAGE-Base.pth', 'pool': 'global',
                     'patch_size': 32, 'modalities': 'slo'},
        'classes': {'num_classes': NUM_CLASSES,
                    'index_to_name': {'0': 'not_poor', '1': 'poor'},
                    'label_map': {'Good': 0, 'Sufficient': 0, 'Poor': 1}},
        'input': {'layers': ['Superficial', 'Deep', 'Retina'], 'images_per_scan': 3,
                  'extensions': EXTENSIONS, 'extension_matching': 'case-insensitive',
                  'color_mode': 'grayscale (PIL convert(\'L\'))'},
        'preprocessing': {'input_size': INPUT_SIZE,
                          'steps': ['Resize 512 bilinear', 'Grayscale',
                                    'ToTensor', 'float32', 'MinMaxNormChannel',
                                    'NaiveNormChannel', 'MinMaxNormChannel']},
        'inference': {
            'per_image_output': 'softmax over 2 classes',
            'layer_fusion': {'method': args.fusion},
            'ensemble': {'method': 'mean',
                         'weights': [f'fold_{k}.pth' for k in range(1, args.k_folds + 1)]},
            'decision': {'method': 'argmax'},
        },
        'checkpoint_format': {'key': 'model'},
        'training_summary': {
            'date': datetime.date.today().isoformat(),
            'images_dir': str(args.images_dir), 'labels_csv': str(args.labels_csv),
            'init_from': args.init_from or 'MIRAGE-Base',
            'train_val_scans': n_train_val, 'test_scans': n_test,
            'k_folds': args.k_folds, 'seed': args.seed,
            'max_epochs': args.epochs, 'patience': args.patience,
        },
    }


def main():
    args = get_args()
    if not torch.cuda.is_available():
        sys.exit('[ERROR] training needs a CUDA GPU.')
    device = torch.device('cuda')
    fix_seeds(args.seed)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # ── Data ─────────────────────────────────────────────────────────────────
    if not Path(args.labels_csv).is_file():
        sys.exit(f'[ERROR] labels_csv not found: {args.labels_csv} (labels are '
                 f'required for training; see dataset/README.md)')
    if not Path(args.mirage_weights).is_file():
        sys.exit(f'[ERROR] MIRAGE-Base pretrained file not found: {args.mirage_weights}')
    cfg_in = {'input': {'extensions': EXTENSIONS, 'images_per_scan': 3},
              'preprocessing': {'input_size': INPUT_SIZE}}
    scans, skipped = collect_scans(args.images_dir, cfg_in, args.allow_incomplete)
    images = dict(scans)
    lab = load_labels(args.labels_csv)
    lab = lab[lab['scan_id'].isin(images)].reset_index(drop=True)
    if skipped:
        print(f'[WARN] {len(skipped)} scan folders skipped (not 3 images), e.g. '
              f'{skipped[:3]}')
    if len(lab) < 2 * args.k_folds:
        sys.exit(f'[ERROR] only {len(lab)} labelled scans with images.')

    strat_col = args.strat_col
    if strat_col == 'auto':
        strat_col = 'center' if 'center' in lab.columns else 'none'
    lab['strat'] = lab['label'].astype(str)
    if strat_col != 'none':
        if strat_col not in lab.columns:
            sys.exit(f'[ERROR] --strat_col {strat_col} not in {args.labels_csv}')
        lab['strat'] = lab[strat_col].fillna('NA').astype(str) + '__' + lab['strat']
    print(f'Labelled scans with images: {len(lab)}  '
          f'(poor {int((lab.label == 1).sum())}, not poor {int((lab.label == 0).sum())}); '
          f'stratified by label{"" if strat_col == "none" else " x " + strat_col}')

    # ── Test split ───────────────────────────────────────────────────────────
    if args.test_csv:
        t = pd.read_csv(args.test_csv, dtype=str)
        col = 'scan_id' if 'scan_id' in t.columns else t.columns[0]
        is_test = lab['scan_id'].isin(set(t[col].str.strip()))
    elif args.test_size > 0:
        counts = lab['strat'].map(lab['strat'].value_counts())
        splittable = lab[counts >= 2]
        sss = StratifiedShuffleSplit(n_splits=1, test_size=args.test_size,
                                     random_state=args.seed)
        _, te = next(sss.split(splittable, splittable['strat']))
        is_test = lab['scan_id'].isin(set(splittable.iloc[te]['scan_id']))
    else:
        is_test = pd.Series(False, index=lab.index)
    test_df, tv_df = lab[is_test].reset_index(drop=True), lab[~is_test].reset_index(drop=True)
    print(f'Test scans: {len(test_df)}   Train+val scans: {len(tv_df)}')

    # ── Folds (scan level) ───────────────────────────────────────────────────
    sgkf = StratifiedGroupKFold(n_splits=args.k_folds, shuffle=True,
                                random_state=args.seed)
    tv_df['fold'] = -1
    for k, (_, va) in enumerate(sgkf.split(tv_df, tv_df['strat'], groups=tv_df['scan_id'])):
        tv_df.loc[va, 'fold'] = k
    split = pd.concat([tv_df.assign(split='train_val'),
                       test_df.assign(split='test', fold=-1)], ignore_index=True)
    split[['scan_id', 'label', 'split', 'fold']].to_csv(out_dir / 'splits.csv', index=False)

    if args.batch_size is None:
        n = len(tv_df) * 3
        args.batch_size = max(8, min(64, 2 ** (int(round(n * 0.25)).bit_length() - 1)))
    print(f'Batch size: {args.batch_size}')

    ns0 = model_namespace(args)
    config0 = fm_config_factory['mirage-base'](deepcopy(ns0))
    t_train = config0.build_transform('train', augment=True)
    t_val   = config0.build_transform('val', augment=False)
    del config0

    def samples(df):
        return [(str(p), int(r.label), r.scan_id)
                for r in df.itertuples() for p in images[r.scan_id]]

    init_files = None
    if args.init_from:
        init_cfg = json.loads((Path(args.init_from) / 'model_config.json').read_text())
        init_files = [Path(args.init_from) / w
                      for w in init_cfg['inference']['ensemble']['weights']]

    # ── Train one model per fold ─────────────────────────────────────────────
    fold_rows = []
    for k in range(args.k_folds):
        print(f'\n{"=" * 60}\n Fold {k + 1}/{args.k_folds}\n{"=" * 60}')
        fix_seeds(args.seed + k)
        log_dir = out_dir / 'logs' / f'fold_{k + 1}'
        log_dir.mkdir(parents=True, exist_ok=True)

        ns = deepcopy(ns0)
        ns.output_dir = str(log_dir)
        config = fm_config_factory['mirage-base'](ns)
        model = config.model
        if init_files:
            f = init_files[k % len(init_files)]
            load_fold_weights(model, f)
            print(f'  initialised from {f}')
        config.set_requires_grad()
        model.to(device)
        optimizer = config.get_optimizer(model)

        tr = DataLoader(TrainDataset(samples(tv_df[tv_df.fold != k]), t_train),
                        batch_size=args.batch_size, shuffle=True,
                        num_workers=args.num_workers, pin_memory=True)
        va = DataLoader(TrainDataset(samples(tv_df[tv_df.fold == k]), t_val),
                        batch_size=args.batch_size, shuffle=False,
                        num_workers=args.num_workers, pin_memory=True)
        print(f'  train scans {int((tv_df.fold != k).sum())}, '
              f'val scans {int((tv_df.fold == k).sum())}')

        criterion = LabelSmoothingCrossEntropy(smoothing=ns.smoothing)
        stopper = EarlyStopping(patience=args.patience, delta=0.001,
                                greater_is_better=True, delta_two=0.001,
                                start_from=args.early_start_from)
        best_state, best_val, best_epoch = None, None, -1
        hist = []
        t0 = time.time()
        for epoch in range(args.epochs):
            try:
                tr_stats = train_1_epoch(model, criterion, tr, optimizer, device,
                                         epoch, args=ns)
            except ValueError as e:
                print(f'Stopping: {e}')
                break
            va_stats = evaluate(model, va, epoch, device, NUM_CLASSES, mode='Valid',
                                args=ns, fusion_strategy=args.fusion)
            hist.append({'epoch': epoch, 'train_loss': tr_stats['loss'],
                         'train_bacc': tr_stats['bacc'],
                         **{f'val_{m}': v for m, v in va_stats.items() if m != 'epoch'}})
            if stopper(va_stats['bacc'], va_stats['loss'], epoch) or best_state is None:
                best_state = {n: t.detach().cpu().clone()
                              for n, t in model.state_dict().items()}
                best_val, best_epoch = va_stats, epoch
                print(f'  best @ epoch {epoch}: val balanced accuracy {va_stats["bacc"]:.4f}')
            if stopper.early_stop:
                print(f'  early stop @ epoch {epoch}')
                break

        torch.save({'model': best_state}, out_dir / f'fold_{k + 1}.pth')
        pd.DataFrame(hist).to_csv(log_dir / 'history.csv', index=False)
        fold_rows.append({'fold': k + 1, 'best_epoch': best_epoch,
                          **{f'val_{m}': v for m, v in best_val.items() if m != 'epoch'}})
        print(f'  saved fold_{k + 1}.pth  '
              f'({datetime.timedelta(seconds=int(time.time() - t0))})')
        del model, optimizer, best_state
        torch.cuda.empty_cache()

    pd.DataFrame(fold_rows).to_csv(out_dir / 'cv_summary.csv', index=False)
    cfg = make_model_config(args, len(tv_df), len(test_df))
    (out_dir / 'model_config.json').write_text(json.dumps(cfg, indent=2))
    print(f'\nWrote {args.k_folds} models + model_config.json to {out_dir}')

    # ── Ensemble on the test set ─────────────────────────────────────────────
    if len(test_df):
        fuse = {'max': np.max, 'mean': np.mean}[args.fusion]
        test_scans = [(s, images[s]) for s in test_df['scan_id']]
        loader = DataLoader(LayerImageDataset(test_scans, build_transform(cfg)),
                            batch_size=16, shuffle=False, num_workers=args.num_workers)
        model = fm_config_factory['mirage-base'](deepcopy(ns0)).model.to(device)
        fold_probs = []
        for k in range(1, args.k_folds + 1):
            load_fold_weights(model, out_dir / f'fold_{k}.pth')
            fold_probs.append(predict_fold(model, loader, device, fuse))
        P = np.stack([np.mean([fp[s] for fp in fold_probs], axis=0)
                      for s in test_df['scan_id']])
        y = test_df['label'].to_numpy()
        pd.DataFrame({'scan_id': test_df['scan_id'], 'label': y,
                      'prob_not_poor': P[:, 0], 'prob_poor': P[:, 1],
                      'pred': P.argmax(1)}).to_csv(out_dir / 'test_predictions.csv',
                                                   index=False)
        m = metrics_row('all', 'all', y, P, args.n_bootstrap)
        pd.DataFrame([m]).to_csv(out_dir / 'test_metrics.csv', index=False)
        print(f'Test ensemble ({len(y)} scans): balanced accuracy '
              f'{m["balanced_accuracy"]:.3f}, MCC {m["mcc"]:.3f}, AUROC {m["auroc"]:.3f}')


if __name__ == '__main__':
    main()
