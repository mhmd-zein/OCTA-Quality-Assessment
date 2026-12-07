# Put your data here

`predict.py` and `train.py` read your OCTA scans from this folder. Organise them exactly like this:

```
dataset/
├── images/
│   ├── <scan_id>/            one folder per OCTA scan (one eye, one acquisition)
│   │   ├── Superficial.png   superficial capillary plexus en-face image
│   │   ├── Deep.png          deep capillary plexus en-face image
│   │   └── Retina.png        full-retina en-face image
│   ├── <scan_id>/
│   │   ├── Superficial.png
│   │   ├── Deep.png
│   │   └── Retina.png
│   └── ...
└── labels.csv                needed for metrics (predict.py) and for training (train.py)
```

Example:

```
dataset/images/P001_OD_3x3/Superficial.png
dataset/images/P001_OD_3x3/Deep.png
dataset/images/P001_OD_3x3/Retina.png
dataset/images/P001_OS_6x6/Superficial.png
...
```

## Rules for the images

- **One folder per scan.** The folder name is the scan ID used in the outputs and in `labels.csv`.
- **Exactly 3 images per scan folder**: the superficial, deep and full-retina en-face OCTA images exported by your device. Folders with a different number of images are skipped and listed in `results/skipped_scans.csv`.
- **Formats**: `.png`, `.jpg`, `.jpeg`, `.tif` or `.tiff` (upper or lower case). Export the en-face images as they are, without cropping, annotations or overlays. Any size works: images are resized to 512 × 512 and converted to grayscale.
- **No other image files** in the scan folders (thumbnails, reports, screenshots), because every image in the folder is used.
- **Do not use patient names or birth dates in folder names.** Use pseudonymised IDs: the IDs appear in the output files that you may send back.

## labels.csv (optional)

If you have quality grades, add `dataset/labels.csv` to get metrics. Columns:

| column | required | values |
|---|---|---|
| `scan_id` | yes | the scan folder name, exactly |
| `label` | yes | `Poor`, `Sufficient` or `Good` (or `1` = poor, `0` = not poor) |
| `center` | no | your center name, for per-center metrics |
| `device` | no | OCTA device, for per-device metrics |

The model predicts **poor vs not poor**: `Sufficient` and `Good` both count as **not poor**.

Example (`labels_template.csv` in this folder):

```
scan_id,label,center,device
P001_OD_3x3,Good,CenterA,PLEX Elite 9000
P001_OS_6x6,Poor,CenterA,PLEX Elite 9000
P002_OD_3x3,Sufficient,CenterA,Cirrus 5000
```

Scans without a row in `labels.csv` are still predicted but are not used for the metrics.

## Run

From the repository root:

```
python predict.py
```

This uses `dataset/images` and, if present, `dataset/labels.csv`, and writes to `results/`:

- `predictions.csv`: one row per scan, with the predicted class and P(poor)
- `metrics.csv`: balanced accuracy, MCC, AUROC, sensitivity and specificity with 95% CIs (only with labels)
- `skipped_scans.csv`: scans that could not be predicted, and why
- `run_info.json`: settings and versions used

Without a GPU, add `--device cpu` (slower but gives the same results).

## What to send back

Please send `results/metrics.csv` and `results/run_info.json`. Only send `results/predictions.csv` if your scan IDs are pseudonymised.
