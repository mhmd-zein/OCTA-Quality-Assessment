# AROMA 2 OCTA image-quality classifier

[![Hugging Face](https://img.shields.io/badge/🤗_Hugging_Face-aroma2--octa--quality-blue)](https://huggingface.co/ZeinMoe/aroma2-octa-quality)
[![Code: CC BY 4.0](https://img.shields.io/badge/Code-CC_BY_4.0-darkgreen.svg)](https://creativecommons.org/licenses/by/4.0/)
[![Weights: CC BY-NC 4.0](https://img.shields.io/badge/Weights-CC_BY--NC_4.0-lightgrey.svg)](https://creativecommons.org/licenses/by-nc/4.0/)

Classifies **OCT angiography (OCTA) scans as poor quality or not poor**. The model
is a 5-model ensemble fine-tuned from the [MIRAGE-Base](https://github.com/j-morano/MIRAGE)
retinal foundation model on AROMA 2, a multicenter, multidevice OCTA data set.

- **Input:** one OCTA scan = 3 en-face images (superficial plexus, deep plexus, full retina)
- **Output:** probability of *poor* quality and the predicted class
- **Classes:** `1 = poor`, `0 = not poor` (graded *Good* or *Sufficient*)

This repository lets you:

1. **predict and evaluate** on your own data with the released model (`predict.py`)
2. **fine-tune** the model on your own data (`train.py`)

> [!IMPORTANT]
> Research use only. This is not a medical device.

## Results

The released model on a held-out test set of 170 scans (57 poor), with 95%
bootstrap confidence intervals:

| Metric | Value |
|---|---|
| Balanced accuracy | **0.802** [0.738, 0.864] |
| MCC | **0.576** [0.454, 0.701] |
| AUROC | **0.853** [0.793, 0.908] |
| Sensitivity (poor) | 0.825 |
| Specificity | 0.779 |

The model does not separate poor from not-poor **Topcon Triton** scans (it
predicts every Triton test scan as poor). See the
[model card](https://huggingface.co/ZeinMoe/aroma2-octa-quality) for per-cohort
results and limitations.

## Installation

Linux, Python 3.10. A CUDA GPU is needed for training; prediction also runs on CPU.

```bash
git clone [ADD GITHUB LINK]
cd <repository folder>
python3.10 -m venv venv
. venv/bin/activate
pip install -r requirements.txt
```

`requirements.txt` installs the CUDA 11.8 build of PyTorch 2.5.1. For another
CUDA version or the CPU build, install `torch==2.5.1` and `torchvision==0.20.1`
from [pytorch.org](https://pytorch.org) first.

### Weights

```bash
# fine-tuned AROMA 2 models (5 x 330 MB)
pip install huggingface_hub
hf download ZeinMoe/aroma2-octa-quality --local-dir __weights/AROMA2_release
(cd __weights/AROMA2_release && sha256sum -c SHA256SUMS)     # all 5 must say OK

# pretrained MIRAGE-Base (400 MB): defines the architecture, needed by both scripts
wget -P __weights https://github.com/j-morano/MIRAGE/releases/download/weights/MIRAGE-Base.pth
```

```
__weights/
├── MIRAGE-Base.pth
└── AROMA2_release/
    ├── fold_1.pth … fold_5.pth
    ├── model_config.json
    └── SHA256SUMS
```

## Your data

One folder per scan with its 3 en-face images, and a `labels.csv`, which is
optional for prediction and required for training:

```
dataset/
├── images/
│   └── <scan_id>/
│       ├── Superficial.png
│       ├── Deep.png
│       └── Retina.png
└── labels.csv          scan_id,label[,center][,device]
```

Labels are `Poor`, `Sufficient` or `Good` (or `1` / `0`). The full rules (exactly
3 images per folder, formats, pseudonymised folder names) are in
[dataset/README.md](dataset/README.md), with a template in
[dataset/labels_template.csv](dataset/labels_template.csv).

## 1. Predict and evaluate

```bash
python predict.py                 # GPU if available
python predict.py --device cpu    # without a GPU
```

This runs the released model on `dataset/images` and, if `dataset/labels.csv`
exists, computes the metrics. Outputs in `results/`:

| File | Content |
|---|---|
| `predictions.csv` | One row per scan: predicted class, ensemble P(poor), per-fold P(poor), your label if given |
| `metrics.csv` | Only with labels, overall and per `center` / `device`: balanced accuracy, MCC, AUROC, sensitivity and specificity with 95% bootstrap CIs, plus accuracy, weighted F1, Cohen's κ and the confusion matrix |
| `skipped_scans.csv` | Scans that could not be predicted, and why |
| `run_info.json` | Settings, weight files and software versions used |

How a scan is classified:
1. Each of the 3 images is resized to 512 × 512 and normalised.
2. Each image goes through each of the 5 models.
3. For each model, the class probabilities are combined by taking the **maximum** over the 3 images.
4. The 5 models are **averaged**.
5. The predicted class is the **argmax**. Don't threshold P(poor) at 0.5: with max fusion the two scores don't sum to 1.

Other options: `--images_dir`, `--labels_csv`, `--out_dir`, `--weights_dir`
(to use a model trained with `train.py`), `--group_col`. See `python predict.py -h`.

**External validation:** please send back `results/metrics.csv` and
`results/run_info.json`, and tell us your OCTA device and scan size. Send
`predictions.csv` only if your scan IDs are pseudonymised.

## 2. Fine-tune on your data

```bash
# start from MIRAGE-Base (how the released model was trained)
python train.py --out_dir __weights/my_model

# or adapt the released AROMA 2 model to your data
python train.py --out_dir __weights/my_model --init_from __weights/AROMA2_release

# then predict / evaluate with your model
python predict.py --weights_dir __weights/my_model --images_dir ... --labels_csv ...
```

`train.py` reads `dataset/images` and `dataset/labels.csv` and:

1. **Holds out a test set:** 15% of scans by default, stratified by label and center. Use `--test_csv` to give your own list of `scan_id`s, or `--test_size 0` for no test set.
2. **Trains 5 models by 5-fold cross-validation** on the other scans. All images of a scan stay in the same fold. Each model keeps the epoch with the best validation balanced accuracy.
3. **Writes the models** to `--out_dir`: `fold_1.pth … fold_5.pth` and `model_config.json`, ready for `predict.py`, plus `splits.csv`, `cv_summary.csv` and training curves in `logs/`.
4. **Evaluates the 5-model ensemble on the test set:** `test_metrics.csv` and `test_predictions.csv`.

Training recipe:
- **Model:** full fine-tuning, 512 × 512 input.
- **Optimiser:** AdamW, lr 1e-5, weight decay 0.01, 10 warm-up epochs then cosine decay.
- **Regularisation and augmentation:** label smoothing 0.1; random flip, intensity and affine augmentation.
- **Layer fusion and early stopping:** max fusion; stop after 40 epochs without improvement.

Main options: `--k_folds`, `--fusion`, `--epochs`, `--patience`,
`--batch_size`, `--seed`, `--strat_col`. See `python train.py -h`.

## About the released model

**Data.** AROMA 2 consists of 5 cohorts from 4 centers in France and 4 OCTA devices:

| Cohort | Device |
|---|---|
| AROMA (Dijon) | Zeiss PLEX Elite 9000 |
| EYE-MI (Dijon) | Zeiss Cirrus 5000 |
| Croix-Rousse (Lyon) | Zeiss PLEX Elite 9000 |
| Tours | Topcon Triton |
| Honoré-Cave | Heidelberg Spectralis |

The images and labels are not distributed (patient data).

**Labels.**
- **Local grading:** each center graded its scans as Good, Sufficient or Poor, binarised as Poor vs not poor.
- **Central regrading:** the 134 Croix-Rousse and Honoré-Cave scans were regraded by two central graders.
  - Where the two graders agreed (103 scans), their label replaced the local one.
  - Where they disagreed (31 scans), a first model trained without those scans pseudo-labelled them. A scan was kept only if the ensemble confidence was at least 0.75 (27 scans). Disagreement scans in the test set were excluded.
- **Final split:** 988 scans for 5-fold cross-validation, and a fixed held-out test set of 170 scans.

## License

- **Code:** [CC BY 4.0](LICENSE), like the MIRAGE code it is based on.
- **Model weights:** [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/),
  non-commercial use only, following the MIRAGE-Base weights.

## Citation

If you use this code or model, please cite the AROMA 2 paper [ADD CITATION WHEN AVAILABLE]
and MIRAGE ([CITATION.bib](CITATION.bib)):

```bibtex
@Article{morano2025mirage,
    author={Morano, Jos{\'e} and Fazekas, Botond and S{\"u}kei, Emese and Fecso, Ronald
        and Emre, Taha and Gumpinger, Markus and Faustmann, Georg and Oghbaie, Marzieh
        and Schmidt-Erfurth, Ursula and Bogunovi{\'{c}}, Hrvoje},
    title={Multimodal foundation model and benchmark for comprehensive retinal OCT image analysis},
    journal={npj Digital Medicine},
    year={2025},
    volume={8},
    number={1},
    pages={576},
    doi={10.1038/s41746-025-01852-3}
}
```

## Acknowledgements

The model code in `mirage/`, `mutils/`, `mirage_wrapper.py` and `fm_cls_config.py`
comes from the official MIRAGE repository, <https://github.com/j-morano/MIRAGE>
(Morano et al., Medical University of Vienna). See that repository for MIRAGE
pretraining, its benchmark and other tasks.
