# breast-cancer-detection-

Breast cancer is a very dangerous cancer which effects mainly women and young men which can cause havoc in their lives. Histopathological images are very good at detecting the breast cancer from the microscopic view but it takes significant time and effort in order to detect the cancer. So, this why CNN is used to detect the cancer in the patients.

This repository fine-tunes EfficientNet-B5 on the eight tumour subtypes of the
[BreaKHis](https://www.kaggle.com/datasets/ambarish/breakhis) histopathology dataset
(adenosis, fibroadenoma, phyllodes tumor, tubular adenoma, ductal carcinoma, lobular
carcinoma, mucinous carcinoma, papillary carcinoma).

## Layout

| Path | What it is |
| --- | --- |
| `B5_net.ipynb` | The notebook to run, built for Colab with the dataset in Google Drive |
| `src/breakhis.py` | The pipeline: patient-level split, training loop, evaluation, Grad-CAM |
| `src/smoke_test.py` | CPU check of the whole pipeline on synthetic images, no dataset needed |
| `requirements.txt` | Python dependencies |

## Running it

1. Download BreaKHis from Kaggle (about 4 GB) and put it in your Google Drive.
2. Open `B5_net.ipynb` in Colab with a GPU runtime and run the cells in order.

**A GPU is required for real training.** On CPU one epoch over the full dataset takes
roughly two hours, so 20 epochs is about two days.

To check the code without the dataset or a GPU:

```bash
pip install -r requirements.txt
python src/smoke_test.py
```

The smoke test builds synthetic images, verifies that no patient crosses the split,
trains one epoch of a small EfficientNet with random weights, and runs Grad-CAM. It
verifies the pipeline, not accuracy.

## Why the split is by patient

BreaKHis photographs each slide at 40x, 100x, 200x and 400x. Splitting on individual
images puts near-identical views of the same patient in both train and test, which
inflates the reported accuracy. `build_patient_level_split` groups images by the
patient id in the file name (`SOB_B_A-14-22549AB-100-001.png` -> `14-22549AB`) and
assigns whole patients to a single split.

## Training setup

- EfficientNet-B5 pretrained on ImageNet, with only the classifier head and the last
  feature block unfrozen
- 456x456 inputs, flips, rotation and colour jitter
- Class-weighted cross-entropy with label smoothing, plus mixup
- AdamW, cosine annealing with warm restarts, mixed precision on GPU
- An exponential moving average of the weights is used for validation and testing
- Early stopping on macro F1, best checkpoint saved to `best_breakhis_effb5.pth`
