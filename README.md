# DigitForge — PyTorch MLP vs CNN for Handwritten Digits

[![CI](https://github.com/bahargoktas/digitforge-pytorch-cnn-benchmark/actions/workflows/ci.yml/badge.svg)](https://github.com/bahargoktas/digitforge-pytorch-cnn-benchmark/actions/workflows/ci.yml)

A CPU-friendly, reproducible comparison of two neural-network architectures for classifying 8×8 grayscale handwritten digits: a multilayer perceptron (MLP) and a convolutional neural network (CNN).

## Features

- 1,797 images, 10 digit classes, scikit-learn **load_digits** dataset.
- Same stratified, sample-disjoint **70% train / 15% validation / 15% test** partitions for both models.
- Adam optimizer, cross-entropy loss, fixed random seed, validation-selected checkpoint.
- Test accuracy, macro-F1, and confusion matrices for each model.
- Reproducible CLI, seven passing local pytest cases, GitHub Actions, and Turkish technical guide.

## Setup (Python 3.10+, Python 3.11 recommended)

~~~bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
python -m pip install -e '.[dev]'
~~~

For Windows PowerShell, use the same pip command with double quotes around .[dev].

## Run tests and benchmark

~~~bash
python -m pytest -q
python -m digitforge --epochs 18 --seed 42 --output reports
~~~

Or for a quick end-to-end smoke test:

~~~bash
python -m digitforge --epochs 1 --seed 42 --output smoke-reports
~~~

Each run produces a **metrics.json**, **model_comparison.png**, and two checkpoint files (**mlp.pt**, **cnn.pt**) in the chosen output folder. Checkpoints are deliberately gitignored; regenerate with the command above.

## Architecture

~~~text
scikit-learn load_digits()  (1,797 × 8 × 8)
  → normalize pixels / 16
  → stratified sample-index train / validation / test split
      ├─ MLP: Flatten → Dense128 → ReLU → Dropout → Dense64 → ReLU → Dense10
      └─ CNN: Conv16 → ReLU → Pool → Conv32 → ReLU → Pool → Dense64 → Dense10
  → train using train partition only
  → choose best epoch by validation accuracy
  → evaluate held-out test partition
  → JSON + comparison plot
~~~

## Actually measured local run

An independent reproduction was executed locally on CPU, **18 epochs**, seed 42, test set 270 images, PyTorch 2.10, scikit-learn 1.8. These values are actual outputs from that run, not inferred metrics.

| Architecture | Test accuracy | Macro-F1 | Selected epoch |
|---|---:|---:|---:|
| MLP | **97.04%** | **0.9702** | 18 |
| CNN | **95.56%** | **0.9546** | 18 |

See [reports/metrics.json](reports/metrics.json) for exact scores and full per-class confusion matrices. Run-to-run results may vary with package/platform versions. These scores do **not** establish general superiority of MLPs over CNNs.

## Dataset origin and evaluation limitations

This project uses the scikit-learn bundled **load_digits** dataset, which is a copy of the original test portion of the **UCI Optical Recognition of Handwritten Digits** dataset. Original authors: E. Alpaydin and C. Kaynak, 1998. Source: [UCI dataset page](https://archive.ics.uci.edu/dataset/80/optical+recognition+of+handwritten+digits); [DOI 10.24432/C50P49](https://doi.org/10.24432/C50P49). The scikit-learn dataset is provided locally by the installed library: no external data files are committed; review the upstream dataset license and citation terms before redistributing data.

**This benchmark does not use the original UCI train/test protocol.** The bundled images are randomly re-split. Sample disjointness is checked, but writer identities are unavailable; the split is not writer-independent. No external validation, writer-shift study, or multi-seed confidence interval is included. It is an educational research benchmark, not a production OCR or high-stakes authentication system.

## Validation and CI

Local: **7/7 pytest tests passed** and both 18-epoch training runs finished; a separate one-epoch smoke run also completed. GitHub Actions is configured to install from scratch with Python 3.11, execute pytest and run the CLI smoke test. Inspect the Actions page for the remote result; a local pass does not imply remote CI success.

## Learning guide and license

See [GUIDE_TR.md](GUIDE_TR.md) for architecture, math, file-by-file walkthrough, experiments and interview questions.

Project code: **MIT**. The scikit-learn dataset and all third-party packages retain their own licenses and attribution terms.
