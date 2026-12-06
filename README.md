# CIFAR-10 Image Tagging: From a Baseline CNN to MobileNetV2 Transfer Learning

> Four convolutional networks trained and compared for automated image tagging. A fine-tuned ImageNet MobileNetV2 reaches **92.4% test accuracy** (macro-F1 0.924), 5.3 points ahead of the best network trained from scratch. Its confidence scores, once calibrated, show how much tagging can be automated safely.

![Python](https://img.shields.io/badge/python-3.11-blue)
![License: MIT](https://img.shields.io/badge/license-MIT-green)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.18-FF6F00)
![Keras](https://img.shields.io/badge/Keras-3.8-D00000)

## Overview

E-commerce catalogues, insurance claims, logistics and media libraries all receive large volumes of photos that must be tagged before they can be searched or routed. Doing this by hand is slow, expensive and inconsistent. This project builds a supervised CNN image classifier for ten object categories and asks which network design gives the best trade-off between accuracy, training cost and explainability. It also asks how a model like this can auto-tag most images while routing the uncertain ones to a person.

## Dataset

| | |
|---|---|
| Source | [CIFAR-10](https://www.cs.toronto.edu/~kriz/cifar.html) (Krizhevsky, 2009), loaded with `keras.datasets.cifar10` |
| Licence | No licence stated on the dataset page; not redistributed here (see [`data/README.md`](data/README.md)) |
| Size | 60,000 colour images, 32 × 32 px, 10 balanced classes |
| Split | 45,000 train / 5,000 stratified validation (500 per class) / 10,000 test, locked away until the final comparison |
| Checks | MD5 hashing found 0 duplicates, 0 train–test leakage and 0 label conflicts |

![Sample images](images/sample_images.png)

## Approach

All model-selection decisions (early stopping, learning-rate reduction, choice of final model) use the validation set only. The test set is used once.

1. **Baseline CNN.** Two strided 5 × 5 conv layers, RMSprop and dropout (the course demo architecture).
2. **Deep CNN.** VGG-style stacks of 3 × 3 convolutions with batch normalisation, dropout, Adam and early stopping.
3. **Deep CNN + augmentation.** Model 2 with random flips and shifts, trained on the same budget.
4. **Transfer learning (MobileNetV2).**
   - Uses ImageNet weights, with images upsampled to 96 px.
   - **Stage A** freezes the backbone and trains a new head (global average pooling → dropout 0.3 → softmax).
   - **Stage B** fine-tunes blocks 13–16 at a 10× smaller learning rate, with batch-norm statistics frozen.
   - Because the bottom of the network (input → block 12) never changes, its 6 × 6 × 96 feature maps are computed once and cached, for each image and its mirror. Both stages then train only the top blocks, which keeps the run to about 10 minutes on a laptop.
5. **Final-model deep dive.**
   - Temperature-scaling calibration.
   - Confidence-threshold operating points for a human-in-the-loop workflow, with thresholds chosen on validation and measured on test.
   - Error analysis.
   - Occlusion-sensitivity maps, which slide a grey 8 × 8 patch over each image and record the drop in true-class probability.

## Results

| Model | Params | Epochs | Train time | Train acc. | Best val. acc. | **Test acc.** | Test macro-F1 |
|---|---|---|---|---|---|---|---|
| Baseline CNN | 0.18 M | 15 | 6 min | 58.2% | 61.8% | 61.4% | 0.600 |
| Deep CNN | 0.55 M | 45 | 22 min | 89.5% | 87.3% | 86.0% | 0.859 |
| Deep CNN + augmentation | 0.55 M | 60 | 31 min | 85.9% | 87.6% | 87.0% | 0.869 |
| **MobileNetV2 transfer learning** | 2.27 M | 18 | 10 min | 99.3% | 92.9% | **92.4%** | **0.924** |

Times are wall-clock on an Apple M3 Pro laptop (TensorFlow 2.18.1, Keras 3.8.0, seed 42).

![Model comparison](images/model_comparison.png)

![Learning curves](images/learning_curves.png)

### Calibration and automation

Raw MobileNetV2 confidence is over-confident (mean 97.4% against 92.4% accuracy). Temperature scaling with T = 2.33, fitted on validation, cuts the expected calibration error from **0.051 to 0.010**.

![Calibration](images/calibration.png)

With calibrated confidence, a threshold decides which images are auto-tagged and which go to a person:

| Target accuracy | Auto-tagged (test) | Accuracy on auto-tagged | Sent to review per 10k | Best scratch CNN auto-tagged |
|---|---|---|---|---|
| 95% | 95.6% | 94.7% | 441 | 82.1% |
| 97% | 89.2% | 96.7% | 1,083 | 74.8% |
| 98% | 85.3% | 97.6% | 1,470 | 67.6% |
| 99% | 76.2% | 98.8% | 2,384 | 59.2% |

![Confidence vs coverage](images/confidence_coverage.png)

## Key findings

- **Design beats size.** Small 3 × 3 filters plus batch normalisation lifted test accuracy from 61.4% to 86.0%. Augmentation with the same network and budget reached 87.0%, and train accuracy fell below validation accuracy, so it removed the over-fitting.
- **Pre-trained knowledge is the biggest lever.** A frozen MobileNetV2 with a new head reached 86.2% validation accuracy in minutes, and fine-tuning its top blocks gave 92.4% on test.
- **Errors concentrate in look-alike classes.** Cat ↔ dog accounts for 168 of the 762 test errors (22%), and automobile → truck adds 33. Cat (F1 0.84) and dog (0.87) are the weakest classes, while automobile, ship and truck are all at 0.95 or above. Many of the most confident "mistakes" are close-ups, ambiguous images or mislabelled images.

  ![Confusion matrix](images/confusion_matrix.png)

  ![Most confident misclassifications](images/misclassified_examples.png)

- **Calibrated confidence enables safe automation.** The final model auto-tags 85% of images at 97.6% accuracy. At the same 98% target, the best scratch model can automate only 67.6%.
- **The model looks at the object.** Occlusion maps show it relies on the object itself rather than the background.

  ![Occlusion sensitivity](images/occlusion_maps.png)

## Repository structure

```text
cifar10-cnn-transfer-learning/
├── README.md
├── LICENSE
├── requirements.txt
├── notebooks/
│   └── Final_Project_5_CIFAR10_CNN.ipynb   # full pipeline, executed
├── reports/
│   └── Final_Project_5_Report.pdf          # written report for a senior audience
├── results/                                # metrics, calibration, operating points, training logs (CSV/JSON)
├── data/
│   └── README.md                           # dataset source and licence
└── images/                                 # figures used in this README
```

Trained models (`models/*.keras`) are not committed. The notebook recreates them.

## How to run

```bash
git clone https://github.com/scp1881/cifar10-cnn-transfer-learning.git
cd cifar10-cnn-transfer-learning
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt            # on Apple silicon, optionally also: pip install tensorflow-metal
jupyter lab notebooks/Final_Project_5_CIFAR10_CNN.ipynb
```

CIFAR-10 and the MobileNetV2 ImageNet weights download automatically on first run. A full run takes a little over an hour on a laptop GPU. Launching Jupyter with `QUICK_RUN=1` set in the environment gives a short smoke-test run with fewer epochs. The notebook writes figures to `figures/`, metrics to `results/` and models to `models/`.

## Tech stack

Python 3.11 · TensorFlow / Keras · NumPy · pandas · scikit-learn · SciPy · Matplotlib · seaborn

## Limitations and next steps

**Limitations**
- Curated benchmark data: 10 fixed classes, one object per image, 32 × 32 px.
- Some label noise.
- A single random seed.
- A laptop compute budget: only the top blocks were fine-tuned, at 96 px.
- Calibration was fitted on 5,000 in-distribution validation images.

**Next steps**
- Retrain on the business's own images and add an "unknown" class.
- Fine-tune the full network at higher resolution with stronger augmentation on a GPU, and compare larger backbones.
- Re-check calibration on production data, and pilot a human-in-the-loop workflow with active learning.
- Audit the mislabelled images.
- Repeat the runs with several seeds to report confidence intervals.

## Acknowledgements

Completed as the final project of *Deep Learning and Reinforcement Learning* (Course 5) in the [IBM Machine Learning Professional Certificate](https://www.coursera.org/professional-certificates/ibm-machine-learning) on Coursera. Dataset: A. Krizhevsky, *Learning Multiple Layers of Features from Tiny Images*, 2009. MobileNetV2: Sandler et al., 2018.
