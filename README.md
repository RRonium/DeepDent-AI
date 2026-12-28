# 🦷 DeepDent

DeepDent looks at a panoramic dental X-ray (an OPG) and tells you whether the teeth look healthy or show signs of a problem: cavities, infection, or impacted, fractured or broken-down teeth. You upload a scan in a small web app; it gives a verdict and marks the impacted and broken-down teeth it finds.

It is a student project and a screening aid, **not a medical diagnosis**. The full write-up is in [REPORT.md](REPORT.md).

![Example scan with three marked teeth](docs/example.png)

*A scan scored by a model that was not trained on it.*

## How well does it work?

The dataset has 232 usable scans: 49 healthy and 183 unhealthy. We used 5-fold cross-validation, so every scan is scored by a model that never saw that patient.

| Model | AUC (95% CI) | Unhealthy caught | Healthy cleared |
| :--- | :--- | :--- | :--- |
| Original MobileNetV2 | 0.31* | 0%* | 100%* |
| Plain CNN | 0.67 (0.58-0.77) | 53% | 67% |
| Plain CNN, lower learning rate | 0.69 (0.58-0.78) | 89% | 43% |
| Lesion-aware CNN | 0.78 (0.70-0.86) | 67% | 73% |
| Lesion-aware CNN, heatmap score only | 0.78 (0.71-0.84) | 62% | 76% |
| Lesion-aware CNN, lower learning rate | 0.71 (0.61-0.79) | 84% | 51% |
| Tooth crops (ResNet-18) | 0.76 (0.68-0.83) | 54% | 84% |
| Small tooth detector (MobileNetV3) | 0.79 (0.71-0.85) | 78% | 59% |
| Large tooth detector (ResNet-50) | 0.84 (0.78-0.89) | 64% | 88% |
| **Final: large detector + lesion-aware CNN** | **0.86 (0.81-0.91)** | **69%** | **86%** |

AUC measures how well a model separates the two groups: 0.5 is guessing, 1.0 is perfect. The final model's plain accuracy is 72%. Always answering "unhealthy" would score 79%, so accuracy says little here.

\* The original model called every scan healthy in the app. It was not cross-validated: it had trained on copies of many of these scans.

What the final model catches depends on the problem:

| Problem in the scan | Scans | Caught |
| :--- | :--- | :--- |
| Only impacted teeth | 35 | 97% |
| Only cavities | 47 | **23%** |
| Anything else, or a mix | 101 | 80% |

## What we did

**1. Found out why the first version failed.** It reported 99% accuracy, but:
- Its validation set had 111 "decay" images and 1 "healthy" one, and it gave them all the same answer.
- The "healthy" folder held 9 images of 4 patients, most with impacted teeth or other problems. They had landed there because their label files did not match after a rename.
- The app read the model's output backwards, so it told everyone they were fine.

**2. Rebuilt the labels.** The dataset marks individual teeth. A scan now counts as healthy only if every marked tooth is healthy.

**3. Made the test fair.** Some patients appear more than once, so their scans always stay in the same fold. Rotated copies of scans are not used.

**4. Trained and compared the models above.** The tooth detector is the strongest single model. We could not show that teaching the CNN where the problems are helps: the plain CNN failed to train properly in two folds, and in a rerun where both versions trained, the gain was only 0.02 AUC, which could be chance. The final model averages two scores:
- **Tooth detector:** Faster R-CNN (ResNet-50 FPN), which finds problem teeth.
- **Lesion-aware CNN:** EfficientNet-B0, which judges the whole scan.

**5. Rebuilt the app** around the new model, with real test results and automated tests.

### Known limits

- It misses most scans where cavities are the only problem. A "no problems" result does not rule them out.
- There are only 49 healthy scans, and two duplicated patients have contradictory labels.
- We picked the final combination after comparing several, so 0.86 is probably slightly optimistic. Its lead over the detector alone (0.02 AUC) could be chance.
- On a separate batch of 28 scans (numbered above 230, mostly healthy), it did no better than guessing: AUC 0.53. That is a small sample, but a warning that it may not work on other X-ray machines.
- It has not been tested on scans from other clinics. The app averages all five fold models, and no unseen scans were left to test that average on.

## How to run it

You need Python 3 (tested with 3.13) and [Git LFS](https://git-lfs.com), which downloads the model weights (about 415 MB).

```bash
git lfs install
git clone https://github.com/RRonium/DeepDent-AI.git
cd DeepDent-AI

python3 -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt

streamlit run app.py
```

Open http://localhost:8501 and upload a panoramic X-ray (JPG or PNG). There are samples in `raw_data/Dental OPG XRAY Dataset/Original_Data/`. If the app says weights are missing, run `git lfs pull`.

Other commands:

```bash
python -m deepdent.predict scan.jpg     # check a scan from the command line
python -m pytest                        # run the tests
```

`DeepDent_Train.ipynb` walks through the data and results. To retrain the final model (a few hours on an Apple M4), delete the saved `fold*` files in `experiments/detector/folds/r50_448` and `experiments/classifier/lesion`, then run:

```bash
python -m deepdent.train_detector --config r50_448 --arch r50 --trainable 2 --height 448 --width 896 --batch 2 --epochs 8 --lr 1e-4
python -m deepdent.train_classifier --config lesion
python -m deepdent.predict --build
```

## Data

[Dental OPG X-Ray Dataset](https://www.kaggle.com/datasets/arfintanim/dental-opg-xray) on Kaggle. It is already in `raw_data/`. To download it again, put `KAGGLE_USERNAME` and `KAGGLE_KEY` in a `.env` file, which git ignores.
