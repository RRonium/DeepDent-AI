# DeepDent: Project Report

*28 December 2026*

## Summary

DeepDent looks at a panoramic dental X-ray (OPG) and says whether it shows signs of dental problems. The original version reported 99% accuracy but did not work: it told every patient their teeth were fine. We rebuilt the labels, the testing, the model and the app.

The new model scores **AUC 0.86** (0.5 is guessing, 1.0 is perfect) on patients it had not seen. It catches 69% of unhealthy scans and clears 86% of healthy ones. It is good at impacted teeth, poor at cavities, and may not work on other X-ray machines. **It is not ready for real patients.**

## 1. Background

### The problem

A panoramic dental X-ray, or OPG (orthopantomogram), shows all the teeth and both jaws in one picture. Dentists use it to spot problems that are hard to see in the mouth, such as impacted wisdom teeth. DeepDent explores whether a computer can do a first check: **does this scan look healthy, or should someone look closer?**

### The idea

We show a neural network many scans that people have already labelled, and it learns the patterns that go with each label. We use a **CNN** (convolutional neural network), a type of network designed for images. Ours start from networks already trained on millions of everyday photos and are then trained further on dental scans. This is called transfer learning, and it helps when there is little data.

### Terms used in this report

| Term | Meaning |
| :--- | :--- |
| Caries | Cavities, or tooth decay |
| Impacted tooth | A tooth stuck in the gum or bone, often a wisdom tooth |
| Broken-down crown or root | A tooth so damaged that only part of it is left |
| Lesion | A problem area; here, any marked tooth problem |
| Detector | A model that draws boxes around things it finds |
| AUC | How often the model ranks a random unhealthy scan above a random healthy one. 0.5 is guessing, 1.0 is perfect |
| 95% CI | The range the true value plausibly lies in. Wide ranges mean little data |
| Fold | One of the five parts the data is split into for testing |
| Threshold | The score at which a scan is flagged |

## 2. What was wrong with the original

The original was a MobileNetV2 network, pre-trained on photos, with a small new decision layer on top.


| Problem | Effect |
| :--- | :--- |
| The app read the model's output backwards | It said "No Decay Detected" for all 232 scans, 183 of which are labelled with a problem |
| The "healthy" training folder was wrong | It held 9 images of 4 patients, and 6 of those images show problems. They landed there because their label files did not match after a rename |
| The 99% accuracy was meaningless | Validation had 111 "decay" images and 1 "healthy" one, and all got the same answer |
| Training and validation could share patients | Rotated copies of one scan could land on both sides |

Even read the right way round, the original model scored AUC 0.31, worse than guessing.

## 3. Data

We used the 232 original scans of the [Dental OPG X-Ray Dataset](https://www.kaggle.com/datasets/arfintanim/dental-opg-xray). Its rotated copies were left out.

- **Labels:** the dataset marks individual teeth. A scan is healthy only if every marked tooth is healthy, which gives **49 healthy and 183 unhealthy** scans.
- **Repeat patients:** some patients appear more than once. We grouped these scans, leaving 218 patient groups. Two of the repeated pairs have contradictory labels.

| Marked teeth | Count |
| :--- | :--- |
| Healthy | 654 |
| Cavities (caries) | 198 |
| Impacted | 198 |
| Broken-down crown or root | 103 |
| Infection | 37 |
| Fractured | 14 |

## 4. How we tested

We used 5-fold cross-validation: train on four fifths of the patients, score the rest, and repeat until every scan has been scored by a model that never saw that patient. Training length was fixed in advance, and each fold's decision threshold was chosen on the other folds.

AUC is the main measure. Accuracy misleads here, because always answering "unhealthy" scores 79%.

## 5. Models compared

| Model | AUC (95% CI) | Unhealthy caught | Healthy cleared |
| :--- | :--- | :--- | :--- |
| Plain CNN | 0.67 (0.58-0.77) | 53% | 67% |
| Plain CNN, lower learning rate | 0.69 (0.58-0.78) | 89% | 43% |
| Lesion-aware CNN | 0.78 (0.70-0.86) | 67% | 73% |
| Lesion-aware CNN, lower learning rate | 0.71 (0.61-0.79) | 84% | 51% |
| Lesion-aware CNN, heatmap score only | 0.78 (0.71-0.84) | 62% | 76% |
| Tooth crops (ResNet-18) | 0.76 (0.68-0.83) | 54% | 84% |
| Small tooth detector (MobileNetV3) | 0.79 (0.71-0.85) | 78% | 59% |
| Large tooth detector (ResNet-50) | 0.84 (0.78-0.89) | 64% | 88% |
| **Final: large detector + lesion-aware CNN** | **0.86 (0.81-0.91)** | **69%** | **86%** |

"Lesion-aware" means the CNN was also trained to locate the marked problems. We could not show that this helps. The plain CNN failed to train properly in two folds, so 0.67 against 0.78 is not a fair comparison. At the lower learning rate, where both trained, the gain was 0.02 (95% CI -0.02 to 0.06), which could be chance.

## 6. The final model

1. A **tooth detector** (Faster R-CNN, ResNet-50 FPN) finds problem teeth. Its highest problem score is its score for the scan.
2. A **lesion-aware CNN** (EfficientNet-B0) scores the whole scan.
3. The two scores are averaged. At 0.60 or above, the scan is flagged.

```mermaid
flowchart LR
    A[Uploaded X-ray] --> B[Convert to grayscale and resize]
    B --> C[Tooth detector]
    B --> D[Lesion-aware CNN]
    C --> E[Average the two scores]
    D --> E
    E --> F{0.60 or above?}
    F -- yes --> G[Signs of dental problems]
    F -- no --> H[No problems detected]
    C --> I[Boxes on impacted and broken-down teeth]
```

The app holds five copies of each model, one per fold, and averages their scores. The score is not a probability: 0.80 does not mean an 80% chance of a problem.

### How it was trained

| | Tooth detector | Lesion-aware CNN |
| :--- | :--- | :--- |
| Learns from | Boxes around marked teeth | Healthy/unhealthy label, plus the boxes |
| Image size | 896 x 448 | 768 x 384 |
| Passes over the data | 8 | 13 |
| Batch size | 2 | 8 |
| Learning rate | 0.0001 | 0.0003 |

- **Varied images:** scans were randomly flipped, shifted, resized and changed in brightness and contrast during training, so the models learn teeth and not one machine's style. For the CNN we also rotated scans slightly and sometimes blanked out the corners, where text is printed.
- **Too few healthy scans:** in CNN training, 3 of every 8 images were healthy, so it could not win by always answering "unhealthy".
- **Unmarked teeth:** many teeth in the dataset have no mark. In unhealthy scans, the CNN gives those areas little weight, because they may have problems nobody marked.
- **Hardware:** everything was trained on the GPU of an Apple M4 Mac.

### Results on 232 scans

| | Flagged | Not flagged |
| :--- | :--- | :--- |
| **Unhealthy (183)** | 126 | 57 |
| **Healthy (49)** | 7 | 42 |

Plain accuracy is 72%.

### What it catches

| Problem in the scan | Scans | Caught |
| :--- | :--- | :--- |
| Only impacted teeth | 35 | 97% |
| Only cavities | 47 | **23%** |
| Anything else, or a mix | 101 | 80% |

### How well the detector locates each problem

| Problem | Found | Boxes that were right |
| :--- | :--- | :--- |
| Impacted | 91% | 73% |
| Broken-down crown or root | 60% | 39% |
| Cavities | 2% | 8% |
| Infection, fractured | 0% | - |

Measured at a detection score of 0.3 and an overlap of 50%. The app draws boxes only for impacted and broken-down teeth, and only when at least three of its five detectors agree.

## 7. The app

The web app is one page. You upload a JPG or PNG and it shows:

1. **The scan**, with numbered boxes on any impacted or broken-down teeth it found.
2. **The verdict:** "Signs of dental problems" or "No problems detected".
3. **The score**, shown against the 0.60 threshold.
4. **A warning** that this is a screening aid and not a diagnosis. If nothing was found, it also says that cavities are often missed.

It rejects damaged or tiny files, and warns if a picture does not look like a panoramic X-ray. The scan is processed on the computer running the app and is not sent to an outside service.

![Example scan with three marked teeth](docs/example.png)

*Boxes 1 and 3 are impacted teeth and box 2 is a broken-down tooth, scored by a model that was not trained on this scan.*

## 8. The code

| File or folder | What it does |
| :--- | :--- |
| `app.py` | The web app |
| `deepdent/data.py` | Loads scans, sets labels, groups repeat patients |
| `deepdent/splits.json` | Fixed assignment of scans to folds |
| `deepdent/train_detector.py` | Trains the tooth detectors |
| `deepdent/train_classifier.py` | Trains the CNNs |
| `deepdent/train_tooth_crops.py` | Trains the tooth-crop model |
| `deepdent/evaluate.py` | Calculates the test results |
| `deepdent/predict.py` | Combines the final models to score a new scan |
| `DeepDent_Train.ipynb` | Walkthrough of the data and results |
| `experiments/` | Saved models, scores and results |
| `tests/` | 31 automated tests |
| `raw_data/` | The dataset |

`deepdent_model.h5` and `binary_dataset/` belong to the original version and are no longer used.

**Built with:** Python, PyTorch and torchvision (models), scikit-learn (evaluation), Streamlit (app), Git LFS (large files).

### Security and privacy

- **Uploads:** only real PNG and JPEG files up to 20 MB are accepted, and images over 50 million pixels are refused, so a small file cannot unpack into a huge one.
- **Access:** the app opens only on the computer running it (`.streamlit/config.toml`). It has no login, so add one before putting it online.
- **Errors:** technical details go to the terminal and not to the web page.
- **Secrets:** the Kaggle key is read from `.env`, which git ignores.
- **Scans:** a few images in the public dataset have dates or reference numbers printed on them. We saw no patient names, but did not read every scan at full size.

## 9. Limitations

- **Cavities:** it misses about 3 in 4 scans where cavities are the only problem. The app warns about this whenever it finds nothing.
- **Other X-ray machines:** on 28 scans that appear to come from a different source, it did no better than guessing (AUC 0.53). On the other 204 it scored 0.84.
- **Little data:** there are only 49 healthy scans.
- **Slightly optimistic score:** we chose the final combination after comparing several. Its lead over the detector alone is 0.02 (95% CI -0.02 to 0.07), which could be chance.
- **Untested average:** the app averages all five fold models. No unseen scans were left to test that average on.

## 10. Next steps

1. Test the current model, unchanged, on a labelled OPG dataset from other clinics.
2. Add more healthy scans and more marked cavities, then retrain.
3. Have a dentist review the contradictory labels.

## 11. Run the app locally

You need Python 3 (tested with 3.13) and [Git LFS](https://git-lfs.com), which downloads the model weights (about 415 MB).

**1. Get the project**

```bash
git lfs install
git clone https://github.com/RRonium/DeepDent-AI.git
cd DeepDent-AI
```

**2. Create an environment and install the packages**

```bash
python3 -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

**3. Start the app**

```bash
streamlit run app.py
```

**4.** Open http://localhost:8501 and upload a panoramic X-ray (JPG or PNG). There are samples in `raw_data/Dental OPG XRAY Dataset/Original_Data/`. Press `Ctrl+C` in the terminal to stop the app.

If the app says weights are missing, run `git lfs pull` and reload. No Kaggle key is needed.

To check a scan without the app, run `python -m deepdent.predict scan.jpg`. To run the tests, use `python -m pytest`. The commands for retraining are in the [README](README.md).

## 12. Common questions

**Why is the new score lower than the old 99%?** The old number was not real: the model gave every scan the same answer, in a test set with one "healthy" image. The new number comes from patients the model had never seen.

**Why not just report accuracy?** 79% of the scans are unhealthy, so a model that always says "unhealthy" gets 79% while being useless.

**Why does it miss cavities?** They are small and faint on a panoramic X-ray, and there are only 198 marked examples. An impacted tooth is large and obvious by comparison.

**Can I use it on my own X-ray?** You can try it, but do not rely on the answer. Only a dentist can tell you whether your teeth are healthy.

**What would improve it most?** More scans from more clinics, especially healthy ones and ones with marked cavities.
