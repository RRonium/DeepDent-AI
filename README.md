# 🦷 DeepDent: Dental X-ray Screening

DeepDent looks at a panoramic dental X-ray (OPG) and says whether it shows signs of dental problems: caries, infection, impacted, fractured or broken-down teeth. It is a student/research project and a screening aid, **not a diagnosis**.

## Results

5-fold cross-validation on 232 scans (49 healthy, 183 unhealthy). Every scan is scored by a model that never saw that patient.

| Model | AUC (95% CI) | Unhealthy caught | Healthy cleared |
| :--- | :--- | :--- | :--- |
| Plain CNN | 0.67 (0.58-0.77) | 53% | 67% |
| Lesion-aware CNN | 0.78 (0.70-0.86) | 67% | 73% |
| Tooth detector | 0.84 (0.78-0.89) | 64% | 88% |
| **Combined (used in the app)** | **0.86 (0.81-0.91)** | **69%** | **86%** |

Plain accuracy is 72%, below the 79% you get by always answering "unhealthy", which is why AUC is the main measure.

**Limitations**
- It is mostly good at impacted teeth. Of scans where caries is the only problem, it catches about 1 in 4.
- Some duplicate scans in the dataset carry contradictory labels, and only 49 scans are healthy.
- The combination was chosen after comparing several, so 0.86 is probably slightly optimistic. It has not been tested on scans from other clinics.
- The app averages all five fold models; that average has no untouched scans left to be tested on.

## How it works

1. **Tooth detector:** Faster R-CNN (ResNet-50 FPN) finds problem teeth; the highest pathology score is its scan score.
2. **Lesion-aware CNN:** EfficientNet-B0 scores the whole scan and is also trained to locate the annotated problems.
3. The two scores are averaged and compared with a threshold (0.60).

## Usage

```bash
git clone https://github.com/RRonium/DeepDent-AI.git
cd DeepDent-AI
pip install -r requirements.txt
streamlit run app.py                       # web app
python -m deepdent.predict scan.jpg        # command line
python -m pytest                           # tests
```

The app needs the detector weights, which are not in the repo (see below). To train everything (a few hours on an Apple M4):

```bash
python -m deepdent.train_detector --config r50_448 --arch r50 --trainable 2 --height 448 --width 896 --batch 2 --epochs 8 --lr 1e-4
python -m deepdent.train_classifier --config lesion
python -m deepdent.predict --build
```

## File structure

- `app.py`: Streamlit web app.
- `deepdent/`: data and folds, training, evaluation and prediction code.
- `DeepDent_Train.ipynb`: walkthrough of the data, training and results.
- `experiments/`: held-out predictions, metrics and weights for each model.
- `tests/`: automated tests.
- **Not in the repo:** the larger detector's weights (`experiments/detector/folds/r50_448/*.pt`, about 79 MB each) are listed in `.gitignore` because of their size; re-create them with the first training command above.

## Data

[Dental OPG X-Ray Dataset](https://www.kaggle.com/datasets/arfintanim/dental-opg-xray). A scan counts as healthy only if every annotated tooth is labelled healthy. To download it again, put `KAGGLE_USERNAME` and `KAGGLE_KEY` in a `.env` file (ignored by git).
