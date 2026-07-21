# 📱 Mobile Health Human Behavior Analysis: Human Activity Recognition

## Overview

This project utilizes the MHEALTH (Mobile Health) dataset to classify human activities based on motion sensor signals. The dataset includes recordings of 12 common activities performed by 10 diverse volunteers, leveraging wearable sensors placed on the chest, right wrist, and left ankle. The objective is to use acceleration and gyroscope data to accurately recognize human behaviors in real-world, out-of-lab conditions.

## 🏃‍♂️ Project Motivation

Wearable sensors have unlocked the ability to continuously monitor human health and behavior outside of a lab. The core challenge, however, is translating raw, noisy sensor data (from accelerometers and gyroscopes) into meaningful insights.

This project tackles this challenge by building a robust **Human Activity Recognition (HAR)** system. By leveraging the MHEALTH dataset, the goal is to develop a machine learning model that can accurately classify a person's activity, such as walking, running, or climbing stairs, using data from wearable sensors. This work has direct applications in remote patient monitoring, fitness tracking, and elder care.

---

## 🎯 Problem Definition

Multi-class, sensor-based human activity classification: given one 50 Hz reading of 12 tri-axial channels (accelerometer + gyroscope from the left ankle and right lower arm), predict which of **12 distinct activities** the wearer is performing. Each sensor sample (row) is classified independently as a 12-dimensional feature vector, giving a **per-sample (row-by-row) classification** formulation of the HAR problem.

> **Note on the label space:** the processed CSV also contains label `0`, the dataset's **null / transition** class covering the periods between annotated activities. It is the single largest class (~72% of all 1,215,745 rows), so the model is trained and evaluated over **13 classes**: the 12 activities plus null. This materially affects how the headline metrics should be read; see [Model Benchmarks](#-model-benchmarks).

---

## Dataset Summary

- **Activities:** 12 (plus a null / transition label, `0`, in the processed CSV)
- **Subjects:** 10
- **Sensors:** 3 (Chest, Right Wrist, Left Ankle)
- **Sampling Rate:** 50 Hz
- **Processed CSV size:** 1,215,745 rows (972,596 train / 243,149 test at an 80/20 split)
- **Features Used:** Acceleration and gyroscope data (ECG and magnetometer available in original dataset)
- **Data Source:** [UCI Machine Learning Repository](https://archive.ics.uci.edu/ml/datasets/MHEALTH+Dataset)
- **License:** CC0: Public Domain

---

## Activities Included

| Label | Activity                         | Duration/Reps  |
|-------|----------------------------------|---------------|
| L1    | Standing still                   | 1 minute      |
| L2    | Sitting and relaxing             | 1 minute      |
| L3    | Lying down                       | 1 minute      |
| L4    | Walking                          | 1 minute      |
| L5    | Climbing stairs                  | 1 minute      |
| L6    | Waist bends forward              | 20 times      |
| L7    | Frontal elevation of arms        | 20 times      |
| L8    | Knees bending (crouching)        | 20 times      |
| L9    | Cycling                          | 1 minute      |
| L10   | Jogging                          | 1 minute      |
| L11   | Running                          | 1 minute      |
| L12   | Jump, front & back               | 20 times      |

---

## Experimental Setup

- Wearable Shimmer2 sensors were placed on:
  - Chest (includes ECG, not used here)
  - Right-lower-arm (wrist)
  - Left-ankle
- Sensors measured acceleration (X, Y, Z), gyroscope rotation (X, Y, Z), and magnetic orientation (not used here).
- Data collected during everyday activities, with video recording for ground truth labeling.
- Data processed to include **only acceleration and gyroscope features** for activity recognition.

---

## Attribute Information

| Column | Description                                           |
|--------|------------------------------------------------------|
| alx    | Left ankle acceleration (X axis)                     |
| aly    | Left ankle acceleration (Y axis)                     |
| alz    | Left ankle acceleration (Z axis)                     |
| glx    | Left ankle gyro (X axis)                             |
| gly    | Left ankle gyro (Y axis)                             |
| glz    | Left ankle gyro (Z axis)                             |
| arx    | Right arm acceleration (X axis)                      |
| ary    | Right arm acceleration (Y axis)                      |
| arz    | Right arm acceleration (Z axis)                      |
| grx    | Right arm gyro (X axis)                              |
| gry    | Right arm gyro (Y axis)                              |
| grz    | Right arm gyro (Z axis)                              |
| subject| Volunteer identifier                                 |
| Activity | Activity label (L1-L12 as above)                   |

*For more on the original magnetometer and ECG channels, see the full dataset [here](https://archive.ics.uci.edu/ml/datasets/MHEALTH+Dataset).*

---

## 🗂️ Project Structure

```
human_activity_project/
├── human_action_detection.py   # end-to-end pipeline (CLI)
├── requirements.txt
├── .gitignore
├── data/                       # place mhealth_raw_data.csv here (gitignored)
└── outputs/                    # figures, per-model reports, model_comparison.csv (gitignored)
```

---

## 🔬 Preprocessing & EDA

- **Channel selection:** only the 12 accelerometer/gyroscope channels are used as inputs; `subject` is excluded from features and ECG/magnetometer channels are not part of the processed CSV.
- **Missing values:** guarded median imputation per channel (logged if triggered).
- **Label encoding:** activity labels are encoded with `LabelEncoder` and mapped to human-readable names (L1-L12, plus "Null / transition" for label `0`) in every report and confusion matrix.
- **Standardization:** `StandardScaler` fit **on the training partition only**, then applied to the test partition. This is a methodological improvement over the original notebook, which scaled before splitting and thereby let test-set statistics leak into preprocessing.
- **Per-sample methodology:** classification operates on individual 50 Hz sensor readings; no windowing or temporal aggregation is applied (see "Design Discussion & Future Extensions").
- **EDA figures** (saved to `outputs/`): activity class balance, samples per subject, sensor-channel correlation heatmap, per-activity channel box plots, and contiguous left-ankle time-series traces.

---

## ⚖️ Handling Class Imbalance

The label distribution is severely imbalanced, on two separate axes:

1. **The null class dominates.** Label `0` (transition periods) holds ~72% of all rows (174,510 of the 243,149 test samples), while each of the 12 activities holds roughly 2.5%.
2. **The activities themselves are uneven.** The 1-minute continuous activities (e.g., standing, walking, cycling) contribute ~6,144 test samples each, whereas the 20-repetition exercises contribute fewer. L12 (jump front and back) has just 2,068, under 1% of the test set.

Two explicit safeguards address this:

1. **Stratified train-test split** (`stratify=y`): the 80/20 split preserves each class's proportion in both partitions, so minority activities are neither missing from the test set nor over-weighted in training. The pipeline logs the maximum class-share deviation between partitions to verify this.
2. **`class_weight='balanced'`** on Random Forest, Logistic Regression, SGD, and Decision Tree: misclassifying a minority-class sample is penalized proportionally more during training.

Evaluation reports **both weighted and macro** precision, recall, and F1. Macro averaging treats every class equally, so it exposes degradation on minority activities that weighted metrics mask. That distinction is not academic here: Random Forest's weighted F1 (0.9427) and macro F1 (0.8893) differ by ~5 points precisely because the dominant null class is easy to predict.

---

## Project Workflow

- **Data Loading & Preprocessing:** Selected only acceleration and gyroscope channels, handled missing values, and encoded activity labels for classification.
- **Exploratory Data Analysis:** Visualized class balance, feature distributions, and sensor correlation to explore informative input signals.
- **Feature Engineering:** Created combined activity instances using multi-sensor data for robust recognition.
- **Model Building:** Compared supervised learning models (Random Forest, Gradient Boosting, Decision Tree, Logistic Regression, SGD, Naive Bayes) for multiclass classification.
- **Model Evaluation:** Used stratified train-test split, accuracy, precision, recall, and weighted/macro F1-score for in-depth performance reporting.
- **Result Highlights:** Achieved best F1-score of 0.94+ (Random Forest) on a challenging, real-world activity recognition problem.

---

## 🤖 Model Benchmarks

Six classifiers are trained and compared. Kernel SVM and KNN are deliberately excluded: their quadratic-or-worse training complexity is impractical on ~1.2 M samples.

| Model | Accuracy | Weighted Precision | Weighted Recall | Weighted F1-Score | Macro F1-Score | Training Time (s) |
|------------------------|------------|------------|------------|------------|------------|--------|
| **Random Forest**      | **0.9430** | **0.9437** | **0.9430** | **0.9427** | **0.8893** | 90.23  |
| Hist Gradient Boosting | 0.8913     | 0.8919     | 0.8913     | 0.8905     | 0.7990     | 21.68  |
| Decision Tree          | 0.8053     | 0.8736     | 0.8053     | 0.8178     | 0.7315     | 27.61  |
| Naive Bayes            | 0.4949     | 0.7150     | 0.4949     | 0.5336     | 0.3950     | 0.34   |
| SGD Classifier         | 0.3184     | 0.6469     | 0.3184     | 0.3652     | 0.2486     | 23.87  |
| Logistic Regression    | 0.2066     | 0.6415     | 0.2066     | 0.1500     | 0.2794     | 29.35  |

*Quality metrics are deterministic at `--random-state 42` and reproduce exactly across runs; training times are wall-clock and vary with machine load.*

**Benchmark result: Random Forest achieves a weighted F1 of 0.9427 (> 0.94)**, as recorded in `outputs/model_comparison.csv`; every model additionally produces a per-class classification report and confusion matrix in `outputs/`.

- **Random Forest dominance:** it leads every metric, posting 0.9430 accuracy and 0.9427 weighted F1, roughly 5 points ahead of the next-best model (Hist Gradient Boosting), and holds the strongest macro F1 (0.8893), so its advantage extends to the minority activity classes rather than resting on the majority one.
- **Read the weighted figures with the null class in mind:** label `0` is 71.8% of the test set and is easy to separate (F1 = 0.96), which lifts every weighted metric. **Macro F1 (0.8893) is the honest measure of activity discrimination**, and averaged over only the 12 real activities the Random Forest F1 is ≈0.88.
- **Per-activity performance:** the strongest classes are waist bends forward and frontal elevation of arms (F1 = 0.93 each); climbing stairs and lying down follow at 0.92. The clear weak point is **jump front and back (F1 = 0.65, recall 0.51)**, the smallest class at 2,068 test samples, and a short, sharp motion that a single 50 Hz sample captures poorly.
- **Linear models failed:** Logistic Regression (0.2066 accuracy) and the SGD Classifier (0.3184) collapsed because raw 50 Hz sensor samples are not linearly separable. Separating 13 overlapping signal signatures requires the non-linear decision boundaries that the tree-based models provide.
- **Most informative channels:** the top 3 Random Forest features were `ary` (right arm acceleration, Y-axis, 0.099), `gry` (right arm gyro, Y-axis, 0.093), and `alz` (left ankle acceleration, Z-axis, 0.093). Importances are near-uniform across the channel set, with 11 of 12 falling between 0.076 and 0.099, so no single sensor carries the signal. Only `alx` (0.043) contributes markedly less.

---

## 🧭 Design Discussion & Future Extensions

- **Sliding-window feature extraction (not implemented here):** the standard alternative in the HAR literature (e.g., Banos et al., 2014, who published MHEALTH) segments the signal into fixed-length overlapping windows and extracts statistics (mean, standard deviation, signal energy, spectral features) per window, classifying each window rather than each raw sample. This captures temporal dynamics that per-sample classification cannot, and is the natural next step for this pipeline. The jump front-and-back result (F1 = 0.65) is exactly the failure mode windowing addresses, since a brief ballistic movement is far more separable as a window of motion than as one isolated 50 Hz reading.
- **Excluding the null class:** many MHEALTH studies drop label `0` and report over the 12 activities only. Doing so here would remove ~72% of the rows and lower the headline weighted metrics toward the current macro figures, while producing numbers directly comparable to that literature. The pipeline retains the null class so the reported results describe the full processed CSV as distributed; the exclusion is a one-line filter if comparability is preferred.
- **Subject-independent evaluation:** the current split is stratified at the row level, so samples from the same subject appear in both partitions. Leave-one-subject-out cross-validation would measure generalization to unseen wearers.
- **Additional modalities:** the original MHEALTH recordings include ECG and magnetometer channels that could enrich the feature space.

---

## ▶️ How to Run

1. **Install dependencies:**
   ```
   pip install -r requirements.txt
   ```
2. **Download the dataset:**
   Download the processed [mhealth_raw_data.csv](https://www.kaggle.com/datasets/gaurav2022/mobile-health)
3. **Place the data file** at `data/mhealth_raw_data.csv` (or pass `--data-path`).
4. **Run the script:**
   ```
   python human_action_detection.py
   ```
5. **Review results:**
   Metrics are logged to the terminal; figures, per-model classification reports, confusion matrices, and `model_comparison.csv` are written to `outputs/`.

Expect roughly 4 minutes end to end on a laptop CPU: the dataset is 1.2 M rows, and Random Forest alone accounts for about 90 seconds of that.

---

## 🔁 Environment & Reproducibility

Requires **Python 3.9 or newer**. The only third-party dependencies are the five packages in `requirements.txt`; everything else the script uses (`argparse`, `dataclasses`, `logging`, `pathlib`) is in the standard library.

The published benchmarks were produced with scikit-learn 1.7, pandas 2.3, numpy 1.26, matplotlib 3.10, and seaborn 0.13.2 on Python 3.12.

The pipeline has been verified end to end in a clean virtual environment built from `requirements.txt` alone, which resolves to a newer stack (numpy 2.5.1, pandas 2.3.3, scikit-learn 1.7.2, matplotlib 3.10.9). It completes there with **zero warnings and zero errors**, and reproduces the headline results exactly: Random Forest at accuracy 0.9430, weighted F1 0.9427, macro F1 0.8893, with the same `ary` / `gry` / `alz` importance ranking. Logistic Regression, SGD, Decision Tree, and Naive Bayes also match to four decimal places.

The one exception is Hist Gradient Boosting, which lands within about 0.002 of the published row (weighted F1 0.8884 vs 0.8905). Its feature binning over 1.2 M rows depends on floating-point reduction order, which differs between numpy 1.x and 2.x. This does not affect the best model or any conclusion drawn from the table.

Two upper bounds in `requirements.txt` are deliberate rather than cosmetic:

- **`scikit-learn<1.8`**: this one is load-bearing. scikit-learn 1.9 changed the ensemble internals, and under it Random Forest falls to weighted F1 0.9131, which would break the "F1 above 0.94" result reported here. Pinning below 1.8 keeps a fresh clone reproducing the published table. Testing confirmed scikit-learn is the cause rather than numpy, since the headline figures reproduce exactly under scikit-learn 1.7.2 even with numpy 2.5.1.
- **`matplotlib<3.11`**: seaborn 0.13.2 calls a boxplot API that matplotlib 3.11 deprecates, which would otherwise print deprecation warnings on every run.

---

## Acknowledgements

- Data from the [UCI Machine Learning Repository: MHEALTH Dataset](https://archive.ics.uci.edu/ml/datasets/MHEALTH+Dataset)
- Data preprocessing idea adapted from [Kaggle notebook](https://www.kaggle.com/gaurav2022/download-data-from-ucs/output)
- Internship project, July 2025

---

## License

CC0: Public Domain. See [dataset details](https://archive.ics.uci.edu/ml/datasets/MHEALTH+Dataset).

---

**Contact:** Rudranshu Paul
*For more details or questions, open an issue or contact via GitHub.*
