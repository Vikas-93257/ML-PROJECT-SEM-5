# ActivitySense — ML-Based Smartphone Sensor Activity Recognition

A complete end-to-end machine learning pipeline that reads a smartphone's motion signal and
reports what its user is doing: walking, walking upstairs, walking downstairs, sitting,
standing or lying down.

**Course project** — Machine Learning (STAI2103), Jagran Lakecity University, Bhopal
**Faculty** — Dr. Dileep Kumar Singh
**Author** — Vikas Maurya · JLU08982 · Enrolment 2024BTAIE020 · jlu08982@student.jlu.edu.in

**Report:** `Vikas_08982_MLProject.pdf` · **Poster:** `Vikas_08982_MLProject_Poster.pdf` (A3)
**Demo:** `streamlit_final/` — a 28 KB model file, runs offline, no dataset needed

---

## Result

| Model | Accuracy | Macro F1 |
|---|---|---|
| Majority class | 0.182 | 0.051 |
| Hand written rule, unlimited depth | 0.862 | 0.860 |
| Decision tree, depth 8 | 0.868 | 0.865 |
| Random forest, 300 trees | 0.926 | 0.924 |
| **Logistic regression (shipped)** | **0.960** | **0.960** |
| Linear SVM | 0.967 | 0.967 |

All scores are on 2,947 windows from **9 subjects never seen during training**.

The shipped model is logistic regression rather than the marginally better linear SVM, because
only it returns calibrated probabilities — a system that shows its output to a human should be
able to say how sure it is.

---

## Dataset

**UCI Machine Learning Repository, dataset ID 240** — Human Activity Recognition Using Smartphones

https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones

10,299 windows recorded from 30 volunteers wearing a Samsung Galaxy S II on the waist at 50 Hz,
each summarised into 561 features.

A copy of the raw dataset is included in this repository under `UCI HAR Dataset/`, so the notebook
and the app run immediately after cloning, with no download step. The official source link above is
kept for attribution; the dataset's own `README.txt` states its licence.

---

## How to run

**1. Get the repository.** Clone or download it. The folder `UCI HAR Dataset/` is included, so
nothing else has to be fetched:

```
ML-PROJECT-SEM-5/
├── ActivitySense_HAR.ipynb
├── ActivitySense_HAR.html
├── requirements.txt
├── README.md
├── streamlit_final/
├── TESTING_INPUTS/
└── UCI HAR Dataset/
    ├── activity_labels.txt
    ├── features.txt
    ├── train/
    └── test/
```

**2. Install dependencies.**

```bash
pip install -r requirements.txt
```

**3. Run.** Open `ActivitySense_HAR.ipynb` and click **Run All**.

About 10 minutes on a two-core machine. 58 code cells, 18 figures, no errors.
The notebook writes `final_model.joblib` (28 KB) at the end.

---

## What is in this repository

```
ActivitySense_HAR.ipynb     the whole study, 58 cells, every figure already rendered
ActivitySense_HAR.html      the same notebook exported, readable in any browser
streamlit_final/            the working demo app, exactly as demonstrated
TESTING_INPUTS/             the test windows the app was checked against
UCI HAR Dataset/            the original UCI recording, so the notebook runs as it is
README.md  LICENSE  requirements.txt
```

## Run the live demo app

`streamlit_final/` is a complete Streamlit interface around the saved model. It needs no dataset
and no internet: two real test windows travel with it.

```bash
cd streamlit_final
pip install -r requirements.txt
streamlit run app.py
```

It opens at `http://localhost:8501`. On Windows, `START.bat` does the same in one double click.

To verify the files and the model before starting:

```bash
python CHECK_FILES.py
```

That prints a tick for every required file and re-checks two known answers
(window 42 to STANDING at 70.1%, window 1091 to STANDING at 99.97%).

The page has four sections:

| Section | What it shows |
|---|---|
| 01 Predict | Live inference. Upload one CSV row of 561 numbers, or paste them. |
| 02 Accuracy | 96.03 percent held-out accuracy, and recall for each activity, weakest first |
| 03 Errors | The 6x6 confusion matrix and the single failure worth 57 percent of all errors |
| 04 Models | Seven models on one split, and why logistic regression ships over the better SVM |

Both built-in demo windows are deliberate failures. The app shows where the model is wrong and
says why, which is the honest half of a demo.

## TESTING_INPUTS

`windows_index.csv` lists every held-out window with its subject, its true label, and the file
that holds its 561 features. Twelve of those windows are included here, two per activity, so
every class can be exercised without downloading anything.

```
windows_index.csv                       executes in Excel or pandas
ActivitySense_test_windows/             12 CSVs, one window each, space separated
```

Upload any of them into the app with **UPLOAD CSV** and it predicts immediately.

The full set of windows is not stored here. Regenerate them from the dataset with
`ActivitySense_HAR.ipynb`.

---

## What the notebook covers

**Part 1 — Foundations and data preparation**
Load the dataset · understand the 561 features · exploratory data analysis · label and one-hot
encoding · missing values · outliers · feature scaling · train/test discipline

**Part 2 — Supervised learning**
Baselines (majority class, hand written rule ladder) · logistic regression · linear SVM ·
model comparison on one protocol

**Part 3 — Optimization and unsupervised learning**
Batch gradient descent written from scratch · effect of the learning rate · K-Means with elbow
and silhouette · cluster-vs-activity cross tabulation · PCA with and without

**Part 4 — Tree-based models and the final system**
Decision tree (gini, entropy, depth sweep) · GridSearchCV with KFold and cost-complexity pruning ·
random forest · feature importance and selection · the saved model · error analysis · conclusion

---

## Key findings

1. **Machine learning is required.** A hand written rule plateaus at 0.862 no matter how many
   leaves it is given. A learned linear boundary reaches 0.960 to 0.967.
2. **Complexity is not accuracy.** A 300-tree random forest finishes 3.4 points below a single
   linear boundary.
3. **Compression hurts.** PCA costs up to 7 accuracy points; feature selection to 150 features
   costs 3. All 561 features are kept.
4. **The failure is in the features, not the algorithm.** 117 of 2,947 windows are wrong, and 67
   of those are the SITTING/STANDING pair. K-Means, given no labels at all, merges the same two
   activities into one cluster.
5. **The split matters more than the model.** A random split reports 0.981; the official
   subject-wise split reports 0.960.

---

## Honest limitation

Both mobile operating systems already ship an activity recognition API built on a similar
pipeline, and the 561 features are provided by the dataset authors rather than computed here.
This project demonstrates necessity and understanding, not novelty; the natural extension is
on-device windowing and feature extraction so the model can run on live sensor data.

---

## References

- Anguita, D., Ghio, A., Oneto, L., Parra, X., Reyes-Ortiz, J. L. (2013). *A Public Domain Dataset
  for Human Activity Recognition Using Smartphones.* ESANN 2013.
- Pedregosa, F. et al. (2011). *Scikit-learn: Machine Learning in Python.* JMLR 12.
- Breiman, L. (2001). *Random Forests.* Machine Learning 45(1).

## License

MIT — see [LICENSE](LICENSE).
