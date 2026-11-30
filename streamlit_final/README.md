# ActivitySense — Streamlit UI

Human activity recognition from a single 2.56-second smartphone motion
window. 561 features in, one of six activities out, with a calibrated
probability attached.

Vikas Gulab Maurya · JLU08982 · Jagran Lakecity University, Bhopal
ML (STAI2103) · Dr. Dileep Kumar Singh

---

## Run it

```powershell
pip install -r requirements.txt
streamlit run app.py
```

The browser opens at `http://localhost:8501`. Or just double-click
`START.bat` on Windows.

Check the files first if you want:

```powershell
python CHECK_FILES.py
```

That verifies every file and proves the model still answers correctly:
window 42 → STANDING 70.1%, window 1091 → STANDING 99.97%.

---

## What is on the page

One scrolling page, four sections, no tabs.

| Section | What it shows |
|---|---|
| **01 Predict** | Live inference. Upload a CSV or paste 561 numbers. The card shows the prediction, the confidence, the true label and a plain-English reading of what happened. |
| **02 Accuracy** | 96.03% held-out accuracy across 9 unseen subjects, and recall for each of the six activities, weakest first. |
| **03 Errors** | The 6×6 confusion matrix and the one failure that accounts for 57% of all mistakes. |
| **04 Models** | Seven models on the same split. Logistic regression ships because it exposes calibrated probabilities, even though linear SVM scores 0.6 points higher. |

The header nav jumps between sections and the underline follows the scroll.

---

## Two ways to give it a window

**Upload CSV** — a single row of 561 numbers, no header, no label.
`example_window_42.csv` is one. A single header row is tolerated and
dropped automatically.

**Paste 561** — paste the numbers directly, separated by commas, spaces or
newlines. Same thing, no file.

Either way it must be exactly one window. The app classifies one 2.56 s
window at a time; it is not a batch tool.

---

## The demo in four moves

1. Page loads on window 42. **STANDING at 70.1%, true label SITTING.** The
   model is wrong and it is not even confident.
2. Point at the note: nearly a coin toss between two postures.
3. Click **Load window 1091**. **STANDING at 99.97%** — and still wrong.
   Confidence is not correctness.
4. Upload your own CSV. The card switches to **NO TRUE LABEL** and the note
   reads the gap between the top two classes instead.

Both demo windows come from the UCI HAR test set, subjects the model never
saw in training.

---

## Files

| File | What it is |
|---|---|
| `app.py` | The whole UI — one page, four sections, Inter embedded |
| `as_core.py` | Model loading, CSV/paste parsing, prediction |
| `final_model.joblib` | The trained LogisticRegression, 27 KB |
| `metrics.json` | Accuracy, confusion matrix, model comparison |
| `example_window_42.csv` | Demo window 42 → STANDING 70.1% |
| `window_1091.csv` | Demo window 1091 → STANDING 99.97% |
| `CHECK_FILES.py` | Pre-flight check with two known answers |
| `START.bat` | Windows one-click launch |
| `.streamlit/config.toml` | Light theme, no telemetry prompts |

Nothing else is needed. No dataset, no internet, no cache files.

---

## The model in one paragraph

Multinomial logistic regression on 561 UCI HAR summary features, fitted on
7,352 training windows and evaluated on 2,947 windows from 9 subjects that
never appear in training. 96.03% accuracy, macro F1 0.9602, 117 errors.
Sitting is the weak class at 0.880 recall; laying is perfect at 1.000.
57% of all errors are sitting↔standing, which is what the app shows on
purpose — a demo that only shows confident wins teaches nothing.

Linear SVM scores 0.9667 on the same split. It is not shipped because
`decision_function` margins are not probabilities, and the whole point of
this UI is the number next to the prediction.

---

## Requirements

Python 3.10 or newer. `streamlit>=1.36`, `numpy`, `pandas`,
`scikit-learn`, `joblib`. Tested on Python 3.13 with Streamlit 1.67.
