# ActivitySense — Human Activity Recognition

A machine-learning project for recognizing six activities from smartphone motion data. The repository includes the Streamlit demo app, its trained model, analysis notebook/export, the UCI HAR dataset, and test-window CSVs.

## Run the app

```bash
cd streamlit_final
python -m pip install -r requirements.txt
streamlit run app.py
```

The app can classify a single 561-feature CSV window or pasted feature vector. See [`streamlit_final/README.md`](streamlit_final/README.md) for usage details and the demo walkthrough. To verify the bundled model and sample predictions:

```bash
cd streamlit_final
python CHECK_FILES.py
```

## Repository contents

- `streamlit_final/` — Streamlit UI, inference helpers, trained model, metrics, and example windows.
- `TESTING_INPUTS/` — test windows and index CSVs.
- `UCI HAR Dataset/` — source dataset used by the analysis.
- `ActivitySense_HAR.ipynb` — analysis notebook.
- `ActivitySense_HAR.html` — exported notebook/report.

The UCI HAR dataset's accompanying `README.txt` contains its attribution and usage terms. Generated Python caches and macOS `.DS_Store` files are intentionally omitted.
