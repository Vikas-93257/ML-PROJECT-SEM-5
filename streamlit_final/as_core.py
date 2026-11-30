"""
ActivitySense - shared prediction core.

Loads final_model.joblib ONCE and turns either an uploaded CSV or a pasted
string of 561 numbers into a prediction.
"""

import io
import os

import joblib
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))

LABELS = [
    "WALKING",
    "WALKING UPSTAIRS",
    "WALKING DOWNSTAIRS",
    "SITTING",
    "STANDING",
    "LAYING",
]

N_FEATURES = 561


def load_model():
    """Load the 27 KB pickled LogisticRegression."""
    return joblib.load(os.path.join(HERE, "final_model.joblib"))


def parse_pasted(text):
    """Turn '0.1, 0.2, 0.3 ...' into a numpy array of floats.

    Accepts commas, spaces, tabs and newlines. Returns a 1-D array.
    """
    if not text:
        return np.array([], dtype=float)

    cleaned = text.replace(",", " ").replace("\t", " ").replace("\n", " ")
    parts = cleaned.split()
    values = []
    for p in parts:
        values.append(float(p))
    return np.array(values, dtype=float)


def parse_csv(file_bytes):
    """Turn an uploaded CSV into a numpy array of floats.

    The file must hold exactly ONE window, so one row of 561 numbers.
    A single header row is tolerated and dropped.
    """
    raw = file_bytes.decode("utf-8", errors="replace")
    lines = [ln for ln in raw.splitlines() if ln.strip() != ""]

    if len(lines) == 0:
        raise ValueError("The file is empty.")

    first = lines[0].replace(",", " ").replace("\t", " ").split()

    # Header detection. Two cases are common in the wild:
    #   1. named columns      -> "a, b, c"          (not numbers at all)
    #   2. exported indices   -> "0, 1, 2, ... 560" (numbers, but no decimals)
    # Real feature values are floats like -0.9958, so "all integers" means header.
    def is_plain_int(token):
        body = token[1:] if token.startswith("-") else token
        return body.isdigit()

    all_int = True
    for t in first:
        if not is_plain_int(t):
            all_int = False
            break

    try:
        float(first[0])
        looks_numeric = True
    except ValueError:
        looks_numeric = False

    header = (not looks_numeric) or all_int

    body = lines[1:] if header else lines

    if len(body) != 1:
        raise ValueError(
            "Expected exactly one row of 561 numbers, found "
            + str(len(body))
            + " data rows. This app classifies one 2.56 second window at a time."
        )

    row = body[0].replace(",", " ").replace("\t", " ").split()
    values = []
    for token in row:
        values.append(float(token))
    return np.array(values, dtype=float)


def check_vector(vec):
    """Raise a friendly error unless the vector is exactly 561 finite numbers."""
    if len(vec) != N_FEATURES:
        raise ValueError(
            "Need exactly "
            + str(N_FEATURES)
            + " numbers, got "
            + str(len(vec))
            + ". One UCI HAR window is 561 summary features, never more or fewer."
        )
    if not np.all(np.isfinite(vec)):
        raise ValueError("Some values are NaN or infinite. Check the file.")


def predict(model, vec):
    """Run the model and return a tidy dict the UI can render directly."""
    check_vector(vec)

    # pass a plain 2-D numpy array: the model was fitted on numpy, not a
    # DataFrame, so this keeps notebook parity and avoids a feature-name warning
    arr = np.asarray(vec, dtype=float).reshape(1, N_FEATURES)

    proba = model.predict_proba(arr)[0]
    classes = [int(c) for c in model.classes_]

    order = np.argsort(proba)[::-1]

    ranked = []
    for i in order:
        ranked.append(
            {
                "label": LABELS[classes[i] - 1],
                "code": classes[i],
                "p": float(proba[i]),
            }
        )

    top = ranked[0]

    return {
        "predicted": top["label"],
        "confidence": top["p"],
        "ranked": ranked,
        "probabilities": {r["label"]: r["p"] for r in ranked},
    }
