"""
CHECK_FILES.py  -  run this BEFORE starting the app.

    python CHECK_FILES.py

It verifies every file the app needs and proves the model still predicts
the known answer (window 42 -> STANDING at 70.1%). No internet needed.
"""

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))

GREEN = "\033[92m"
RED = "\033[91m"
DIM = "\033[2m"
RESET = "\033[0m"

# colour only works in a real terminal and on Windows 10+
if os.name == "nt":
    os.system("")

EXPECTED_MODEL_BYTES = 27863
EXPECTED_ACCURACY = 0.9603


def tick(ok, label, detail=""):
    mark = GREEN + "  OK  " + RESET if ok else RED + " FAIL " + RESET
    print(mark + "  " + label + (("  " + DIM + detail + RESET) if detail else ""))
    return ok


def main():
    print()
    print("ActivitySense - file check")
    print("=" * 58)
    print()

    all_ok = True

    # ---- required files ----
    required = [
        ("app.py", "the Streamlit app"),
        ("as_core.py", "model loading + parsing"),
        ("final_model.joblib", "the trained model"),
        ("metrics.json", "accuracy, matrix, comparison"),
        ("example_window_42.csv", "window 42, the 70.1% demo"),
        ("window_1091.csv", "window 1091, the 99.97% demo"),
        ("requirements.txt", "package list"),
    ]

    for name, what in required:
        path = os.path.join(HERE, name)
        exists = os.path.exists(path)
        size = ""
        if exists:
            size = "%d B" % os.path.getsize(path)
        all_ok &= tick(exists, name, "%-14s %s" % (size, what))
        if exists and name == "final_model.joblib":
            actual = os.path.getsize(path)
            if actual != EXPECTED_MODEL_BYTES:
                print(
                    RED
                    + "         wrong size: expected %d B, found %d B"
                    % (EXPECTED_MODEL_BYTES, actual)
                    + RESET
                )
                all_ok = False

    print()
    print("-" * 58)
    print("Model")
    print("-" * 58)

    # ---- load and predict ----
    try:
        import joblib
        import numpy as np

        model = joblib.load(os.path.join(HERE, "final_model.joblib"))
        all_ok &= tick(True, "final_model.joblib loads")
        all_ok &= tick(
            hasattr(model, "predict_proba"), "has predict_proba", "so it can show confidence"
        )
        all_ok &= tick(
            model.n_features_in_ == 561,
            "expects 561 features",
            "found %d" % model.n_features_in_,
        )
        all_ok &= tick(
            len(model.classes_) == 6, "6 classes", str(list(model.classes_))
        )

        # the known-answer test
        csv_path = os.path.join(HERE, "example_window_42.csv")
        if os.path.exists(csv_path) and all_ok:
            import as_core

            with open(csv_path, "rb") as fh:
                vec = as_core.parse_csv(fh.read())
            result = as_core.predict(model, vec)
            got = result["predicted"]
            conf = result["confidence"]

            good = got == "STANDING" and abs(conf - 0.7008) < 0.001
            all_ok &= tick(
                good,
                "known answer: window 42",
                "%s at %.1f%% (expected STANDING 70.1%%)" % (got, conf * 100),
            )

        # second known answer: the overconfident mistake
        csv1091 = os.path.join(HERE, "window_1091.csv")
        if os.path.exists(csv1091) and all_ok:
            import as_core

            with open(csv1091, "rb") as fh:
                vec1091 = as_core.parse_csv(fh.read())
            r2 = as_core.predict(model, vec1091)
            good2 = r2["predicted"] == "STANDING" and abs(r2["confidence"] - 0.9997) < 0.001
            all_ok &= tick(
                good2,
                "known answer: window 1091",
                "%s at %.2f%% (expected STANDING 99.97%%)"
                % (r2["predicted"], r2["confidence"] * 100),
            )

    except ImportError as err:
        print(RED + "  FAIL   missing package: %s" % err.name + RESET)
        print(DIM + "         run: pip install -r requirements.txt" + RESET)
        all_ok = False
    except Exception as err:
        print(RED + "  FAIL   %s" % err + RESET)
        all_ok = False

    print()
    print("-" * 58)
    print("Dataset (optional - only needed for the notebook)")
    print("-" * 58)

    found = False
    for rel in ["UCI HAR Dataset", "../UCI HAR Dataset"]:
        candidate = os.path.join(HERE, rel)
        if os.path.isdir(candidate):
            all_ok &= tick(True, "found", os.path.abspath(candidate))
            found = True
            break
    if not found:
        print(
            DIM
            + "   --   not found. Not required. The app runs from the five files"
            + " above. Only the notebook needs the dataset."
            + RESET
        )

    print()
    print("=" * 58)
    if all_ok:
        print(GREEN + "  All good. Start the app with:" + RESET)
        print()
        print("     streamlit run app.py")
        print()
    else:
        print(RED + "  Fix the FAIL lines above before running the app." + RESET)
        print()
        sys.exit(1)


if __name__ == "__main__":
    main()
