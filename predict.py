"""Classify a message from the command line.

Usage:  python predict.py "Free entry! Text WIN to 87121 now"
"""
import sys

import joblib


def main() -> None:
    if len(sys.argv) < 2:
        sys.exit('Usage: python predict.py "your message here"')
    model = joblib.load("model.joblib")
    text = " ".join(sys.argv[1:])
    proba = model.predict_proba([text])[0][1]
    label = "SPAM" if proba >= 0.5 else "HAM"
    print(f"{label}  (spam probability: {proba:.3f})")


if __name__ == "__main__":
    main()
