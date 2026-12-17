"""SMS Spam Classifier — TF-IDF + Logistic Regression vs Multinomial Naive Bayes.

Dataset: UCI SMS Spam Collection (5,574 labeled messages).
Usage:  python train.py
Outputs: metrics to stdout, confusion_matrix.png, model.joblib
"""
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, classification_report,
                             confusion_matrix, f1_score)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

RANDOM_STATE = 42


def load_data(path: str = "SMSSpamCollection") -> pd.DataFrame:
    df = pd.read_csv(path, sep="\t", header=None, names=["label", "text"])
    df["target"] = (df["label"] == "spam").astype(int)
    return df


def build_pipelines() -> dict:
    tfidf = dict(lowercase=True, stop_words="english",
                 ngram_range=(1, 2), sublinear_tf=True, min_df=2)
    return {
        "logistic_regression": Pipeline([
            ("tfidf", TfidfVectorizer(**tfidf)),
            ("clf", LogisticRegression(max_iter=1000, C=10.0,
                                       class_weight="balanced",
                                       random_state=RANDOM_STATE)),
        ]),
        "multinomial_nb": Pipeline([
            ("tfidf", TfidfVectorizer(**tfidf)),
            ("clf", MultinomialNB(alpha=0.1)),
        ]),
    }


def main() -> None:
    df = load_data().drop_duplicates(subset="text")
    x_train, x_test, y_train, y_test = train_test_split(
        df["text"], df["target"], test_size=0.2,
        stratify=df["target"], random_state=RANDOM_STATE)
    print(f"Train: {len(x_train)}  Test: {len(x_test)}  "
          f"Spam ratio: {df['target'].mean():.3f}\n")

    x_fit, x_val, y_fit, y_val = train_test_split(
        x_train, y_train, test_size=0.2, stratify=y_train, random_state=RANDOM_STATE)
    best_name, best_f1, best_model = None, -1.0, None
    for name, pipe in build_pipelines().items():
        pipe.fit(x_fit, y_fit)
        preds = pipe.predict(x_val)
        f1 = f1_score(y_val, preds)
        print(f"=== {name} (validation) ===")
        print(classification_report(y_val, preds,
                                    target_names=["ham", "spam"], digits=3))
        if f1 > best_f1:
            best_name, best_f1, best_model = name, f1, pipe

    best_model.fit(x_train, y_train)
    preds = best_model.predict(x_test)
    test_f1 = f1_score(y_test, preds)
    print("Held-out test results")
    print(classification_report(y_test, preds, target_names=["ham", "spam"], digits=3))
    cm = confusion_matrix(y_test, preds)
    ConfusionMatrixDisplay(cm, display_labels=["ham", "spam"]).plot(
        cmap="Blues", colorbar=False)
    plt.title(f"Confusion Matrix — {best_name} (spam F1={test_f1:.3f})")
    plt.savefig("confusion_matrix.png", dpi=150, bbox_inches="tight")
    joblib.dump(best_model, "model.joblib")
    print(f"Best model: {best_name} (spam F1={test_f1:.3f}) "
          f"-> model.joblib, confusion_matrix.png")


if __name__ == "__main__":
    main()
