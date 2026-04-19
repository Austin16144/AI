"""
CyberSanskar - Layer 2: Logistic Regression (upgraded from Naive Bayes)
Better precision/recall for toxic content. Same sklearn, no GPU needed.
Retrain: python layer2_ml_model.py train
"""
import os, joblib
from typing import Tuple

MODEL_PATH      = os.path.join(os.path.dirname(__file__), "model_lr.joblib")
VECTORIZER_PATH = os.path.join(os.path.dirname(__file__), "vectorizer.joblib")


def train_model(csv_path="train.csv"):
    import pandas as pd
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import classification_report

    df = pd.read_csv(csv_path).dropna(subset=["comment_text"])

    label_cols = ["toxic","severe_toxic","obscene","threat","insult","identity_hate"]
    df["label"] = df[[c for c in label_cols if c in df.columns]].max(axis=1)

    print(f"Samples: {len(df)} | Toxic ratio: {df['label'].mean():.2%}")

    vectorizer = TfidfVectorizer(
        max_features=50000,
        ngram_range=(1,2),
        stop_words="english",
        min_df=2,
        sublinear_tf=True
    )

    X = vectorizer.fit_transform(df["comment_text"].astype(str))
    y = df["label"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # ✅ MODEL INSIDE FUNCTION
    model = LogisticRegression(C=5, max_iter=200, solver="lbfgs", n_jobs=-1)
    model.fit(X_train, y_train)

    print(classification_report(
        y_test,
        model.predict(X_test),
        target_names=["clean", "toxic"]
    ))

    # ✅ Save both
    print("Saving model...")
    joblib.dump(model, MODEL_PATH)

    print("Saving vectorizer...")
    joblib.dump(vectorizer, VECTORIZER_PATH)

    print(f"Saved model to: {MODEL_PATH}")
    print(f"Saved vectorizer to: {VECTORIZER_PATH}")


def load_model():
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError("Model missing. Run: python layer2_ml_model.py train")

    if not os.path.exists(VECTORIZER_PATH):
        raise FileNotFoundError("Vectorizer missing. Retrain model.")

    model = joblib.load(MODEL_PATH)
    vectorizer = joblib.load(VECTORIZER_PATH)

    return model, vectorizer


def run_layer2(text: str, model=None, vectorizer=None) -> Tuple[str, dict]:
    if model is None:
        model, vectorizer = load_model()

    score = float(model.predict_proba(vectorizer.transform([text]))[0][1])

    if score < 0.50:
        label = "approved"
    elif score < 0.75:
        label = "admin_queue"
    else:
        label = "rejected"

    msgs = {
        "approved":    "Content approved.",
        "admin_queue": f"Borderline (score {score:.2f}). Sent to admin review.",
        "rejected":    f"Toxic content (score {score:.2f}). Rejected.",
    }

    return label, {
        "score": round(score, 4),
        "label": label,
        "confidence": round(max(1-score, score), 4),
        "message": msgs[label]
    }


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == "train":
        train_model(sys.argv[2] if len(sys.argv) > 2 else "train.csv")
    else:
        print("Usage: python layer2_ml_model.py train [path/to/train.csv]")