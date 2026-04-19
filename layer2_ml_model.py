"""
CyberSanskar - Layer 2: ML-Based Classifier
Paper reference: FAIRMod (IEEE 2024) - LSTM-based detection
                 Real-Time Content Moderation (ResearchGate 2024) - NLP pipeline

This layer runs ONLY on content that PASSED Layer 1 (no obvious blocklist hits).
It uses a trained Naive Bayes classifier on the Jigsaw Toxic Comment dataset.

Thresholds (from paper-inspired design):
    score < 0.50  → APPROVED
    score 0.50–0.75 → ADMIN QUEUE (borderline, needs human review)
    score > 0.75  → REJECTED

Install: pip install scikit-learn pandas numpy joblib
Dataset: https://www.kaggle.com/c/jigsaw-toxic-comment-classification-challenge/data
         (place train.csv in same folder as this file)
"""

import os
import joblib
import numpy as np
from typing import Tuple

MODEL_PATH      = os.path.join(os.path.dirname(__file__), "model_nb.joblib")
VECTORIZER_PATH = os.path.join(os.path.dirname(__file__), "vectorizer.joblib")


# ─── Training (run once) ─────────────────────────────────────────────────────

def train_model(csv_path: str = "train.csv"):
    """
    Train a Naive Bayes classifier on Jigsaw dataset.
    Run this ONCE to generate model files.

    Usage: python layer2_ml_model.py train
    """
    import pandas as pd
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.naive_bayes import MultinomialNB
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import classification_report

    print("Loading dataset...")
    df = pd.read_csv(csv_path)

    # Jigsaw has multiple label columns — create a single 'toxic' label
    # (1 if ANY harmful category is flagged)
    label_cols = ["toxic", "severe_toxic", "obscene", "threat", "insult", "identity_hate"]
    available = [c for c in label_cols if c in df.columns]

    if "toxic" in available:
        df["label"] = df[available].max(axis=1)
    else:
        raise ValueError("Could not find label columns in dataset.")

    df = df.dropna(subset=["comment_text"])
    X = df["comment_text"].astype(str)
    y = df["label"]

    print(f"Dataset size: {len(df)} samples")
    print(f"Toxic ratio: {y.mean():.2%}")

    # TF-IDF vectorizer (unigrams + bigrams, max 50k features)
    vectorizer = TfidfVectorizer(
        max_features=50000,
        ngram_range=(1, 2),
        stop_words="english",
        min_df=2
    )

    print("Vectorizing text...")
    X_vec = vectorizer.fit_transform(X)

    X_train, X_test, y_train, y_test = train_test_split(
        X_vec, y, test_size=0.2, random_state=42, stratify=y
    )

    print("Training Naive Bayes model...")
    model = MultinomialNB(alpha=0.1)
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    print("\nEvaluation:")
    print(classification_report(y_test, y_pred, target_names=["clean", "toxic"]))

    # Save model and vectorizer
    joblib.dump(model, MODEL_PATH)
    joblib.dump(vectorizer, VECTORIZER_PATH)
    print(f"\nModel saved to: {MODEL_PATH}")
    print(f"Vectorizer saved to: {VECTORIZER_PATH}")
    return model, vectorizer


# ─── Prediction ──────────────────────────────────────────────────────────────

def load_model():
    """Load saved model and vectorizer from disk."""
    if not os.path.exists(MODEL_PATH) or not os.path.exists(VECTORIZER_PATH):
        raise FileNotFoundError(
            "Model not trained yet. Run: python layer2_ml_model.py train\n"
            "Or use predict_without_model() for a demo with a placeholder."
        )
    model      = joblib.load(MODEL_PATH)
    vectorizer = joblib.load(VECTORIZER_PATH)
    return model, vectorizer


def predict_toxicity(text: str, model=None, vectorizer=None) -> dict:
    """
    Predict toxicity score for a given text.

    Returns:
        {
            score: float (0.0 = clean, 1.0 = highly toxic),
            label: 'approved' | 'admin_queue' | 'rejected',
            confidence: float,
        }
    """
    if model is None or vectorizer is None:
        model, vectorizer = load_model()

    X = vectorizer.transform([text])
    proba = model.predict_proba(X)[0]

    # proba[1] = probability of being toxic
    toxic_score = float(proba[1])

    if toxic_score < 0.50:
        label = "approved"
    elif toxic_score < 0.75:
        label = "admin_queue"
    else:
        label = "rejected"

    return {
        "score": round(toxic_score, 4),
        "label": label,
        "confidence": round(max(proba), 4),
    }


def run_layer2(text: str, model=None, vectorizer=None) -> Tuple[str, dict]:
    """
    Main Layer 2 runner.

    Returns:
        (verdict: str, result_dict: dict)
        verdict = 'approved' | 'admin_queue' | 'rejected'
    """
    result = predict_toxicity(text, model, vectorizer)

    verdict_messages = {
        "approved":    "Content is clean. Approved for publishing.",
        "admin_queue": f"Borderline content (score {result['score']}). Sent to admin review.",
        "rejected":    f"Toxic content detected (score {result['score']}). Rejected.",
    }

    return result["label"], {
        **result,
        "message": verdict_messages[result["label"]]
    }


if __name__ == "__main__":
    import sys

    if len(sys.argv) > 1 and sys.argv[1] == "train":
        csv = sys.argv[2] if len(sys.argv) > 2 else "train.csv"
        train_model(csv)
    else:
        # Quick demo without dataset
        print("Demo mode (model may not be trained yet)\n")
        samples = [
            "This is a wonderful tutorial about React hooks.",
            "You are so dumb I cannot believe it.",
            "This article changed my perspective on climate change.",
        ]
        try:
            for s in samples:
                verdict, result = run_layer2(s)
                print(f"Score: {result['score']:.3f} | {verdict.upper():12} | {s[:60]}")
        except FileNotFoundError as e:
            print(str(e))
