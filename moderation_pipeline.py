"""
CyberSanskar - Main Moderation Pipeline
Ties Layer 1 (rule-based) + Layer 2 (ML) together.
Exposes a Flask REST API that your Node.js backend calls.

Usage:
    pip install flask scikit-learn joblib pydub SpeechRecognition pymupdf pillow
    python moderation_pipeline.py

Your Node.js backend calls:
    POST http://localhost:5001/moderate
    Body: { "text": "content here" }        ← for direct text
    or
    POST http://localhost:5001/moderate-file
    Form-data: file=<upload>                 ← for file uploads
"""

import os
import sys
import tempfile
from typing import Optional

# ─── Import our modules ───────────────────────────────────────────────────────
from file_converter import convert_to_text
from layer1_filter  import run_layer1
from layer2_ml_model_Revised import run_layer2, load_model

# ─── Core pipeline function ───────────────────────────────────────────────────

_model = None
_vectorizer = None


def _get_model():
    """Lazy-load the ML model once on first use."""
    global _model, _vectorizer
    if _model is None:
        try:
            _model, _vectorizer = load_model()
            print("✅ ML model loaded")
        except FileNotFoundError:
            print("⚠️  ML model not found. Layer 2 will use fallback scoring.")
    return _model, _vectorizer


def moderate_text(text: str, filename: Optional[str] = None) -> dict:
    """
    Full 2-layer pipeline for a text string.

    Returns a result dict that your Node.js backend can store in MongoDB.
    """
    if not text or not text.strip():
        return {
            "verdict":      "error",
            "layer_stopped": None,
            "message":      "Empty content submitted",
            "layer1":       None,
            "layer2":       None,
            "filename":     filename,
        }

    # ── LAYER 1: Rule-based filter ─────────────────────────────────────────
    l1_clean, l1_verdict, l1_details = run_layer1(text)

    if not l1_clean:
        # BLOCKED at Layer 1 — do NOT proceed to Layer 2
        return {
            "verdict":       "blocked",
            "layer_stopped": 1,
            "message":       f"Blocked at Layer 1: {l1_verdict}",
            "layer1": {
                "passed": False,
                "reason": l1_verdict,
                "flags":  l1_details,
            },
            "layer2":   None,
            "filename": filename,
        }

    # ── LAYER 2: ML classifier ─────────────────────────────────────────────
    model, vectorizer = _get_model()
    l2_verdict, l2_result = run_layer2(text, model, vectorizer)

    final_verdict_map = {
        "approved":    "approved",
        "admin_queue": "admin_queue",
        "rejected":    "rejected",
    }

    return {
        "verdict":       final_verdict_map[l2_verdict],
        "layer_stopped": 2,
        "message":       l2_result["message"],
        "layer1": {
            "passed": True,
            "reason": l1_verdict,
            "flags":  l1_details,
        },
        "layer2": {
            "score":      l2_result["score"],
            "label":      l2_result["label"],
            "confidence": l2_result["confidence"],
        },
        "filename": filename,
    }


def moderate_file(filepath: str) -> dict:
    """
    Full pipeline starting from a file.
    Converts to text first, then runs both layers.
    """
    # Step 1: Convert to text
    conversion = convert_to_text(filepath)

    if conversion["error"]:
        return {
            "verdict":       "error",
            "layer_stopped": None,
            "message":       f"File conversion failed: {conversion['error']}",
            "file_type":     conversion["file_type"],
            "filename":      os.path.basename(filepath),
            "layer1":        None,
            "layer2":        None,
        }

    if not conversion["extracted_text"].strip():
        return {
            "verdict":       "error",
            "layer_stopped": None,
            "message":       "Could not extract any text from file",
            "file_type":     conversion["file_type"],
            "filename":      os.path.basename(filepath),
            "layer1":        None,
            "layer2":        None,
        }

    # Step 2: Run moderation on extracted text
    result = moderate_text(
        text=conversion["extracted_text"],
        filename=os.path.basename(filepath)
    )
    result["file_type"]     = conversion["file_type"]
    result["char_count"]    = conversion["char_count"]
    result["extracted_text_preview"] = conversion["extracted_text"][:200]

    return result


# ─── Flask REST API ────────────────────────────────────────────────────────────

def create_app():
    from flask import Flask, request, jsonify
    app = Flask(__name__)

    @app.route("/health", methods=["GET"])
    def health():
        return jsonify({"status": "ok", "service": "CyberSanskar Moderation API"})

    @app.route("/moderate", methods=["POST"])
    def moderate_text_endpoint():
        """
        Moderate plain text.
        Body: { "text": "content to check" }
        """
        data = request.get_json()
        if not data or "text" not in data:
            return jsonify({"error": "Missing 'text' field"}), 400

        result = moderate_text(data["text"])
        return jsonify(result)

    @app.route("/moderate-file", methods=["POST"])
    def moderate_file_endpoint():
        """
        Moderate an uploaded file (text, audio, video, image).
        Form-data: file=<upload>
        """
        if "file" not in request.files:
            return jsonify({"error": "No file uploaded"}), 400

        f = request.files["file"]
        if f.filename == "":
            return jsonify({"error": "No file selected"}), 400

        # Save to temp location
        suffix = os.path.splitext(f.filename)[1]
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            f.save(tmp.name)
            tmp_path = tmp.name

        try:
            result = moderate_file(tmp_path)
        finally:
            if os.path.exists(tmp_path):
                os.unlink(tmp_path)

        return jsonify(result)

    return app


# ─── CLI test mode ─────────────────────────────────────────────────────────────

def _cli_test():
    print("\n=== CyberSanskar Moderation Pipeline - CLI Test ===\n")

    test_cases = [
        ("This is a great photography tutorial. Very helpful!", "clean text"),
        ("Buy now!!! FREE MONEY http://a.com http://b.com http://c.com", "spam"),
        ("I hate all those people, kill them all.", "hate speech"),
        ("This documentary explores environmental challenges in urban areas.", "clean article"),
        ("You are so stupid and worthless, nobody likes you.", "mild toxic"),
    ]

    for text, label in test_cases:
        result = moderate_text(text)
        verdict   = result["verdict"].upper()
        layer     = result["layer_stopped"]
        message   = result["message"][:70]

        print(f"[{label}]")
        print(f"  Verdict : {verdict}  (stopped at layer {layer})")
        print(f"  Message : {message}")
        if result["layer2"]:
            print(f"  ML score: {result['layer2']['score']}")
        print()


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "test":
        _cli_test()
    else:
        # Start Flask server
        _get_model()  # preload model on startup
        app = create_app()
        print("\n🚀 CyberSanskar Moderation API running on http://localhost:5001")
        print("   POST /moderate       → moderate plain text")
        print("   POST /moderate-file  → moderate uploaded file\n")
        app.run(host="0.0.0.0", port=5001, debug=False)
