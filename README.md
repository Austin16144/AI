# CyberSanskar - 2-Layer Content Moderation System
# Paper references: FAIRMod (IEEE 2024), Real-Time Content Moderation (ResearchGate 2024)

## Files
- layer1_filter.py        → Rule-based filter (no ML, very fast)
- layer2_ml_model.py      → Naive Bayes ML classifier
- file_converter.py       → Converts audio/video/image → text
- moderation_pipeline.py  → Main pipeline + Flask API
- moderationMiddleware.js → Node.js integration

## Setup

### 1. Install Python dependencies
pip install flask scikit-learn joblib pandas numpy pymupdf \
            SpeechRecognition pydub pytesseract pillow opencv-python

### 2. Install system dependencies (Ubuntu/Debian)
sudo apt install ffmpeg tesseract-ocr

### 3. Train the ML model (one-time)
# Download Jigsaw dataset from Kaggle: https://www.kaggle.com/c/jigsaw-toxic-comment-classification-challenge
# Place train.csv in this folder, then:
python layer2_ml_model.py train

### 4. Start the API server
python moderation_pipeline.py

### 5. Test the pipeline
python moderation_pipeline.py test

## How it works

LAYER 1 (Rule-Based) — runs on ALL content
  - Profanity blocklist check
  - Hate speech regex patterns
  - Spam detection (links, repeated words)
  - Self-harm pattern detection
  → BLOCKED immediately if flagged

LAYER 2 (ML Naive Bayes) — runs ONLY if Layer 1 passes
  - TF-IDF vectorization
  - Naive Bayes classifier trained on Jigsaw dataset
  - score < 0.50  → APPROVED
  - score 0.50–0.75 → ADMIN QUEUE
  - score > 0.75  → REJECTED

FILE SUPPORT
  - .txt, .pdf         → text extraction
  - .mp3, .wav         → speech-to-text
  - .mp4, .avi, .mkv   → audio track transcription + OCR on frames
  - .jpg, .png         → OCR

## MongoDB schema addition
Add to your Post model:
  moderationStatus: { type: String, enum: ['approved','pending_review','rejected','not_checked'], default: 'not_checked' }
  moderationScore:  { type: Number, default: null }
  moderationLayer:  { type: Number, default: null }  // which layer caught it
