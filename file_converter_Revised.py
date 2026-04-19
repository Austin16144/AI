"""
CyberSanskar - File Converter (video + image complete)
Converts any uploaded file → plain text for moderation pipeline.

Install:
  pip install pymupdf SpeechRecognition pydub openai-whisper pytesseract pillow opencv-python
  sudo apt install ffmpeg tesseract-ocr
"""
import os, tempfile, mimetypes
from pathlib import Path


def get_file_type(filepath: str) -> str:
    mime, _ = mimetypes.guess_type(filepath)
    ext = Path(filepath).suffix.lower()
    ext_map = {
        ".txt":"text/plain", ".pdf":"application/pdf",
        ".mp3":"audio/mpeg", ".wav":"audio/wav", ".ogg":"audio/ogg", ".m4a":"audio/mp4",
        ".mp4":"video/mp4", ".avi":"video/x-msvideo",
        ".mkv":"video/x-matroska", ".mov":"video/quicktime",
        ".jpg":"image/jpeg", ".jpeg":"image/jpeg", ".png":"image/png", ".webp":"image/webp",
    }
    mime = mime or ext_map.get(ext, "unknown")
    if mime.startswith("text") or "pdf" in mime:  return "text"
    if mime.startswith("audio"):                   return "audio"
    if mime.startswith("video"):                   return "video"
    if mime.startswith("image"):                   return "image"
    return "unknown"


# ── Text / PDF ────────────────────────────────────────────────────────────────

def extract_from_text(filepath: str) -> str:
    ext = Path(filepath).suffix.lower()
    if ext == ".pdf":
        try:
            import fitz  # pymupdf
            return "\n".join(page.get_text() for page in fitz.open(filepath)).strip()
        except ImportError:
            return "[PDF needs: pip install pymupdf]"
    with open(filepath, "r", encoding="utf-8", errors="ignore") as f:
        return f.read()


# ── Audio ─────────────────────────────────────────────────────────────────────

def extract_from_audio(filepath: str) -> str:
    """
    Uses OpenAI Whisper (local, free, no API key needed).
    Much better than SpeechRecognition for real content.
    pip install openai-whisper
    """
    try:
        import whisper
        model = whisper.load_model("base")   # 'base' = fast, good enough
        result = model.transcribe(filepath)
        return result["text"].strip()
    except ImportError:
        # Fallback to SpeechRecognition
        try:
            import speech_recognition as sr
            from pydub import AudioSegment

            ext = Path(filepath).suffix.lower()
            if ext != ".wav":
                tmp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
                AudioSegment.from_file(filepath).export(tmp.name, format="wav")
                wav_path = tmp.name
            else:
                wav_path = filepath

            r = sr.Recognizer()
            with sr.AudioFile(wav_path) as src:
                audio = r.record(src)
            text = r.recognize_google(audio)
            if wav_path != filepath: os.unlink(wav_path)
            return text
        except Exception as e:
            return f"[Audio extraction failed: {e}]"


# ── Video ─────────────────────────────────────────────────────────────────────

def extract_from_video(filepath: str) -> str:
    """
    Two-step video extraction (from Paper 3 - multimodal moderation):
      1. Audio track → Whisper transcription (spoken words)
      2. Frame sampling every 5s → Tesseract OCR (on-screen text)
    """
    parts = []

    # ── Step 1: Extract audio and transcribe ──
    try:
        from pydub import AudioSegment
        tmp_audio = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
        AudioSegment.from_file(filepath).export(tmp_audio.name, format="wav")
        spoken = extract_from_audio(tmp_audio.name)
        os.unlink(tmp_audio.name)
        if spoken and not spoken.startswith("["):
            parts.append(f"[SPOKEN] {spoken}")
    except Exception as e:
        parts.append(f"[SPOKEN] extraction failed: {str(e)[:60]}")

    # ── Step 2: Sample frames and OCR ──
    try:
        import cv2
        from PIL import Image
        import pytesseract
        import numpy as np

        cap = cv2.VideoCapture(filepath)
        fps = cap.get(cv2.CAP_PROP_FPS) or 24
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        step  = int(fps * 5)          # 1 frame every 5 seconds
        seen  = set()
        ocr_texts = []

        for idx in range(0, total, step):
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ret, frame = cap.read()
            if not ret: break

            # Preprocess: grayscale + threshold improves OCR accuracy
            gray   = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            _, bw  = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            text   = pytesseract.image_to_string(Image.fromarray(bw)).strip()

            if text and len(text) > 4 and text not in seen:
                seen.add(text)
                ocr_texts.append(text)

        cap.release()
        if ocr_texts:
            parts.append(f"[ON-SCREEN] {' | '.join(ocr_texts)}")

    except Exception as e:
        parts.append(f"[ON-SCREEN] extraction failed: {str(e)[:60]}")

    return "\n".join(parts) or "[No text extracted from video]"


# ── Image ─────────────────────────────────────────────────────────────────────

def extract_from_image(filepath: str) -> str:
    """
    OCR on uploaded images.
    Preprocessing (grayscale + threshold) improves accuracy on low-contrast images.
    """
    try:
        import cv2
        import pytesseract
        from PIL import Image
        import numpy as np

        img  = cv2.imread(filepath)
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        _, bw = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        text = pytesseract.image_to_string(Image.fromarray(bw)).strip()
        return text or "[No text found in image]"

    except ImportError:
        # Fallback: PIL only
        try:
            import pytesseract
            from PIL import Image
            return pytesseract.image_to_string(Image.open(filepath)).strip()
        except Exception as e:
            return f"[Image OCR failed: {e}]"


# ── Master converter ──────────────────────────────────────────────────────────

def convert_to_text(filepath: str) -> dict:
    """
    Call this on any uploaded file.
    Returns: { file_type, extracted_text, char_count, error }
    """
    file_type = get_file_type(filepath)
    text = ""
    error = None

    try:
        if file_type == "text":   text = extract_from_text(filepath)
        elif file_type == "audio": text = extract_from_audio(filepath)
        elif file_type == "video": text = extract_from_video(filepath)
        elif file_type == "image": text = extract_from_image(filepath)
        else: error = f"Unsupported type: {Path(filepath).suffix}"
    except Exception as e:
        error = str(e)

    return {"file_type": file_type, "extracted_text": text,
            "char_count": len(text), "error": error}


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1:
        r = convert_to_text(sys.argv[1])
        print(f"Type   : {r['file_type']}")
        print(f"Chars  : {r['char_count']}")
        print(f"Error  : {r['error']}")
        print(f"Text   :\n{r['extracted_text'][:400]}")
    else:
        print("Usage: python file_converter.py <filepath>")
