"""
CyberSanskar - File Type Converter
Paper reference: Real-Time Content Moderation (ResearchGate 2024)
                 - audio analysis, NLP on text, video frame extraction

Converts any uploaded file to plain text so both layers can process it.
Supports: .txt, .pdf, .mp3, .wav, .mp4, .avi, .mkv, .jpg, .png
"""

import os
import mimetypes
from pathlib import Path


def get_file_type(filepath: str) -> str:
    """Returns 'text', 'audio', 'video', or 'image'."""
    mime, _ = mimetypes.guess_type(filepath)
    if mime is None:
        ext = Path(filepath).suffix.lower()
        mime_map = {
            ".txt": "text/plain", ".pdf": "application/pdf",
            ".mp3": "audio/mpeg", ".wav": "audio/wav", ".ogg": "audio/ogg",
            ".mp4": "video/mp4", ".avi": "video/x-msvideo",
            ".mkv": "video/x-matroska", ".mov": "video/quicktime",
            ".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".png": "image/png",
        }
        mime = mime_map.get(ext, "unknown")

    if mime.startswith("text") or mime == "application/pdf":
        return "text"
    elif mime.startswith("audio"):
        return "audio"
    elif mime.startswith("video"):
        return "video"
    elif mime.startswith("image"):
        return "image"
    return "unknown"


def extract_text_from_textfile(filepath: str) -> str:
    """Read plain .txt file."""
    with open(filepath, "r", encoding="utf-8", errors="ignore") as f:
        return f.read()


def extract_text_from_pdf(filepath: str) -> str:
    """Extract text from PDF using PyMuPDF (fitz)."""
    try:
        import fitz  # pip install pymupdf
        doc = fitz.open(filepath)
        text = ""
        for page in doc:
            text += page.get_text()
        return text.strip()
    except ImportError:
        return "[PDF extraction requires: pip install pymupdf]"


def extract_text_from_audio(filepath: str) -> str:
    """
    Convert audio to text using SpeechRecognition + pydub.
    Install: pip install SpeechRecognition pydub
    Also needs: ffmpeg installed on system
    """
    try:
        import speech_recognition as sr
        from pydub import AudioSegment
        import tempfile

        # Convert to WAV if not already
        ext = Path(filepath).suffix.lower()
        if ext != ".wav":
            audio = AudioSegment.from_file(filepath)
            tmp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
            audio.export(tmp.name, format="wav")
            wav_path = tmp.name
        else:
            wav_path = filepath

        recognizer = sr.Recognizer()
        with sr.AudioFile(wav_path) as source:
            audio_data = recognizer.record(source)
            text = recognizer.recognize_google(audio_data)

        if wav_path != filepath:
            os.unlink(wav_path)

        return text

    except ImportError:
        return "[Audio extraction requires: pip install SpeechRecognition pydub  +  ffmpeg]"
    except Exception as e:
        return f"[Audio extraction failed: {str(e)}]"


def extract_text_from_video(filepath: str) -> str:
    """
    Extract text from video two ways:
    1. Audio track → speech-to-text (spoken content)
    2. Frame sampling → OCR (text visible in video frames)

    Install: pip install opencv-python pytesseract pillow pydub SpeechRecognition
    Also needs: ffmpeg + tesseract-ocr installed on system
    """
    result_parts = []

    # ── Part 1: Extract audio track and transcribe ──
    try:
        from pydub import AudioSegment
        import tempfile

        audio = AudioSegment.from_file(filepath)
        tmp_audio = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
        audio.export(tmp_audio.name, format="wav")

        import speech_recognition as sr
        recognizer = sr.Recognizer()
        with sr.AudioFile(tmp_audio.name) as source:
            audio_data = recognizer.record(source)
            spoken_text = recognizer.recognize_google(audio_data)
            result_parts.append(f"[SPOKEN]: {spoken_text}")

        os.unlink(tmp_audio.name)

    except Exception as e:
        result_parts.append(f"[SPOKEN]: extraction skipped ({str(e)[:50]})")

    # ── Part 2: Sample frames and OCR ──
    try:
        import cv2
        from PIL import Image
        import pytesseract
        import numpy as np
        import tempfile

        cap = cv2.VideoCapture(filepath)
        fps = cap.get(cv2.CAP_PROP_FPS) or 24
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        # Sample 1 frame every 5 seconds
        sample_interval = int(fps * 5)
        ocr_texts = []
        frame_idx = 0

        while cap.isOpened() and frame_idx < total_frames:
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
            ret, frame = cap.read()
            if not ret:
                break

            # OCR the frame
            pil_img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            text = pytesseract.image_to_string(pil_img).strip()
            if text and len(text) > 3:  # ignore noise
                ocr_texts.append(text)

            frame_idx += sample_interval

        cap.release()

        if ocr_texts:
            result_parts.append(f"[ON-SCREEN TEXT]: {' | '.join(set(ocr_texts))}")

    except Exception as e:
        result_parts.append(f"[ON-SCREEN TEXT]: extraction skipped ({str(e)[:50]})")

    return "\n".join(result_parts) if result_parts else "[No text could be extracted]"


def extract_text_from_image(filepath: str) -> str:
    """OCR on images using pytesseract."""
    try:
        from PIL import Image
        import pytesseract
        img = Image.open(filepath)
        return pytesseract.image_to_string(img).strip()
    except ImportError:
        return "[Image OCR requires: pip install pytesseract pillow  +  tesseract-ocr]"
    except Exception as e:
        return f"[Image OCR failed: {str(e)}]"


def convert_to_text(filepath: str) -> dict:
    """
    Master converter. Call this on any uploaded file.
    Returns dict with:
        - file_type: 'text' | 'audio' | 'video' | 'image'
        - extracted_text: the raw text string for moderation
        - error: None or error message
    """
    file_type = get_file_type(filepath)
    text = ""
    error = None

    try:
        ext = Path(filepath).suffix.lower()

        if file_type == "text":
            if ext == ".pdf":
                text = extract_text_from_pdf(filepath)
            else:
                text = extract_text_from_textfile(filepath)

        elif file_type == "audio":
            text = extract_text_from_audio(filepath)

        elif file_type == "video":
            text = extract_text_from_video(filepath)

        elif file_type == "image":
            text = extract_text_from_image(filepath)

        else:
            error = f"Unsupported file type: {file_type}"

    except Exception as e:
        error = str(e)

    return {
        "file_type": file_type,
        "extracted_text": text,
        "char_count": len(text),
        "error": error
    }


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1:
        result = convert_to_text(sys.argv[1])
        print(f"File type  : {result['file_type']}")
        print(f"Char count : {result['char_count']}")
        print(f"Error      : {result['error']}")
        print(f"Text (first 300 chars):\n{result['extracted_text'][:300]}")
    else:
        print("Usage: python file_converter.py <filepath>")
