import os
import re
import whisper
import subprocess
from flask import Flask, render_template, request, send_file, jsonify
from googletrans import Translator
from gtts import gTTS
from gtts.lang import tts_langs

app = Flask(__name__)
model = whisper.load_model("base")

UPLOAD_FOLDER = "uploads"
OUTPUT_FOLDER = "outputs"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(OUTPUT_FOLDER, exist_ok=True)

#  GTTS uses slightly different language codes for some languages, so we map them here.
GTTS_LANG_MAP = {"zh-cn": "zh", "zh-tw": "zh-TW", "pt-br": "pt"}

# Helper function to format seconds into VTT time format (HH:MM:SS.mmm)
def format_vtt_time(seconds):
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = seconds % 60
    return f"{h:02d}:{m:02d}:{s:06.3f}"

# This function splits translated text into small chunks suitable for YouTube-style captions.
def split_into_chunks(text, max_chars=60):
    """
    Split translated text into small display chunks (~60 chars max),
    breaking at natural points: punctuation, then spaces.
    This mimics YouTube auto-captions which show 1-2 short lines at a time.
    """

    # Step 1: Split on sentence-ending punctuation first
    # Handles: English . ! ? | Hindi । | Kannada/Telugu ।  | Arabic ؟ ۔
    sentence_endings = r'(?<=[.।!?؟۔\n])\s+'
    sentences = [s.strip() for s in re.split(sentence_endings, text) if s.strip()]

    chunks = []
    for sentence in sentences:
        if len(sentence) <= max_chars:
            chunks.append(sentence)
        else:
            # Split long sentence into word-based chunks of max_chars
            words = sentence.split()
            current = ""
            for word in words:
                if not current:
                    current = word
                elif len(current) + 1 + len(word) <= max_chars:
                    current += " " + word
                else:
                    if current:
                        chunks.append(current)
                    current = word
            if current:
                chunks.append(current)

    return [c for c in chunks if c.strip()]

# This function generates VTT subtitles from the translated text, allocating display time proportional to character count.
def generate_vtt_from_translated_text(translated_text, tts_audio_path, output_path):
    """
    Generate YouTube-style VTT subtitles from translated text.

    Key insight: Instead of equal time per sentence (which causes all text
    to dump at once), we allocate time PROPORTIONAL TO CHARACTER COUNT.
    Longer chunks get more display time, shorter ones get less —
    exactly how YouTube times its auto-captions.

    Why NOT Whisper:
    - base model romanizes Indic scripts (Hindi → 'Kaaryale' not 'कार्यालय')
    - We already have correct native script from Google Translate
    """

    # Get total audio duration via ffprobe
    probe = subprocess.run([
        "ffprobe", "-v", "error",
        "-show_entries", "format=duration",
        "-of", "default=noprint_wrappers=1:nokey=1",
        tts_audio_path
    ], capture_output=True, text=True)

    try:
        total_duration = float(probe.stdout.strip())
    except Exception:
        total_duration = 60.0

    # Split into small YouTube-style display chunks (~60 chars each)
    chunks = split_into_chunks(translated_text, max_chars=60)
    if not chunks:
        chunks = [translated_text.strip()]

    print(f"📝 Split into {len(chunks)} CC chunks for {total_duration:.1f}s audio")

    # Allocate time proportional to character count
    # Longer text = more reading time. Minimum 0.8s, no maximum cap.
    total_chars = sum(len(c) for c in chunks)

    # Small gap between cues (like YouTube's brief blank between lines)
    gap = 0.06  # 60ms gap between cues

    with open(output_path, "w", encoding="utf-8") as f:
        f.write("WEBVTT\n\n")
        cursor = 0.0
        for i, chunk in enumerate(chunks):
            # Proportional duration based on char count
            proportion = len(chunk) / total_chars
            duration = proportion * total_duration

            # Enforce minimum readable duration (0.8s)
            duration = max(duration, 0.8)

            # Don't exceed remaining time
            remaining = total_duration - cursor
            if duration > remaining:
                duration = remaining
            if duration <= 0:
                break

            start = cursor
            end = cursor + duration - gap
            if end <= start:
                end = start + 0.5

            f.write(f"{format_vtt_time(start)} --> {format_vtt_time(end)}\n{chunk}\n\n")
            cursor += duration

    print(f"✅ VTT written: {len(chunks)} cues, {total_duration:.1f}s → {output_path}")


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/upload", methods=["POST"])
def upload_video():
    try:
        video = request.files["video"]
        filename = video.filename
        video_path = os.path.join(UPLOAD_FOLDER, filename)
        video.save(video_path)
        print(f"✅ Video saved: {video_path}")

        # Check audio stream
        probe = subprocess.run([
            "ffprobe", "-v", "error", "-select_streams", "a",
            "-show_entries", "stream=codec_type",
            "-of", "default=noprint_wrappers=1:nokey=1",
            video_path
        ], capture_output=True, text=True)

        if "audio" not in probe.stdout:
            return jsonify({"status": "error", "message": "no_audio"}), 400

        extracted_audio = os.path.join(OUTPUT_FOLDER, "original_audio.mp3")
        r = subprocess.run([
            "ffmpeg", "-y", "-i", video_path,
            "-q:a", "0", "-map", "a", extracted_audio
        ], capture_output=True, text=True)

        if r.returncode != 0:
            return jsonify({"status": "error", "message": "ffmpeg failed: " + r.stderr}), 500

        print("✅ Audio extracted")

        transcription = model.transcribe(extracted_audio)
        transcript_text = transcription["text"].strip()
        print(f"✅ Transcribed: {transcript_text[:100]}")

        if not transcript_text:
            return jsonify({"status": "error", "message": "no_speech"}), 400

        with open(os.path.join(OUTPUT_FOLDER, "transcript.txt"), "w", encoding="utf-8") as f:
            f.write(transcript_text)

        return jsonify({
            "status": "success",
            "filename": filename,
            "detected_language": transcription.get("language", "unknown")
        })

    except Exception as e:
        import traceback
        print(f"❌ Upload error:\n{traceback.format_exc()}")
        return jsonify({"status": "error", "message": str(e)}), 500


@app.route("/change_language", methods=["POST"])
def change_language():
    try:
        data = request.json
        lang = data["language"]
        filename = data["filename"]

        video_path      = os.path.join(UPLOAD_FOLDER, filename)
        output_video    = os.path.join(OUTPUT_FOLDER, f"video_{lang}.mp4")
        vtt_path        = os.path.join(OUTPUT_FOLDER, f"subs_{lang}.vtt")
        tts_path        = os.path.join(OUTPUT_FOLDER, f"tts_{lang}.mp3")
        translated_path = os.path.join(OUTPUT_FOLDER, f"translated_{lang}.txt")

        # ── Cached video ────────────────────────────────────────────────────
        # Always regenerate VTT from saved translated text (never Whisper)
        # so native script is always correct and chunked properly
        if os.path.exists(output_video):
            print(f"⚡ Cached: {output_video}")
            if os.path.exists(tts_path) and os.path.exists(translated_path):
                with open(translated_path, "r", encoding="utf-8") as f:
                    saved_text = f.read()
                if os.path.exists(vtt_path):
                    os.remove(vtt_path)
                generate_vtt_from_translated_text(saved_text, tts_path, vtt_path)
            return jsonify({
                "status": "success",
                "video": f"/outputs/video_{lang}.mp4",
                "vtt": f"/outputs/subs_{lang}.vtt" if os.path.exists(vtt_path) else None,
                "cached": True
            })

        # ── Fresh request ───────────────────────────────────────────────────

        # 1. Read original transcript
        with open(os.path.join(OUTPUT_FOLDER, "transcript.txt"), "r", encoding="utf-8") as f:
            original_text = f.read()

        # 2. Translate (Google Translate preserves native script automatically)
        translator = Translator()
        translated = translator.translate(original_text, dest=lang)
        translated_text = translated.text
        print(f"✅ Translated ({lang}): {translated_text[:80]}")

        # 3. Save translated text for cache use later
        with open(translated_path, "w", encoding="utf-8") as f:
            f.write(translated_text)

        # 4. TTS audio
        gtts_lang = GTTS_LANG_MAP.get(lang, lang)
        if gtts_lang not in tts_langs():
            return jsonify({"status": "error", "message": f"TTS not available for '{lang}'."}), 400

        tts = gTTS(text=translated_text, lang=gtts_lang)
        tts.save(tts_path)

        if not os.path.exists(tts_path) or os.path.getsize(tts_path) == 0:
            return jsonify({"status": "error", "message": "TTS file empty"}), 500

        print(f"✅ TTS saved: {os.path.getsize(tts_path)} bytes")

        # 5. Generate VTT — native script, YouTube-style chunked timing
        generate_vtt_from_translated_text(translated_text, tts_path, vtt_path)

        # 6. Merge video + dubbed audio
        r = subprocess.run([
            "ffmpeg", "-y",
            "-i", video_path, "-i", tts_path,
            "-map", "0:v:0", "-map", "1:a:0",
            "-c:v", "copy", "-c:a", "aac", "-b:a", "192k",
            "-shortest", output_video
        ], capture_output=True, text=True)

        if r.returncode != 0:
            return jsonify({"status": "error", "message": "ffmpeg merge failed: " + r.stderr}), 500

        print(f"✅ Output video: {os.path.getsize(output_video)} bytes")
        return jsonify({
            "status": "success",
            "video": f"/outputs/video_{lang}.mp4",
            "vtt": f"/outputs/subs_{lang}.vtt",
            "cached": False
        })

    except Exception as e:
        import traceback
        print(f"❌ Error:\n{traceback.format_exc()}")
        return jsonify({"status": "error", "message": str(e)}), 500


@app.route("/outputs/<filename>")
def serve_output(filename):
    filepath = os.path.join(OUTPUT_FOLDER, filename)
    if not os.path.exists(filepath):
        return jsonify({"error": "File not found"}), 404
    if filename.endswith(".vtt"):
        return send_file(filepath, mimetype="text/vtt")
    return send_file(filepath)


@app.route("/video/<filename>")
def serve_video(filename):
    return send_file(os.path.join(UPLOAD_FOLDER, filename))


if __name__ == "__main__":
    app.run(debug=True)