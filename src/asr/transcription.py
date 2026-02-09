"""
Audio transcription module using OpenAI Whisper.

Implements automatic speech recognition using the openai-whisper library.

Supported audio formats: WAV, MP3, M4A, FLAC, OGG, WMA, AAC
"""

import os
from typing import Optional
from pathlib import Path
import whisper

# Add common ffmpeg locations to PATH
_ffmpeg_paths = [
    str(Path.home() / "bin"),  # ~/bin
    "/usr/local/bin",
    "/opt/homebrew/bin",
    "/usr/bin",
]

# Update PATH to include ffmpeg locations
current_path = os.environ.get("PATH", "")
for path in _ffmpeg_paths:
    if path not in current_path:
        current_path = f"{path}:{current_path}"
os.environ["PATH"] = current_path


# Global model instance (lazy loaded)
_whisper_model = None


def get_whisper_model(model_size: str = "base"):
    """
    Get or initialize the Whisper model.
    Uses a global instance to avoid reloading on every transcription.

    Args:
        model_size: Model size (tiny, base, small, medium, large)

    Returns:
        Whisper model instance
    """
    global _whisper_model

    if _whisper_model is None:
        import sys
        print(f"🔄 Loading Whisper model ({model_size})...", flush=True)
        print("📥 Note: First run will download the model (~150MB for base)", flush=True)
        sys.stdout.flush()

        _whisper_model = whisper.load_model(model_size)

        print("✅ Model loaded successfully!", flush=True)
        sys.stdout.flush()

    return _whisper_model


def transcribe_audio(audio_path: str, model_size: str = "base", language: str = "en") -> str:
    """
    Transcribe audio file to text using OpenAI Whisper.

    Args:
        audio_path: Path to audio file (WAV, MP3, M4A, FLAC, etc.)
        model_size: Whisper model size - "tiny", "base", "small", "medium", or "large"
                   Default is "base" for good speed/accuracy balance
        language: Language code (e.g., "en" for English, "es" for Spanish).
                 Default is "en". Set to None for auto-detection.

    Returns:
        Transcribed text

    Raises:
        FileNotFoundError: If audio file doesn't exist
        Exception: If transcription fails

    Example:
        >>> transcript = transcribe_audio("doctor_visit.mp3")
        >>> print(transcript)
        "Doctor: Hello, how can I help you today? Patient: I have a cough..."
    """
    if not os.path.exists(audio_path):
        raise FileNotFoundError(f"Audio file not found: {audio_path}")

    try:
        import sys

        # Get model instance
        print(f"🎯 Loading Whisper model...", flush=True)
        sys.stdout.flush()
        model = get_whisper_model(model_size)

        print(f"🎤 Transcribing audio file: {os.path.basename(audio_path)}", flush=True)
        if language:
            print(f"🌍 Language: {language}", flush=True)
        else:
            print(f"🌍 Language: Auto-detect", flush=True)
        print(f"⏳ This may take a minute... Please wait...", flush=True)
        sys.stdout.flush()

        # Transcribe the audio
        result = model.transcribe(
            audio_path,
            language=language,  # Use specified language (default: English)
            fp16=False,  # Use FP32 for CPU
            verbose=True,  # Show progress in terminal
        )

        detected_lang = result.get('language', 'unknown')
        print(f"🌍 Detected/Used language: {detected_lang}", flush=True)
        sys.stdout.flush()

        transcript = result["text"].strip()

        print(f"✅ Transcription complete! ({len(transcript)} characters)", flush=True)
        sys.stdout.flush()

        return transcript

    except Exception as e:
        print(f"❌ Transcription error: {str(e)}", flush=True)
        sys.stdout.flush()
        raise Exception(f"Transcription failed: {str(e)}")


def transcribe_audio_mock(scenario: str = "default") -> str:
    """
    Mock transcription for testing without real audio files.

    Args:
        scenario: Which mock scenario to use

    Returns:
        Mock transcript text
    """
    mock_transcripts = {
        "default": """
Doctor: Good morning! What brings you in today?
Patient: Hi doctor. I've been having this persistent cough for about a week now.
Doctor: I see. Can you describe the cough for me?
Patient: It's a dry cough, and it seems to get worse at night. I've also had a low-grade fever.
Doctor: When did the fever start?
Patient: About three days ago. It's not too high, maybe around 100 degrees.
Doctor: Any other symptoms? Sore throat, body aches, difficulty breathing?
Patient: My throat has been a bit scratchy, and I feel more tired than usual.
Doctor: Okay. Let me check your vitals and do a quick examination.
Doctor: Your temperature is 99.8°F, blood pressure is 120 over 80, and your oxygen saturation is 98%. Your lungs sound clear.
Patient: That's good to hear.
Doctor: Based on your symptoms, this looks like a viral upper respiratory infection. I'll prescribe some medication to help with the symptoms.
Patient: Should I be worried?
Doctor: No, this should resolve on its own in about a week. Get plenty of rest and fluids.
Patient: Okay, thank you.
Doctor: I'm prescribing you a cough suppressant and some acetaminophen for the fever. If your symptoms worsen or you develop difficulty breathing, come back immediately.
Patient: Will do. Thanks, doctor.
        """.strip(),

        "diabetes": """
Doctor: Hello! How have you been managing your diabetes?
Patient: Pretty well, I think. I've been checking my blood sugar regularly.
Doctor: That's great. What have your readings been like?
Patient: Usually between 110 and 140 in the morning.
Doctor: Good. Any episodes of hypoglycemia?
Patient: No, nothing like that.
Doctor: How about your diet and exercise?
Patient: I've been walking 30 minutes most days, and trying to watch my carbs.
Doctor: Excellent. Let me check your A1C. Your last one was 7.2 three months ago.
Patient: I'm hoping it's better this time.
Doctor: Your new A1C is 6.8. That's a nice improvement!
Patient: That's great news!
Doctor: Yes, you're doing well. Let's continue your current medication - metformin 1000mg twice daily.
Patient: Should I change anything?
Doctor: Keep up with what you're doing. I'd like to see you back in three months.
        """.strip(),

        "ankle_sprain": """
Doctor: What happened to your ankle?
Patient: I rolled it playing basketball yesterday.
Doctor: Can you walk on it?
Patient: It hurts a lot, but I can put some weight on it.
Doctor: Let me take a look. Any swelling or bruising?
Patient: Yes, it's pretty swollen on the outside.
Doctor: I'm going to examine it. Tell me if anything hurts too much.
Patient: Ouch! Yeah, right there on the outside.
Doctor: Can you move your foot up and down?
Patient: A little bit, but it's painful.
Doctor: Based on the exam, this looks like a grade 2 ankle sprain of the lateral ligaments.
Patient: Do I need an X-ray?
Doctor: Yes, let's get an X-ray to rule out a fracture, just to be safe.
Patient: Okay.
Doctor: I'm also going to give you crutches and an ankle brace. Use ice and elevation.
Patient: How long until I can play sports again?
Doctor: Probably 4-6 weeks. We'll follow up after we see the X-ray results.
        """.strip()
    }

    return mock_transcripts.get(scenario, mock_transcripts["default"])


def is_audio_file(file_path: str) -> bool:
    """
    Check if a file path appears to be an audio file.

    Args:
        file_path: Path to check

    Returns:
        True if file extension suggests audio
    """
    audio_extensions = ['.wav', '.mp3', '.m4a', '.flac', '.ogg', '.wma', '.aac']
    _, ext = os.path.splitext(file_path.lower())
    return ext in audio_extensions


if __name__ == "__main__":
    # Test mock transcription
    print("Testing mock transcription...")

    for scenario in ["default", "diabetes", "ankle_sprain"]:
        transcript = transcribe_audio_mock(scenario)
        print(f"\n{'='*60}")
        print(f"Scenario: {scenario}")
        print(f"{'='*60}")
        print(transcript[:200] + "...")
        print(f"Length: {len(transcript)} characters")

    print("\n✓ Mock transcription working!")
