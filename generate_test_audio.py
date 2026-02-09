"""
Generate test audio files from sample dialogues using text-to-speech.

This script converts the sample medical dialogues to audio files
for testing the transcription functionality.

Requirements: pip install pyttsx3 (offline TTS)
or: pip install gtts (Google TTS, requires internet)
"""

import os
from pathlib import Path


def generate_audio_with_gtts():
    """Generate audio using Google Text-to-Speech (requires internet)."""
    try:
        from gtts import gTTS
    except ImportError:
        print("Installing gTTS...")
        os.system("pip install gtts")
        from gtts import gTTS

    from src.asr.transcription import transcribe_audio_mock

    # Create audio directory
    audio_dir = Path("data/audio_samples")
    audio_dir.mkdir(parents=True, exist_ok=True)

    scenarios = ["default", "diabetes", "ankle_sprain"]

    for scenario in scenarios:
        print(f"\nGenerating audio for scenario: {scenario}")

        # Get the dialogue
        dialogue = transcribe_audio_mock(scenario)

        # Generate audio
        output_file = audio_dir / f"{scenario}.mp3"

        # Use gTTS to create audio
        tts = gTTS(text=dialogue, lang='en', slow=False)
        tts.save(str(output_file))

        print(f"  ✓ Saved to: {output_file}")
        print(f"  Duration: ~{len(dialogue.split())/150:.1f} minutes (estimated)")

    print("\n✓ All audio files generated!")
    print(f"  Location: {audio_dir.absolute()}")
    print("\nYou can now test the transcription with these files in the Streamlit app.")


def generate_audio_with_pyttsx3():
    """Generate audio using pyttsx3 (offline, lower quality)."""
    try:
        import pyttsx3
    except ImportError:
        print("Installing pyttsx3...")
        os.system("pip install pyttsx3")
        import pyttsx3

    from src.asr.transcription import transcribe_audio_mock

    # Initialize TTS engine
    engine = pyttsx3.init()

    # Set properties
    engine.setProperty('rate', 150)  # Speed
    engine.setProperty('volume', 0.9)  # Volume

    # Create audio directory
    audio_dir = Path("data/audio_samples")
    audio_dir.mkdir(parents=True, exist_ok=True)

    scenarios = ["default", "diabetes", "ankle_sprain"]

    for scenario in scenarios:
        print(f"\nGenerating audio for scenario: {scenario}")

        # Get the dialogue
        dialogue = transcribe_audio_mock(scenario)

        # Generate audio
        output_file = audio_dir / f"{scenario}.wav"

        # Use pyttsx3 to create audio
        engine.save_to_file(dialogue, str(output_file))
        engine.runAndWait()

        print(f"  ✓ Saved to: {output_file}")

    print("\n✓ All audio files generated!")
    print(f"  Location: {audio_dir.absolute()}")
    print("\nYou can now test the transcription with these files in the Streamlit app.")


if __name__ == "__main__":
    print("=" * 60)
    print("Medical Scribe - Test Audio Generator")
    print("=" * 60)

    print("\nChoose TTS method:")
    print("1. Google TTS (gTTS) - Better quality, requires internet")
    print("2. pyttsx3 - Offline, lower quality")

    choice = input("\nEnter choice (1 or 2) [default: 1]: ").strip() or "1"

    if choice == "1":
        print("\nUsing Google TTS...")
        generate_audio_with_gtts()
    else:
        print("\nUsing pyttsx3...")
        generate_audio_with_pyttsx3()
