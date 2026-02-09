"""
Transcription Agent - LangGraph Node 1

This agent handles converting audio to text OR accepting pre-provided text.
It's the entry point of our clinical data processing pipeline.
"""

import sys
from pathlib import Path

# Add project root to Python path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.models import MedicalScribeState
from src.asr.transcription import transcribe_audio, is_audio_file
from src.llm_utils import clean_transcript


def transcription_node(state: MedicalScribeState) -> MedicalScribeState:
    """
    LangGraph node function for transcription.

    This node:
    1. Checks if audio_path is provided → transcribe it
    2. Otherwise uses input_text directly
    3. Cleans and normalizes the transcript
    4. Updates state with the transcript

    Args:
        state: Current MedicalScribeState

    Returns:
        Updated MedicalScribeState with transcript populated
    """
    import sys
    print("\n" + "="*60, flush=True)
    print("📝 STEP 1/4: Processing Transcript", flush=True)
    print("="*60, flush=True)
    sys.stdout.flush()

    state.add_log("transcription_agent", "started", {
        "has_audio": state.audio_path is not None,
        "has_text": state.input_text is not None
    })

    try:
        # Case 1: Audio file provided
        if state.audio_path:
            if not is_audio_file(state.audio_path):
                state.error = f"File does not appear to be audio: {state.audio_path}"
                state.add_log("transcription_agent", "error", {"message": state.error})
                return state

            try:
                raw_transcript = transcribe_audio(state.audio_path)
                state.add_log("transcription_agent", "transcribed_audio", {
                    "audio_path": state.audio_path,
                    "transcript_length": len(raw_transcript)
                })
            except NotImplementedError as e:
                # ASR not implemented - this is expected in the stub version
                state.error = str(e)
                state.add_log("transcription_agent", "asr_not_implemented", {
                    "message": "ASR is a stub - please provide text input instead"
                })
                return state
            except Exception as e:
                state.error = f"Transcription failed: {str(e)}"
                state.add_log("transcription_agent", "error", {"message": state.error})
                return state

        # Case 2: Text input provided directly
        elif state.input_text:
            raw_transcript = state.input_text
            state.add_log("transcription_agent", "used_text_input", {
                "transcript_length": len(raw_transcript)
            })

        # Case 3: Neither provided - error
        else:
            state.error = "No audio_path or input_text provided"
            state.add_log("transcription_agent", "error", {"message": state.error})
            return state

        # Clean and normalize the transcript
        cleaned_transcript = clean_transcript(raw_transcript)
        state.transcript = cleaned_transcript

        print(f"✅ Transcript ready! ({len(cleaned_transcript)} characters)", flush=True)
        sys.stdout.flush()

        state.add_log("transcription_agent", "completed", {
            "transcript_length": len(cleaned_transcript),
            "preview": cleaned_transcript[:100] + "..."
        })

    except Exception as e:
        state.error = f"Unexpected error in transcription: {str(e)}"
        state.add_log("transcription_agent", "error", {"message": state.error})

    return state


if __name__ == "__main__":
    # Test the transcription node
    print("Testing transcription node...")

    # Test with text input
    test_state = MedicalScribeState(
        input_text="Doctor: Hello! Patient: Hi, I have a cough."
    )

    result_state = transcription_node(test_state)

    if result_state.transcript:
        print(f"✓ Transcript generated: {result_state.transcript[:50]}...")
        print(f"✓ Logs: {len(result_state.logs)} entries")
    else:
        print(f"✗ Error: {result_state.error}")

    print("\n✓ Transcription agent tested!")
