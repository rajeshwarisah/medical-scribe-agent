"""
Command-line demo interface for the medical scribe agent.

Provides an interactive way to test the system with different inputs.
"""

import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.graph import run_medical_scribe_pipeline
from src.asr.transcription import transcribe_audio_mock
from src.config import Config


def print_banner():
    """Print welcome banner."""
    print("=" * 80)
    print(" " * 20 + "MEDICAL SCRIBE AGENT - DEMO")
    print(" " * 15 + "LangGraph Multi-Agent AI System")
    print("=" * 80)
    print()
    print("⚠️  EDUCATIONAL USE ONLY - NOT FOR CLINICAL USE")
    print()


def print_menu():
    """Print main menu options."""
    print("\nMAIN MENU:")
    print("  1. Run on sample dialogue (pre-loaded cases)")
    print("  2. Enter custom text conversation")
    print("  3. Process audio file (requires ASR setup)")
    print("  4. Show configuration")
    print("  5. Exit")
    print()


def show_configuration():
    """Display current configuration."""
    print("\n" + "=" * 80)
    print("CURRENT CONFIGURATION")
    print("=" * 80)
    print(f"  LLM Provider:    {Config.LLM_PROVIDER}")
    print(f"  Model:           {Config.LLM_MODEL_NAME}")
    print(f"  Temperature:     {Config.LLM_TEMPERATURE}")
    print(f"  Max Tokens:      {Config.LLM_MAX_TOKENS}")
    print("=" * 80)


def display_results(result):
    """Display pipeline results in a formatted way."""
    print("\n" + "=" * 80)
    print("PIPELINE RESULTS")
    print("=" * 80)

    if result.error:
        print(f"\n✗ ERROR: {result.error}")
        return

    # Show transcript
    if result.transcript:
        print(f"\n{'─' * 80}")
        print("TRANSCRIPT")
        print(f"{'─' * 80}")
        print(result.transcript)

    # Show extracted entities
    if result.encounter:
        print(f"\n{'─' * 80}")
        print("EXTRACTED CLINICAL INFORMATION")
        print(f"{'─' * 80}")

        enc = result.encounter

        if enc.chief_complaint:
            print(f"\nChief Complaint: {enc.chief_complaint}")

        if enc.symptoms:
            print(f"\nSymptoms ({len(enc.symptoms)}):")
            for symptom in enc.symptoms:
                details = f"{symptom.severity or 'N/A'}, {symptom.duration or 'N/A'}"
                print(f"  • {symptom.name} ({details})")

        if enc.vital_signs:
            print(f"\nVital Signs ({len(enc.vital_signs)}):")
            for vs in enc.vital_signs:
                print(f"  • {vs.name}: {vs.value}")

        if enc.diagnoses:
            print(f"\nDiagnoses ({len(enc.diagnoses)}):")
            for dx in enc.diagnoses:
                status = f"[{dx.status}]" if dx.status else ""
                print(f"  • {dx.condition} {status}")

        if enc.medications:
            print(f"\nMedications ({len(enc.medications)}):")
            for med in enc.medications:
                details = f"{med.dosage or ''} {med.frequency or ''}".strip()
                print(f"  • {med.name} {details}")

        if enc.test_orders:
            print(f"\nTests Ordered ({len(enc.test_orders)}):")
            for test in enc.test_orders:
                print(f"  • {test.test_name}")

        if enc.follow_up:
            print(f"\nFollow-up:")
            if enc.follow_up.timeframe:
                print(f"  • Timeframe: {enc.follow_up.timeframe}")
            if enc.follow_up.reason:
                print(f"  • Reason: {enc.follow_up.reason}")

    # Show SOAP note
    if result.soap_note:
        print(f"\n{'─' * 80}")
        print("SOAP NOTE")
        print(f"{'─' * 80}")
        print(result.soap_note.to_formatted_string())

    # Show consistency check
    if result.consistency_report:
        print(f"\n{'─' * 80}")
        print("CONSISTENCY CHECK")
        print(f"{'─' * 80}")
        print(f"Is Consistent: {'✓ Yes' if result.consistency_report.is_consistent else '✗ No'}")

        if result.consistency_report.issues_found:
            print(f"\nIssues Found ({len(result.consistency_report.issues_found)}):")
            for i, issue in enumerate(result.consistency_report.issues_found, 1):
                print(f"  {i}. {issue}")

        if result.consistency_report.recommendations:
            print(f"\nRecommendations ({len(result.consistency_report.recommendations)}):")
            for i, rec in enumerate(result.consistency_report.recommendations, 1):
                print(f"  {i}. {rec}")

        if result.consistency_report.was_revised:
            print("\n⚠️  SOAP note was automatically revised based on consistency check")

    # Show execution summary
    print(f"\n{'─' * 80}")
    print(f"EXECUTION SUMMARY")
    print(f"{'─' * 80}")
    print(f"Total steps executed: {len(result.logs)}")

    for log in result.logs:
        print(f"  • {log['agent']}: {log['action']}")

    print("\n" + "=" * 80)


def run_sample_dialogue():
    """Run pipeline on a pre-loaded sample dialogue."""
    print("\nAVAILABLE SAMPLE DIALOGUES:")
    print("  1. Upper respiratory infection (cough and fever)")
    print("  2. Type 2 diabetes follow-up")
    print("  3. Acute ankle sprain")
    print()

    choice = input("Select sample (1-3): ").strip()

    scenario_map = {
        '1': 'default',
        '2': 'diabetes',
        '3': 'ankle_sprain'
    }

    scenario = scenario_map.get(choice)
    if not scenario:
        print("Invalid choice.")
        return

    print(f"\nLoading sample dialogue '{scenario}'...")
    transcript = transcribe_audio_mock(scenario)

    print(f"\nRunning medical scribe pipeline...")
    result = run_medical_scribe_pipeline(input_text=transcript)

    display_results(result)


def run_custom_text():
    """Run pipeline on user-provided text."""
    print("\nENTER CONVERSATION TEXT:")
    print("(Paste a doctor-patient conversation. Press Ctrl+D when done)")
    print("Example format:")
    print("  Doctor: Hello, how are you?")
    print("  Patient: I have a cough.")
    print()

    lines = []
    try:
        while True:
            line = input()
            lines.append(line)
    except EOFError:
        pass

    text = '\n'.join(lines).strip()

    if not text:
        print("\n✗ No text provided.")
        return

    print(f"\nReceived {len(text)} characters of text.")
    print(f"\nRunning medical scribe pipeline...")

    result = run_medical_scribe_pipeline(input_text=text)
    display_results(result)


def run_audio_file():
    """Run pipeline on an audio file."""
    print("\nAUDIO FILE PROCESSING:")
    print("⚠️  Note: ASR is not implemented in this demo version.")
    print("    To use audio, you would need to integrate:")
    print("    - OpenAI Whisper")
    print("    - AssemblyAI")
    print("    - Or another ASR service")
    print()
    print("For this demo, please use option 1 (sample dialogues) or option 2 (custom text).")


def main():
    """Main CLI loop."""
    print_banner()

    # Validate configuration
    try:
        Config.validate()
        print(f"✓ Using {Config.LLM_PROVIDER} with model {Config.LLM_MODEL_NAME}\n")
    except ValueError as e:
        print(f"✗ Configuration error: {e}")
        print("\nPlease check your .env file and ensure you have:")
        print("  1. Set LLM_PROVIDER (anthropic or openai)")
        print("  2. Added the corresponding API key")
        print("  3. Set LLM_MODEL_NAME")
        sys.exit(1)

    # Main loop
    while True:
        print_menu()
        choice = input("Select an option (1-5): ").strip()

        if choice == '1':
            try:
                run_sample_dialogue()
            except Exception as e:
                print(f"\n✗ Error: {e}")
                import traceback
                traceback.print_exc()

        elif choice == '2':
            try:
                run_custom_text()
            except Exception as e:
                print(f"\n✗ Error: {e}")
                import traceback
                traceback.print_exc()

        elif choice == '3':
            run_audio_file()

        elif choice == '4':
            show_configuration()

        elif choice == '5':
            print("\nGoodbye!")
            break

        else:
            print("\n✗ Invalid choice. Please select 1-5.")

        input("\n\nPress Enter to continue...")


if __name__ == "__main__":
    main()
