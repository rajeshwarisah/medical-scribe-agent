"""
Summarization Agent - LangGraph Node 3

This agent generates a professional SOAP note from the structured clinical data.
SOAP = Subjective, Objective, Assessment, Plan
"""

import sys
from pathlib import Path

# Add project root to Python path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import json
from src.models import MedicalScribeState, SoapNote
from src.llm_utils import call_llm_with_structured_output, create_soap_note_prompt


def summarization_node(state: MedicalScribeState) -> MedicalScribeState:
    """
    LangGraph node function for SOAP note generation.

    This node:
    1. Takes the structured ClinicalEncounter from state
    2. Prompts an LLM to generate a professional SOAP note
    3. Parses the response into a SoapNote Pydantic model
    4. Updates state

    Args:
        state: Current MedicalScribeState

    Returns:
        Updated MedicalScribeState with soap_note populated
    """
    import sys
    print("\n" + "="*60, flush=True)
    print("📋 STEP 3/4: Generating SOAP Note", flush=True)
    print("="*60, flush=True)
    sys.stdout.flush()

    state.add_log("summarization_agent", "started", {
        "has_encounter": state.encounter is not None,
        "has_transcript": state.transcript is not None
    })

    # Validate we have structured clinical data
    if not state.encounter:
        state.error = "No clinical encounter data available for summarization"
        state.add_log("summarization_agent", "error", {"message": state.error})
        print(f"❌ Error: {state.error}", flush=True)
        sys.stdout.flush()
        return state

    try:
        # Convert encounter to JSON for the prompt
        encounter_json = state.encounter.model_dump_json(indent=2)

        # Create the SOAP note generation prompt
        # We pass the original transcript as well for reference
        prompt = create_soap_note_prompt(
            encounter_json=encounter_json,
            transcript=state.transcript
        )

        state.add_log("summarization_agent", "calling_llm", {
            "prompt_length": len(prompt),
            "encounter_data_size": len(encounter_json)
        })

        print("🤖 Calling LLM to generate SOAP note...", flush=True)
        print("⏳ Please wait (30-60 seconds)...", flush=True)
        sys.stdout.flush()

        # Call LLM with structured output
        system_prompt = """You are an expert medical scribe with years of experience
in clinical documentation. Generate professional, concise, and accurate SOAP notes
that would be suitable for an electronic health record (EHR) system."""

        soap_note = call_llm_with_structured_output(
            prompt=prompt,
            system_prompt=system_prompt,
            model_class=SoapNote,
            temperature=0.0
        )

        state.soap_note = soap_note

        # Log SOAP note metadata
        soap_summary = {
            "subjective_length": len(soap_note.subjective),
            "objective_length": len(soap_note.objective),
            "assessment_length": len(soap_note.assessment),
            "plan_length": len(soap_note.plan),
            "total_length": sum([
                len(soap_note.subjective),
                len(soap_note.objective),
                len(soap_note.assessment),
                len(soap_note.plan)
            ])
        }

        state.add_log("summarization_agent", "completed", soap_summary)

        print("✅ SOAP note generated!", flush=True)
        print(f"   • Subjective: {soap_summary['subjective_length']} chars", flush=True)
        print(f"   • Objective: {soap_summary['objective_length']} chars", flush=True)
        print(f"   • Assessment: {soap_summary['assessment_length']} chars", flush=True)
        print(f"   • Plan: {soap_summary['plan_length']} chars", flush=True)
        sys.stdout.flush()

    except ValueError as e:
        state.error = f"Failed to parse SOAP note response: {str(e)}"
        state.add_log("summarization_agent", "error", {"message": state.error})
    except Exception as e:
        state.error = f"Unexpected error in summarization: {str(e)}"
        state.add_log("summarization_agent", "error", {"message": state.error})

    return state


if __name__ == "__main__":
    # Test the summarization node (requires API key and a populated encounter)
    print("Testing summarization node...")
    print("Note: This test requires a valid LLM API key in .env")

    from src.models import ClinicalEncounter, Symptom, Diagnosis, VitalSign, Medication

    # Create a test encounter
    test_encounter = ClinicalEncounter(
        chief_complaint="Persistent cough and fever",
        symptoms=[
            Symptom(
                name="cough",
                severity="moderate",
                duration="5 days",
                description="Dry cough, worse at night"
            ),
            Symptom(
                name="fever",
                severity="mild",
                duration="3 days",
                description="Low-grade fever"
            )
        ],
        vital_signs=[
            VitalSign(
                name="temperature",
                value="100.4",
                unit="°F"
            )
        ],
        diagnoses=[
            Diagnosis(
                condition="Upper respiratory infection",
                status="suspected"
            )
        ],
        medications=[
            Medication(
                name="Dextromethorphan",
                dosage="10mg",
                frequency="every 6 hours",
                indication="cough suppression"
            ),
            Medication(
                name="Acetaminophen",
                dosage="500mg",
                frequency="every 6 hours as needed",
                indication="fever reduction"
            )
        ]
    )

    test_state = MedicalScribeState(
        transcript="[Sample transcript]",
        encounter=test_encounter
    )

    try:
        result_state = summarization_node(test_state)

        if result_state.soap_note:
            print(f"✓ SOAP note generated!")
            print(f"\n{'='*60}")
            print(result_state.soap_note.to_formatted_string())
            print(f"{'='*60}\n")

        elif result_state.error:
            print(f"✗ Error: {result_state.error}")
        else:
            print(f"✗ No SOAP note or error in result")

    except Exception as e:
        print(f"✗ Test failed: {e}")

    print("\n✓ Summarization agent tested!")
