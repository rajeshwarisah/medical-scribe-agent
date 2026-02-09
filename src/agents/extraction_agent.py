"""
Extraction Agent - LangGraph Node 2

This agent extracts structured clinical information from the transcript.
It uses an LLM with structured prompting to populate the ClinicalEncounter model.
"""

import sys
from pathlib import Path

# Add project root to Python path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import json
from src.models import MedicalScribeState, ClinicalEncounter
from src.llm_utils import call_llm_with_structured_output, create_extraction_prompt


# Schema description for the LLM
CLINICAL_ENCOUNTER_SCHEMA = """
{
  "demographics": {
    "age": integer or null,
    "sex": string or null,
    "other_demographics": object or null
  },
  "chief_complaint": string or null,
  "history_of_present_illness": string or null,
  "symptoms": [
    {
      "name": string (required),
      "severity": string or null (mild/moderate/severe),
      "duration": string or null,
      "description": string or null
    }
  ],
  "vital_signs": [
    {
      "name": string (required),
      "value": string (required),
      "unit": string or null,
      "timestamp": string or null
    }
  ],
  "physical_exam_findings": string or null,
  "diagnoses": [
    {
      "condition": string (required),
      "icd_code": string or null,
      "status": string or null (confirmed/suspected/ruled out),
      "notes": string or null
    }
  ],
  "medications": [
    {
      "name": string (required),
      "dosage": string or null,
      "frequency": string or null,
      "route": string or null,
      "duration": string or null,
      "indication": string or null
    }
  ],
  "test_orders": [
    {
      "test_name": string (required),
      "reason": string or null,
      "urgency": string or null (routine/urgent/stat)
    }
  ],
  "follow_up": {
    "timeframe": string or null,
    "reason": string or null,
    "instructions": string or null
  },
  "patient_education": string or null
}
"""


def extraction_node(state: MedicalScribeState) -> MedicalScribeState:
    """
    LangGraph node function for clinical information extraction.

    This node:
    1. Takes the transcript from state
    2. Prompts an LLM to extract structured clinical data
    3. Parses the response into a ClinicalEncounter Pydantic model
    4. Validates and updates state

    Args:
        state: Current MedicalScribeState

    Returns:
        Updated MedicalScribeState with encounter populated
    """
    import sys
    print("\n" + "="*60, flush=True)
    print("📊 STEP 2/4: Extracting Clinical Information", flush=True)
    print("="*60, flush=True)
    sys.stdout.flush()

    state.add_log("extraction_agent", "started", {
        "has_transcript": state.transcript is not None
    })

    # Validate we have a transcript
    if not state.transcript:
        state.error = "No transcript available for extraction"
        state.add_log("extraction_agent", "error", {"message": state.error})
        print(f"❌ Error: {state.error}", flush=True)
        sys.stdout.flush()
        return state

    try:
        # Create the extraction prompt
        prompt = create_extraction_prompt(
            transcript=state.transcript,
            schema_description=CLINICAL_ENCOUNTER_SCHEMA
        )

        state.add_log("extraction_agent", "calling_llm", {
            "prompt_length": len(prompt)
        })

        print("🤖 Calling LLM to extract structured data...", flush=True)
        print("⏳ Please wait (30-60 seconds)...", flush=True)
        sys.stdout.flush()

        # Call LLM with structured output
        system_prompt = """You are an expert medical information extraction system.
Extract clinical information from medical transcripts with high accuracy.
Return only valid JSON matching the provided schema."""

        encounter = call_llm_with_structured_output(
            prompt=prompt,
            system_prompt=system_prompt,
            model_class=ClinicalEncounter,
            temperature=0.0
        )

        state.encounter = encounter

        # Log what was extracted
        extraction_summary = {
            "num_symptoms": len(encounter.symptoms),
            "num_vital_signs": len(encounter.vital_signs),
            "num_diagnoses": len(encounter.diagnoses),
            "num_medications": len(encounter.medications),
            "num_test_orders": len(encounter.test_orders),
            "has_chief_complaint": encounter.chief_complaint is not None,
            "has_demographics": encounter.demographics is not None
        }

        state.add_log("extraction_agent", "completed", extraction_summary)

        print("✅ Extraction complete!", flush=True)
        print(f"   • Symptoms: {extraction_summary['num_symptoms']}", flush=True)
        print(f"   • Vital Signs: {extraction_summary['num_vital_signs']}", flush=True)
        print(f"   • Diagnoses: {extraction_summary['num_diagnoses']}", flush=True)
        print(f"   • Medications: {extraction_summary['num_medications']}", flush=True)
        sys.stdout.flush()

    except ValueError as e:
        state.error = f"Failed to parse extraction response: {str(e)}"
        state.add_log("extraction_agent", "error", {"message": state.error})
    except Exception as e:
        state.error = f"Unexpected error in extraction: {str(e)}"
        state.add_log("extraction_agent", "error", {"message": state.error})

    return state


if __name__ == "__main__":
    # Test the extraction node (requires API key)
    print("Testing extraction node...")
    print("Note: This test requires a valid LLM API key in .env")

    # Create test state with a sample transcript
    test_transcript = """
Doctor: Good morning! What brings you in today?
Patient: I've been having a bad cough for about 5 days.
Doctor: I see. How would you describe the cough?
Patient: It's dry and gets worse at night. I also have a fever.
Doctor: Let me check your temperature. It's 100.4 degrees Fahrenheit.
Patient: Is that bad?
Doctor: It's a low-grade fever. Based on your symptoms, this appears to be an upper respiratory infection.
Patient: What should I do?
Doctor: I'll prescribe a cough suppressant and acetaminophen for the fever. Get plenty of rest.
Patient: Okay, thank you.
    """.strip()

    test_state = MedicalScribeState(transcript=test_transcript)

    try:
        result_state = extraction_node(test_state)

        if result_state.encounter:
            print(f"✓ Extraction successful!")
            print(f"  Symptoms: {len(result_state.encounter.symptoms)}")
            print(f"  Diagnoses: {len(result_state.encounter.diagnoses)}")
            print(f"  Medications: {len(result_state.encounter.medications)}")
            print(f"  Vital signs: {len(result_state.encounter.vital_signs)}")

            if result_state.encounter.symptoms:
                print(f"\n  First symptom: {result_state.encounter.symptoms[0].name}")

        elif result_state.error:
            print(f"✗ Error: {result_state.error}")
        else:
            print(f"✗ No encounter or error in result")

    except Exception as e:
        print(f"✗ Test failed: {e}")

    print("\n✓ Extraction agent tested!")
