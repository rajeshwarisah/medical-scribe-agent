"""
Consistency Check Agent - LangGraph Node 4

This is a self-reflective agent that validates the SOAP note against
the structured clinical data, checking for consistency and potential errors.
"""

import sys
from pathlib import Path

# Add project root to Python path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import json
from typing import Dict, Any
from src.models import MedicalScribeState, ConsistencyReport, SoapNote
from src.llm_utils import (
    call_llm_with_structured_output,
    create_consistency_check_prompt,
    parse_llm_response_to_model,
    extract_json_from_response
)


def consistency_check_node(state: MedicalScribeState) -> MedicalScribeState:
    """
    LangGraph node function for consistency checking and self-reflection.

    This node:
    1. Takes the SOAP note and structured encounter data
    2. Prompts an LLM to check for consistency
    3. Identifies omissions, hallucinations, and contradictions
    4. Optionally revises the SOAP note if major issues are found
    5. Updates state with the consistency report

    Teaching note: This demonstrates "self-reflection" - the system
    critically evaluating its own output and potentially revising it.

    Args:
        state: Current MedicalScribeState

    Returns:
        Updated MedicalScribeState with consistency_report and potentially revised soap_note
    """
    import sys
    print("\n" + "="*60, flush=True)
    print("✓ STEP 4/4: Checking Consistency", flush=True)
    print("="*60, flush=True)
    sys.stdout.flush()

    state.add_log("consistency_agent", "started", {
        "has_soap_note": state.soap_note is not None,
        "has_encounter": state.encounter is not None
    })

    # Validate we have both SOAP note and encounter data
    if not state.soap_note:
        state.error = "No SOAP note available for consistency check"
        state.add_log("consistency_agent", "error", {"message": state.error})
        print(f"❌ Error: {state.error}", flush=True)
        sys.stdout.flush()
        return state

    if not state.encounter:
        state.error = "No encounter data available for consistency check"
        state.add_log("consistency_agent", "error", {"message": state.error})
        print(f"❌ Error: {state.error}", flush=True)
        sys.stdout.flush()
        return state

    try:
        # Convert data to strings for the prompt
        soap_text = state.soap_note.to_formatted_string()
        encounter_json = state.encounter.model_dump_json(indent=2)

        # Create the consistency check prompt
        prompt = create_consistency_check_prompt(
            soap_note=soap_text,
            encounter_json=encounter_json
        )

        state.add_log("consistency_agent", "calling_llm", {
            "prompt_length": len(prompt)
        })

        print("🤖 Calling LLM to verify consistency...", flush=True)
        print("⏳ Please wait (20-40 seconds)...", flush=True)
        sys.stdout.flush()

        # Call LLM
        system_prompt = """You are a medical quality assurance expert.
Your job is to verify that clinical documentation is accurate and consistent.
Be thorough but fair in your assessment."""

        from src.config import invoke_chat_model

        response = invoke_chat_model(
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": prompt}
            ],
            temperature=0.0
        )

        # Parse response
        response_json = extract_json_from_response(response)

        if not response_json:
            state.error = "Failed to parse consistency check response"
            state.add_log("consistency_agent", "error", {"message": state.error})
            return state

        # Check if a revised SOAP note was provided
        revised_soap_data = response_json.get("revised_soap_note")
        if revised_soap_data:
            # Parse and update the SOAP note
            try:
                revised_soap = SoapNote(**revised_soap_data)
                state.soap_note = revised_soap
                response_json["was_revised"] = True

                state.add_log("consistency_agent", "soap_note_revised", {
                    "num_issues": len(response_json.get("issues_found", [])),
                    "revision_applied": True
                })
            except Exception as e:
                state.add_log("consistency_agent", "warning", {
                    "message": f"Could not parse revised SOAP note: {e}"
                })
                response_json["was_revised"] = False
        else:
            response_json["was_revised"] = False

        # Create consistency report
        consistency_report = ConsistencyReport(
            is_consistent=response_json.get("is_consistent", True),
            issues_found=response_json.get("issues_found", []),
            recommendations=response_json.get("recommendations", []),
            was_revised=response_json.get("was_revised", False)
        )

        state.consistency_report = consistency_report

        # Log results
        print("✅ Consistency check complete!", flush=True)
        print(f"   • Status: {'✓ Consistent' if consistency_report.is_consistent else '⚠ Issues found'}", flush=True)
        print(f"   • Issues: {len(consistency_report.issues_found)}", flush=True)
        if consistency_report.was_revised:
            print("   • 📝 SOAP note was revised", flush=True)
        sys.stdout.flush()

        state.add_log("consistency_agent", "completed", {
            "is_consistent": consistency_report.is_consistent,
            "num_issues": len(consistency_report.issues_found),
            "num_recommendations": len(consistency_report.recommendations),
            "was_revised": consistency_report.was_revised
        })

    except Exception as e:
        state.error = f"Unexpected error in consistency check: {str(e)}"
        state.add_log("consistency_agent", "error", {"message": state.error})

    return state


if __name__ == "__main__":
    # Test the consistency check node
    print("Testing consistency check node...")
    print("Note: This test requires a valid LLM API key in .env")

    from src.models import (
        ClinicalEncounter,
        Symptom,
        Diagnosis,
        VitalSign,
        SoapNote
    )

    # Create a test encounter
    test_encounter = ClinicalEncounter(
        chief_complaint="Persistent cough",
        symptoms=[
            Symptom(name="cough", severity="moderate", duration="5 days"),
            Symptom(name="fever", severity="mild", duration="3 days")
        ],
        vital_signs=[
            VitalSign(name="temperature", value="100.4", unit="°F")
        ],
        diagnoses=[
            Diagnosis(condition="Upper respiratory infection", status="suspected")
        ]
    )

    # Create a SOAP note (intentionally with a minor inconsistency for testing)
    test_soap = SoapNote(
        subjective="Patient reports cough for 5 days and fever for 3 days.",
        objective="Temperature 100.4°F. Lungs clear to auscultation.",
        assessment="Suspected upper respiratory infection.",
        # Missing the fever mention in the plan - an omission!
        plan="Prescribe cough suppressant. Rest and fluids. Follow up in 1 week."
    )

    test_state = MedicalScribeState(
        encounter=test_encounter,
        soap_note=test_soap
    )

    try:
        result_state = consistency_check_node(test_state)

        if result_state.consistency_report:
            report = result_state.consistency_report
            print(f"✓ Consistency check completed!")
            print(f"  Is consistent: {report.is_consistent}")
            print(f"  Issues found: {len(report.issues_found)}")

            if report.issues_found:
                print(f"\n  Issues:")
                for issue in report.issues_found:
                    print(f"    - {issue}")

            if report.recommendations:
                print(f"\n  Recommendations:")
                for rec in report.recommendations:
                    print(f"    - {rec}")

            print(f"\n  Was revised: {report.was_revised}")

        elif result_state.error:
            print(f"✗ Error: {result_state.error}")
        else:
            print(f"✗ No consistency report or error in result")

    except Exception as e:
        print(f"✗ Test failed: {e}")

    print("\n✓ Consistency agent tested!")
