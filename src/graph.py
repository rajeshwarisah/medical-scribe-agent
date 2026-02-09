"""
LangGraph Workflow Definition

This module defines the medical scribe agent workflow as a LangGraph StateGraph.
It connects all four agents (transcription, extraction, summarization, consistency)
in a sequential pipeline with conditional routing.

Teaching note: This is the heart of our multi-agent system!
"""

import sys
from pathlib import Path

# Add project root to Python path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from typing import Literal
from langgraph.graph import StateGraph, END
from src.models import MedicalScribeState
from src.agents.transcription_agent import transcription_node
from src.agents.extraction_agent import extraction_node
from src.agents.summarization_agent import summarization_node
from src.agents.consistency_agent import consistency_check_node


def should_continue_after_transcription(state: MedicalScribeState) -> Literal["extract", "end"]:
    """
    Conditional edge after transcription.
    Only continue if we have a valid transcript.

    Args:
        state: Current state

    Returns:
        "extract" if transcript is ready, "end" if there was an error
    """
    if state.error:
        return "end"
    if state.transcript:
        return "extract"
    return "end"


def should_continue_after_extraction(state: MedicalScribeState) -> Literal["summarize", "end"]:
    """
    Conditional edge after extraction.
    Only continue if we have extracted encounter data.

    Args:
        state: Current state

    Returns:
        "summarize" if encounter is ready, "end" if there was an error
    """
    if state.error:
        return "end"
    if state.encounter:
        return "summarize"
    return "end"


def should_continue_after_summarization(state: MedicalScribeState) -> Literal["check_consistency", "end"]:
    """
    Conditional edge after summarization.
    Only continue if we have a SOAP note.

    Args:
        state: Current state

    Returns:
        "check_consistency" if SOAP note is ready, "end" if there was an error
    """
    if state.error:
        return "end"
    if state.soap_note:
        return "check_consistency"
    return "end"


def create_medical_scribe_graph() -> StateGraph:
    """
    Create and compile the medical scribe LangGraph workflow.

    The graph structure:
    1. START → transcription_node
    2. transcription_node → [conditional] → extraction_node OR END
    3. extraction_node → [conditional] → summarization_node OR END
    4. summarization_node → [conditional] → consistency_check_node OR END
    5. consistency_check_node → END

    Returns:
        Compiled LangGraph StateGraph
    """
    # Create the graph with our state schema
    workflow = StateGraph(MedicalScribeState)

    # Add nodes
    workflow.add_node("transcribe", transcription_node)
    workflow.add_node("extract", extraction_node)
    workflow.add_node("summarize", summarization_node)
    workflow.add_node("check_consistency", consistency_check_node)

    # Set entry point
    workflow.set_entry_point("transcribe")

    # Add conditional edges
    workflow.add_conditional_edges(
        "transcribe",
        should_continue_after_transcription,
        {
            "extract": "extract",
            "end": END
        }
    )

    workflow.add_conditional_edges(
        "extract",
        should_continue_after_extraction,
        {
            "summarize": "summarize",
            "end": END
        }
    )

    workflow.add_conditional_edges(
        "summarize",
        should_continue_after_summarization,
        {
            "check_consistency": "check_consistency",
            "end": END
        }
    )

    # Final node always ends
    workflow.add_edge("check_consistency", END)

    # Compile the graph
    return workflow.compile()


def run_medical_scribe_pipeline(
    input_text: str = None,
    audio_path: str = None
) -> MedicalScribeState:
    """
    Convenience function to run the entire medical scribe pipeline.

    Args:
        input_text: Raw text transcript (optional if audio_path provided)
        audio_path: Path to audio file (optional if input_text provided)

    Returns:
        Final MedicalScribeState with all outputs

    Example:
        >>> result = run_medical_scribe_pipeline(
        ...     input_text="Doctor: Hello! Patient: I have a cough."
        ... )
        >>> print(result.soap_note.to_formatted_string())
    """
    # Create initial state
    initial_state = MedicalScribeState(
        input_text=input_text,
        audio_path=audio_path
    )

    # Create and run the graph
    graph = create_medical_scribe_graph()
    final_state = graph.invoke(initial_state)

    # LangGraph's invoke() returns a dict, convert back to MedicalScribeState
    if isinstance(final_state, dict):
        return MedicalScribeState(**final_state)

    return final_state


if __name__ == "__main__":
    # Test the complete workflow
    print("Testing complete medical scribe workflow...")
    print("Note: This test requires a valid LLM API key in .env\n")

    # Sample conversation
    sample_conversation = """
Doctor: Good morning! What brings you in today?
Patient: Hi doctor, I've had this terrible cough for about a week now.
Doctor: I see. Can you tell me more about the cough?
Patient: It's dry and really bad at night. I also had a fever a few days ago.
Doctor: What was your temperature?
Patient: Around 100 degrees.
Doctor: Let me check your vitals now. Your temperature is 99.2°F, blood pressure 118/76, and oxygen saturation 98%.
Patient: Is everything okay?
Doctor: Your lungs sound clear. This looks like a viral upper respiratory infection.
Patient: What should I do?
Doctor: I'll prescribe dextromethorphan for the cough and you can take acetaminophen for any fever or discomfort. Get plenty of rest and fluids.
Patient: How long will this last?
Doctor: Usually about 7-10 days. If it gets worse or you develop difficulty breathing, come back immediately.
Patient: Okay, thank you doctor.
Doctor: Follow up with me in two weeks if symptoms persist.
    """.strip()

    try:
        # Run the pipeline
        print("Running pipeline...")
        result = run_medical_scribe_pipeline(input_text=sample_conversation)

        # Check for errors
        if result.error:
            print(f"✗ Pipeline error: {result.error}")
        else:
            print("✓ Pipeline completed successfully!\n")

            # Display transcript (truncated)
            if result.transcript:
                print(f"{'='*60}")
                print("TRANSCRIPT (first 200 chars):")
                print(f"{'='*60}")
                print(result.transcript[:200] + "...\n")

            # Display extracted entities
            if result.encounter:
                print(f"{'='*60}")
                print("EXTRACTED ENTITIES:")
                print(f"{'='*60}")
                print(f"Chief Complaint: {result.encounter.chief_complaint}")
                print(f"Symptoms: {len(result.encounter.symptoms)}")
                if result.encounter.symptoms:
                    for symptom in result.encounter.symptoms:
                        print(f"  - {symptom.name} ({symptom.severity}, {symptom.duration})")
                print(f"Vital Signs: {len(result.encounter.vital_signs)}")
                if result.encounter.vital_signs:
                    for vs in result.encounter.vital_signs:
                        print(f"  - {vs.name}: {vs.value}")
                print(f"Diagnoses: {len(result.encounter.diagnoses)}")
                if result.encounter.diagnoses:
                    for dx in result.encounter.diagnoses:
                        print(f"  - {dx.condition} ({dx.status})")
                print(f"Medications: {len(result.encounter.medications)}")
                if result.encounter.medications:
                    for med in result.encounter.medications:
                        print(f"  - {med.name} {med.dosage} {med.frequency}")
                print()

            # Display SOAP note
            if result.soap_note:
                print(f"{'='*60}")
                print("SOAP NOTE:")
                print(f"{'='*60}")
                print(result.soap_note.to_formatted_string())
                print()

            # Display consistency report
            if result.consistency_report:
                print(f"{'='*60}")
                print("CONSISTENCY CHECK:")
                print(f"{'='*60}")
                print(f"Is Consistent: {result.consistency_report.is_consistent}")
                if result.consistency_report.issues_found:
                    print(f"\nIssues Found ({len(result.consistency_report.issues_found)}):")
                    for issue in result.consistency_report.issues_found:
                        print(f"  - {issue}")
                if result.consistency_report.recommendations:
                    print(f"\nRecommendations ({len(result.consistency_report.recommendations)}):")
                    for rec in result.consistency_report.recommendations:
                        print(f"  - {rec}")
                print(f"\nWas Revised: {result.consistency_report.was_revised}")
                print()

            # Display logs
            print(f"{'='*60}")
            print(f"EXECUTION LOG ({len(result.logs)} entries):")
            print(f"{'='*60}")
            for log in result.logs:
                print(f"[{log['timestamp']}] {log['agent']}: {log['action']}")

    except Exception as e:
        print(f"✗ Test failed with exception: {e}")
        import traceback
        traceback.print_exc()

    print("\n✓ Workflow test completed!")
