"""
Pydantic data models for structured clinical information.
These models define the schema for information extraction and state management.
"""

from typing import List, Optional, Dict, Any
from datetime import datetime
from pydantic import BaseModel, Field


# ============================================================================
# Clinical Entity Models
# ============================================================================

class Symptom(BaseModel):
    """Represents a patient-reported symptom."""
    name: str = Field(description="Name of the symptom (e.g., 'cough', 'fever')")
    severity: Optional[str] = Field(None, description="Severity: mild, moderate, severe")
    duration: Optional[str] = Field(None, description="How long the symptom has been present")
    description: Optional[str] = Field(None, description="Additional details about the symptom")


class VitalSign(BaseModel):
    """Represents a measured vital sign."""
    name: str = Field(description="Vital sign name (e.g., 'blood_pressure', 'temperature')")
    value: str = Field(description="Measured value with units")
    unit: Optional[str] = Field(None, description="Unit of measurement")
    timestamp: Optional[str] = Field(None, description="When the measurement was taken")


class Diagnosis(BaseModel):
    """Represents a diagnosis or assessment."""
    condition: str = Field(description="Name of the condition or diagnosis")
    icd_code: Optional[str] = Field(None, description="ICD-10 code if mentioned")
    status: Optional[str] = Field(None, description="Status: confirmed, suspected, ruled out")
    notes: Optional[str] = Field(None, description="Additional clinical notes")


class Medication(BaseModel):
    """Represents a medication (current or prescribed)."""
    name: str = Field(description="Medication name")
    dosage: Optional[str] = Field(None, description="Dosage amount")
    frequency: Optional[str] = Field(None, description="How often to take")
    route: Optional[str] = Field(None, description="Route of administration")
    duration: Optional[str] = Field(None, description="How long to take the medication")
    indication: Optional[str] = Field(None, description="What the medication is for")


class TestOrder(BaseModel):
    """Represents a diagnostic test or lab order."""
    test_name: str = Field(description="Name of the test")
    reason: Optional[str] = Field(None, description="Clinical indication for the test")
    urgency: Optional[str] = Field(None, description="Urgency level: routine, urgent, stat")


class PatientDemographics(BaseModel):
    """Basic patient demographic information."""
    age: Optional[int] = Field(None, description="Patient age in years")
    sex: Optional[str] = Field(None, description="Patient sex")
    other_demographics: Optional[Dict[str, Any]] = Field(None, description="Other demographic data")


class FollowUp(BaseModel):
    """Represents follow-up instructions."""
    timeframe: Optional[str] = Field(None, description="When to follow up")
    reason: Optional[str] = Field(None, description="Reason for follow-up")
    instructions: Optional[str] = Field(None, description="Specific instructions")


# ============================================================================
# Composite Models
# ============================================================================

class ClinicalEncounter(BaseModel):
    """
    Comprehensive structured representation of a clinical encounter.
    This is the main output of the extraction agent.
    """
    # Patient information
    demographics: Optional[PatientDemographics] = Field(
        None,
        description="Patient demographic information"
    )

    # Subjective findings
    symptoms: List[Symptom] = Field(
        default_factory=list,
        description="Patient-reported symptoms and complaints"
    )
    chief_complaint: Optional[str] = Field(
        None,
        description="Primary reason for the visit"
    )
    history_of_present_illness: Optional[str] = Field(
        None,
        description="Narrative of the current illness"
    )

    # Objective findings
    vital_signs: List[VitalSign] = Field(
        default_factory=list,
        description="Measured vital signs"
    )
    physical_exam_findings: Optional[str] = Field(
        None,
        description="Physical examination findings"
    )

    # Assessment
    diagnoses: List[Diagnosis] = Field(
        default_factory=list,
        description="Diagnoses and differential diagnoses"
    )

    # Plan
    medications: List[Medication] = Field(
        default_factory=list,
        description="Medications prescribed or discussed"
    )
    test_orders: List[TestOrder] = Field(
        default_factory=list,
        description="Diagnostic tests ordered"
    )
    follow_up: Optional[FollowUp] = Field(
        None,
        description="Follow-up instructions"
    )
    patient_education: Optional[str] = Field(
        None,
        description="Education provided to patient"
    )


class SoapNote(BaseModel):
    """
    Structured SOAP (Subjective, Objective, Assessment, Plan) note.
    This is the main output of the summarization agent.
    """
    subjective: str = Field(description="Subjective section - patient's perspective")
    objective: str = Field(description="Objective section - measurable findings")
    assessment: str = Field(description="Assessment section - diagnoses and clinical reasoning")
    plan: str = Field(description="Plan section - treatment and follow-up")

    def to_formatted_string(self) -> str:
        """Convert SOAP note to a formatted string for display."""
        return f"""
SUBJECTIVE:
{self.subjective}

OBJECTIVE:
{self.objective}

ASSESSMENT:
{self.assessment}

PLAN:
{self.plan}
        """.strip()


class ConsistencyReport(BaseModel):
    """
    Report from the consistency checking agent.
    Documents any discrepancies found between structured data and SOAP note.
    """
    is_consistent: bool = Field(description="Whether the SOAP note is consistent with extracted data")
    issues_found: List[str] = Field(
        default_factory=list,
        description="List of consistency issues identified"
    )
    recommendations: List[str] = Field(
        default_factory=list,
        description="Recommendations for improvement"
    )
    was_revised: bool = Field(
        default=False,
        description="Whether the SOAP note was revised based on this check"
    )


# ============================================================================
# LangGraph State Model
# ============================================================================

class MedicalScribeState(BaseModel):
    """
    State object for the LangGraph workflow.
    This is passed through all nodes and accumulates information.

    Teaching note: This is the core state machine for our multi-agent system.
    Each agent reads from and writes to this state object.
    """

    # Input data
    input_text: Optional[str] = Field(
        None,
        description="Raw text input (if no audio provided)"
    )
    audio_path: Optional[str] = Field(
        None,
        description="Path to audio file for transcription"
    )

    # Intermediate outputs
    transcript: Optional[str] = Field(
        None,
        description="Transcribed conversation text"
    )
    encounter: Optional[ClinicalEncounter] = Field(
        None,
        description="Structured clinical information extracted from transcript"
    )

    # Final outputs
    soap_note: Optional[SoapNote] = Field(
        None,
        description="Generated SOAP note"
    )
    consistency_report: Optional[ConsistencyReport] = Field(
        None,
        description="Consistency check results"
    )

    # Metadata and logging
    logs: List[Dict[str, Any]] = Field(
        default_factory=list,
        description="Audit trail of all agent operations"
    )
    error: Optional[str] = Field(
        None,
        description="Error message if something went wrong"
    )

    # Configuration for nested models
    model_config = {
        "arbitrary_types_allowed": True,
    }

    def add_log(self, agent_name: str, action: str, details: Optional[Dict[str, Any]] = None):
        """
        Add a log entry for audit trail.

        Args:
            agent_name: Name of the agent performing the action
            action: Description of the action
            details: Additional details to log
        """
        log_entry = {
            "timestamp": datetime.now().isoformat(),
            "agent": agent_name,
            "action": action,
            "details": details or {}
        }
        self.logs.append(log_entry)


# ============================================================================
# Evaluation Models
# ============================================================================

class EvaluationMetrics(BaseModel):
    """Container for evaluation metrics."""
    entity_f1: Optional[float] = Field(None, description="F1 score for entity extraction")
    rouge_l: Optional[float] = Field(None, description="ROUGE-L score for SOAP note")
    readability_score: Optional[float] = Field(None, description="Flesch reading ease score")
    custom_metrics: Dict[str, float] = Field(
        default_factory=dict,
        description="Additional custom metrics"
    )


class GoldStandardCase(BaseModel):
    """Gold standard data for a single test case."""
    case_id: str
    transcript: str
    gold_encounter: Optional[ClinicalEncounter] = None
    gold_soap_note: Optional[str] = None
    gold_entities: Optional[Dict[str, List[str]]] = None


if __name__ == "__main__":
    # Test model instantiation
    print("Testing Pydantic models...")

    # Create a sample symptom
    symptom = Symptom(
        name="cough",
        severity="moderate",
        duration="3 days",
        description="Dry cough, worse at night"
    )
    print(f"✓ Symptom created: {symptom.name}")

    # Create a sample clinical encounter
    encounter = ClinicalEncounter(
        chief_complaint="Cough and fever",
        symptoms=[symptom],
        diagnoses=[Diagnosis(condition="Upper respiratory infection", status="suspected")]
    )
    print(f"✓ ClinicalEncounter created with {len(encounter.symptoms)} symptoms")

    # Create a sample SOAP note
    soap = SoapNote(
        subjective="Patient reports cough for 3 days.",
        objective="Temperature 38.2°C",
        assessment="Likely viral upper respiratory infection",
        plan="Symptomatic treatment, follow up if worsens"
    )
    print(f"✓ SOAP note created")
    print("\nFormatted SOAP note:")
    print(soap.to_formatted_string())

    # Create state object
    state = MedicalScribeState()
    state.add_log("test", "model_validation", {"status": "success"})
    print(f"\n✓ MedicalScribeState created with {len(state.logs)} log entries")

    print("\n✓ All models validated successfully!")
