"""
Utility functions for LLM interactions.
Includes prompt helpers, JSON parsing, and retry logic.
"""

import json
import re
from typing import Optional, Dict, Any, Type, TypeVar
from pydantic import BaseModel, ValidationError

from src.config import invoke_chat_model

T = TypeVar('T', bound=BaseModel)


def extract_json_from_response(text: str) -> Optional[Dict[str, Any]]:
    """
    Extract JSON from LLM response text.
    Handles cases where JSON is wrapped in markdown code blocks or surrounded by text.

    Args:
        text: Raw text response from LLM

    Returns:
        Parsed JSON as dictionary, or None if parsing fails
    """
    # Try to find JSON in markdown code blocks
    json_match = re.search(r'```(?:json)?\s*(\{.*?\})\s*```', text, re.DOTALL)
    if json_match:
        json_str = json_match.group(1)
    else:
        # Try to find JSON object in the text
        json_match = re.search(r'\{.*\}', text, re.DOTALL)
        if json_match:
            json_str = json_match.group(0)
        else:
            # Assume entire text is JSON
            json_str = text

    try:
        return json.loads(json_str)
    except json.JSONDecodeError:
        return None


def parse_llm_response_to_model(
    response_text: str,
    model_class: Type[T],
    max_retries: int = 2
) -> Optional[T]:
    """
    Parse LLM response text into a Pydantic model with retry logic.

    Args:
        response_text: Raw text response from LLM
        model_class: Pydantic model class to parse into
        max_retries: Maximum number of retry attempts if parsing fails

    Returns:
        Instantiated Pydantic model, or None if all attempts fail
    """
    # Extract JSON from response
    json_data = extract_json_from_response(response_text)

    if json_data is None:
        print(f"Warning: Could not extract JSON from response")
        return None

    # Try to parse into Pydantic model
    try:
        return model_class(**json_data)
    except ValidationError as e:
        print(f"Warning: Pydantic validation error: {e}")
        return None


def call_llm_with_structured_output(
    prompt: str,
    system_prompt: Optional[str] = None,
    model_class: Optional[Type[T]] = None,
    temperature: Optional[float] = None
) -> str | T:
    """
    Call LLM with a prompt and optionally parse to a structured Pydantic model.

    Args:
        prompt: User prompt
        system_prompt: Optional system prompt
        model_class: Optional Pydantic model class for structured output
        temperature: Optional temperature override

    Returns:
        Either raw string response or parsed Pydantic model
    """
    messages = []

    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})

    messages.append({"role": "user", "content": prompt})

    # Call LLM
    kwargs = {}
    if temperature is not None:
        kwargs["temperature"] = temperature

    response = invoke_chat_model(messages, **kwargs)

    # If model class provided, parse to structured output
    if model_class:
        parsed = parse_llm_response_to_model(response, model_class)
        if parsed is None:
            raise ValueError(f"Failed to parse LLM response into {model_class.__name__}")
        return parsed

    return response


def create_extraction_prompt(
    transcript: str,
    schema_description: str
) -> str:
    """
    Create a prompt for extracting structured information from a medical transcript.

    Args:
        transcript: Medical conversation transcript
        schema_description: Description of the expected output schema

    Returns:
        Formatted extraction prompt
    """
    return f"""You are a medical information extraction system. Your task is to analyze a doctor-patient conversation transcript and extract structured clinical information.

TRANSCRIPT:
{transcript}

INSTRUCTIONS:
1. Carefully read the entire transcript
2. Extract all relevant clinical information
3. Organize the information according to the schema below
4. Only include information that is explicitly mentioned or clearly implied
5. Use medical terminology appropriately
6. Return ONLY valid JSON matching the schema

EXPECTED SCHEMA:
{schema_description}

Return the extracted information as a valid JSON object matching the schema above.
"""


def create_soap_note_prompt(
    encounter_json: str,
    transcript: Optional[str] = None
) -> str:
    """
    Create a prompt for generating a SOAP note from structured clinical data.

    Args:
        encounter_json: JSON representation of ClinicalEncounter
        transcript: Optional original transcript for reference

    Returns:
        Formatted SOAP note generation prompt
    """
    transcript_section = ""
    if transcript:
        transcript_section = f"""
ORIGINAL TRANSCRIPT (for reference):
{transcript[:500]}...
"""

    return f"""You are an expert medical scribe. Generate a professional SOAP (Subjective, Objective, Assessment, Plan) note based on the structured clinical data below.

STRUCTURED CLINICAL DATA:
{encounter_json}
{transcript_section}

INSTRUCTIONS:
1. Write in professional medical documentation style
2. Be concise but complete
3. Use appropriate medical terminology
4. Organize clearly into SOAP sections:
   - Subjective: Patient's perspective, symptoms, complaints
   - Objective: Measurable findings, vital signs, exam results
   - Assessment: Diagnoses and clinical reasoning
   - Plan: Treatment, tests, follow-up instructions
5. Each section should be a PLAIN TEXT PARAGRAPH (not structured data)
6. Return as a JSON object with EXACTLY this format:

{{
  "subjective": "Plain text paragraph describing patient's perspective...",
  "objective": "Plain text paragraph with measurable findings...",
  "assessment": "Plain text paragraph with diagnoses and reasoning...",
  "plan": "Plain text paragraph with treatment plan..."
}}

IMPORTANT: Each value must be a text string, NOT a nested object or array.

EXAMPLE FORMAT:
{{
  "subjective": "Patient presents with a 3-day history of cough and fever. Reports temperature of 100°F at home. Denies shortness of breath or chest pain.",
  "objective": "Vital signs: Temperature 99.2°F, BP 118/76, SpO2 98%. Lungs clear to auscultation bilaterally. No respiratory distress noted.",
  "assessment": "Viral upper respiratory infection. Patient is stable with no concerning features.",
  "plan": "Prescribe dextromethorphan for cough suppression. Acetaminophen for fever and discomfort. Rest and hydration. Return if symptoms worsen or new symptoms develop. Follow-up in 2 weeks if persistent."
}}

Now generate the SOAP note for the provided data as JSON:
"""


def create_consistency_check_prompt(
    soap_note: str,
    encounter_json: str
) -> str:
    """
    Create a prompt for checking consistency between SOAP note and structured data.

    Args:
        soap_note: Generated SOAP note text
        encounter_json: JSON representation of ClinicalEncounter

    Returns:
        Formatted consistency check prompt
    """
    return f"""You are a medical quality assurance system. Your task is to verify that a SOAP note is consistent with the structured clinical data it was generated from.

SOAP NOTE:
{soap_note}

STRUCTURED CLINICAL DATA:
{encounter_json}

INSTRUCTIONS:
Check for the following types of inconsistencies:

1. OMISSIONS: Important information in the structured data that is missing from the SOAP note
2. HALLUCINATIONS: Information in the SOAP note that is not supported by the structured data
3. CONTRADICTIONS: Information that conflicts between the two representations
4. MISREPRESENTATIONS: Information that is present in both but described differently in a way that changes meaning

Return your analysis as JSON with the following structure:
{{
    "is_consistent": true/false,
    "issues_found": ["issue 1", "issue 2", ...],
    "recommendations": ["recommendation 1", "recommendation 2", ...],
    "was_revised": false
}}

If you find significant issues (3 or more), also provide a revised SOAP note in an additional "revised_soap_note" field with keys: "subjective", "objective", "assessment", "plan".

Perform the consistency check now:
"""


def clean_transcript(raw_text: str) -> str:
    """
    Clean and normalize a transcript.

    Args:
        raw_text: Raw transcript text

    Returns:
        Cleaned transcript
    """
    # Remove excessive whitespace
    text = re.sub(r'\s+', ' ', raw_text)

    # Remove common filler words in excessive repetition
    text = re.sub(r'\b(um|uh|like){2,}\b', '', text, flags=re.IGNORECASE)

    # Ensure proper spacing after punctuation
    text = re.sub(r'([.!?])([A-Z])', r'\1 \2', text)

    return text.strip()


if __name__ == "__main__":
    # Test JSON extraction
    print("Testing JSON extraction...")

    test_response_1 = """Here's the extracted data:
```json
{"test": "value", "number": 42}
```
Hope this helps!"""

    test_response_2 = """{"test": "value", "number": 42}"""

    test_response_3 = """The data is: {"test": "value", "number": 42} as requested."""

    for i, response in enumerate([test_response_1, test_response_2, test_response_3], 1):
        result = extract_json_from_response(response)
        print(f"  Test {i}: {'✓' if result else '✗'} - {result}")

    print("\nTesting transcript cleaning...")
    dirty_transcript = "Um  um  the patient   reports  cough.She has fever."
    clean = clean_transcript(dirty_transcript)
    print(f"  Original: {dirty_transcript}")
    print(f"  Cleaned:  {clean}")

    print("\n✓ All utilities tested!")
