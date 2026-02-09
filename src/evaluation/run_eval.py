"""
Evaluation runner script.

Runs the medical scribe pipeline on all sample test cases and computes metrics.
"""

import json
import os
from typing import List, Dict, Any
from pathlib import Path

from src.graph import run_medical_scribe_pipeline
from src.evaluation.metrics import compute_comprehensive_metrics
from src.models import GoldStandardCase


def load_sample_dialogues(data_dir: str = "data") -> List[Dict[str, Any]]:
    """
    Load sample dialogues from JSONL file.

    Args:
        data_dir: Directory containing data files

    Returns:
        List of dialogue dicts
    """
    dialogues_path = os.path.join(data_dir, "sample_dialogues.jsonl")

    if not os.path.exists(dialogues_path):
        print(f"Warning: {dialogues_path} not found")
        return []

    dialogues = []
    with open(dialogues_path, 'r') as f:
        for line in f:
            if line.strip():
                dialogues.append(json.loads(line))

    return dialogues


def load_gold_soap_notes(data_dir: str = "data") -> Dict[str, Any]:
    """
    Load gold standard SOAP notes from JSONL file.

    Args:
        data_dir: Directory containing data files

    Returns:
        Dict mapping case_id to gold SOAP data
    """
    gold_path = os.path.join(data_dir, "gold_soap_notes.jsonl")

    if not os.path.exists(gold_path):
        print(f"Warning: {gold_path} not found")
        return {}

    gold_data = {}
    with open(gold_path, 'r') as f:
        for line in f:
            if line.strip():
                case = json.loads(line)
                gold_data[case['case_id']] = case

    return gold_data


def format_dialogue_as_transcript(dialogue: Dict[str, Any]) -> str:
    """
    Convert dialogue turns into a transcript string.

    Args:
        dialogue: Dialogue dict with 'turns' list

    Returns:
        Formatted transcript
    """
    turns = dialogue.get('turns', [])
    transcript_lines = []

    for turn in turns:
        speaker = turn.get('speaker', 'Unknown')
        text = turn.get('text', '')
        transcript_lines.append(f"{speaker}: {text}")

    return '\n'.join(transcript_lines)


def run_evaluation(data_dir: str = "data") -> None:
    """
    Run evaluation on all sample cases and print results.

    Args:
        data_dir: Directory containing data files
    """
    print("="*80)
    print("MEDICAL SCRIBE EVALUATION")
    print("="*80)
    print()

    # Load data
    print("Loading evaluation data...")
    dialogues = load_sample_dialogues(data_dir)
    gold_soap_notes = load_gold_soap_notes(data_dir)

    if not dialogues:
        print("✗ No sample dialogues found. Please create data/sample_dialogues.jsonl")
        return

    if not gold_soap_notes:
        print("✗ No gold SOAP notes found. Please create data/gold_soap_notes.jsonl")
        return

    print(f"✓ Loaded {len(dialogues)} dialogues and {len(gold_soap_notes)} gold references\n")

    # Run evaluation on each case
    all_metrics = []

    for dialogue in dialogues:
        case_id = dialogue.get('case_id')
        print(f"\n{'='*80}")
        print(f"CASE {case_id}: {dialogue.get('description', 'No description')}")
        print(f"{'='*80}\n")

        # Get gold data
        gold = gold_soap_notes.get(case_id)
        if not gold:
            print(f"✗ No gold data found for case {case_id}, skipping...")
            continue

        # Format transcript
        transcript = format_dialogue_as_transcript(dialogue)
        print(f"Transcript ({len(transcript)} chars):")
        print(transcript[:200] + "...\n")

        # Run pipeline
        print("Running medical scribe pipeline...")
        try:
            result = run_medical_scribe_pipeline(input_text=transcript)

            if result.error:
                print(f"✗ Pipeline error: {result.error}")
                continue

            # Extract outputs
            predicted_encounter = result.encounter
            predicted_soap_text = result.soap_note.to_formatted_string() if result.soap_note else ""

            gold_entities = gold.get('entities', {})
            gold_soap_text = gold.get('soap_note', '')

            # Compute metrics
            print("\nComputing metrics...")
            metrics = compute_comprehensive_metrics(
                predicted_encounter=predicted_encounter,
                predicted_soap_text=predicted_soap_text,
                gold_entities=gold_entities,
                gold_soap_text=gold_soap_text
            )

            metrics['case_id'] = case_id
            all_metrics.append(metrics)

            # Print case results
            print(f"\nRESULTS FOR CASE {case_id}:")
            print(f"  Entity Extraction:")
            if 'symptom_f1' in metrics:
                print(f"    Symptom F1:    {metrics['symptom_f1']:.3f}")
            if 'diagnosis_f1' in metrics:
                print(f"    Diagnosis F1:  {metrics['diagnosis_f1']:.3f}")
            if 'medication_f1' in metrics:
                print(f"    Medication F1: {metrics['medication_f1']:.3f}")
            print(f"    Average F1:    {metrics['avg_entity_f1']:.3f}")

            print(f"\n  SOAP Note Quality:")
            print(f"    ROUGE-L:       {metrics['rouge_l']:.3f}")

            print(f"\n  Readability:")
            print(f"    Flesch Reading Ease:   {metrics['flesch_reading_ease']:.1f}")
            print(f"    Flesch-Kincaid Grade:  {metrics['flesch_kincaid_grade']:.1f}")
            print(f"    Avg Sentence Length:   {metrics['avg_sentence_length']:.1f} words")

            # Show consistency check results
            if result.consistency_report:
                print(f"\n  Consistency Check:")
                print(f"    Is Consistent: {result.consistency_report.is_consistent}")
                print(f"    Issues Found:  {len(result.consistency_report.issues_found)}")
                print(f"    Was Revised:   {result.consistency_report.was_revised}")

        except Exception as e:
            print(f"✗ Error processing case {case_id}: {e}")
            import traceback
            traceback.print_exc()
            continue

    # Compute aggregate metrics
    if all_metrics:
        print(f"\n\n{'='*80}")
        print("AGGREGATE RESULTS")
        print(f"{'='*80}\n")

        # Average metrics across all cases
        metric_keys = [
            'avg_entity_f1',
            'symptom_f1',
            'diagnosis_f1',
            'medication_f1',
            'rouge_l',
            'flesch_reading_ease',
            'flesch_kincaid_grade',
            'avg_sentence_length'
        ]

        print(f"Results across {len(all_metrics)} cases:\n")

        for key in metric_keys:
            values = [m[key] for m in all_metrics if key in m]
            if values:
                avg = sum(values) / len(values)
                print(f"  {key:25s}: {avg:.3f}")

        print(f"\n{'='*80}")
        print("✓ Evaluation complete!")
        print(f"{'='*80}\n")

    else:
        print("\n✗ No metrics computed. Check for errors above.")


if __name__ == "__main__":
    # Run evaluation from project root
    import sys

    # Add project root to path if needed
    project_root = Path(__file__).parent.parent.parent
    if str(project_root) not in sys.path:
        sys.path.insert(0, str(project_root))

    run_evaluation(data_dir=str(project_root / "data"))
