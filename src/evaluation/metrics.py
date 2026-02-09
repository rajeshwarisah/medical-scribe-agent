"""
Evaluation metrics for the medical scribe system.

Includes:
- Entity extraction F1 score
- ROUGE-L for text similarity
- Flesch Reading Ease for readability
"""

from typing import List, Set, Dict, Any, Tuple
import re
import textstat
from rouge_score import rouge_scorer


def normalize_text(text: str) -> str:
    """
    Normalize text for comparison.

    Args:
        text: Input text

    Returns:
        Normalized text (lowercase, no extra whitespace)
    """
    text = text.lower()
    text = re.sub(r'\s+', ' ', text)
    text = re.sub(r'[^\w\s]', '', text)
    return text.strip()


def extract_entity_names(entities: List[Any]) -> Set[str]:
    """
    Extract entity names from a list of Pydantic model instances.

    Args:
        entities: List of entity objects (Symptom, Diagnosis, Medication, etc.)

    Returns:
        Set of normalized entity names
    """
    names = set()
    for entity in entities:
        # Handle different entity types
        if hasattr(entity, 'name'):
            names.add(normalize_text(entity.name))
        elif hasattr(entity, 'condition'):
            names.add(normalize_text(entity.condition))
        elif hasattr(entity, 'test_name'):
            names.add(normalize_text(entity.test_name))
    return names


def compute_entity_f1(
    predicted_entities: List[Any],
    gold_entities: List[str] | List[Any],
    fuzzy_match: bool = False
) -> Dict[str, float]:
    """
    Compute precision, recall, and F1 for entity extraction.

    Args:
        predicted_entities: List of predicted entity objects
        gold_entities: List of gold entity objects or strings
        fuzzy_match: If True, use substring matching instead of exact

    Returns:
        Dict with 'precision', 'recall', 'f1' scores
    """
    # Extract names from predicted entities
    predicted_names = extract_entity_names(predicted_entities)

    # Handle gold entities (could be strings or objects)
    if gold_entities and isinstance(gold_entities[0], str):
        gold_names = {normalize_text(name) for name in gold_entities}
    else:
        gold_names = extract_entity_names(gold_entities)

    if len(predicted_names) == 0 and len(gold_names) == 0:
        return {'precision': 1.0, 'recall': 1.0, 'f1': 1.0}

    if len(predicted_names) == 0:
        return {'precision': 0.0, 'recall': 0.0, 'f1': 0.0}

    if len(gold_names) == 0:
        return {'precision': 0.0, 'recall': 0.0, 'f1': 0.0}

    # Compute matches
    if fuzzy_match:
        # Fuzzy matching: count substring matches
        matches = 0
        for pred in predicted_names:
            for gold in gold_names:
                if pred in gold or gold in pred:
                    matches += 1
                    break
    else:
        # Exact matching
        matches = len(predicted_names & gold_names)

    # Compute metrics
    precision = matches / len(predicted_names) if len(predicted_names) > 0 else 0
    recall = matches / len(gold_names) if len(gold_names) > 0 else 0
    f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0

    return {
        'precision': round(precision, 4),
        'recall': round(recall, 4),
        'f1': round(f1, 4),
        'predicted_count': len(predicted_names),
        'gold_count': len(gold_names),
        'matches': matches
    }


def compute_rouge_l(predicted_text: str, reference_text: str) -> float:
    """
    Compute ROUGE-L score between predicted and reference text.

    ROUGE-L measures the longest common subsequence between texts.

    Args:
        predicted_text: Generated text
        reference_text: Reference/gold text

    Returns:
        ROUGE-L F1 score (0-1)
    """
    scorer = rouge_scorer.RougeScorer(['rougeL'], use_stemmer=True)
    scores = scorer.score(reference_text, predicted_text)
    return round(scores['rougeL'].fmeasure, 4)


def compute_readability(text: str) -> Dict[str, float]:
    """
    Compute readability metrics for text.

    Uses Flesch Reading Ease and other standard metrics.

    Args:
        text: Input text

    Returns:
        Dict with various readability scores
    """
    if not text or len(text.strip()) == 0:
        return {
            'flesch_reading_ease': 0.0,
            'flesch_kincaid_grade': 0.0,
            'avg_sentence_length': 0.0
        }

    try:
        flesch_ease = textstat.flesch_reading_ease(text)
        flesch_grade = textstat.flesch_kincaid_grade(text)

        # Calculate average sentence length
        sentences = textstat.sentence_count(text)
        words = textstat.lexicon_count(text, removepunct=True)
        avg_sentence_length = words / sentences if sentences > 0 else 0

        return {
            'flesch_reading_ease': round(flesch_ease, 2),
            'flesch_kincaid_grade': round(flesch_grade, 2),
            'avg_sentence_length': round(avg_sentence_length, 2)
        }
    except Exception as e:
        print(f"Warning: Readability computation failed: {e}")
        return {
            'flesch_reading_ease': 0.0,
            'flesch_kincaid_grade': 0.0,
            'avg_sentence_length': 0.0
        }


def compute_comprehensive_metrics(
    predicted_encounter: Any,
    predicted_soap_text: str,
    gold_entities: Dict[str, List[str]],
    gold_soap_text: str
) -> Dict[str, Any]:
    """
    Compute all evaluation metrics for a case.

    Args:
        predicted_encounter: Predicted ClinicalEncounter object
        predicted_soap_text: Generated SOAP note text
        gold_entities: Dict with keys like 'symptoms', 'diagnoses', 'medications'
        gold_soap_text: Reference SOAP note text

    Returns:
        Dict with all computed metrics
    """
    metrics = {}

    # Entity extraction metrics
    if 'symptoms' in gold_entities:
        symptom_f1 = compute_entity_f1(
            predicted_encounter.symptoms,
            gold_entities['symptoms']
        )
        metrics['symptom_f1'] = symptom_f1['f1']
        metrics['symptom_precision'] = symptom_f1['precision']
        metrics['symptom_recall'] = symptom_f1['recall']

    if 'diagnoses' in gold_entities:
        diagnosis_f1 = compute_entity_f1(
            predicted_encounter.diagnoses,
            gold_entities['diagnoses']
        )
        metrics['diagnosis_f1'] = diagnosis_f1['f1']
        metrics['diagnosis_precision'] = diagnosis_f1['precision']
        metrics['diagnosis_recall'] = diagnosis_f1['recall']

    if 'medications' in gold_entities:
        medication_f1 = compute_entity_f1(
            predicted_encounter.medications,
            gold_entities['medications']
        )
        metrics['medication_f1'] = medication_f1['f1']
        metrics['medication_precision'] = medication_f1['precision']
        metrics['medication_recall'] = medication_f1['recall']

    # Compute average entity F1
    f1_scores = [
        metrics.get('symptom_f1', 0),
        metrics.get('diagnosis_f1', 0),
        metrics.get('medication_f1', 0)
    ]
    metrics['avg_entity_f1'] = round(sum(f1_scores) / len(f1_scores), 4)

    # ROUGE-L for SOAP note
    metrics['rouge_l'] = compute_rouge_l(predicted_soap_text, gold_soap_text)

    # Readability
    readability = compute_readability(predicted_soap_text)
    metrics['flesch_reading_ease'] = readability['flesch_reading_ease']
    metrics['flesch_kincaid_grade'] = readability['flesch_kincaid_grade']
    metrics['avg_sentence_length'] = readability['avg_sentence_length']

    return metrics


if __name__ == "__main__":
    # Test metrics
    print("Testing evaluation metrics...\n")

    # Test entity F1
    print("Testing Entity F1:")
    from src.models import Symptom, Diagnosis

    predicted = [
        Symptom(name="cough", severity="moderate"),
        Symptom(name="fever", severity="mild")
    ]
    gold = ["cough", "fever", "headache"]

    f1_result = compute_entity_f1(predicted, gold)
    print(f"  Predicted: {[s.name for s in predicted]}")
    print(f"  Gold: {gold}")
    print(f"  Precision: {f1_result['precision']}")
    print(f"  Recall: {f1_result['recall']}")
    print(f"  F1: {f1_result['f1']}")

    # Test ROUGE-L
    print("\nTesting ROUGE-L:")
    pred_text = "Patient has cough and fever. Diagnosed with upper respiratory infection."
    ref_text = "Patient presents with cough and fever. Assessment is upper respiratory infection."
    rouge = compute_rouge_l(pred_text, ref_text)
    print(f"  ROUGE-L: {rouge}")

    # Test readability
    print("\nTesting Readability:")
    sample_text = """
    The patient presents with a persistent cough lasting five days.
    Temperature is elevated at 100.4 degrees Fahrenheit.
    Assessment indicates a probable viral upper respiratory infection.
    """
    readability = compute_readability(sample_text)
    print(f"  Flesch Reading Ease: {readability['flesch_reading_ease']}")
    print(f"  Flesch-Kincaid Grade: {readability['flesch_kincaid_grade']}")
    print(f"  Avg Sentence Length: {readability['avg_sentence_length']}")

    print("\n✓ All metrics tested!")
