"""Tests for deterministic Task 3 mutation generation."""

from quality_ml.task3_mutations import generate_mutations


def test_generates_distinct_mutations():
    original = "The system shall retain records for 30 days."
    mutations = generate_mutations(original)
    texts = [item["modified_text"] for item in mutations]
    assert len(texts) >= 3
    assert len(texts) == len(set(texts))
    assert original not in texts
    assert {item["mutation_type"] for item in mutations} >= {
        "numeric_change", "negation", "modal_paraphrase"
    }


def test_no_mutations_when_no_supported_pattern():
    assert generate_mutations("An overview of data storage.") == []


def test_max_mutations():
    assert len(generate_mutations(
        "The system shall retain records for 30 days.", 2)) == 2
