
"""Evaluate first-stage ranking weight configurations on DAMIR validation."""

from pathlib import Path

import pandas as pd

from quality_ml.ambiguity_checks import (
    find_candidate_antecedents,
    find_pronouns,
)
from quality_ml.damir import load_damir, split_damir
from quality_ml.interpretations import generate_interpretations
from quality_ml.ranking import (
    calculate_combined_score,
    calculate_proximity_score,
    calculate_syntactic_score,
)
from quality_ml.semantic_similarity import rank_candidates


DATA_PATH = (
    Path(__file__).resolve().parents[3]
    / "Datasets"
    / "requirement-quality"
    / "DAMIR.xlsx"
)

# All weights sum to 1.0.
# W4 matches the current calculate_combined_score defaults.
# W5 matches the weights used in the earlier evaluation script.
WEIGHT_CONFIGURATIONS = {
    "W1_semantic_only": (1.00, 0.00, 0.00),
    "W2_semantic_proximity": (0.90, 0.10, 0.00),
    "W3_semantic_dominant": (0.80, 0.10, 0.10),
    "W4_current_defaults": (0.70, 0.15, 0.15),
    "W5_previous_evaluation": (0.70, 0.20, 0.10),
    "W6_balanced": (0.60, 0.20, 0.20),
    "W7_proximity_emphasis": (0.60, 0.30, 0.10),
}


def normalize(text: str) -> str:
    """Normalize text for annotation matching."""
    return " ".join(str(text).strip().lower().split())


def find_matching_pronoun(context, pronoun_text, position):
    """Find the DAMIR pronoun at the annotated position."""
    pronouns = find_pronouns(context)

    for pronoun in pronouns:
        if (
            pronoun["position"] == int(position)
            and pronoun["text"].lower() == str(pronoun_text).lower()
        ):
            return pronoun

    return None


def prepare_validation_occurrences(validation):
    """
    Generate candidates and semantic scores once per occurrence.

    The same prepared candidates are reused for every weight
    configuration so that only the ranking weights change.
    """
    prepared = []

    groups = validation.groupby(
        ["Id", "Context", "Pronoun", "Position"],
        sort=False,
    )

    for (
        occurrence_id,
        context,
        pronoun_text,
        position,
    ), group in groups:

        pronoun = find_matching_pronoun(
            context,
            pronoun_text,
            position,
        )

        if pronoun is None:
            continue

        candidates = find_candidate_antecedents(
            context,
            pronoun["position"],
        )

        annotated = {
            normalize(row["Candidate Antecedent"])
            for _, row in group.iterrows()
        }

        correct = {
            normalize(row["Candidate Antecedent"])
            for _, row in group.iterrows()
            if normalize(row["ResolvedAs"]) == "correct"
        }

        extracted_texts = {
            normalize(candidate["text"])
            for candidate in candidates
        }

        matched_annotated = annotated & extracted_texts
        matched_correct = correct & extracted_texts

        # Keep candidate-generation results even when no correct
        # candidate was extracted. This allows coverage reporting.
        candidate_records = []

        if candidates:
            interpretations = generate_interpretations(
                context,
                pronoun,
                candidates,
            )

            semantic_ranked = rank_candidates(
                context,
                interpretations,
            )

            for semantic_candidate in semantic_ranked:
                candidate_text = semantic_candidate["candidate"]
                normalized_text = normalize(candidate_text)

                extracted = next(
                    (
                        candidate
                        for candidate in candidates
                        if normalize(candidate["text"]) == normalized_text
                    ),
                    None,
                )

                if extracted is None:
                    continue

                candidate_records.append(
                    {
                        "candidate": candidate_text,
                        "similarity": semantic_candidate["similarity"],
                        "proximity": calculate_proximity_score(
                            pronoun["position"],
                            extracted["root_position"],
                        ),
                        "syntactic": calculate_syntactic_score(
                            extracted["dependency"],
                        ),
                        "is_correct": normalized_text in correct,
                    }
                )

        prepared.append(
            {
                "occurrence_id": str(occurrence_id),
                "candidate_count": len(candidates),
                "annotated_count": len(annotated),
                "correct_count": len(correct),
                "matched_annotated_count": len(matched_annotated),
                "matched_correct_count": len(matched_correct),
                "candidates": candidate_records,
            }
        )

    return prepared


def evaluate_configuration(prepared_occurrences, weights):
    """Evaluate one weight configuration using Top-1 and MRR."""
    semantic_weight, proximity_weight, syntactic_weight = weights

    ranking_evaluated = 0
    top1_correct = 0
    reciprocal_rank_sum = 0.0

    for occurrence in prepared_occurrences:
        candidates = occurrence["candidates"]

        # Ranking metrics are meaningful only when at least one
        # correctly annotated candidate was generated.
        if not any(candidate["is_correct"] for candidate in candidates):
            continue

        scored = []

        for candidate in candidates:
            combined_score = calculate_combined_score(
                semantic_score=candidate["similarity"],
                proximity_score=candidate["proximity"],
                syntactic_score=candidate["syntactic"],
                semantic_weight=semantic_weight,
                proximity_weight=proximity_weight,
                syntactic_weight=syntactic_weight,
            )

            scored.append(
                {
                    **candidate,
                    "combined_score": combined_score,
                }
            )

        scored.sort(
            key=lambda item: item["combined_score"],
            reverse=True,
        )

        ranking_evaluated += 1

        correct_ranks = [
            rank
            for rank, candidate in enumerate(scored, start=1)
            if candidate["is_correct"]
        ]

        best_correct_rank = min(correct_ranks)

        if best_correct_rank == 1:
            top1_correct += 1

        reciprocal_rank_sum += 1.0 / best_correct_rank

    if ranking_evaluated == 0:
        return {
            "ranking_evaluated": 0,
            "top1": 0.0,
            "mrr": 0.0,
        }

    return {
        "ranking_evaluated": ranking_evaluated,
        "top1": top1_correct / ranking_evaluated,
        "mrr": reciprocal_rank_sum / ranking_evaluated,
    }


def calculate_coverage(prepared_occurrences):
    """Calculate candidate and correct-candidate coverage."""
    total_annotated = sum(
        occurrence["annotated_count"]
        for occurrence in prepared_occurrences
    )

    matched_annotated = sum(
        occurrence["matched_annotated_count"]
        for occurrence in prepared_occurrences
    )

    total_correct = sum(
        occurrence["correct_count"]
        for occurrence in prepared_occurrences
    )

    matched_correct = sum(
        occurrence["matched_correct_count"]
        for occurrence in prepared_occurrences
    )

    candidate_coverage = (
        matched_annotated / total_annotated
        if total_annotated
        else 0.0
    )

    correct_candidate_coverage = (
        matched_correct / total_correct
        if total_correct
        else 0.0
    )

    occurrences_with_correct_candidate = sum(
        occurrence["matched_correct_count"] > 0
        for occurrence in prepared_occurrences
    )

    return {
        "occurrences_processed": len(prepared_occurrences),
        "occurrences_with_correct_candidate": (
            occurrences_with_correct_candidate
        ),
        "total_annotated_candidates": total_annotated,
        "matched_annotated_candidates": matched_annotated,
        "candidate_coverage": candidate_coverage,
        "total_correct_candidates": total_correct,
        "matched_correct_candidates": matched_correct,
        "correct_candidate_coverage": correct_candidate_coverage,
    }


def main():
    """Run the validation weight sensitivity experiment."""
    print("Loading DAMIR...")
    df = load_damir(DATA_PATH)

    print("Creating the fixed train/validation/test split...")
    _, validation, _ = split_damir(df)

    print()
    print("Validation split")
    print("================")
    print(f"Unique occurrences: {validation['Id'].nunique()}")
    print(f"Candidate annotation rows: {len(validation)}")

    print()
    print("Checking configured semantic model...")
    import os

    model_path = os.environ.get("QUALITY_ML_SEMANTIC_MODEL_PATH")

    if not model_path:
        raise EnvironmentError(
            "QUALITY_ML_SEMANTIC_MODEL_PATH is not set. "
            "Set it to the EXP-04 model directory before running."
        )

    print(f"Semantic model path: {model_path}")

    print()
    print("Preparing validation occurrences...")
    prepared = prepare_validation_occurrences(validation)

    coverage = calculate_coverage(prepared)

    print()
    print("Candidate-generation coverage")
    print("=============================")
    print(f"Occurrences processed: {coverage['occurrences_processed']}")
    print(
        "Occurrences with at least one correct candidate: "
        f"{coverage['occurrences_with_correct_candidate']}"
    )
    print(
        "Annotated candidates matched: "
        f"{coverage['matched_annotated_candidates']}/"
        f"{coverage['total_annotated_candidates']}"
    )
    print(f"Candidate coverage: {coverage['candidate_coverage']:.4f}")
    print(
        "Correct candidates matched: "
        f"{coverage['matched_correct_candidates']}/"
        f"{coverage['total_correct_candidates']}"
    )
    print(
        "Correct-candidate coverage: "
        f"{coverage['correct_candidate_coverage']:.4f}"
    )

    print()
    print("Ranking weight sensitivity results")
    print("==================================")

    results = []

    for name, weights in WEIGHT_CONFIGURATIONS.items():
        result = evaluate_configuration(prepared, weights)

        semantic, proximity, syntactic = weights

        row = {
            "configuration": name,
            "semantic_weight": semantic,
            "proximity_weight": proximity,
            "syntactic_weight": syntactic,
            **result,
        }

        results.append(row)

        print()
        print(name)
        print("-" * len(name))
        print(f"Semantic weight: {semantic:.2f}")
        print(f"Proximity weight: {proximity:.2f}")
        print(f"Syntactic weight: {syntactic:.2f}")
        print(f"Evaluated occurrences: {result['ranking_evaluated']}")
        print(f"Top-1 accuracy: {result['top1']:.4f}")
        print(f"MRR: {result['mrr']:.4f}")

    results_df = pd.DataFrame(results)

    output_path = Path(__file__).resolve().parent / (
        "experiment_weight_sensitivity_results.csv"
    )
    results_df.to_csv(output_path, index=False)

    print()
    print("Summary")
    print("=======")
    print(
        results_df[
            [
                "configuration",
                "ranking_evaluated",
                "top1",
                "mrr",
            ]
        ].to_string(index=False)
    )

    print()
    print(f"Results saved to: {output_path}")
    print()
    print(
        "Important: these results use the validation split only. "
        "Do not select weights using the test split."
    )


if __name__ == "__main__":
    main()
