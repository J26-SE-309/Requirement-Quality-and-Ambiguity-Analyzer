
from quality_ml.ambiguity_checks import (
    NLP,
    find_reference_expressions,
    find_candidate_antecedents,
)
from quality_ml.interpretations import build_interpretation
from quality_ml.semantic_similarity import calculate_similarity
from quality_ml.ranking import (
    calculate_combined_score,
    calculate_proximity_score,
)

cases = [
    (
        "The manager reviewed the developer and the tester "
        "before they submitted the report.",
        "they",
        "the developer and the tester",
    ),
    (
        "The application sends the transaction "
        "to the payment service which validates the request.",
        "which",
        "the payment service",
    ),
    (
        "The project manager discussed the requirements "
        "with the software engineer who updated the document "
        "before she submitted it.",
        "who",
        "the software engineer",
    ),
    (
        "The project manager discussed the requirements "
        "with the software engineer who updated the document "
        "before she submitted it.",
        "she",
        "the software engineer",
    ),
    (
        "The project manager discussed the requirements "
        "with the software engineer who updated the document "
        "before she submitted it.",
        "it",
        "the document",
    ),
]

for text, reference_word, expected in cases:
    doc = NLP(text)
    reference = next(
        ref for ref in find_reference_expressions(text)
        if ref["text"].lower() == reference_word
    )

    token = doc[reference["position"]]
    head = token.head

    clause_start = head.left_edge.idx
    clause_end = head.right_edge.idx + len(head.right_edge.text)

    clause = text[clause_start:clause_end]
    reference_start = reference["start"] - clause_start
    reference_end = reference["end"] - clause_start

    results = []

    for candidate in find_candidate_antecedents(
        text, reference["position"]
    ):
        interpretation = build_interpretation(
            clause,
            reference_start,
            reference_end,
            candidate["text"],
        )

        semantic = calculate_similarity(clause, interpretation)
        proximity = calculate_proximity_score(
            reference["position"],
            candidate["root_position"],
        )
        score = calculate_combined_score(semantic, proximity)

        results.append((score, candidate["text"]))

    results.sort(reverse=True)
    predicted = results[0][1] if results else None

    print("\nReference:", reference_word)
    print("Clause:", clause)
    print("Expected:", expected)
    print("Predicted:", predicted)
    print("Correct:", predicted == expected)
    print("Top candidates:", [
        (round(score, 4), name)
        for score, name in results[:3]
    ])
