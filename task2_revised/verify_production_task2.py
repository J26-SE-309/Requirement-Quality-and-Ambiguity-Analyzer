
import sys

sys.path.insert(0, "ml-engine/src")

from quality_ml.task2 import Task2AmbiguityAnalyzer

cases = [
    (
        "The manager reviewed the developer and the tester "
        "before they submitted the report.",
        "they",
        "the developer and the tester",
    ),
    (
        "The application sends the transaction to the payment "
        "service which validates the request.",
        "which",
        "the payment service",
    ),
    (
        "The project manager discussed the requirements with "
        "the software engineer who updated the document "
        "before she submitted it.",
        "she",
        "the software engineer",
    ),
]

analyzer = Task2AmbiguityAnalyzer()
passed = 0

for text, reference_text, expected in cases:
    result = analyzer.analyze(text)

    reference = next(
        item
        for item in result["references"]
        if item["reference"] == reference_text
    )

    actual = reference["best_candidate"]
    success = actual == expected

    print(
        f'{"PASS" if success else "FAIL"}: '
        f'{reference_text} -> {actual!r}; '
        f'expected {expected!r}'
    )

    passed += success

print(f"\nResult: {passed}/{len(cases)} passed")

if passed != len(cases):
    sys.exit(1)
