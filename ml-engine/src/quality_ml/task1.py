
"""Task 1 contextual requirement quality assessment."""

from quality_ml.inference import RequirementQualityModel
from quality_ml.quality_checks import (
    check_structural_completeness,
    find_detailed_quality_issues,
    find_vague_terms,
)


class Task1QualityAnalyzer:
    """Combine the trained classifier with explainable quality checks."""

    def __init__(self):
        self.model = RequirementQualityModel()

    def analyze(self, text: str) -> dict:
        """Assess quality and return evidence-based improvement suggestions."""

        if not text or not text.strip():
            raise ValueError("Requirement text must not be empty.")

        # Run the existing trained model.
        model_result = self.model.predict(text)

        # Run structural and detailed quality checks.
        structure_result = check_structural_completeness(text)
        vague_terms = find_vague_terms(text)
        detailed_issues = find_detailed_quality_issues(text)

        model_label = model_result["label"]
        ok_probability = model_result["probabilities"]["ok"]

        # --------------------------------------------------------
        # Determine whether clarification is needed.
        #
        # Only selected issue types influence this decision.
        # A vague word alone does not automatically change
        # the final quality label.
        # --------------------------------------------------------

        clarification_types = {
            "missing_actor",
            "missing_action",
            "unmeasurable_condition",
            "missing_acceptance_details",
        }

        needs_clarification = (
            not structure_result["complete"]
            or any(
                issue["type"] in clarification_types
                for issue in detailed_issues
            )
        )

        # --------------------------------------------------------
        # Final quality classification.
        #
        # The trained model's prediction is preserved internally.
        # The final label combines that prediction with
        # the explicit clarification checks.
        # --------------------------------------------------------

        if needs_clarification:
            quality_label = "Needs Clarification"
        elif model_label == "ok":
            quality_label = "Good"
        else:
            quality_label = "Poor"

        # Preserve the existing quality-score calculation.
        quality_score = min(
            ok_probability,
            structure_result["score"],
        )

        # --------------------------------------------------------
        # Build clear, non-duplicated quality issues.
        # --------------------------------------------------------

        issues: list[dict] = []

        detailed_types = {
            issue["type"]
            for issue in detailed_issues
        }

        # Keep structural warnings unless a detailed warning
        # already explains the same missing element.
        for element in structure_result["missing_elements"]:

            if (
                element == "subject"
                and "missing_actor" in detailed_types
            ):
                continue

            if (
                element == "action"
                and "missing_action" in detailed_types
            ):
                continue

            issues.append(
                {
                    "type": "missing_information",
                    "message": (
                        f"Missing structural element: {element}."
                    ),
                }
            )

        # Avoid duplicating the vague-word finding.
        if (
            vague_terms
            and "vague_terms" not in detailed_types
        ):
            issues.append(
                {
                    "type": "vague_terms",
                    "message": (
                        "Potentially vague terms detected: "
                        + ", ".join(
                            f'"{term}"'
                            for term in vague_terms
                        )
                        + "."
                    ),
                    "terms": vague_terms,
                }
            )

        # Add detailed reasons and suggested improvements.
        for finding in detailed_issues:

            message = finding["message"]
            suggestion = finding.get("suggestion")

            if suggestion:
                message += (
                    " Suggested improvement: "
                    + suggestion
                )

            issues.append(
                {
                    "type": finding["type"],
                    "message": message,
                    "terms": finding.get("terms", []),
                }
            )

        # Preserve a general concern when the trained model
        # predicts a defect but no specific issue is detected.
        #
        # Do not invent a reason that the checks did not find.
        if model_label == "defect" and not issues:
            issues.append(
                {
                    "type": "quality_defect",
                    "message": (
                        "The requirement was flagged for a "
                        "possible quality concern, but the "
                        "checks did not identify a specific "
                        "missing element or unclear word. "
                        "Review whether the requirement is "
                        "clear, complete, and testable; "
                        "no specific defect is confirmed."
                    ),
                }
            )

        # --------------------------------------------------------
        # Return the existing response structure.
        #
        # This remains compatible with routes.py and the
        # current frontend API types.
        # --------------------------------------------------------

        return {
            "label": quality_label,
            "score": quality_score,
            "model_label": model_label,
            "model_probabilities": model_result["probabilities"],
            "structural_completeness": structure_result,
            "vague_terms": vague_terms,
            "issues": issues,
        }
