
"""Deterministic, controlled mutations for Task 3 stability testing.

Generation intent is a hypothesis, not verified semantic ground truth.
"""

import re

# Conservative alternatives for common software requirement actions.
# These are candidate paraphrases, not universally equivalent expressions.
ACTION_PARAPHRASES = {
    "notify": "alert",
    "display": "show",
    "show": "display",
    "retrieve": "fetch",
    "fetch": "retrieve",
    "store": "save",
    "save": "store",
    "send": "transmit",
    "transmit": "send",
}

# Restrict paraphrasing to an action directly following an obligation
# or to an action following "shall/must be able to".
ACTION_PATTERN = re.compile(
    r"\b(shall|must)\s+"
    r"(?:(?:be\s+able\s+to)\s+)?"
    r"(?P<action>notify|display|show|retrieve|fetch|"
    r"store|save|send|transmit)\b",
    flags=re.IGNORECASE,
)


def _match_case(original: str, replacement: str) -> str:
    """Preserve capitalization of the replaced word."""
    if original.isupper():
        return replacement.upper()

    if original.istitle():
        return replacement.capitalize()

    return replacement


def generate_mutations(text: str, max_mutations: int = 6) -> list[dict[str, str]]:
    """Generate unique, one-edit variations of a software requirement."""
    original = text.strip()

    if not original:
        raise ValueError("Original requirement must not be empty.")

    if not 1 <= max_mutations <= 8:
        raise ValueError("max_mutations must be between 1 and 8.")

    candidates: list[dict[str, str]] = []
    seen = {original.casefold()}

    def add(kind: str, intent: str, description: str, modified: str) -> None:
        modified = modified.strip()

        if not modified or modified.casefold() in seen:
            return

        seen.add(modified.casefold())

        candidates.append(
            {
                "mutation_type": kind,
                "intended_effect": intent,
                "description": description,
                "modified_text": modified,
            }
        )

    modal = re.search(
        r"\b(shall|must)\b",
        original,
        flags=re.IGNORECASE,
    )

    # First try a controlled action-word paraphrase.
    # The meaning-preserving intention still requires validation.
    action_match = ACTION_PATTERN.search(original)

    if action_match:
        action = action_match.group("action")
        replacement = ACTION_PARAPHRASES[action.lower()]
        replacement = _match_case(action, replacement)

        add(
            "action_paraphrase",
            "preserve",
            f"Replace '{action.lower()}' with '{replacement.lower()}'.",
            original[:action_match.start("action")]
            + replacement
            + original[action_match.end("action"):],
        )

    # Fall back to modal paraphrasing if no supported action was found.
    elif modal:
        current_modal = modal.group()
        new_modal = (
            "must" if current_modal.lower() == "shall" else "shall"
        )
        new_modal = _match_case(current_modal, new_modal)

        add(
            "modal_paraphrase",
            "preserve",
            (
                f"Replace '{current_modal.lower()}' "
                f"with '{new_modal.lower()}'."
            ),
            original[:modal.start()]
            + new_modal
            + original[modal.end():],
        )

    # Change one numerical constraint.
    number = re.search(
        r"(?<![\w.])\d+(?:\.\d+)?(?![\w.])",
        original,
    )

    if number:
        value = float(number.group())

        new_value = value + (
            1 if value == 0 else max(1, round(value))
        )

        new_number = (
            str(int(new_value))
            if new_value.is_integer()
            else str(new_value)
        )

        add(
            "numeric_change",
            "change",
            (
                f"Change numeric value from "
                f"'{number.group()}' to '{new_number}'."
            ),
            original[:number.start()]
            + new_number
            + original[number.end():],
        )

    # Replace mandatory obligation with permission.
    if modal:
        replacement = _match_case(modal.group(), "may")

        add(
            "obligation_to_permission",
            "change",
            "Replace a mandatory obligation with permissive 'may'.",
            original[:modal.start()]
            + replacement
            + original[modal.end():],
        )

    # Negate a positive shall/must obligation.
    auxiliary = re.search(
        r"\b(shall|must)\b(?!\s+not\b)",
        original,
        flags=re.IGNORECASE,
    )

    if auxiliary:
        add(
            "negation",
            "change",
            "Negate the stated obligation.",
            original[:auxiliary.end()]
            + " not"
            + original[auxiliary.end():],
        )

    # Reverse quantitative boundaries.
    for word, replacement in (
        ("at least", "at most"),
        ("at most", "at least"),
    ):
        match = re.search(
            rf"\b{re.escape(word)}\b",
            original,
            flags=re.IGNORECASE,
        )

        if match:
            replacement = _match_case(
                match.group(),
                replacement,
            )

            add(
                "boundary_reversal",
                "change",
                (
                    f"Replace '{word}' "
                    f"with '{replacement.lower()}'."
                ),
                original[:match.start()]
                + replacement
                + original[match.end():],
            )
            break

    return candidates[:max_mutations]
