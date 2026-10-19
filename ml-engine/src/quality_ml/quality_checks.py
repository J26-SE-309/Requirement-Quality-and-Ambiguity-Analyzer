
"""spaCy-based structural, vagueness, and explainable quality checks for Task 1."""

import re

import spacy

NLP = spacy.load("en_core_web_sm")

VAGUE_TERMS = {
    "adequate", "appropriate", "bad", "certain", "close", "common",
    "comparable", "convenient", "detail", "early", "easy", "effective",
    "efficient", "fast", "few", "flexible", "good", "large", "long",
    "much", "near", "normal", "normally", "particular", "powerful",
    "quick", "quickly", "reasonable", "reliable", "robust", "satisfactory",
    "secure", "several", "short", "similar", "simple", "small", "soon",
    "special", "sufficient", "various", "better", "best", "modern",
    "minimal", "maximum", "immediately", "usually",
}

VAGUE_PHRASES = {
    "as needed",
    "as soon as possible",
    "easy to use",
    "high performance",
    "user friendly",
    "user-friendly",
    "where appropriate",
    "and so on",
    "etc",
}

REQUIREMENT_MODALS = {
    "shall",
    "must",
    "should",
    "will",
    "required",
}

# Verbs that can describe complete actions without a direct object.
# This is a limited heuristic, not a complete grammar rule.
INTRANSITIVE_ACTIONS = {
    "respond",
    "start",
    "stop",
    "run",
    "operate",
    "restart",
    "wait",
    "connect",
    "disconnect",
}

# Expressions that may need measurable performance targets.
# They are review signals, not confirmed defects.
MEASUREMENT_TERMS = {
    "fast",
    "quick",
    "quickly",
    "soon",
    "immediately",
    "efficient",
    "high performance",
    "low latency",
    "responsive",
    "minimal delay",
}

TIME_UNITS = (
    r"milliseconds?|ms|seconds?|secs?|minutes?|mins?|"
    r"hours?|days?|weeks?|months?|years?"
)


def _require_text(text: str) -> None:
    """Reject empty requirement text."""

    if not text or not text.strip():
        raise ValueError("Requirement text must not be empty.")


def check_structural_completeness(text: str) -> dict:
    """Check basic structural elements of a requirement."""

    _require_text(text)

    doc = NLP(text)

    # Check whether a subject is present.
    has_subject = any(
        token.dep_ in {"nsubj", "nsubjpass", "csubj"}
        for token in doc
    )

    # Check whether the requirement contains obligation wording.
    has_requirement_modal = any(
        token.lemma_.lower() in REQUIREMENT_MODALS
        or token.text.lower() in REQUIREMENT_MODALS
        for token in doc
    )

    # Check whether an action or state is expressed.
    has_action_verb = any(
        token.pos_ in {"VERB", "AUX"}
        and token.lemma_.lower() not in REQUIREMENT_MODALS
        for token in doc
    )

    # Check whether an object or complement is present.
    has_object_or_complement = any(
        token.dep_ in {
            "dobj",
            "obj",
            "attr",
            "oprd",
            "acomp",
            "xcomp",
            "ccomp",
            "pobj",
        }
        for token in doc
    )

    # Some verbs do not require an object.
    has_intransitive_action = any(
        token.pos_ == "VERB"
        and token.lemma_.lower() in INTRANSITIVE_ACTIONS
        for token in doc
    )

    # Do not flag a missing object when an intransitive
    # action already forms a meaningful sentence.
    has_object_or_complement = (
        has_object_or_complement or has_intransitive_action
    )

    checks = {
        "subject": has_subject,
        "requirement_modal": has_requirement_modal,
        "action": has_action_verb,
        "object_or_complement": has_object_or_complement,
    }

    missing_elements = [
        name.replace("_", " ")
        for name, present in checks.items()
        if not present
    ]

    completeness_score = sum(checks.values()) / len(checks)

    return {
        "complete": completeness_score == 1.0,
        "score": completeness_score,
        "checks": checks,
        "missing_elements": missing_elements,
    }


def find_vague_terms(text: str) -> list[str]:
    """Find potentially vague words and phrases."""

    _require_text(text)

    doc = NLP(text)

    found: dict[str, str] = {}

    # Detect single-word vague expressions.
    for token in doc:
        if (
            token.is_alpha
            and token.lemma_.lower() in VAGUE_TERMS
        ):
            found.setdefault(
                token.text.casefold(),
                token.text,
            )

    # Detect multi-word expressions using original offsets.
    for phrase in sorted(
        VAGUE_PHRASES,
        key=len,
        reverse=True,
    ):
        pattern = (
            r"(?<!\w)"
            + r"\s+".join(
                re.escape(part)
                for part in phrase.split()
            )
            + r"(?!\w)"
        )

        match = re.search(
            pattern,
            text,
            flags=re.IGNORECASE,
        )

        if match:
            found.setdefault(
                match.group().casefold(),
                match.group(),
            )

    return list(found.values())


def find_detailed_quality_issues(text: str) -> list[dict]:
    """Identify supported quality concerns and suggested improvements.

    These findings are review signals, not confirmed defects.
    This function does not change the trained model's prediction.
    """

    _require_text(text)

    issues: list[dict] = []

    structure = check_structural_completeness(text)
    checks = structure["checks"]

    # 1. Missing actor or subject.
    if not checks["subject"]:
        issues.append(
            {
                "type": "missing_actor",
                "message": (
                    "The sentence does not clearly identify "
                    "who or what performs the action."
                ),
                "suggestion": (
                    "Name the system, user, or component "
                    "responsible for the action."
                ),
                "terms": [],
            }
        )

    # 2. Missing action.
    if not checks["action"]:
        issues.append(
            {
                "type": "missing_action",
                "message": (
                    "The expected action could not "
                    "be identified clearly."
                ),
                "suggestion": (
                    "Describe what the system or user must do."
                ),
                "terms": [],
            }
        )

    # 3. Vague or subjective wording.
    vague_terms = find_vague_terms(text)

    if vague_terms:
        issues.append(
            {
                "type": "vague_terms",
                "message": (
                    "Some words may have an unclear or "
                    "subjective meaning: "
                    + ", ".join(vague_terms)
                    + "."
                ),
                "suggestion": (
                    "Replace these words with precise wording "
                    "when the context requires it."
                ),
                "terms": vague_terms,
            }
        )

    # 4. Performance expressions without measurable targets.
    measurement_matches = [
        term
        for term in vague_terms
        if term.casefold() in MEASUREMENT_TERMS
    ]

    # Also detect expressions not in the vague-term list.
    for phrase in (
        "low latency",
        "minimal delay",
        "responsive",
    ):
        pattern = (
            r"(?<!\w)"
            + re.escape(phrase)
            + r"(?!\w)"
        )

        match = re.search(
            pattern,
            text,
            flags=re.IGNORECASE,
        )

        if match and not any(
            term.casefold() == match.group().casefold()
            for term in measurement_matches
        ):
            measurement_matches.append(match.group())

    # Detect a numerical time target.
    has_time_limit = bool(
        re.search(
            rf"\b\d+(?:\.\d+)?\s*(?:{TIME_UNITS})\b",
            text,
            flags=re.IGNORECASE,
        )
    )

    # Detect a numerical percentage, throughput,
    # storage, or bandwidth target.
    has_numeric_target = bool(
        re.search(
            r"\b\d+(?:\.\d+)?\s*"
            r"(?:%|percent|requests?/second|"
            r"transactions?/second|mb|gb|kb|mbps|gbps)\b",
            text,
            flags=re.IGNORECASE,
        )
    )

    if (
        measurement_matches
        and not has_time_limit
        and not has_numeric_target
    ):
        issues.append(
            {
                "type": "unmeasurable_condition",
                "message": (
                    "The requirement uses a performance "
                    "expression without a clear measurable "
                    "target: "
                    + ", ".join(measurement_matches)
                    + "."
                ),
                "suggestion": (
                    "If performance is important, specify "
                    "how it will be measured and the "
                    "acceptable limit."
                ),
                "terms": measurement_matches,
            }
        )

    # 5. Explicitly unfinished requirement details.
    # A standalone requirement does not always need
    # acceptance criteria inside the same sentence.
    placeholder = re.search(
        r"\b(?:TBD|to be determined|to be defined|"
        r"details? pending)\b",
        text,
        flags=re.IGNORECASE,
    )

    if placeholder:
        issues.append(
            {
                "type": "missing_acceptance_details",
                "message": (
                    "The requirement contains an "
                    "unfinished detail: "
                    + placeholder.group()
                    + "."
                ),
                "suggestion": (
                    "Replace the placeholder with the "
                    "agreed requirement before approval."
                ),
                "terms": [placeholder.group()],
            }
        )

    return issues
