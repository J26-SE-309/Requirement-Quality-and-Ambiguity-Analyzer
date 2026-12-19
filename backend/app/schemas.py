
"""Request and response models: The API contract of this service.

They mirror the JSON Schemas in Synapse-Web/contracts/requirement-quality;
change both together.
"""

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field


# ---------------------------------------------------------------------
# Requirement input
# ---------------------------------------------------------------------


class RequirementIn(BaseModel):
    requirement_id: str
    project_id: str | None = None
    text: str = Field(min_length=1)
    modified_text: str | None = Field(default=None, min_length=1)


# ---------------------------------------------------------------------
# Common text span
# ---------------------------------------------------------------------


class TextSpan(BaseModel):
    start: int = Field(ge=0)
    end: int = Field(ge=0)
    text: str


# ---------------------------------------------------------------------
# Task 1: Requirement quality analysis
# ---------------------------------------------------------------------


class QualityIssue(BaseModel):
    type: str = Field(
        description=(
            "Defect category, e.g. incomplete, inconsistent, "
            "grammar, missing_information"
        )
    )
    message: str
    span: TextSpan | None = None
    terms: list[str] = Field(default_factory=list)


class QualityResult(BaseModel):
    label: str = Field(description="Overall quality category")
    score: float = Field(
        ge=0,
        le=1,
        description="1 = high quality",
    )
    issues: list[QualityIssue] = Field(default_factory=list)


# ---------------------------------------------------------------------
# Task 2: Referential and lexical ambiguity analysis
# ---------------------------------------------------------------------


class AmbiguityCandidate(BaseModel):
    candidate: str
    similarity: float = Field(ge=0, le=1)
    proximity: float = Field(ge=0, le=1)
    combined_score: float = Field(ge=0, le=1)
    rank: int = Field(ge=1)
    candidate_start: int = Field(ge=0)


class AmbiguityReference(BaseModel):
    reference: str

    reference_kind: Literal[
        "pronoun",
        "demonstrative",
        "relative",
    ]

    position: int = Field(ge=0)
    span: TextSpan
    linguistic: dict[str, str | int | None]

    candidate_count: int = Field(ge=0)
    is_ambiguous: bool
    signals: dict[str, bool]

    candidate_interpretations: list[AmbiguityCandidate] = Field(
        default_factory=list
    )

    similarity_gap: float = Field(ge=0, le=1)
    best_candidate: str | None = None
    confidence: float = Field(ge=0, le=1)
    competition_score: float = Field(ge=0, le=1)


class LexicalSenseCandidate(BaseModel):
    sense: str
    definition: str
    similarity: float
    combined_score: float


class LexicalAmbiguity(BaseModel):
    term: str
    span: TextSpan

    candidate_senses: list[LexicalSenseCandidate] = Field(
        default_factory=list
    )

    candidate_count: int = Field(ge=0)
    top2_margin: float | None = None

    normalized_entropy: float | None = Field(
        default=None,
        ge=0,
        le=1,
    )


class AmbiguityResult(BaseModel):
    is_ambiguous: bool

    score: float = Field(
        ge=0,
        le=1,
        description="1 = highly ambiguous",
    )

    spans: list[TextSpan] = Field(default_factory=list)
    references: list[AmbiguityReference] = Field(default_factory=list)

    lexical_ambiguities: list[LexicalAmbiguity] = Field(
        default_factory=list
    )


# ---------------------------------------------------------------------
# Task 1: Vagueness analysis
# ---------------------------------------------------------------------


class VaguenessResult(BaseModel):
    count: int = Field(ge=0)
    terms: list[TextSpan] = Field(default_factory=list)


# ---------------------------------------------------------------------
# Task 3: Interpretation stability analysis
# ---------------------------------------------------------------------


class StabilityResult(BaseModel):
    label: Literal[
        "stable",
        "potentially_unstable",
        "not_evaluated",
    ]

    score: float | None = Field(
        default=None,
        ge=0,
        le=1,
        description=(
            "Cosine similarity scaled to [0, 1], "
            "or null when stability was not evaluated. "
            "Not a calibrated probability."
        ),
    )


# ---------------------------------------------------------------------
# Combined requirement analysis response
# ---------------------------------------------------------------------


class RequirementAnalysis(BaseModel):
    requirement_id: str
    quality: QualityResult
    ambiguity: AmbiguityResult
    vagueness: VaguenessResult
    stability: StabilityResult

    confidence: float = Field(ge=0, le=1)

    explanation: str
    model_version: str
    analysed_at: datetime


# ---------------------------------------------------------------------
# Gemini: Lexical meaning selection and regeneration
# ---------------------------------------------------------------------


class LexicalMeaningSelection(BaseModel):
    """A meaning explicitly selected by the user for one word."""

    term: str = Field(min_length=1)
    start: int = Field(ge=0)
    end: int = Field(ge=0)
    definition: str = Field(min_length=1)


class RequirementRegenerationIn(BaseModel):
    """Original requirement and the user's selected lexical meanings."""

    text: str = Field(min_length=1)

    lexical_choices: list[LexicalMeaningSelection] = Field(
        default_factory=list
    )


class RequirementRegenerationOut(BaseModel):
    """The regenerated requirement returned by the AI service."""

    regenerated_text: str


# ---------------------------------------------------------------------
# Gemini: Regenerated requirement meaning comparison
# ---------------------------------------------------------------------


class RegenerationComparisonIn(BaseModel):
    """
    Original and regenerated requirements for semantic comparison.

    Gemini evaluates whether the regenerated requirement preserves
    the original requirement's intended meaning.
    """

    original_text: str = Field(min_length=1)
    regenerated_text: str = Field(min_length=1)


class RegenerationComparisonOut(BaseModel):
    """
    Gemini's assessment of meaning preservation.

    This is a semantic assessment, not a calibrated probability
    or an EXP-04 SBERT similarity score.
    """

    decision: Literal[
        "meaning_preserved",
        "meaning_changed",
        "needs_review",
    ]

    meaning_preserved: bool | None

    explanation: str

    changed_meaning: list[str] = Field(
        default_factory=list
    )

    added_constraints: list[str] = Field(
        default_factory=list
    )

    removed_information: list[str] = Field(
        default_factory=list
    )

    recommendation: str
