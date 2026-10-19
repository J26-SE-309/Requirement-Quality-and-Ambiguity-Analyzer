
"""API tests for raw EXP-04 and rule-assisted stability decisions."""

import pytest
from fastapi.testclient import TestClient
from quality_ml import task3_mutations

from app.api.v1 import routes
from app.main import create_app

client = TestClient(create_app())

ENDPOINT = "/api/v1/stability/auto-analyze"

ORIGINAL = (
    "The system must send an email notification "
    "within 5 minutes after a user submits a request."
)


class FakeStabilityAnalyzer:
    """Return controlled predictions without loading EXP-04."""

    threshold = 0.90

    def analyze(self, original: str, modified: str) -> dict:
        """Simulate the trained stability model."""

        if "10 minutes" in modified:
            similarity = 0.4982
        elif "must not send" in modified:
            similarity = 0.9782
        elif "may send" in modified:
            similarity = 0.9704
        else:
            similarity = 0.9641

        label = (
            "stable"
            if similarity >= self.threshold
            else "potentially_unstable"
        )

        return {
            "label": label,
            "score": similarity,
            "similarity": similarity,
        }


@pytest.fixture
def mocked_analyzer(monkeypatch):
    """Prevent loading the actual EXP-04 model."""

    monkeypatch.setattr(
        routes,
        "_get_task3_analyzer",
        lambda: FakeStabilityAnalyzer(),
    )


def analyze_mutation(
    monkeypatch,
    mutation_type: str,
    modified_text: str,
    intended_effect: str = "change",
):
    """Call the API with a controlled mutation."""

    mutation = {
        "mutation_type": mutation_type,
        "intended_effect": intended_effect,
        "description": "Controlled test mutation.",
        "modified_text": modified_text,
    }

    monkeypatch.setattr(
        task3_mutations,
        "generate_mutations",
        lambda text, max_mutations: [mutation],
    )

    response = client.post(
        ENDPOINT,
        json={
            "requirement_id": "TEST-001",
            "text": ORIGINAL,
            "max_mutations": 6,
        },
    )

    assert response.status_code == 200, response.text
    return response.json()


@pytest.mark.usefixtures("mocked_analyzer")
def test_negation_preserves_model_but_changes_final_decision(monkeypatch):
    modified = ORIGINAL.replace(
        "must send",
        "must not send",
    )

    data = analyze_mutation(monkeypatch, "negation", modified)
    result = data["mutations"][0]

    assert result["model_label"] == "stable"
    assert result["stability"]["label"] == "potentially_unstable"
    assert result["rule_assisted_label"] == "potentially_unstable"
    assert result["model_rule_disagreement"] is True
    assert result["similarity"] == pytest.approx(0.9782)


@pytest.mark.usefixtures("mocked_analyzer")
def test_permission_change_uses_verified_rule(monkeypatch):
    modified = ORIGINAL.replace(
        "must send",
        "may send",
    )

    data = analyze_mutation(
        monkeypatch,
        "obligation_to_permission",
        modified,
    )
    result = data["mutations"][0]

    assert result["model_label"] == "stable"
    assert result["stability"]["label"] == "potentially_unstable"
    assert result["rule_assisted_label"] == "potentially_unstable"
    assert result["model_rule_disagreement"] is True


@pytest.mark.usefixtures("mocked_analyzer")
def test_modal_paraphrase_reports_agreement(monkeypatch):
    modified = ORIGINAL.replace(
        "must send",
        "shall send",
    )

    data = analyze_mutation(
        monkeypatch,
        "modal_paraphrase",
        modified,
        intended_effect="preserve",
    )
    result = data["mutations"][0]

    assert result["model_label"] == "stable"
    assert result["stability"]["label"] == "stable"
    assert result["rule_assisted_label"] == "stable"
    assert result["model_rule_disagreement"] is False


@pytest.mark.usefixtures("mocked_analyzer")
def test_numeric_change_uses_verified_rule(monkeypatch):
    modified = ORIGINAL.replace(
        "5 minutes",
        "10 minutes",
    )

    data = analyze_mutation(
        monkeypatch,
        "numeric_change",
        modified,
    )
    result = data["mutations"][0]

    assert result["model_label"] == "potentially_unstable"
    assert result["stability"]["label"] == "potentially_unstable"
    assert result["rule_assisted_label"] == "potentially_unstable"
    assert result["model_rule_disagreement"] is False


@pytest.mark.usefixtures("mocked_analyzer")
def test_action_paraphrase_falls_back_to_model(monkeypatch):
    modified = ORIGINAL.replace(
        "must send",
        "must transmit",
    )

    data = analyze_mutation(
        monkeypatch,
        "action_paraphrase",
        modified,
        intended_effect="preserve",
    )
    result = data["mutations"][0]

    assert result["model_label"] == "stable"
    assert result["stability"]["label"] == "stable"
    assert result["rule_assisted_label"] is None
    assert result["model_rule_disagreement"] is False


@pytest.mark.usefixtures("mocked_analyzer")
def test_mismatched_mutation_type_does_not_trigger_rule(monkeypatch):
    modified = ORIGINAL.replace(
        "must send",
        "may send",
    )

    data = analyze_mutation(
        monkeypatch,
        "negation",
        modified,
    )
    result = data["mutations"][0]

    assert result["model_label"] == "stable"
    assert result["rule_assisted_label"] is None
    assert result["stability"]["label"] == "stable"
    assert result["model_rule_disagreement"] is False


@pytest.mark.usefixtures("mocked_analyzer")
def test_boundary_reversal_uses_verified_rule(monkeypatch):
    original = "The system must retain at least 5 records."
    modified = "The system must retain at most 5 records."

    assert routes._verify_controlled_mutation(
        original,
        modified,
        "boundary_reversal",
    ) == "potentially_unstable"


@pytest.mark.usefixtures("mocked_analyzer")
def test_unverified_numeric_edit_has_no_rule_label(monkeypatch):
    modified = ORIGINAL.replace(
        "5 minutes",
        "20 minutes",
    )

    data = analyze_mutation(
        monkeypatch,
        "numeric_change",
        modified,
    )
    result = data["mutations"][0]

    assert result["rule_assisted_label"] is None
    assert result["stability"]["label"] == result["model_label"]


@pytest.mark.usefixtures("mocked_analyzer")
def test_summary_counts_use_final_decisions(monkeypatch):
    mutations = [
        {
            "mutation_type": "negation",
            "intended_effect": "change",
            "description": "Negation mutation.",
            "modified_text": ORIGINAL.replace(
                "must send",
                "must not send",
            ),
        },
        {
            "mutation_type": "numeric_change",
            "intended_effect": "change",
            "description": "Numeric mutation.",
            "modified_text": ORIGINAL.replace(
                "5 minutes",
                "10 minutes",
            ),
        },
    ]

    monkeypatch.setattr(
        task3_mutations,
        "generate_mutations",
        lambda text, max_mutations: mutations,
    )

    response = client.post(
        ENDPOINT,
        json={
            "requirement_id": "TEST-001",
            "text": ORIGINAL,
            "max_mutations": 6,
        },
    )

    assert response.status_code == 200, response.text

    data = response.json()

    assert data["total_mutations"] == 2
    assert data["stable_count"] == 0
    assert data["potentially_unstable_count"] == 2
    assert all(
        item["stability"]["label"] == "potentially_unstable"
        for item in data["mutations"]
    )


@pytest.mark.usefixtures("mocked_analyzer")
def test_empty_requirement_is_rejected():
    response = client.post(
        ENDPOINT,
        json={
            "requirement_id": "TEST-001",
            "text": "   ",
            "max_mutations": 6,
        },
    )

    assert response.status_code == 422
