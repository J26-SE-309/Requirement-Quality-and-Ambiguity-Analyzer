
"""Task 3 interpretation stability inference using fine-tuned SBERT."""

import json
import os
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer

from quality_ml.config import DATA_DIR

DEFAULT_MODEL_DIR = (
    DATA_DIR / "task3" / "final_model_EXP04"
)


class Task3StabilityAnalyzer:
    """Compare original and modified software requirements."""

    def __init__(self, model_dir: str | Path | None = None):
        configured_path = os.getenv("QUALITY_ML_STABILITY_MODEL_PATH")

        self.model_dir = Path(
            model_dir or configured_path or DEFAULT_MODEL_DIR
        ).resolve()

        encoder_dir = self.model_dir / "encoder"
        config_file = self.model_dir / "inference_config.json"

        if not encoder_dir.is_dir():
            raise FileNotFoundError(
                f"Task 3 encoder not found: {encoder_dir}"
            )

        if not config_file.is_file():
            raise FileNotFoundError(
                f"Task 3 configuration not found: {config_file}"
            )

        with config_file.open(encoding="utf-8") as file:
            config = json.load(file)

        if config.get("selected_model") != "EXP-04":
            raise ValueError("Expected the selected EXP-04 model.")

        self.threshold = float(config["threshold"])

        if not 0 <= self.threshold <= 1:
            raise ValueError("Invalid stability threshold.")

        self.model = SentenceTransformer(str(encoder_dir))

    def analyze(self, original_text: str, modified_text: str) -> dict:
        """Predict whether a modification preserves meaning."""

        if not original_text or not original_text.strip():
            raise ValueError("Original requirement must not be empty.")

        if not modified_text or not modified_text.strip():
            raise ValueError("Modified requirement must not be empty.")

        embeddings = self.model.encode(
            [original_text, modified_text],
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )

        cosine = float(np.dot(embeddings[0], embeddings[1]))
        cosine = max(-1.0, min(1.0, cosine))

        stable = cosine >= self.threshold

        return {
            "label": "stable" if stable else "potentially_unstable",
            "score": max(0.0, min(1.0, cosine)),
            "similarity": cosine,
            "threshold": self.threshold,
            "model_version": "task3-exp04-sbert",
        }
