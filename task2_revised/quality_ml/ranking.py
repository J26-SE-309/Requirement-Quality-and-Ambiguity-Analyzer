"""EXP-04 reference ranking: 90% semantic similarity, 10% proximity."""
import math


def calculate_proximity_score(pronoun_position: int, candidate_position: int) -> float:
    distance = abs(pronoun_position - candidate_position)
    return 1.0 / (1.0 + math.log1p(distance))


def calculate_combined_score(semantic_score: float, proximity_score: float,
                             syntactic_score: float = 0.0,
                             semantic_weight: float = 0.9,
                             proximity_weight: float = 0.1,
                             syntactic_weight: float = 0.0) -> float:
    """Preserve EXP-04 validated weighting; syntactic input kept for API compatibility."""
    weights = (semantic_weight, proximity_weight, syntactic_weight)
    if any(w < 0 for w in weights) or sum(weights) <= 0:
        raise ValueError('Ranking weights must be nonnegative with positive total.')
    value = (semantic_weight * semantic_score + proximity_weight * proximity_score
             + syntactic_weight * syntactic_score) / sum(weights)
    return max(0.0, min(1.0, value))
