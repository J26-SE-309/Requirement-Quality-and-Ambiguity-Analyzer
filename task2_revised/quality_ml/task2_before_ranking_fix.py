"""Referential + lexical ambiguity screening without handcrafted ranking rules."""
from quality_ml.ambiguity_checks import NLP, find_reference_expressions, get_ambiguity_signals
from quality_ml.interpretations import generate_interpretations
from quality_ml.ranking import calculate_combined_score, calculate_proximity_score
from quality_ml.semantic_similarity import rank_candidates, similarity_gap
from quality_ml.competition import candidate_competition
from quality_ml.lexical_ambiguity import analyze_word_senses

class Task2AmbiguityAnalyzer:
    # Provisional screening cutoff; must be calibrated on annotated evaluation examples.
    AMBIGUITY_COMPETITION_THRESHOLD = 0.95

    def _rank_reference_candidates(self, text: str, reference: dict, signals: dict) -> list[dict]:
        interpretations = generate_interpretations(text, reference, signals['candidates'])
        ranked = rank_candidates(text, interpretations)
        for item in ranked:
            matching = next((c for c in signals['candidates']
                             if c['text'] == item.get('candidate')
                             and c['start'] == item.get('candidate_start')), None)
            position = matching['root_position'] if matching else reference['position']
            proximity = calculate_proximity_score(reference['position'], position)
            score = calculate_combined_score(item['similarity'], proximity)
            item.update({'proximity': proximity, 'combined_score': score, 'ranking_score': score})
        ranked.sort(key=lambda c: c['combined_score'], reverse=True)
        for index, item in enumerate(ranked, 1):
            item['rank'] = index
        return ranked

    def analyze(self, text: str) -> dict:
        if not text or not text.strip():
            raise ValueError('Requirement text must not be empty.')
        analyses = []
        for reference in find_reference_expressions(text):
            signals = get_ambiguity_signals(text, reference['position'])
            ranked = self._rank_reference_candidates(text, reference, signals)
            evidence = candidate_competition(ranked)
            margin = evidence['top2_margin']
            competition = max(0.0, 1.0 - margin) if margin is not None else 0.0
            ambiguous = len(ranked) >= 2 and competition >= self.AMBIGUITY_COMPETITION_THRESHOLD
            best = ranked[0] if ranked else None
            analyses.append({
                'reference': reference['text'], 'reference_kind': reference['kind'],
                'position': reference['position'],
                'span': {'start': reference['start'], 'end': reference['end']},
                'linguistic': {k: reference.get(k) for k in
                               ('part_of_speech', 'dependency', 'head', 'head_position')},
                'candidate_count': len(ranked), 'is_ambiguous': ambiguous,
                'signals': {'lexical': False, 'syntactic': False,
                            'semantic': len(ranked) >= 2, 'anaphoric': len(ranked) >= 2},
                'candidate_interpretations': ranked,
                'similarity_gap': similarity_gap(ranked),
                'best_candidate': best.get('candidate') if best else None,
                'confidence': best['combined_score'] if best else 0.0,
                'competition_score': competition, **evidence,
            })
        lexical = analyze_word_senses(text, NLP)
        ambiguous_count = sum(item['is_ambiguous'] for item in analyses)
        return {
            'is_ambiguous': ambiguous_count > 0,  # Reference decision only; lexical is screening evidence.
            'score': ambiguous_count / len(analyses) if analyses else 0.0,
            'references': analyses,
            'pronouns': [a for a in analyses if a['reference_kind'] == 'pronoun'],
            'lexical': lexical,
        }
