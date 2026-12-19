
"""Minimal spaCy preprocessing: reference detection and candidate extraction only."""

import spacy

NLP = spacy.load('en_core_web_sm')

PRONOUNS = {
    'it', 'its', 'itself', 'they', 'their', 'them', 'themselves',
    'he', 'his', 'him', 'she', 'her', 'hers', 'your', 'our', 'one'
}

DEMONSTRATIVES = {'this', 'that', 'these', 'those'}
RELATIVES = {'which', 'who', 'whom', 'whose'}


def find_reference_expressions(text: str) -> list[dict]:
    if not text.strip():
        raise ValueError('Requirement text must not be empty.')

    doc = NLP(text)
    result = []

    for t in doc:
        lower = t.text.lower()

        if t.pos_ == 'PRON' and (
            lower in PRONOUNS or t.lemma_.lower() in PRONOUNS
        ):
            kind = 'pronoun'

        elif lower in RELATIVES and t.pos_ in {'PRON', 'DET'}:
            kind = 'relative'

        elif lower in DEMONSTRATIVES and t.pos_ in {'PRON', 'DET'}:
            kind = 'demonstrative'

        else:
            continue

        result.append({
            'text': t.text,
            'lemma': t.lemma_.lower(),
            'start': t.idx,
            'end': t.idx + len(t.text),
            'position': t.i,
            'kind': kind,
            'part_of_speech': t.pos_,
            'dependency': t.dep_,
            'head': t.head.text,
            'head_position': t.head.i
        })

    return result


def find_candidate_antecedents(
    text: str,
    reference_position: int
) -> list[dict]:

    doc = NLP(text)
    candidates = []
    seen = set()

    for chunk in doc.noun_chunks:
        if chunk.root.i >= reference_position:
            continue

        # Exclude pronouns such as "who" from antecedent candidates.
        # This is candidate extraction, not a ranking rule.
        if chunk.root.pos_ == 'PRON':
            continue

        key = (chunk.start_char, chunk.end_char)

        if key not in seen:
            seen.add(key)

            candidates.append({
                'text': chunk.text,
                'start': chunk.start_char,
                'end': chunk.end_char,
                'root': chunk.root.text,
                'root_position': chunk.root.i,
                'dependency': chunk.root.dep_
            })

    # Keep coordinated groups as candidates (e.g., "developer and tester").
    for t in doc:
        if (
            t.dep_ != 'conj'
            or t.pos_ != 'NOUN'
            or t.i >= reference_position
        ):
            continue

        head = t.head

        if head.i >= reference_position:
            continue

        start = min(head.left_edge.i, t.left_edge.i)
        end = max(head.right_edge.i, t.right_edge.i) + 1

        span = doc[start:end]
        key = (span.start_char, span.end_char)

        if key not in seen:
            seen.add(key)

            candidates.append({
                'text': span.text,
                'start': span.start_char,
                'end': span.end_char,
                'root': t.text,
                'root_position': t.i,
                'dependency': 'conj'
            })

    return sorted(candidates, key=lambda x: x['start'])


def get_ambiguity_signals(
    text: str,
    reference_position: int
) -> dict:

    candidates = find_candidate_antecedents(
        text,
        reference_position
    )

    reference = next((r for r in find_reference_expressions(text) if r['position'] == reference_position), None)
    return {
        'reference': reference['text'] if reference else None,
        'reference_kind': reference['kind'] if reference else None,
        'pronoun': reference['text'] if reference and reference['kind'] == 'pronoun' else None,
        'candidates': candidates,
        'signals': {
            'lexical': False,
            'syntactic': False,
            'anaphoric': len(candidates) >= 2
        }
    }


def find_pronouns(text: str) -> list[dict]:
    """Backward-compatible pronoun extraction."""
    return [r for r in find_reference_expressions(text) if r["kind"] == "pronoun"]
