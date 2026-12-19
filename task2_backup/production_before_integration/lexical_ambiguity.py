"""WordNet sense competition: no new model training or lexical trigger lists."""
from nltk.corpus import wordnet as wn
from .semantic_similarity import load_embedding_model
from .competition import candidate_competition

POS_MAP = {'NOUN': wn.NOUN, 'VERB': wn.VERB, 'ADJ': wn.ADJ, 'ADV': wn.ADV}

def analyze_word_senses(text: str, nlp, max_senses: int = 12) -> list[dict]:
    doc = nlp(text)
    model = load_embedding_model()
    terms = []
    for token in doc:
        if token.pos_ not in POS_MAP or token.is_stop or not token.is_alpha:
            continue
        senses = wn.synsets(token.lemma_.lower(), pos=POS_MAP[token.pos_])[:max_senses]
        if len(senses) < 2:
            continue
        # Compare context to natural-language sense definitions. This is a
        # screening heuristic, not a calibrated WSD probability model.
        descriptions = [s.definition() + (' Examples: ' + ' '.join(s.examples()) if s.examples() else '') for s in senses]
        embeddings = model.encode([text, *descriptions], normalize_embeddings=True)
        similarities = embeddings[1:] @ embeddings[0]
        ranked = sorted(({'sense': s.name(), 'definition': s.definition(),
                          'similarity': float(sim), 'combined_score': float(sim)}
                         for s, sim in zip(senses, similarities)),
                        key=lambda item: item['similarity'], reverse=True)
        terms.append({'term': token.text, 'span': {'start': token.idx, 'end': token.idx + len(token.text)},
                      'candidate_senses': ranked, **candidate_competition(ranked)})
    return terms
