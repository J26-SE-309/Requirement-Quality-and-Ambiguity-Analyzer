TASK 2 REVISED - EXPERIMENTAL DROP-IN FILES

Files: ranking.py, semantic_similarity.py, ambiguity_checks.py, competition.py,
lexical_ambiguity.py, task2.py.

Do not overwrite your working project without a backup.
Keep your EXISTING interpretations.py, which this code calls.

Install dependencies in your activated venv:
    pip install nltk
    python -m nltk.downloader wordnet omw-1.4

Set the model path in the SAME CMD session that starts your backend:
    set QUALITY_ML_SEMANTIC_MODEL_PATH=C:\Users\ASUS\Downloads\EXP-04\EXP-04

Copy all six .py files into ml-engine\src\quality_ml\ only after backing up.
Run existing tests; expect some old tests to fail because they assert removed
linguistic scores/fields. Update tests only after reviewing intended behavior.

IMPORTANT:
- The old API fields 'references', 'pronouns', and 'score' are retained.
- New lexical output is in 'lexical', not yet integrated into your backend schema/UI.
- Overall is_ambiguous still describes only the referential branch. Do NOT claim
  it covers lexical ambiguity until a validated decision threshold is established.
- The 0.95 competition cutoff is provisional, not validated for the new ranking.
- Entropy depends on the softmax temperature (currently 0.1) and number of senses.
- WordNet sense definition similarity is a baseline, not a proven WSD detector.
- EXP-04 was trained for DAMIR reference resolution; using it for WordNet sense
  definitions is transfer and requires evaluation against a general MiniLM baseline.
- The candidate extraction is simplified; regression in antecedent quality is possible.
- Existing backend response validation may strip or reject the new lexical field.
