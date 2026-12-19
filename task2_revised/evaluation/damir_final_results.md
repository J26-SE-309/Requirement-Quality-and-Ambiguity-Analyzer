# Task 2 - DAMIR Evaluation Results 
 
## Production ambiguity detection - DAMIR test split 
Threshold: 0.95; Evaluated: 59; Accuracy: 62.71%; Precision: 54.29%; Recall: 76.00%; F1: 63.33%. 
Confusion matrix: TN=18, FP=16, FN=6, TP=19.
 
## Experimental threshold - DAMIR test split 
Threshold: 0.80; Evaluated: 59; Accuracy: 49.15%; Precision: 45.28%; Recall: 96.00%; F1: 61.54%. 
Confusion matrix: TN=5, FP=29, FN=1, TP=24.
 
## Antecedent ranking - DAMIR test split 
Evaluated: 59; Top-1 accuracy: 28.81%; MRR: 0.3635. 
Ranking weights: semantic=0.7, proximity=0.2, syntactic=0.1.
 
## Final conclusion 
Validation selected competition threshold 0.80, but test F1 decreased from 63.33% to 61.54% and accuracy decreased from 62.71% to 49.15%. 
Decision: retain production competition threshold 0.95. No model retraining or permanent production threshold changes were performed. 
Production unit tests: 42/42 passed at the last full test run.
