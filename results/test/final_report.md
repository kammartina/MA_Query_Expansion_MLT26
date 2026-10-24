Final test-set evaluation report
Generated: 2026-10-23T13:17:44
Languages: EN, DE, SK
Top-k (retrieval depth / Recall@k): 100
Keyword-pipeline winner (resolved from dev-set ablation): variant1_dist_only
Pseudo-doc-pipeline winner (resolved from dev-set ablation): pseudodoc_variant1_dist_only

MRR@10
| Configuration                       | EN      | DE      | SK      |
|-------------------------------------------------------------------|
| baseline1_naive                     | 0.5955  | 0.4666  | 0.4055  |
| variant1_dist_only                  | 0.6024  | 0.5209  | 0.4408  |
| pseudodoc_variant1_dist_only        | 0.6036  | 0.5138  | 0.4403  |

nDCG@10
| Configuration                       | EN      | DE      | SK      |
|-------------------------------------------------------------------|
| baseline1_naive                     | 0.6639  | 0.5308  | 0.4650  |
| variant1_dist_only                  | 0.6709  | 0.5870  | 0.5025  |
| pseudodoc_variant1_dist_only        | 0.6720  | 0.5803  | 0.5019  |

Recall@100
| Configuration                       | EN      | DE      | SK      |
|-------------------------------------------------------------------|
| baseline1_naive                     | 0.9879  | 0.9176  | 0.8643  |
| variant1_dist_only                  | 0.9914  | 0.9449  | 0.8993  |
| pseudodoc_variant1_dist_only        | 0.9905  | 0.9472  | 0.8981  |

Sub-Q1 (keyword pipeline): keyword winner vs. Baseline 1
  EN: MRR@10 +0.0069  nDCG@10 +0.0070  Recall@100 +0.0034
      paired t-test on nDCG@10: t=+1.999  p=0.04565  significant (p<0.05)  (n=3485)
  DE: MRR@10 +0.0543  nDCG@10 +0.0562  Recall@100 +0.0273
      paired t-test on nDCG@10: t=+12.337  p=2.945e-34  significant (p<0.05)  (n=3485)
  SK: MRR@10 +0.0352  nDCG@10 +0.0375  Recall@100 +0.0350
      paired t-test on nDCG@10: t=+8.261  p=2.024e-16  significant (p<0.05)  (n=3485)

Sub-Q1 (pseudo-doc pipeline): pseudo-doc winner vs. Baseline 1
  EN: MRR@10 +0.0081  nDCG@10 +0.0081  Recall@100 +0.0026
      paired t-test on nDCG@10: t=+2.324  p=0.02019  significant (p<0.05)  (n=3485)
  DE: MRR@10 +0.0472  nDCG@10 +0.0495  Recall@100 +0.0296
      paired t-test on nDCG@10: t=+10.848  p=5.479e-27  significant (p<0.05)  (n=3485)
  SK: MRR@10 +0.0347  nDCG@10 +0.0369  Recall@100 +0.0339
      paired t-test on nDCG@10: t=+8.003  p=1.641e-15  significant (p<0.05)  (n=3485)

Extension question: pseudo-doc winner vs. keyword winner
  EN: MRR@10 +0.0012  nDCG@10 +0.0011  Recall@100 -0.0009
      paired t-test on nDCG@10: t=+0.534  p=0.5935  not significant  (n=3485)
  DE: MRR@10 -0.0071  nDCG@10 -0.0067  Recall@100 +0.0023
      paired t-test on nDCG@10: t=-2.633  p=0.008509  significant (p<0.05)  (n=3485)
  SK: MRR@10 -0.0005  nDCG@10 -0.0006  Recall@100 -0.0011
      paired t-test on nDCG@10: t=-0.232  p=0.8169  not significant  (n=3485)
