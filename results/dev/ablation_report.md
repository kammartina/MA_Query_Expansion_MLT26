Dev-set ablation report
Generated: 2026-08-12T11:13:15
Languages: EN, DE, SK
Top-k (retrieval depth / Recall@k): 100
NOTE: --configs restricted this run to: pseudodoc_variant1_dist_only, pseudodoc_variant2_cont_only, pseudodoc_variant3_combined_fixed, pseudodoc_variant4_warmup (other entries below are merged in from a previous run).

MRR@10
| Configuration                       | EN      | DE      | SK      |
|-------------------------------------------------------------------|
| baseline1_naive                     | 0.5961  | 0.4668  | 0.4077  |
| variant1_dist_only                  | 0.5980  | 0.5109  | 0.4482  |
| variant2_cont_only                  | 0.5826  | 0.4966  | 0.4391  |
| variant3_combined_fixed             | 0.5828  | 0.4938  | 0.4363  |
| variant4_warmup                     | 0.5890  | 0.5014  | 0.4431  |
| pseudodoc_variant1_dist_only        | 0.6017  | 0.5128  | 0.4478  |
| pseudodoc_variant2_cont_only        | 0.5849  | 0.4967  | 0.4362  |
| pseudodoc_variant3_combined_fixed   | 0.5836  | 0.4977  | 0.4335  |
| pseudodoc_variant4_warmup           | 0.5859  | 0.5012  | 0.4374  |

nDCG@10
| Configuration                       | EN      | DE      | SK      |
|-------------------------------------------------------------------|
| baseline1_naive                     | 0.6646  | 0.5293  | 0.4707  |
| variant1_dist_only                  | 0.6679  | 0.5776  | 0.5134  |
| variant2_cont_only                  | 0.6525  | 0.5631  | 0.5035  |
| variant3_combined_fixed             | 0.6518  | 0.5609  | 0.5016  |
| variant4_warmup                     | 0.6578  | 0.5674  | 0.5090  |
| pseudodoc_variant1_dist_only        | 0.6698  | 0.5786  | 0.5118  |
| pseudodoc_variant2_cont_only        | 0.6536  | 0.5624  | 0.4996  |
| pseudodoc_variant3_combined_fixed   | 0.6522  | 0.5632  | 0.4979  |
| pseudodoc_variant4_warmup           | 0.6555  | 0.5671  | 0.5026  |

Recall@100
| Configuration                       | EN      | DE      | SK      |
|-------------------------------------------------------------------|
| baseline1_naive                     | 0.9874  | 0.9119  | 0.8708  |
| variant1_dist_only                  | 0.9900  | 0.9423  | 0.9082  |
| variant2_cont_only                  | 0.9868  | 0.9369  | 0.9004  |
| variant3_combined_fixed             | 0.9871  | 0.9348  | 0.8972  |
| variant4_warmup                     | 0.9891  | 0.9383  | 0.9013  |
| pseudodoc_variant1_dist_only        | 0.9891  | 0.9449  | 0.9021  |
| pseudodoc_variant2_cont_only        | 0.9859  | 0.9348  | 0.8929  |
| pseudodoc_variant3_combined_fixed   | 0.9842  | 0.9346  | 0.8958  |
| pseudodoc_variant4_warmup           | 0.9865  | 0.9366  | 0.8987  |

Keyword-pipeline variant selection (by mean nDCG@10 across languages):
  variant1_dist_only                 mean nDCG@10 = 0.5863  <-- best
  variant4_warmup                    mean nDCG@10 = 0.5781
  variant2_cont_only                 mean nDCG@10 = 0.5730
  variant3_combined_fixed            mean nDCG@10 = 0.5714

Pseudo-doc-pipeline variant selection (by mean nDCG@10 across languages):
  pseudodoc_variant1_dist_only       mean nDCG@10 = 0.5868  <-- best
  pseudodoc_variant4_warmup          mean nDCG@10 = 0.5751
  pseudodoc_variant2_cont_only       mean nDCG@10 = 0.5719
  pseudodoc_variant3_combined_fixed  mean nDCG@10 = 0.5711

Head-to-head delta: pseudodoc_variant1_dist_only (pseudo-doc) - variant1_dist_only (keyword), per language:
  EN: MRR@10 +0.0036  nDCG@10 +0.0019  Recall@100 -0.0009
  DE: MRR@10 +0.0019  nDCG@10 +0.0009  Recall@100 +0.0026
  SK: MRR@10 -0.0004  nDCG@10 -0.0015  Recall@100 -0.0060
