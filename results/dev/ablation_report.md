Dev-set ablation report
Generated: 2026-08-05T14:10:40
Languages: EN, DE, SK
Top-k (retrieval depth / Recall@k): 100

MRR@10
| Configuration             | EN      | DE      | SK      |
|---------------------------------------------------------|
| baseline1_naive           | 0.5961  | 0.4668  | 0.4077  |
| variant1_dist_only        | 0.5980  | 0.5109  | 0.4482  |
| variant2_cont_only        | 0.5826  | 0.4966  | 0.4391  |
| variant3_combined_fixed   | 0.5828  | 0.4938  | 0.4363  |
| variant4_warmup           | 0.5890  | 0.5014  | 0.4431  |

nDCG@10
| Configuration             | EN      | DE      | SK      |
|---------------------------------------------------------|
| baseline1_naive           | 0.6646  | 0.5293  | 0.4707  |
| variant1_dist_only        | 0.6679  | 0.5776  | 0.5134  |
| variant2_cont_only        | 0.6525  | 0.5631  | 0.5035  |
| variant3_combined_fixed   | 0.6518  | 0.5609  | 0.5016  |
| variant4_warmup           | 0.6578  | 0.5674  | 0.5090  |

Recall@100
| Configuration             | EN      | DE      | SK      |
|---------------------------------------------------------|
| baseline1_naive           | 0.9874  | 0.9119  | 0.8708  |
| variant1_dist_only        | 0.9900  | 0.9423  | 0.9082  |
| variant2_cont_only        | 0.9868  | 0.9369  | 0.9004  |
| variant3_combined_fixed   | 0.9871  | 0.9348  | 0.8972  |
| variant4_warmup           | 0.9891  | 0.9383  | 0.9013  |

Dev-set variant selection (by mean nDCG@10 across languages):
  variant1_dist_only         mean nDCG@10 = 0.5863  <-- best
  variant4_warmup            mean nDCG@10 = 0.5781
  variant2_cont_only         mean nDCG@10 = 0.5730
  variant3_combined_fixed    mean nDCG@10 = 0.5714
