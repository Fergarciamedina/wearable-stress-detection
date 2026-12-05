# Similarity retrieval (H2)

H2 compares EDA + PPG features with nearby examples from the training participants. H2 finds seven nearest neighbors by Euclidean distance in standardized feature space. It holds the stress alert when at least 40% of the neighbors are exercise windows. The index and scaler are fitted on the training participants only. The EmotiBit dashboard uses a separate EDA-only index.

## Recorded result

H2 lowered mean exercise false alarm rate from E0's 61.58% to 2.79%. Mean Macro-F1 decreased from 0.648 to 0.523. [Comparison CSV](../05_comparison/results/movement_context.csv)

## Reproduce

[Shared runner and instructions](../05_comparison/REPRODUCTION.md) · [Run configuration](../05_comparison/configs/context.yaml) · [Code guide](../../src/m04_similarity_retrieval/SIMILARITY_RETRIEVAL_CODE.md)
