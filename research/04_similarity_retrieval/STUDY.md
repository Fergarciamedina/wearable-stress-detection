# Similarity retrieval (H2)

H2 compares EDA + PPG features with nearby examples from the training participants. If exercise examples dominate sufficiently among the nearest windows, it suppresses the stress prediction.

## Recorded result

H2 lowered mean exercise false alarm rate from E0's 61.58% to 2.79%. Mean Macro-F1 decreased from 0.648 to 0.523. [Comparison CSV](../05_comparison/results/movement_context.csv)

## Reproduce

[Shared runner and instructions](../05_comparison/REPRODUCTION.md) · [Run configuration](../05_comparison/configs/context.yaml) · [Code guide](../../src/m04_similarity_retrieval/CODE_GUIDE.md) · [Method details](DETAILS.md)
