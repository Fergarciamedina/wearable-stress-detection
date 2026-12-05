# Random Forest

Random Forest learns from engineered EDA and PPG features. The factorial comparison evaluates each signal alone and together.

## Recorded result

The best factorial result used EDA + PPG with mean subject Macro-F1 of 0.653. The contextualization comparison uses a separate Random Forest reference, E0. [Comparison CSV](../05_comparison/results/physionet_factorial.csv)

## Reproduce

[Shared runner and instructions](../05_comparison/REPRODUCTION.md) · [Run configuration](../05_comparison/configs/factorial.yaml) · [Code guide](../../src/m01_random_forest/RANDOM_FOREST_CODE.md)
