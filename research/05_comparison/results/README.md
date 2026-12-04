# Recorded public benchmark results

- [physionet_factorial.csv](physionet_factorial.csv) contains the three seeds from the public PhysioNet factorial run. The dashboard aggregates the rows by model and signal set.
- [movement_context.csv](movement_context.csv) compares the unmodified Random Forest with the ACC gate, similarity retrieval and combined policies. In this run the ACC gate lowered the mean exercise false alarm rate from 61.58% to 15.58%, with mean Macro-F1 of 0.653 vs. 0.648. These values are from the public comparison across 34 held-out folds.

The tables are aggregate metrics from the public dataset. The [reproduction guide](../REPRODUCTION.md) lists the commands and output locations.
