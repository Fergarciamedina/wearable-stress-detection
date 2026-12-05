# Movement gate (H1)

H1 uses tri-axial acceleration to check whether a stress prediction coincides with physical movement. The motion score is the mean absolute deviation of acceleration magnitude from its one-second rolling mean. The threshold is the 25th percentile of exercise-window scores from the training participants of each fold. H1 holds a stress alert at or above this threshold.

## Recorded result

Against the uncontextualized forest E0, H1 reduced mean exercise false alarm rate from 61.58% to 15.58%. Mean Macro-F1 was 0.653 versus 0.648 for E0. [Comparison CSV](../05_comparison/results/movement_context.csv)

## Reproduce

[Shared runner and instructions](../05_comparison/REPRODUCTION.md) · [Run configuration](../05_comparison/configs/context.yaml) · [Code guide](../../src/m03_movement_gate/MOVEMENT_GATE_CODE.md)
