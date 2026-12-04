# 1D CNN

The 1D CNN learns from fixed-length waveform windows. Inputs are resampled to 16 Hz, with one channel for a single signal or two for EDA + PPG.

## Recorded result

The highest 1D CNN mean subject Macro-F1 was 0.506 with PPG. Its fusion score was 0.478. [Comparison CSV](../05_comparison/results/physionet_factorial.csv)

## Reproduce

[Shared runner and instructions](../05_comparison/REPRODUCTION.md) · [Run configuration](../05_comparison/configs/factorial.yaml) · [Code guide](../../src/m02_cnn1d/CODE_GUIDE.md)
