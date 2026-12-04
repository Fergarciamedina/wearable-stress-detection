# Dashboard data flow

```mermaid
flowchart LR
    P[PhysioNet recording] --> W[Select a 30-second window]
    C[EmotiBit CSV] --> E[Reconstruct channel times]
    L[Oscilloscope UDP] --> E
    E --> W
    L --> S[Local CSV and phase markers]
    W --> M[Plot EDA, PPG and ACC]
    W --> R[Optional Random Forest score]
```

[EmotiBit adapter](../../../../src/act/emotibit.py) decodes vendor packets and restores each channel's sample timing. [Signal preparation](../../../../src/act/signals.py) checks coverage and resamples EDA from EmotiBit to the checkpoint's input grid. [Dashboard](../../../../src/act/dashboard.py) handles all three modes and labels the exploratory transfer score. PhysioNet uses native EDA and BVP rates; ACC is plotted as movement context. The benchmark and contextualization experiments run independently. [Recording guide](../../../06_emotibit/STUDY.md)
