# Sense–Think–Act architecture

~~~mermaid
flowchart LR
    A["PhysioNet, recorded CSV or live EmotiBit"] --> B["Sense · align EDA, PPG and ACC"]
    B --> C["Think · check a 30 s window and score it"]
    C --> D["Act · show feedback or hold an alert"]
    B --> E["Local recording and phase markers"]
    F["Public model and context references"] --> C
~~~

- **Sense** aligns streams on the recording clock and checks whether the samples support a prediction. [Signal processing and inputs](../../../src/CODE_CATALOG.md)
- **Think** estimates stress with Random Forest and applies the movement or similarity checks when the selected policy uses them. [Policy inputs and results](../BENCHMARK.md#stress-alert-policies)
- **Act** uses the movement-aware decision on EmotiBit to offer guidance, hold an unnecessary prompt or ask the wearer to check the signal. [Dashboard outputs and ACT comparison](../../06_emotibit/DASHBOARD_OUTPUTS.md)

The public benchmark fits and tests models on separate participants. The dashboard loads models and reference data fitted on the eligible public cohort. [Reproduce the benchmark](../REPRODUCTION.md) · [Explore PCA](visualizations/PCA_EXPLORATION.md)
