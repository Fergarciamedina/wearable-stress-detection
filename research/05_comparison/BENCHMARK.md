# Public benchmark

The factorial benchmark compares three classifiers on EDA, PPG and their combination with participants held out. The context benchmark holds the Random Forest fixed and evaluates four alert policies. Both use exercise sessions to measure false stress alerts.

| Run | Settings | Results |
| --- | --- | --- |
| [Model × sensor](run_experiments.py) | [factorial.yaml](configs/factorial.yaml) | [Factorial scores](results/physionet_factorial.csv) |
| [Context ablation](run_research_experiments.py) | [context.yaml](configs/context.yaml) | [E0–E3 scores](results/movement_context.csv) |

## Stress alert policies

| Policy | Method | PhysioNet inputs | EmotiBit inputs |
| --- | --- | --- | --- |
| E0 | Random Forest | EDA + PPG | EDA |
| E1 | E0 + H1 movement gate | EDA + PPG + ACC | EDA + ACC |
| E2 | E0 + H2 nearest neighbors | EDA + PPG | EDA |
| E3 | E0 + H1 + H2 | EDA + PPG + ACC | EDA + ACC |

E3 checks movement first. For remaining stress predictions, H2 holds the alert when at least 40% of the seven neighbors are from exercise sessions. PhysioNet and EmotiBit use different optical signals. The personal models use the EDA-only classifier and a separate EDA-only similarity reference.

[Reproduction](REPRODUCTION.md) · [Reading the results](results/PUBLIC_RESULTS.md) · [Architecture](architecture/ARCHITECTURE.md) · [ACT study runner](run_act_eval.py)
