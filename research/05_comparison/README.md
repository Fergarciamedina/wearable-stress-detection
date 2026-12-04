# Shared benchmark and comparison

| Run | Settings | Report |
| --- | --- | --- |
| [Factorial](run_experiments.py) | [factorial.yaml](configs/factorial.yaml) | [Public factorial scores](results/physionet_factorial.csv) |
| [Contextualization](run_research_experiments.py) | [context.yaml](configs/context.yaml) | [Movement and similarity scores](results/movement_context.csv) |

The factorial benchmark compares three models on EDA, PPG and their combination. The contextualization comparison uses Random Forest with EDA + PPG as E0 and compares H1, H2 and [both together as E3](FUSION.md). Both hold out participants. Exercise sessions measure false stress alarms.

[Reproduction](REPRODUCTION.md) · [Result definitions](results/README.md) · [Architecture](architecture/README.md) · [Action study runner](run_act_eval.py)
