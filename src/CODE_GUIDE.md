# Source catalog

| Path | Role |
| --- | --- |
| [config.py](config.py) | Resolve dataset, output and checkpoint paths. |
| [preprocessing/](preprocessing/) | Load Empatica E4 recordings and reconstruct protocol phases. Segment the benchmark by participant, session and phase. |
| [features/](features/) | Compute features from EDA and BVP/PPG windows. |
| [models/](models/) | Model and input tensor definitions. |
| [evaluation/](evaluation/) | Participant-level splits and metrics. |
| [act/dashboard.py](act/dashboard.py) | PhysioNet results and replay, EmotiBit CSV, and EmotiBit Live. |
| [act/emotibit.py](act/emotibit.py) | Parse EmotiBit packets and CSVs, receive local UDP, and save a marked session. |
| [act/signals.py](act/signals.py) | Build dashboard windows at native signal rates and prepare inputs for the saved Random Forest. |
| [act/act_evaluator.py](act/act_evaluator.py) | Rules and comparison helpers for the action study. |

Run experiments from [research/](../research/README.md). The dashboard launch command is in the [repository README](../README.md).
