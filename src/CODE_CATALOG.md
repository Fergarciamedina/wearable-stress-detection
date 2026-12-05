# Code catalog

| Method | Reusable implementation | Study |
| --- | --- | --- |
| 00 · Majority baseline | [m00_majority](m00_majority/MAJORITY_CODE.md) | [Study](../research/00_majority/MAJORITY_STUDY.md) |
| 01 · Random Forest | [m01_random_forest](m01_random_forest/RANDOM_FOREST_CODE.md) | [Study](../research/01_random_forest/RANDOM_FOREST_STUDY.md) |
| 02 · 1D CNN | [m02_cnn1d](m02_cnn1d/CNN1D_CODE.md) | [Study](../research/02_cnn1d/CNN1D_STUDY.md) |
| 03 · Movement gate | [m03_movement_gate](m03_movement_gate/MOVEMENT_GATE_CODE.md) | [Study](../research/03_movement_gate/MOVEMENT_GATE_STUDY.md) |
| 04 · Similarity retrieval | [m04_similarity_retrieval](m04_similarity_retrieval/SIMILARITY_RETRIEVAL_CODE.md) | [Study](../research/04_similarity_retrieval/SIMILARITY_RETRIEVAL_STUDY.md) |

Shared code lives in [preprocessing](preprocessing/), [features](features/), [model input tensors](models/tensor_builder.py), and [evaluation](evaluation/). The [fusion policy](evaluation/fusion_policy.py) combines the two contextualization methods for the comparison. The [dashboard](act/dashboard.py), [EmotiBit adapter](act/emotibit.py), and [window preparation](act/signals.py) implement the three demonstration modes. [Collection protocols](act/collection_protocols.py) define the guided live tasks. [Direct Wi-Fi](act/direct_wifi.py) handles automatic device discovery, the control connection and UDP data. [Assessment](act/assessment.py) shares the Sense–Think–Act decisions across all input modes.
