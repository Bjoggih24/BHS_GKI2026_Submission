# Gervigreindakeppni Íslands 2026

These are my submissions for Gervigreindakeppni Íslands 2026. I placed **second in the university division and eighth overall** on the test set.

| Challenge | Submitted approach | Validation leaderboard | Test leaderboard |
| --- | --- | --- | --- |
| [Language modeling](project_1_language_modeling/) | A quantized GRU predicts the next byte of Icelandic text. | 1.5478 BPB | 1.51 BPB |
| [Habitat classification](project_2_habitat_classification/) | A CNN and three tabular models classify satellite patches into 71 habitats. | 0.3899 weighted F1 | 0.39 weighted F1 |
| [Hot water forecasting](project_3_hot_water_forecasting/) | LightGBM and ExtraTrees forecast the next 72 hours for 45 sensors. | | 0.34 skill |

BPB means bits per byte. Lower is better for BPB and higher is better for weighted F1 and skill.

## Getting started

Open a project and follow its README in a separate Python environment. Each project includes small offline tests. The habitat and hot water archives are included. The language corpus is a separate download.

The original trained models are outside Git. The instructions cover training new models and using compatible checkpoints. The table records the competition results, which may differ from a new run.
