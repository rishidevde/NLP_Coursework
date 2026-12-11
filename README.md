# IndicBERTv2 Fine-Tuning for Odia Natural Language Inference (OdiaEval — Group 3)

[![Dataset](https://img.shields.io/badge/Dataset-IndicXNLI%20(Odia)-blue)](https://huggingface.co/datasets/Divyanshu/indicxnli)
[![Model](https://img.shields.io/badge/Base%20Model-IndicBERTv2--MLM--only-green)](https://huggingface.co/ai4bharat/IndicBERTv2-MLM-only)
[![Course](https://img.shields.io/badge/Course-DTSC422%20%C2%B7%20OdiaEval-purple)](./OdiaEval_Report.md)

End-to-end Natural Language Inference (NLI) evaluation pipeline for **Odia (`or`)** using **`ai4bharat/IndicBERTv2-MLM-only`** across all three OdiaEval tasks:
1. **Task 1 (`train.py`):** Benchmark reproduction on machine-translated **IndicXNLI** (`392,702` train / `2,490` val / `5,010` test).
2. **Task 2 (`evaluate_native.py`):** Zero-shot evaluation of the Task 1 checkpoint on the **Native Odia Gold Test Set** (`264` pairs) and Translationese Gap calculation.
3. **Task 3 (`task 3/train_native_odia.py`):** Fresh fine-tuning exclusively on the **Native Odia training pool** (`870` rows $\rightarrow$ `696` train / `174` val group-aware split by `original_id`) using **strictly retained Task 1 hyperparameters**, evaluated on the unchanged `264`-row Native Odia Gold Test Set.

---

## Target Labels

| Label ID | Classification | Description |
| :---: | :--- | :--- |
| `0` | **Entailment** | The hypothesis logically follows from the premise. |
| `1` | **Neutral** | The hypothesis is plausible or undetermined given the premise. |
| `2` | **Contradiction** | The hypothesis contradicts the premise. |

---

## Project Structure (`main` branch)

```text
nlp-project/
├── train.py                          # Task 1: IndicXNLI benchmark fine-tuning & evaluation
├── train.log                         # Task 1 training & evaluation log (76.91% test accuracy)
├── evaluate_native.py                # Task 2: Native Odia evaluation & translationese gap
├── task 3/
│   ├── train_native_odia.py          # Task 3: Native Odia fine-tuning (Task 1 settings)
│   ├── training.log                  # Task 3 training & test log (34.47% test accuracy)
│   ├── native_test_predictions.csv   # Task 3 per-row predictions (264 test examples)
│   └── final_model/                  # Task 3 saved config, tokenizer, and training_args
├── OdiaEval_Report.md                # Full research paper report (with 34-item error analysis)
├── requirements.txt                  # Python dependencies
├── .gitignore                        # Excludes *.safetensors and checkpoints
└── README.md                         # Project documentation
```

---

## Dataset Summary

| Dataset / Split | Rows | Unique Premises (`original_id`) | Class Balance (`E / N / C`) | Notes |
| :--- | :---: | :---: | :---: | :--- |
| **IndicXNLI Train / Val / Test** (Task 1) | `392,702` / `2,490` / `5,010` | — | Balanced | Machine-translated from English XNLI via IndicTrans |
| **Native Odia Train Pool** (Task 3 total) | `870` | `290` | `290 / 290 / 290` (`33.33%` each) | Sourced from `ai4bharat/IndicCorpV2` |
| **Native Train Split (80%)** | `696` | `232` | `232 / 232 / 232` (`33.33%` each) | Group-aware split by `original_id` (`random_state=42`) |
| **Native Val Split (20%)** | `174` | `58` | `58 / 58 / 58` (`33.33%` each) | Zero premise overlap with train split |
| **Native Gold Test Set** (Tasks 2 & 3) | `264` | `88` | `88 / 88 / 88` (`33.33%` each) | `0` overlap with the `870`-row train pool |

---

## Hyperparameters & Training Setup (Aligned Across Task 1 and Task 3)

| Parameter | Task 1 (`train.py`) | Task 3 (`task 3/train_native_odia.py`) |
| :--- | :--- | :--- |
| **Base Model** | `ai4bharat/IndicBERTv2-MLM-only` | `ai4bharat/IndicBERTv2-MLM-only` (fresh weights) |
| **Optimizer** | AdamW (HuggingFace `Trainer` default) | AdamW (HuggingFace `Trainer` default) |
| **Epochs** | `3` (`18,408` total steps) | `3` (`33` total steps; `11` steps/epoch) |
| **Learning Rate** | `2e-5` | `2e-5` |
| **Per-Device Train / Eval Batch Size** | `64` / `64` | `64` / `64` |
| **Gradient Accumulation Steps** | `1` | `1` |
| **Warmup Steps** | `100` (`~0.543%` of `18,408` steps) | `1` (proportionally scaled of `33` steps) |
| **Weight Decay** | `0.01` | `0.01` |
| **Max Sequence Length** | `256` | `256` |
| **Precision & Hardware** | `bf16` + `tf32` (NVIDIA RTX 6000 Ada) | `bf16` + `tf32` (NVIDIA RTX 6000 Ada) |
| **Checkpoint Selection Metric** | `f1_macro` (every `500` steps; best: `15500`) | `f1_macro` (every epoch; best: Epoch 3 / step `33`) |
| **Random Seed** | `42` (`Trainer` default) | `42` (`set_all_seeds(42)` + `Trainer`) |

---

## Results Summary

| Stage | Script | Evaluation Dataset | Accuracy | Macro F1 | Notes |
| :--- | :--- | :--- | :---: | :---: | :--- |
| **Published Target** | — | IndicXNLI Odia (`5,010`) | `72.60%` | — | Aggarwal et al. (EMNLP 2022) |
| **Task 1** | `train.py` | IndicXNLI Test (`5,010`) | **`76.91%`** | **`76.95%`** | `+4.31%` vs. published target (`loss = 0.5700`) |
| **Task 2** | `evaluate_native.py` | Native Gold Test (`264`) | **`87.12%`** | **`87.10%`** | Translationese Gap: **`-10.21%`** (`230/264` correct) |
| **Task 3** | `task 3/train_native_odia.py` | Native Gold Test (`264`) | **`34.47%`** | **`20.92%`** | Underfits with only `33` steps on `696` rows (`loss = 1.0953`) |

- **Why Task 2 exceeds Task 1 (`-10.21%` gap):** Machine-translated IndicXNLI contains English-to-Odia MT noise, whereas `IndicBERTv2-MLM-only` was pretrained on native `IndicCorpV2` Odia prose and transfers cleanly onto native Odia sentences.
- **Why Task 3 underfits (`34.47%`):** Strictly retaining `batch_size=64` and `epochs=3` on `696` rows provides only `33` total optimizer updates (vs. `18,408` in Task 1), leaving the newly initialized 3-class classifier head near random initialization (`250 / 264` predictions collapsed onto `contradiction`).

---

## Error Analysis Summary (All `34` Task-2 Mistakes)

Manual inspection of all `34` Task-2 errors (`230 / 264` correct; `11` corrected by Task-3 class collapse, `23` wrong in both) grouped them into four linguistic failure patterns (detailed item-by-item in [OdiaEval_Report.md](./OdiaEval_Report.md#6-error-analysis)):

| Error Pattern | Count (`n = 34`) | Share | Key Phenomenon |
| :--- | :---: | :---: | :--- |
| **1. Negation, Antonymy & Role/Temporal Inversion** | `12` | `35.3%` | High surface overlap masks Odia negation (`ନୁହେଁ`, `ନାହିଁ`) or role swaps (`ଆଗୁଆ`/`ପଛୁଆ`) |
| **2. Paraphrases, Native Idioms & Code-Mixing** | `10` | `29.4%` | Cultural idioms (`ମୁଣ୍ଡିଆ ମାରି`), medical/sports transliterations (`ଫିଜିଓଥେରାପି`), typos (`ଚଳିଚ`) |
| **3. Numerical, Counting & Cross-Script Synthesis** | `6` | `17.6%` | ASCII vs. Odia digits (`117` vs. `୧୧୭`), salary comparison (`୧୮ ହଜାର` $\rightarrow$ `୩୫ ହଜାର`), counting |
| **4. Extrinsic / Unmentioned Event Confusion (`Neutral`)** | `6` | `17.6%` | Missing facts flagged as `contradiction` or proper-noun priming (`ସ୍ୱାସ୍ଥ୍ୟପ୍ଲସ`) flagged as `entailment` |

---

## Usage

```bash
# Install dependencies
pip install -r requirements.txt

# Task 1: Benchmark reproduction on Odia IndicXNLI
python train.py

# Task 2: Zero-shot evaluation on Native Odia Gold Test Set
python evaluate_native.py --model_path ./results/indicbertv2_odia/final_model --test_file 03_nli_groups_3_9_updated.jsonl

# Task 3: Fresh fine-tuning on Native Odia training pool (strict Task 1 settings)
python "task 3/train_native_odia.py"
```

---

## Report
- **Full Research Report:** [OdiaEval_Report.md](./OdiaEval_Report.md)

---

## References
- **IndicXNLI:** Aggarwal et al. (EMNLP 2022) — https://aclanthology.org/2022.emnlp-main.755/
- **IndicBERTv2:** Doddapaneni et al. (ACL 2023) — https://aclanthology.org/2023.acl-long.693/
