# Evaluating Translationese and Native Odia Fine-Tuning for Natural Language Inference with IndicBERTv2

**Group:** Group 3 (OdiaEval — Natural Language Inference)  
**Authors:** Omkar (Group Leader), [Team Member Names]  
**Course:** DTSC422 · OdiaEval  
**Code Repository:** https://github.com/poorvithdevang861/nlp-project (branch: `main`)  
**Formatting Note:** Single-column research paper layout (11 pt font, single spacing, 6–8 pages).

---

## Abstract

We evaluate `ai4bharat/IndicBERTv2-MLM-only` on Odia Natural Language Inference (NLI) across three experimental stages: benchmark reproduction on machine-translated IndicXNLI (Step 1), zero-shot evaluation on a newly curated Native Odia Gold Test Set (Step 2), and fresh fine-tuning exclusively on Native Odia training data using Step 1 hyperparameters (Step 3). On the IndicXNLI Odia test set (`5,010` pairs), our model achieves **76.91% accuracy** (`76.95%` Macro F1), exceeding the published **72.60%** target by `+4.31` percentage points. Surprisingly, on the Native Odia test set (`264` pairs), the same model achieves **87.12% accuracy** (`87.10%` Macro F1), yielding a **−10.21% translationese gap** due to cleaner native phrasing than machine-translated IndicXNLI. Conversely, retaining Step 1's large-batch, 3-epoch schedule (`batch_size=64`, `lr=2e-5`) on `696` native training pairs executes only `33` updates and underfits (**34.47% accuracy**). Manual inspection of all `34` Step-2 errors identifies four concrete linguistic failure patterns.

*(Word count: 139 words — within the `≤ 150`-word limit.)*

---

## 1. Introduction

Natural Language Inference (NLI) is a foundational natural language understanding task that requires determining whether a natural language **hypothesis** is logically entailed by (`entailment`), contradicted by (`contradiction`), or undetermined given (`neutral`) a **premise**. Because NLI demands compositional semantic reasoning—tracking negation scope, quantifiers, entity-role bindings, temporal ordering, and world-knowledge boundaries—it serves as a rigorous diagnostic probe for multilingual pretrained encoders.

For low- and medium-resource Indian languages such as Odia, large-scale NLI benchmarks have historically been constructed by machine-translating English datasets (such as XNLI) rather than authoring premises and hypotheses directly in the target language. While translation enables rapid benchmark creation, it introduces **translationese**—structural, lexical, and pragmatic artifacts inherited from the English source text, alongside translation errors, literal calques, and register mismatches. Conversely, native Odia text drawn from regional news, literature, and everyday discourse exhibits culturally grounded idioms (e.g., `ମୁଣ୍ଡିଆ ମାରି` for respectful bowing), code-mixed English transliterations (e.g., `ମଡେଲିଙ୍ଗ୍`, `ଫିଜିଓଥେରାପି`, `କରୋନା ପଜିଟିଭ୍‌`), mixed ASCII/Odia numeral scripts (`117` vs. `୧୧୭`), occasional authentic corpus spelling variants, and concise syntactic constructions that rarely appear in translated English benchmarks.

Consequently, a model trained and evaluated solely on translated benchmarks may misrepresent real-world performance on native Odia text. Either translationese inflates benchmark scores through source-language structural cues, or translation noise suppresses benchmark scores relative to clean native prose—obscuring where models genuinely fail on native reasoning. In this paper, we systematically measure both benchmark reproduction and native Odia performance for Odia NLI using **`ai4bharat/IndicBERTv2-MLM-only`**, following the three-step OdiaEval experimental protocol:
1. **Step 1:** Fine-tune `IndicBERTv2-MLM-only` on the Odia split of **IndicXNLI** and verify reproduction against the published `72.60%` target.
2. **Step 2:** Evaluate the unchanged Step-1 model on an independently annotated **Native Odia Gold Test Set** (`264` pairs) and quantify the **translationese gap** (`Benchmark Score − Native Score`).
3. **Step 3:** Fine-tune a **fresh** `IndicBERTv2-MLM-only` checkpoint from scratch solely on the **Native Odia training pool** (`870` pairs) using Step 1's training settings, and evaluate on the unchanged Native Odia test set.

Beyond aggregate accuracy, we conduct a complete manual error analysis across **all `34` mistakes** committed by the Step-2 model (comparing every item against Step-3 predictions) to uncover the specific linguistic phenomena—negation and role inversion under lexical overlap, native Odia idioms, code-mixed domain terminology, cross-script numerals, and unmentioned-event confusion—that govern NLI errors in native Odia.

---

## 2. Related Work

### 2.1 The IndicXNLI Benchmark and How Its Odia Was Produced
Our benchmark dataset is **IndicXNLI** (*IndicXNLI: Evaluating Multilingual Inference for Indian Languages*, Aggarwal et al., EMNLP 2022; ACL Anthology `2022.emnlp-main.755`). IndicXNLI extends the cross-lingual XNLI benchmark (Conneau et al., 2018) to 11 Indian languages, including Odia (`or`). Crucially, the Odia split of IndicXNLI was **not** originally authored in Odia; instead, it was produced via **machine translation** from the English XNLI dataset:
- **Source Corpus:** English MultiNLI/XNLI premises, hypotheses, and gold 3-class labels (`392,702` training pairs, `2,490` validation pairs, and `5,010` evaluation/test pairs spanning English fiction, telephone speech, travel guides, and government reports).
- **Translation Pipeline:** Aggarwal et al. (2022) translated all English premises and hypotheses into Odia using **IndicTrans** (Ramesh et al., 2022), a Transformer-based multilingual neural machine translation system trained on the **Samanantar** parallel corpus.

Because IndicXNLI relies on automated English-to-Odia translation, both its training set and its held-out test set carry English-to-Odia translationese artifacts and MT noise. Aggarwal et al. (2022) report a published baseline accuracy of **72.60%** on Odia IndicXNLI when fine-tuning `IndicBERTv2-MLM-only` (serving as the reproduction target in the OdiaEval specification).

### 2.2 IndicBERTv2 Pretraining
We use **`ai4bharat/IndicBERTv2-MLM-only`** introduced by Doddapaneni et al. (ACL 2023, *Towards Leaving No Indic Language Behind: Building Monolingual Corpora, Benchmark and Models for Indic Languages*). Unlike translation-augmented variants, `IndicBERTv2-MLM-only` is a 12-layer BERT-base multilingual encoder trained purely with a **Masked Language Modeling (MLM)** objective on **IndicCorp v2**, a large-scale monolingual corpus of native text across 24 Indic languages (including Odia) and English, using a `250,000`-token vocabulary. Because its pretraining corpus consists of native Odia documents (`IndicCorp v2`) rather than translated text, `IndicBERTv2-MLM-only` provides strong native Odia lexical and syntactic representations prior to downstream NLI fine-tuning.

---

## 3. Data

### 3.1 Benchmark Dataset (IndicXNLI Odia)
For Step 1, we load the official Parquet release of `Divyanshu/indicxnli` (`or` configuration) directly from Hugging Face without altering any splits:
- **Train:** `392,702` premise–hypothesis pairs
- **Validation:** `2,490` pairs
- **Held-out Test:** `5,010` pairs

### 3.2 Native Odia Dataset (Training Pool & Gold Test Set)
The Native Odia NLI datasets (`03_nli_groups_3_9_updated (1).jsonl` for training and `03_nli_groups_3_9_updated.jsonl` / `03_nli_groups_3_9_updated (2).jsonl` for testing) are derived directly from native Odia sentences in **`ai4bharat/IndicCorpV2`** (`source: "indiccorp_v2"`), spanning authentic Odia news reporting, editorial essays, recipes, sports, politics, and public-health bulletins.

#### Annotation Process and Metadata
Each unique native Odia premise (identified by `original_id` / `source_id` from `IndicCorpV2`) was paired with **three human-authored Odia hypotheses**—one `entailment`, one `neutral`, and one `contradiction`—producing a strictly balanced 3-way classification dataset. Inspection of the JSONL metadata (`annotator_id`, `reviewer_name`, `annotated_at`, `centrally_saved_at`) shows that annotations were created on October 18, 2026 by two annotators:
- **Native Training Pool (`870` items, `290` unique `original_id` premises):** `NLI-R02` (`Annotator 2`) annotated `474` items (`54.48%`); `NLI-R01` (`Annotator 1`) annotated `396` items (`45.52%`).
  - Inside the `696`-row training split (`232` premises): `NLI-R02` (`381` items, `54.74%`), `NLI-R01` (`315` items, `45.26%`).
  - Inside the `174`-row validation split (`58` premises): `NLI-R02` (`93` items, `53.45%`), `NLI-R01` (`81` items, `46.55%`).
- **Native Gold Test Set (`264` items, `88` unique `original_id` premises):** `NLI-R02` (`Annotator 2`) annotated `210` items (`79.55%`); `NLI-R01` (`Annotator 1`) annotated `54` items (`20.45%`).

#### Inter-Annotator Agreement ($\kappa$)
In the released JSONL files, each `(premise, hypothesis)` item carries a single `annotator_id` and `reviewer_name` entry (`notes` is empty across all rows), and no dual-annotated overlap subset or adjudication log is included in the dataset release. Consequently, Cohen's $\kappa$ cannot be computed directly from the released files (`κ = Not reported / N/A in released metadata`). Obtaining dual-annotated overlap for formal $\kappa$ computation is noted as a data limitation in Section 7.

#### Dataset Sizes, Class Balance & Length Statistics
For Step 3, we partition the `870`-item Native Odia training pool into an **80/20 group-aware train/validation split** grouped by `original_id` (`random_state=42`). Grouping by `original_id` guarantees that all three hypotheses for a given premise remain in the same split, preventing premise leakage between training and validation while preserving an exact `1:1:1` class balance:

| Dataset / Split | Rows | Unique Premises (`original_id`) | `entailment` | `neutral` | `contradiction` | Mean Words (P / H) | Word Range (P / H) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **IndicXNLI Train** (Step 1) | 392,702 | — | — | — | — | — | — |
| **IndicXNLI Val** (Step 1) | 2,490 | — | — | — | — | — | — |
| **IndicXNLI Test** (Step 1) | 5,010 | — | — | — | — | — | — |
| **Native Train Pool** (Total) | 870 | 290 | 290 (33.33%) | 290 (33.33%) | 290 (33.33%) | 23.2 / 11.7 | 12–35 / 4–29 |
| **Native Train Split (80%)** | **696** | 232 | 232 (33.33%) | 232 (33.33%) | 232 (33.33%) | 23.1 / 11.8 | 12–35 / 4–29 |
| **Native Val Split (20%)** | **174** | 58 | 58 (33.33%) | 58 (33.33%) | 58 (33.33%) | 23.8 / 11.5 | 13–35 / 5–22 |
| **Native Gold Test Set** (Steps 2 & 3) | **264** | 88 | 88 (33.33%) | 88 (33.33%) | 88 (33.33%) | 24.6 / 11.2 | 12–35 / 3–25 |

#### Train–Test Overlap Check
We performed an automated integrity check across all `870` rows of the Native Training Pool and all `264` rows of the Native Gold Test Set (and verified via MD5 checksum `f5d22a371754c83cf5074e79ebce3c7a` that the Step-2 and Step-3 test files are byte-for-byte identical):

| Overlap Dimension | Overlap Count (Train 870 vs. Test 264) |
| :--- | :---: |
| Exact `id` overlap | **0** |
| `original_id` (source premise ID) overlap | **0** |
| `source_id` overlap | **0** |
| Exact normalized `premise` string overlap | **0** |
| Exact normalized `hypothesis` string overlap | **0** |
| Exact `(premise, hypothesis)` pair overlap | **0** |

Additionally, our Step-3 training script asserts `len(set(train_df["premise"]) & set(val_df["premise"])) == 0`, confirming zero premise leakage between the `696`-row training split and `174`-row validation split.

---

## 4. Method

### 4.1 Model and Tokenization
All experiments fine-tune **`ai4bharat/IndicBERTv2-MLM-only`** using `AutoModelForSequenceClassification` (`num_labels=3`; `entailment=0`, `neutral=1`, `contradiction=2`). The encoder comprises `12` Transformer layers, `768` hidden dimensions, `12` attention heads, `3,072` FFN intermediate dimensions, a `250,000`-token vocabulary, and `512` maximum position embeddings (`pad_token_id=3`). When loaded for sequence classification, the pretraining MLM/NSP heads are discarded (`UNEXPECTED`) and a randomly initialized linear classification head (`classifier.weight`, `classifier.bias`, marked `MISSING`) is attached.

Premise–hypothesis pairs are encoded via `AutoTokenizer` with `truncation=True` and `max_length=256`, using dynamic batch padding (`DataCollatorWithPadding`). All runs executed on a single **NVIDIA RTX 6000 Ada Generation** GPU (`47.37 GB` VRAM) using `bf16` mixed precision and `tf32` tensor cores.

### 4.2 Experimental Setup (Steps 1–3)

1. **Step 1 — Benchmark Fine-Tuning (`train.py`):**
   - **Data:** `IndicXNLI` Odia (`392,702` train, `2,490` val, `5,010` test).
   - **Hyperparameters:** `epochs=3`, `learning_rate=2e-5`, `per_device_train_batch_size=64`, `per_device_eval_batch_size=64`, `gradient_accumulation_steps=1`, `weight_decay=0.01`, `warmup_steps=100` (`18,408` total steps), AdamW optimizer (HuggingFace `Trainer` default), default seed `42`.
   - **Model Selection:** Evaluated and checkpointed every `500` steps; best checkpoint (`checkpoint-15500`, ~epoch `2.53`) selected by highest validation **`f1_macro`** (`load_best_model_at_end=True`). Training completed in `1,371` s.

2. **Step 2 — Native Odia Evaluation Before Fine-Tuning (`evaluate_native.py`):**
   - **Model:** Exact saved Step-1 model (`results/indicbertv2_odia/final_model`).
   - **Protocol:** Zero additional training or threshold tuning. Identical tokenizer, `max_length=256`, label map, and `evaluate` metric definitions applied to the `264`-row Native Odia Gold Test Set (`eval_batch_size=32`).
   - **Translationese Gap:** Computed as $\text{Gap} = \text{Accuracy}_{\text{IndicXNLI}} - \text{Accuracy}_{\text{Native}}$.

3. **Step 3 — Native Odia Fine-Tuning Using Step 1 Settings (`task 3/train_native_odia.py`):**
   - **Protocol:** Fresh `ai4bharat/IndicBERTv2-MLM-only` loaded anew (no Step-1 weights reused, no IndicXNLI data mixed). Fine-tuned exclusively on the `696`-row Native train split and validated on the `174`-row Native validation split; the `264`-row Native test set was held out strictly until post-training inference.
   - **Hyperparameters (Aligned with Step 1):** `epochs=3`, `learning_rate=2e-5`, `per_device_train_batch_size=64`, `per_device_eval_batch_size=64`, `gradient_accumulation_steps=1`, `weight_decay=0.01`, AdamW optimizer (HuggingFace `Trainer` default), `seed=42`. Warmup steps were scaled proportionally to Step 1's warmup ratio (`100 / 18,408 ≈ 0.543%`), yielding `warmup_steps=1` over `33` total steps (`11` steps/epoch × `3` epochs). Evaluated and saved at each epoch (`eval_strategy="epoch"`, best model selected by validation `f1_macro`, `checkpoint-33`). Training completed in `9.623` s.

---

## 5. Results

### 5.1 Primary Comparison Across Steps 1, 2, and 3

Because each step was executed once with a fixed random seed (`seed=42`), standard deviation across multiple random seeds is not observed in this run (`SD = N/A (single run, seed=42)`).

| Metric | Step 1: Published (Translated) Test Set (`n = 5,010`) | Step 2: Native Test Set, Before Native Fine-Tuning (`n = 264`) | Step 3: Native Test Set, After Native Fine-Tuning (`n = 264`) |
| :--- | :---: | :---: | :---: |
| **Accuracy (mean ± sd)** | **76.91% ± N/A** *(single run)* | **87.12% ± N/A** *(single run)* | **34.47% ± N/A** *(single run)* |
| **Macro F1 (mean ± sd)** | **76.95% ± N/A** *(single run)* | **87.10% ± N/A** *(single run)* | **20.92% ± N/A** *(single run)* |
| **Weighted Precision** | 77.12% | 87.40% | 45.68% |
| **Weighted Recall** | 76.91% | 87.12% | 34.47% |
| **Test Loss** | 0.5700 | — | 1.0953 |

### 5.2 Benchmark Reproduction & Translationese Gap Summary

| Evaluation Dataset | Metric | Published Target | Our Score | Difference from Target |
| :--- | :--- | :---: | :---: | :---: |
| **IndicXNLI Benchmark Test** (`n = 5,010`) | Accuracy | `72.60%` | **`76.91%`** | **`+4.31%`** |
| **Native Odia Gold Test** (`n = 264`) | Accuracy | N/A | **`87.12%`** | N/A |
| **Translationese Gap** (`Step 1 − Step 2`) | Accuracy Diff | — | **`−10.21%`** | Native `+10.21%` higher |

- **Step 1 Reproduction:** Our IndicXNLI accuracy (**76.91%**) surpasses the published `72.60%` target by **+4.31 percentage points** (Validation accuracy at `checkpoint-15500`: `76.99%`, Macro F1: `77.04%`, loss `0.5787`).
- **Step 2 Negative Translationese Gap (`−10.21%`):** Contrary to the typical positive gap where models degrade on native data, our IndicXNLI-trained model achieved **+10.21 percentage points higher accuracy** on the Native Odia Gold Test Set than on the machine-translated IndicXNLI test set. This reflects two complementary effects: (1) machine-translated IndicXNLI introduces English-to-Odia translation noise and unnatural syntax that limits benchmark accuracy, whereas (2) `IndicBERTv2-MLM-only` was pretrained on native `IndicCorpV2` Odia text, enabling smooth transfer of NLI decision boundaries onto clean native Odia sentences.

### 5.3 Per-Class Breakdown, Confusion Matrices & Step 3 Underfitting Dynamics

| Class (`n = 88` each) | Step 2 Precision | Step 2 Recall | Step 2 F1 | Step 3 Precision | Step 3 Recall | Step 3 F1 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`entailment`** | 0.8780 | 0.8182 | 0.8471 | 0.6667 | 0.0227 | 0.0440 |
| **`neutral`** | 0.8283 | 0.9318 | 0.8770 | 0.3636 | 0.0455 | 0.0808 |
| **`contradiction`** | 0.9157 | 0.8636 | 0.8889 | 0.3400 | 0.9659 | 0.5030 |

**Step 2 Confusion Matrix (`230 / 264` correct, `87.12%`):**

| True \ Predicted | `entailment` | `neutral` | `contradiction` | Support |
| :--- | :---: | :---: | :---: | :---: |
| **`entailment`** | **72** | 12 | 4 | 88 |
| **`neutral`** | 3 | **82** | 3 | 88 |
| **`contradiction`** | 7 | 5 | **76** | 88 |

**Step 3 Confusion Matrix (`91 / 264` correct, `34.47%`):**

| True \ Predicted | `entailment` | `neutral` | `contradiction` | Support |
| :--- | :---: | :---: | :---: | :---: |
| **`entailment`** | **2** | 4 | 82 | 88 |
| **`neutral`** | 1 | **4** | 83 | 88 |
| **`contradiction`** | 0 | 3 | **85** | 88 |

**Step 3 Epoch-by-Epoch Validation Trajectory:**

| Epoch | Global Step | Train Loss (end of epoch) | Val Loss | Val Accuracy | Val Macro F1 |
| :---: | :---: | :---: | :---: | :---: | :---: |
| `1` | `11` | `1.101` | `1.097` | `34.48%` | `23.11%` |
| `2` | `22` | `1.101` | `1.095` | `37.36%` | `25.31%` |
| `3` *(selected)* | `33` | `1.091` | `1.093` | `39.08%` | `28.31%` |

Keeping Step 1's `batch_size=64` and `epochs=3` on `696` rows resulted in only **`33` total gradient steps** (`11` steps/epoch) vs. **`18,408` steps** in Step 1—far too few updates at `lr=2e-5` to train a randomly initialized 3-class classification head. Consequently, test loss stayed near random baseline ($\ln 3 \approx 1.0986$; observed `1.0953`) and Step 3 predicted `contradiction` for **250 of 264** (`94.7%`) test examples.

---

## 6. Error Analysis

To move beyond aggregate accuracy and diagnose *why* NLI fails on native Odia—as well as how Step 2 compares to Step 3—we manually read and analyzed **all `34` test mistakes (`100%` of Step 2's errors)** out of the `264`-example Native Odia Gold Test Set (exceeding the `≥ 30`-example requirement). Cross-referencing Step 2 (`results/native_test_predictions.csv`) against Step 3 (`results/native_odia_indicbertv2_task1_settings/native_test_predictions.csv`) yields:
- **Step 2 wrong & Step 3 right:** **`11`** items (all `11` carry true label `contradiction`).
- **Step 2 wrong & Step 3 wrong:** **`23`** items.
- **Step 2 right & Step 3 wrong:** **`150`** items (caused by Step 3's underfitting collapse onto `contradiction`).

> **Diagnostic Caveat on the `11` Step-3 "Recoveries":** Although `11` mistakes committed by Step 2 were answered correctly by Step 3, `10` of those `11` fall in Pattern 1 and `1` in Pattern 3 solely because Step 3 collapsed onto predicting `contradiction` on `94.7%` (`250 / 264`) of all test examples—not because Step 3 learned deeper semantic negation or numerical comparison. Accordingly, our manual inspection of **all `34` Step-2 errors** provides the primary, non-confounded linguistic evidence of where IndicXNLI-trained NLI breaks down on native Odia.

### 6.1 Error Pattern Distribution (`n = 34` Errors)

| Error Pattern | Count (`n = 34`) | Share | Gold Labels | Step 3 Correct |
| :--- | :---: | :---: | :--- | :---: |
| **1. Negation, Antonymy & Role/Temporal Inversion under High Lexical Overlap** | **12** | 35.3% | 11 `contradiction`, 1 `entailment` | 10 |
| **2. Paraphrases, Native Idioms & Code-Mixed/Domain Abstraction** | **10** | 29.4% | 10 `entailment` | 0 |
| **3. Numerical, Counting & Cross-Script/Temporal Synthesis** | **6** | 17.6% | 5 `entailment`, 1 `contradiction` | 1 |
| **4. Extrinsic / Unmentioned Event & Unsupported Inference (`Neutral` Errors)** | **6** | 17.6% | 6 `neutral` | 0 |
| **Total** | **34** | **100.0%** | **16 E, 6 N, 12 C** | **11** |

---

### 6.2 Pattern 1: Negation, Antonymy & Role/Temporal Inversion under High Lexical Overlap (`12 / 34`, 35.3%)
This is the largest error category (`12` of `34` mistakes; `11` `contradiction` and `1` `entailment`). When premise and hypothesis share substantial surface token overlap, the Step-2 model relies on bag-of-words similarity and defaults to `entailment` (or hedges to `neutral`), missing Odia negation markers (`ନୁହେଁ`, `ନାହିଁ`, `କେବେ ଆସିନାହିଁ`, `ନ କରି`), antonymic nouns/verbs (`ଅସାରତା` vs. `ଗୁରୁତ୍ୱ`, `ଆଗୁଆ` vs. `ପଛୁଆ`, `ବିରୋଧୀ` vs. `କ୍ଷମତାସୀନ`), or swapped agent/patient roles and temporal ordering (`ପୂର୍ବ ଦିନ` vs. `ସରିବା ପରେ`). Conversely, in `icv2-00808090::entailment`, negated negative phrasing ("could not diminish") triggered a false `contradiction` prediction.

**Representative Examples (`3`):**
1. **`icv2-00570070::contradiction`** *(Gold: `contradiction` | Step 2: `entailment` [P(E)=0.5584] | Step 3: `neutral` [✗])*
   - **Premise:** *ଓଡ଼ିଶାରେ ହୋଲି ପୂର୍ବ ଦିନ ଦୋଳ ପୂର୍ଣ୍ଣିମା ପାଳନ ହେଉଥିବା ବେଳେ ଦେଶର କେତେକ ରାଜ୍ୟରେ ହୋଲିକା ଦହନ ପାଳନ ହୁଏ ।...* ("In Odisha, Dola Purnima is celebrated the day **before** Holi, while in some states Holika Dahan is observed.")
   - **Hypothesis:** *ଓଡ଼ିଶାରେ ହୋଲି ପର୍ବ ସରିବା ପରେ ଦୋଳ ପୂର୍ଣ୍ଣିମା ପାଳନ କରାଯାଏ।* ("In Odisha, Dola Purnima is celebrated **after** the Holi festival ends.")
   - **Why it failed:** High overlap on cultural festival nouns (`ଓଡ଼ିଶାରେ`, `ହୋଲି`, `ଦୋଳ ପୂର୍ଣ୍ଣିମା`, `ପାଳନ`) masks the contradictory temporal relation (`ପୂର୍ବ ଦିନ` "day before" vs. `ସରିବା ପରେ` "after ending").
2. **`icv2-00879170::contradiction`** *(Gold: `contradiction` | Step 2: `entailment` [P(E)=0.9162] | Step 3: `contradiction` [✓])*
   - **Premise:** *ଗୋଟିଏ ମୂଷାର ଓଜନ ୧କିଲୋରୁ ଅଧିକ ହୋଇଥାଏ। ମୂଷାକୁ ଧରିବା ଦ୍ବାରା ଚାଷୀର ଫସଲ କ୍ଷୟ ହେବାରୁ ମଧ୍ୟ ରକ୍ଷା ପାଇଥାଏ।* ("A rat weighs over 1 kg. By catching the rat, the farmer's crop is also saved from destruction.")
   - **Hypothesis:** *ମୂଷା ଫସଲ କୁ ରକ୍ଷା କରନ୍ତି* ("Rats protect crops.")
   - **Why it failed:** Both sentences share `ମୂଷା` (rat), `ଫସଲ` (crop), and `ରକ୍ଷା` (save/protect). Step 2 ignores the causal instrumental phrase *ଧରିବା ଦ୍ବାରା* ("by catching [the rat]") and swaps the semantic role of rats from crop-damagers to crop-protectors with `91.62%` confidence.
3. **`icv2-00759544::contradiction`** *(Gold: `contradiction` | Step 2: `entailment` [P(E)=0.8795] | Step 3: `contradiction` [✓])*
   - **Premise:** *କେଶ ଓ ଚର୍ମ ସମସ୍ୟା ଦୂର କରେ କିସମିସ୍ । ପ୍ରତିଦିନ କିସମିସ ଖାଇବା ଦ୍ୱାରା କେଶ ଉପୁଡିବା କମ୍ ହୋଇଥାଏ ଓ ଚର୍ମରେ କୁଞ୍ଚନ ଏତେ ଶୀଘ୍ର ପଡିନଥାଏ ।* ("Raisins solve hair and skin problems; daily consumption reduces hair fall and wrinkles do not appear quickly.")
   - **Hypothesis:** *କିସମିସ୍‌ ଖାଇବା ଦ୍ୱାରା କେଶ ଝଡ଼ିବା ହ୍ରାସ ପାଏ ନାହିଁ ଏବଂ ତ୍ୱଚାରେ ବୟସର ଚିହ୍ନ ଦେଖାଦେବା ମଧ୍ୟ ବିଳମ୍ବ ହୁଏ ନାହିଁ।* ("Eating raisins does **not** reduce hair fall and signs of skin aging are also **not** delayed.")
   - **Why it failed:** Explicit double negation (`ନାହିଁ` ... `ନାହିଁ`) is overridden by topical overlap (`କିସମିସ୍‌`, `କେଶ`, `ତ୍ୱଚା/ଚର୍ମ`), causing Step 2 to predict `entailment` at `87.95%` confidence.

---

### 6.3 Pattern 2: Paraphrases, Native Idioms & Code-Mixed/Domain Abstraction (`10 / 34`, 29.4%)
All `10` errors in this category are **`entailment` pairs misclassified by Step 2** (`9` as `neutral`, `1` sports example as `contradiction`), and `0 / 10` were recovered by Step 3. Unlike machine-translated IndicXNLI hypotheses—which frequently mirror English source phrasing—native Odia annotators paraphrased premises using culturally rooted Odia idioms, domain generalizations, English loanword transliterations, and informal corpus spelling variants, causing the Step-2 model to fail to recognize semantic equivalence.

**Representative Examples (`3`):**
1. **`icv2-00603591::entailment`** *(Gold: `entailment` | Step 2: `neutral` [P(N)=0.7265] | Step 3: `contradiction` [✗])*
   - **Premise:** *କଟକ (ଦେବାଶିଷ ମହାନ୍ତି ) : କିଏ ଲୋକଙ୍କ ସହ ଚାହା ପିଇ ଭୋଟ ମାଗୁଛି ତ ପୁଣି କିଏ ଲୋକଙ୍କୁ ମୁଣ୍ଡିଆ ମାରି ଆଶୀର୍ବାଦ ନେଉଛି। କଟକ ସହର ଗଳି କନ୍ଦିରେ ଏବେ ଦେଖିବାକୁ ମିଳୁଛି ଏଭଳି ରାଜନୈତିକ ଉଷ୍ମତା।* ("Cuttack: Some ask for votes drinking tea with people, while others seek blessings by bowing (`ମୁଣ୍ଡିଆ ମାରି`); such political warmth is seen in Cuttack's lanes and bylanes.")
   - **Hypothesis:** *କଟକ ସହରରେ ନିର୍ବାଚନକୁ ନେଇ ପ୍ରାର୍ଥୀମାନେ ଘରକୁ ଘର ବୁଲି ଭୋଟରଙ୍କ ସମର୍ଥନ ହାସଲ କରିବାକୁ ଉଦ୍ୟମ କରୁଛନ୍ତି।* ("In Cuttack city, candidates are going door-to-door trying to win voters' support for the election.")
   - **Why it failed:** Native Odia cultural expressions (`ମୁଣ୍ଡିଆ ମାରି` = bowing respectfully to elders, `ଚାହା ପିଇ ଭୋଟ ମାଗୁଛି`, `ଗଳି କନ୍ଦିରେ`, `ରାଜନୈତିକ ଉଷ୍ମତା`) are generalized into formal campaign terminology (`ଘରକୁ ଘର ବୁଲି ଭୋଟରଙ୍କ ସମର୍ଥନ`). Step 2 fails to bridge this idiomatic register gap.
2. **`icv2-00672802::entailment`** *(Gold: `entailment` | Step 2: `neutral` [P(N)=0.8474] | Step 3: `contradiction` [✗])*
   - **Premise:** *କଳିଙ୍ଗ ଇନ୍‌ଷ୍ଟିଚ୍ୟୁଟ୍ ଅଫ ମେଡିକାଲ ସାଇନ୍‌ସରେ (କିମ୍‌ସ) ଅତ୍ୟାଧୁନିକ ଫିଜିଓଥେରାପି ଆକ୍ୟୁପେସ୍‌ନାଲ ଥେରାପି କେନ୍ଦ୍ର ଉଦ୍‌ଘାଟିତ ହୋଇଛି।...* ("At KIMS, a modern Physiotherapy and Occupational Therapy centre was inaugurated...")
   - **Hypothesis:** *କିମ୍‌ସରେ ରୋଗୀଙ୍କ ପୁନର୍ବାସ ଓ ଦୈନନ୍ଦିନ କାର୍ଯ୍ୟକ୍ଷମତା ବୃଦ୍ଧି ପାଇଁ ଏକ ନୂତନ ଚିକିତ୍ସା ସୁବିଧା ଆରମ୍ଭ ହୋଇଛି।* ("At KIMS, a new medical facility has been started for patient rehabilitation and improving daily functioning.")
   - **Why it failed:** Code-mixed English medical transliterations (`ଫିଜିଓଥେରାପି ଆକ୍ୟୁପେସ୍‌ନାଲ ଥେରାପି`) must be connected to their pure Odia functional definitions (`ରୋଗୀଙ୍କ ପୁନର୍ବାସ ଓ ଦୈନନ୍ଦିନ କାର୍ଯ୍ୟକ୍ଷମତା ବୃଦ୍ଧି`). Step 2 predicts `neutral` with `84.74%` confidence.
3. **`icv2-00909450::entailment`** *(Gold: `entailment` | Step 2: `neutral` [P(N)=0.5539] | Step 3: `contradiction` [✗])*
   - **Premise:** *ଚଳିଚ ବର୍ଷ ମୋଟ୍ ୩ ଲକ୍ଷ ୬୫ ହଜାର ୮୨୬ ଛାତ୍ରଛାତ୍ରୀ ପରୀକ୍ଷା ଦେବେ ଏଥିପାଇଁ ରାଜ୍ୟରେ ମୋଟ ୧ ହଜାର ୧୦୪ଟି ପରୀକ୍ଷା କେନ୍ଦ୍ର ସହ ୨୦୨ଟି ହବ୍ କରାଯାଇଛି। କପି ରୋକିବା ପାଇଁ ତ୍ରୀସ୍ତରୀୟ ସ୍କ୍ୱାର୍ଡ ସହ ସିସିଟିଭି ବ୍ୟବସ୍ଥା ମଧ୍ୟ କରାଯାଇଛି।* ("This year [source typo `ଚଳିଚ` for `ଚଳିତ`] 365,826 students will take the exam; 1,104 centres, 202 hubs, 3-tier squads, and CCTV arranged.")
   - **Hypothesis:** *ଆସନ୍ତା ପରୀକ୍ଷା ପାଇଁ ରାଜ୍ୟରେ ଲକ୍ଷାଧିକ ପରୀକ୍ଷାର୍ଥୀଙ୍କ ନିମନ୍ତେ ବ୍ୟାପକ ଆୟୋଜନ କରାଯାଇଛି।* ("For the upcoming exam, extensive arrangements have been made for lakhs of examinees in the state.")
   - **Why it failed:** Combines an authentic corpus spelling variant (`ଚଳିଚ` instead of `ଚଳିତ`), mixed Odia numeral abstraction (`୩ ଲକ୍ଷ ୬୫ ହଜାର ୮୨୬` $\rightarrow$ `ଲକ୍ଷାଧିକ`), and English administrative loanwords (`ହବ୍`, `ସ୍କ୍ୱାର୍ଡ`, `ସିସିଟିଭି` $\rightarrow$ `ବ୍ୟାପକ ଆୟୋଜନ`).

---

### 6.4 Pattern 3: Numerical, Counting & Cross-Script/Temporal Synthesis (`6 / 34`, 17.6%)
Six errors require cross-script numeral alignment, numerical magnitude comparison, compositional counting, or multi-clause temporal aggregation (`5` `entailment`, `1` `contradiction`; `1 / 6` recovered by Step 3 via `contradiction` collapse).

**Representative Examples (`3`):**
1. **`icv2-00423939::entailment`** *(Gold: `entailment` | Step 2: `contradiction` [P(C)=0.6743] | Step 3: `contradiction` [✗])*
   - **Premise:** *ଏପର୍ଯ୍ୟନ୍ତ 117 ଜଣଙ୍କୁ ସାହିତ୍ୟିକ କାର୍ଯ୍ୟ ପାଇଁ ଏକାଡେମୀ ଦ୍ୱାରା ସମ୍ମାନିତ କରାଯାଇଛି, ସେଥିମଧ୍ୟରୁ 16 ଜଣ ମହିଳା ।...* ("So far `117` people have been honoured by the Academy for literary work...")
   - **Hypothesis:** *ସାହିତ୍ୟ କ୍ଷେତ୍ରରେ ଏପର୍ଯ୍ୟନ୍ତ ୧୧୭ ଜଣଙ୍କୁ ଏକାଡେମୀ ଦ୍ୱାରା ସମ୍ମାନିତ କରାଯାଇଛି।* ("In the field of literature, so far `୧୧୭` people have been honoured by the Academy.")
   - **Why it failed:** A striking **cross-script numerical equivalence failure**: the premise uses ASCII digits (`117`), while the hypothesis uses native Odia script digits (`୧୧୭`). Despite nearly verbatim lexical overlap, Step 2 treats `117` vs. `୧୧୭` as conflicting quantities and predicts `contradiction` (`67.43%`).
2. **`icv2-00100280::entailment` & `icv2-00100280::contradiction`** *(Both predicted `neutral` [P(N)=0.8005 and 0.7966] by Step 2; Step 3 got `contradiction` [✓] and missed `entailment` [✗])*
   - **Premise:** *୬୬୨ ବର୍ଗ କଲେଜ ଅଧ୍ୟାପକମାନେ ବ୍ଲକଗ୍ରାଣ୍ଟ ବ୍ୟବସ୍ଥାରେ ୧୮ ହଜାର ପାଉଥିଲେ। ଏବେ ପାଇବେ ୩୫ ହଜାର।* ("662-category college lecturers used to get 18 thousand under block grant. Now they will get 35 thousand.")
   - **Hypotheses:** (a) *ସଂଶୋଧିତ ବେତନ ଅନୁସାରେ ସମ୍ପୃକ୍ତ ଅଧ୍ୟାପକମାନଙ୍କ ମାସିକ ଆୟରେ ବୃଦ୍ଧି ହେବ।* ("...monthly income will increase." — `entailment`), and (b) *ସଂଶୋଧିତ ବେତନ ବ୍ୟବସ୍ଥାରେ ମଧ୍ୟ ଅଧ୍ୟାପକମାନଙ୍କ ମାସିକ ଦରମା ପୂର୍ବ ଅପେକ୍ଷା କମିଯିବ।* ("...monthly salary will decrease." — `contradiction`).
   - **Why it failed:** Step 2 fails on **both** opposite hypotheses for the same premise because it cannot perform the elementary numerical comparison $35{,}000 > 18{,}000$ to connect `୧୮ ହଜାର ... ୩୫ ହଜାର` to `ବୃଦ୍ଧି` (increase) vs. `କମିଯିବ` (decrease).
3. **`icv2-00711007::entailment`** *(Gold: `entailment` | Step 2: `contradiction` [P(C)=0.4788] | Step 3: `neutral` [✗])*
   - **Premise:** *କୁନି ଝିଅ କିଣିଲା ୫ କୋଟିର ଘର । ଅଷ୍ଟ୍ରେଲିଆର ମେଲବୋର୍ଣ୍ଣରେ ଜଣେ ଛଅ ବର୍ଷର କୁନି ଝିଅ ନିଜର ଦୁଇ ସାନ ଭାଇଭଉଣୀଙ୍କ ସହ ମିଶି ୫ କୋଟି ମୂଲ୍ୟର ପ୍ରଥମ ଘର କିଣିଛନ୍ତି ।* ("...in Melbourne, Australia, a 6-year-old little girl together with her two younger siblings bought their first house worth 5 crore.")
   - **Hypothesis:** *ଅଷ୍ଟ୍ରେଲିଆର ମେଲବୋର୍ଣ୍ଣ ସହରରେ ତିନି ଜଣ ଛୋଟ ପିଲା ମିଶି ନିଜ ପାଇଁ ଏକ ବାସଗୃହ କିଣିଛନ୍ତି।* ("In Melbourne, Australia, three young children together bought a residence for themselves.")
   - **Why it failed:** Requires compositional counting (`one 6-year-old girl + two younger siblings = three children`). Step 2 misreads the singular subject + accompanying phrase as contradicting `ତିନି ଜଣ` (three).

---

### 6.5 Pattern 4: Extrinsic / Unmentioned Event & Unsupported Inference (`Neutral` Errors) (`6 / 34`, 17.6%)
All `6` items here have gold label `neutral` (`0 / 6` recovered by Step 3). Step 2 splits evenly: `3` were over-confidently pushed to `contradiction` (`icv2-00172524`, `icv2-00887092`, `icv2-00919065`), confusing missing information with logical contradiction, and `3` were falsely accepted as `entailment` (`icv2-00067910`, `icv2-00140016`, `icv2-00358839`) due to lexical/entity priming or unsupported world-knowledge generalizations.

**Representative Examples (`3`):**
1. **`icv2-00887092::neutral`** *(Gold: `neutral` | Step 2: `contradiction` [P(C)=0.6581] | Step 3: `contradiction` [✗])*
   - **Premise:** *ଗ୍ରାମରେ ମୁଖ୍ଯତଃ ହିନ୍ଦୁ ରହନ୍ତି ଓ ଦେବୀ ମନ୍ଦିର ଏଠାରେ ଏକ ପ୍ରାଚୀନ ମନ୍ଦିର । ଖ୍ରୀଷ୍ଟିୟାନ ଓ ମୁସଲମାନ ସଂପ୍ରଦାଯର ଲୋକଙ୍କ ପାଇଁ ମଧ୍ୟ ଏଠାରେ ଉପାସନା ସ୍ଥଳ ମାନ ରହିଛି ।* ("Mainly Hindus live in the village, Devi temple is an ancient temple here, and there are also places of worship for Christians and Muslims.")
   - **Hypothesis:** *ଏହି ଗ୍ରାମରେ ଏକ ବିଦ୍ୟାଳୟ ରହିଛି।* ("There is a school in this village.")
   - **Why it failed:** A school (`ବିଦ୍ୟାଳୟ`) is an unmentioned extrinsic entity—neither confirmed nor ruled out by the village's religious landmarks. Step 2 confuses topic shift / missing information with `contradiction`.
2. **`icv2-00140016::neutral`** *(Gold: `neutral` | Step 2: `entailment` [P(E)=0.7137] | Step 3: `contradiction` [✗])*
   - **Premise:** *ଅଡିଓ ସିରିଜ ଓ ଭିଡିଓ ସଂସ୍କରଣ ଛଡ଼ା ‘କେତେ ନୂଆ ବାଟ’ ଅଭିଯାନ ଅଧୀନରେ ପ୍ରତି ସପ୍ତାହରେ ବିଭିନ୍ନ ବିଷୟରେ ‘ଓଡ଼ିଶାଲାଇଭ୍’ ଓ ‘ସ୍ୱାସ୍ଥ୍ୟପ୍ଲସ’ର ୟୁଟ୍ୟୁବ୍‌ ଫେସବୁକରେ ଭିଡିଓ ପୋଷ୍ଟ କରାଯିବ।...* ("Under the 'Kete Nua Bata' campaign, videos on various topics will be posted weekly on OdishaLive and SwasthyaPlus YouTube/Facebook...")
   - **Hypothesis:** *ଓଡ଼ିଶାରେ ସ୍ୱାସ୍ଥ୍ୟ ସଚେତନତା ସମ୍ପର୍କିତ କାର୍ଯ୍ୟକ୍ରମ ଆୟୋଜନ କରାଯାଏ।* ("Health awareness programs are organized in Odisha.")
   - **Why it failed:** Proper-noun priming from `ଓଡ଼ିଶାଲାଇଭ୍` ("OdishaLive") and `ସ୍ୱାସ୍ଥ୍ୟପ୍ଲସ` ("SwasthyaPlus", lit. HealthPlus) induces Step 2 to predict `entailment` (`71.37%`) even though the premise only mentions posting weekly videos on *various topics* (`ବିଭିନ୍ନ ବିଷୟରେ`), without establishing organized health-awareness programs.
3. **`icv2-00172524::neutral`** *(Gold: `neutral` | Step 2: `contradiction` [P(C)=0.4993] | Step 3: `contradiction` [✗])*
   - **Premise:** *ଅନ୍ୟପକ୍ଷରେ ଟିମ୍‌ ଇଣ୍ଡିଆ ମଧ୍ୟ ଚୂଡ଼ାନ୍ତ ଏକାଦଶରେ ୨ଟି ପରିବର୍ତ୍ତନ କରିଛି। ମହମ୍ମଦ ସିରାଜଙ୍କ ବଦଳରେ ଯଶପ୍ରୀତ ବୁମ୍ରା ଓ କୁଲଦୀପ ଯାଦବଙ୍କ ବଦଳରେ ୱାଶିଂଟନ ସୁନ୍ଦରଙ୍କୁ ଟିମ୍‌ ମ୍ୟାନେଜମେଣ୍ଟ ଚୂଡ଼ାନ୍ତ ଏକାଦଶରେ ସାମିଲ କରିଛି।* ("Meanwhile, Team India made 2 changes in the playing XI, including Jasprit Bumrah and Washington Sundar in place of Mohammed Siraj and Kuldeep Yadav.")
   - **Hypothesis:** *ଏହି ମ୍ୟାଚରେ ଟିମ୍‌ ଇଣ୍ଡିଆ ବିଜୟୀ ହୋଇଛି* ("Team India won this match.")
   - **Why it failed:** Pre-match/lineup team changes do not indicate match outcome (`ବିଜୟୀ ହୋଇଛି`). Step 2 again conflates an unmentioned outcome with `contradiction` (`49.93%`).

---

### 6.6 Complete Manual Catalog of All 34 Step-2 Errors (with Step-3 Comparison)

The table below documents every single mistake (`34 / 34`) from the `264`-item Native Odia Gold Test Set, including its gold label, Step-2 prediction and confidence, Step-3 prediction, pattern assignment, and specific failure reason:

| # | Item ID | Gold | Step 2 Pred (Conf) | Step 3 Pred | Pattern | Manual Failure Reason |
| :---: | :--- | :---: | :--- | :---: | :---: | :--- |
| 1 | `icv2-00172524::neutral` | N | `contradiction` (0.499) | `contradiction` (✗) | P4 | Lineup changes do not imply/deny match win |
| 2 | `icv2-00356424::entailment` | E | `neutral` (0.430) | `contradiction` (✗) | P2 | Code-mixed `ମଡେଲିଙ୍ଗ୍`/`ସଙ୍ଗୀତ ଭିଡିଓ` $\rightarrow$ `ସ୍ୱଳ୍ପ ଚଳଚ୍ଚିତ୍ର` |
| 3 | `icv2-00423939::entailment` | E | `contradiction` (0.674) | `contradiction` (✗) | P3 | Cross-script numeral mismatch: ASCII `117` vs. Odia `୧୧୭` |
| 4 | `icv2-00466265::entailment` | E | `neutral` (0.510) | `contradiction` (✗) | P2 | Specific recipe spices abstracted to general spice usage |
| 5 | `icv2-00879170::contradiction` | C | `entailment` (0.916) | `contradiction` (✓) | P1 | Causal role swap: catching rats saves crops vs. rats protect crops |
| 6 | `icv2-00887092::neutral` | N | `contradiction` (0.658) | `contradiction` (✗) | P4 | Unmentioned school entity in religious-landmarks premise |
| 7 | `icv2-00919065::neutral` | N | `contradiction` (0.598) | `contradiction` (✗) | P4 | Unmentioned post-rescue release into forest |
| 8 | `icv2-00059816::contradiction` | C | `neutral` (0.472) | `contradiction` (✓) | P1 | Explicit negation `ନୁହେଁ` contradicting `୨୦୧୮` dateline |
| 9 | `icv2-00067910::neutral` | N | `entailment` (0.636) | `contradiction` (✗) | P4 | Generic world-knowledge platitude unsupported by clothing tip |
| 10 | `icv2-00083335::entailment` | E | `neutral` (0.657) | `contradiction` (✗) | P2 | Idiomatic quote (`୪୦ ବର୍ଷ ... ସାଙ୍ଗରେ`) $\rightarrow$ formal paraphrase |
| 11 | `icv2-00099701::contradiction` | C | `neutral` (0.582) | `contradiction` (✓) | P1 | Role inversion (`ବିରୋଧୀ` vs. `କ୍ଷମତାସୀନ`) + negation `କରିନଥିଲେ` |
| 12 | `icv2-00100280::entailment` | E | `neutral` (0.801) | `contradiction` (✗) | P3 | Numerical comparison missed: `୧୮ ହଜାର` $\rightarrow$ `୩୫ ହଜାର` (`ବୃଦ୍ଧି`) |
| 13 | `icv2-00100280::contradiction` | C | `neutral` (0.797) | `contradiction` (✓) | P3 | Numerical comparison missed: `୧୮ ହଜାର` $\rightarrow$ `୩୫ ହଜାର` (`କମିଯିବ`) |
| 14 | `icv2-00140016::neutral` | N | `entailment` (0.714) | `contradiction` (✗) | P4 | Proper-noun priming (`ସ୍ୱାସ୍ଥ୍ୟପ୍ଲସ`) $\rightarrow$ health programs |
| 15 | `icv2-00270551::contradiction` | C | `entailment` (0.493) | `contradiction` (✓) | P1 | Antonymy missed: futility (`ଅସାରତା`) vs. importance (`ଗୁରୁତ୍ୱ`) |
| 16 | `icv2-00292816::contradiction` | C | `entailment` (0.484) | `contradiction` (✓) | P1 | Temporal/negation inversion (`2019` old photo vs. `୨୦୧୯ର ନୁହେଁ`) |
| 17 | `icv2-00358839::contradiction` | C | `neutral` (0.524) | `contradiction` (✓) | P1 | Negated comparison (`କେବେ ଆସିନାହିଁ`) inverted (`ଅଧିକ ଭଲ`) |
| 18 | `icv2-00358839::neutral` | N | `entailment` (0.898) | `contradiction` (✗) | P4 | Speaker prefix `"ଉତ୍ସାହୀ ବାଇକର"` over-generalized to public fame |
| 19 | `icv2-00424951::entailment` | E | `neutral` (0.839) | `contradiction` (✗) | P2 | Typos (`ଏପ୍ରିଏ`, `ଟକେଟ୍‌`) + institutional delay paraphrase |
| 20 | `icv2-00446944::entailment` | E | `contradiction` (0.522) | `contradiction` (✗) | P2 | Code-mixed IPL terms (`କ୍ଵାଲିଫାୟର`) + final defeat misread |
| 21 | `icv2-00552723::contradiction` | C | `entailment` (0.628) | `contradiction` (✓) | P1 | Election role swap: `ଆଗୁଆ` (leading) vs. `ପଛୁଆ` (trailing) |
| 22 | `icv2-00558336::entailment` | E | `neutral` (0.525) | `contradiction` (✗) | P2 | Native culinary idiom (`ପାଟିରେ ପକାଇଲେ ମିଳାଇଯାଏ`) paraphrased |
| 23 | `icv2-00570070::contradiction` | C | `entailment` (0.558) | `neutral` (✗) | P1 | Temporal inversion around festival: `ପୂର୍ବ ଦିନ` vs. `ସରିବା ପରେ` |
| 24 | `icv2-00603591::entailment` | E | `neutral` (0.727) | `contradiction` (✗) | P2 | Cultural idiom (`ମୁଣ୍ଡିଆ ମାରି`, `ଚାହା ପିଇ`) $\rightarrow$ door-to-door |
| 25 | `icv2-00616888::contradiction` | C | `entailment` (0.832) | `contradiction` (✓) | P1 | Negated contrast (`ପ୍ରୟୋଗ ନ କରି` vs. `ଗୁରୁତ୍ୱ ନଦେଇ କେବଳ`) |
| 26 | `icv2-00672802::entailment` | E | `neutral` (0.847) | `contradiction` (✗) | P2 | Code-mixed `ଫିଜିଓଥେରାପି` $\rightarrow$ Odia `ରୋଗୀଙ୍କ ପୁନର୍ବାସ` |
| 27 | `icv2-00711007::entailment` | E | `contradiction` (0.479) | `neutral` (✗) | P3 | Compositional counting: 1 girl + 2 siblings = 3 children |
| 28 | `icv2-00759544::contradiction` | C | `entailment` (0.880) | `contradiction` (✓) | P1 | Explicit double `ନାହିଁ` negation missed under word overlap |
| 29 | `icv2-00808090::entailment` | E | `contradiction` (0.499) | `contradiction` (✗) | P1 | Double-negative litotes (`କମାଇ ପାରିନଥିଲା`) misread as `C` |
| 30 | `icv2-00808090::contradiction` | C | `neutral` (0.561) | `contradiction` (✓) | P1 | Negated loss (`କମାଇ ପାରିନଥିଲା`) vs. `ଆଶା ହରାଇ ବସିଥିଲି` |
| 31 | `icv2-00834675::entailment` | E | `neutral` (0.375) | `contradiction` (✗) | P3 | Temporal window (`୨୪ ଘଣ୍ଟାରେ` $\rightarrow$ `ଗତକାଲିଠାରୁ`) + COVID terms |
| 32 | `icv2-00846427::entailment` | E | `neutral` (0.934) | `contradiction` (✗) | P3 | Temporal count (`ଗତବର୍ଷ ପରି ଆଜି ମଧ୍ୟ` $\rightarrow$ `ଦୁଇ ବର୍ଷ ଧରି`) |
| 33 | `icv2-00909450::entailment` | E | `neutral` (0.554) | `contradiction` (✗) | P2 | Typo (`ଚଳିଚ`), `୩ ଲକ୍ଷ ୬୫ ହଜାର ୮୨୬` $\rightarrow$ `ଲକ୍ଷାଧିକ`, `ହବ୍` |
| 34 | `icv2-00993063::entailment` | E | `neutral` (0.915) | `contradiction` (✗) | P2 | Administrative paraphrase (`ଗୁଣାତ୍ମକ ମାନ` $\rightarrow$ `ଉର୍ବରତା`) |

---

### 6.7 Synthesis: Connecting Error Patterns to Translationese & Actionable Remedies
Overall, this analysis shows that the model's mistakes are **not random classification noise**:
1. **Why Step 2 succeeded overall (`87.12%` vs. `76.91%`, `−10.21%` gap) yet failed on these `34` items:** Because `IndicBERTv2-MLM-only` was pretrained on native `IndicCorpV2` Odia, clean native syntax boosted general comprehension above MT-noisy IndicXNLI. However, the remaining `34` mistakes pinpoint the exact phenomena that **translated English XNLI training never exposed the model to**: native Odia cultural idioms (`ମୁଣ୍ଡିଆ ମାରି`, `ପାଟିରେ ପକାଇଲେ ମିଳାଇଯାଏ`), code-mixed medical/sports transliterations (`ଫିଜିଓଥେରାପି`, `କ୍ଵାଲିଫାୟର`), mixed ASCII/Odia numerals (`117` vs. `୧୧୭`), authentic corpus typos (`ଚଳିଚ`, `ଏପ୍ରିଏ`), and non-English negation/role-inversion structures under high surface overlap.
2. **Concrete Remedies for Future Native Odia NLI Systems:**
   - **Unicode numeral normalization:** Normalize Odia digits (`୦–୯`) and ASCII digits (`0–9`) to a canonical representation before tokenization (directly resolving errors like `icv2-00423939`).
   - **Dataset-appropriate step budgets for Step 3:** Scale `batch_size` and `epochs` (e.g., `batch_size=16`, `epochs=8`, `lr=3e-5`, ~`352` steps) when fine-tuning on small (`~700`-example) native pools so the newly initialized classifier head can converge instead of collapsing to a single majority class.
   - **Contrastive negation & role-swap augmentation:** Pair native premises with minimally edited role-swapped and negated hypotheses during training to break surface-overlap shortcuts.

---

## 7. Limitations

1. **Single-Seed Execution (No Multi-Seed Variance):** Each of Steps 1–3 was executed once (`seed=42`). Consequently, `mean ± sd` across multiple random seeds cannot be reported without additional runs.
2. **Hyperparameter Scale Mismatch in Step 3:** Strictly preserving Step 1's `batch_size=64`, `lr=2e-5`, and `epochs=3` on `696` training rows yielded only `33` optimizer updates (`11` steps/epoch), causing severe underfitting (`34.47%`). While this faithfully executes Step 3 under strict Step 1 settings, small-dataset fine-tuning requires smaller batch sizes and more epochs to converge.
3. **Absence of Dual-Annotation $\kappa$:** Because each item in the released Native Odia JSONL files carries only one annotator ID (`NLI-R01` or `NLI-R02`), formal inter-annotator agreement ($\kappa$) could not be calculated.
4. **Native Test Set Size & Occasional Annotation Strictness:** With `264` test examples (`88` per class), individual errors represent `0.38%` accuracy swings, and isolated corpus typos (`ଚଳିଚ`, `ଏପ୍ରିଏ`) or borderline `neutral`/`entailment` boundary calls (e.g., `icv2-00358839::neutral`, `icv2-00356424::entailment`) introduce minor variance.

---

## 8. Conclusion

We presented a three-step evaluation of **`ai4bharat/IndicBERTv2-MLM-only`** for Odia NLI. In **Step 1**, fine-tuning on IndicXNLI (`392,702` pairs) achieved **76.91% accuracy** (`76.95%` Macro F1), exceeding the `72.60%` published benchmark by `+4.31%`. In **Step 2**, evaluating the same checkpoint on the Native Odia Gold Test Set (`264` pairs) yielded **87.12% accuracy** (`87.10%` Macro F1), revealing a **−10.21% translationese gap** driven by cleaner native `IndicCorpV2` phrasing relative to machine-translated IndicXNLI. In **Step 3**, fine-tuning a fresh checkpoint exclusively on `696` native pairs using Step 1's exact batch size (`64`), learning rate (`2e-5`), and `3`-epoch schedule executed only `33` updates and underfit (**34.47% accuracy**). Manual inspection of **all `34` Step-2 errors** demonstrates that remaining native NLI failures are systematic rather than random—stemming from negation and role inversion under lexical overlap (`12/34`), native idioms and code-mixed abstraction (`10/34`), numerical and cross-script reasoning (`6/34`), and extrinsic `neutral` confusion (`6/34`).

---

## References

1. Aggarwal, D., Gupta, V., & Kunchukuttan, A. (2022). *IndicXNLI: Evaluating Multilingual Inference for Indian Languages*. Proceedings of the 2022 Conference on Empirical Methods in Natural Language Processing (EMNLP 2022), pp. 10994–11006. https://aclanthology.org/2022.emnlp-main.755/
2. Doddapaneni, S., Aralikatte, R., Ramesh, G., Goyal, S., Khapra, M. M., Kunchukuttan, A., & Kumar, P. (2023). *Towards Leaving No Indic Language Behind: Building Monolingual Corpora, Benchmark and Models for Indic Languages*. Proceedings of the 61st Annual Meeting of the Association for Computational Linguistics (ACL 2023), pp. 12402–12426. https://aclanthology.org/2023.acl-long.693/
3. Conneau, A., Rinott, R., Lample, G., Williams, A., Bowman, S. R., Schwenk, H., & Stoyanov, V. (2018). *XNLI: Evaluating Cross-lingual Sentence Representations*. Proceedings of EMNLP 2018.
4. Ramesh, G., Doddapaneni, S., Bheemaraj, A., Jobanputra, M., AK, R., Sharma, A., Sahoo, S., Diddee, H., Kakwani, D., Kumar, N., et al. (2022). *Samanantar: The Largest Publicly Available Parallel Corpora Collection for 11 Indic Languages*. Transactions of the Association for Computational Linguistics (TACL), 10, 145–162.
5. Course Specification Documents: [OdiaEval.docx](file:///home/rushikesh/NLP/OdiaEval.docx), [Native_Odia_Training.pptx](file:///home/rushikesh/NLP/Native_Odia_Training.pptx), and [OdiaEval_Report_and_Presentation_Guidelines.docx](file:///home/rushikesh/NLP/OdiaEval_Report_and_Presentation_Guidelines.docx).

---

## Appendix: Code, Logs & Configurations

### A.1 Repository Links & File Map (GitHub `main` + Local Workspace)
- **GitHub Repository:** https://github.com/poorvithdevang861/nlp-project (branch: `main`)
- **Documentation & Presentation:** [README.md](file:///home/rushikesh/NLP/README.md) (`README.md` on `main`) | [OdiaEval_Presentation.md](file:///home/rushikesh/NLP/OdiaEval_Presentation.md) | [error_an.md](file:///home/rushikesh/NLP/error_an.md)
- **Step 1 / Task 1 (Root folder on GitHub `main`):** `train.py` ([local](file:///home/rushikesh/NLP/train.py)) | `train.log` ([local](file:///home/rushikesh/NLP/train.log)) | Saved model: [results/indicbertv2_odia/final_model](file:///home/rushikesh/NLP/results/indicbertv2_odia/final_model)
- **Step 2 / Task 2 (Root folder on GitHub `main`):** `evaluate_native.py` ([local](file:///home/rushikesh/NLP/evaluate_native.py)) | Local predictions: [results/native_test_predictions.csv](file:///home/rushikesh/NLP/results/native_test_predictions.csv)
- **Step 3 / Task 3 (`task 3/` folder on GitHub `main`):** `task 3/train_native_odia.py` | `task 3/training.log` ([local](file:///home/rushikesh/NLP/results/native_odia_indicbertv2_task1_settings/training.log)) | `task 3/native_test_predictions.csv` ([local](file:///home/rushikesh/NLP/results/native_odia_indicbertv2_task1_settings/native_test_predictions.csv)) | `task 3/final_model/` ([local](file:///home/rushikesh/NLP/results/native_odia_indicbertv2_task1_settings/final_model))
- **Native Datasets (Local):** [Train Pool (870)](file:///home/rushikesh/NLP/fine_tune_with_native_odia_data/train/03_nli_groups_3_9_updated%20%281%29.jsonl) | [Gold Test Set (264)](file:///home/rushikesh/NLP/03_nli_groups_3_9_updated.jsonl)

### A.2 Exact Training Configuration Summary
```yaml
model_name: ai4bharat/IndicBERTv2-MLM-only
num_labels: 3  # {0: entailment, 1: neutral, 2: contradiction}
max_length: 256
padding: dynamic (DataCollatorWithPadding)
optimizer: AdamW (HuggingFace Trainer default)
learning_rate: 2e-5
weight_decay: 0.01
epochs: 3
per_device_train_batch_size: 64
per_device_eval_batch_size: 64 (Step 1 & 3) / 32 (Step 2)
gradient_accumulation_steps: 1
warmup_steps: 100 (Step 1, total_steps=18408) / 1 (Step 3, total_steps=33)
precision: bf16 + tf32 (NVIDIA RTX 6000 Ada Generation, 47.37 GB)
model_selection_metric: f1_macro (validation split)
seed: 42
```
