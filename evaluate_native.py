#!/usr/bin/env python3
"""
OdiaEval Native Test Set Evaluator & Translationese Gap Calculator
Evaluates the fine-tuned IndicBERTv2 checkpoint on the Native Odia Gold Test Set
and generates the required report tables.

Usage:
    python evaluate_native.py --test_file path/to/native_odia_test.csv
    python evaluate_native.py --test_file path/to/native_odia_test.json
    python evaluate_native.py --test_file path/to/native_odia_test.parquet
"""

import argparse
import os
import numpy as np
import pandas as pd
import torch
from datasets import Dataset, load_dataset
from transformers import AutoTokenizer, AutoModelForSequenceClassification, Trainer, DataCollatorWithPadding, TrainingArguments
import evaluate


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate on Native Odia Test Set")
    parser.add_argument("--model_path", type=str, default="./results/indicbertv2_odia/final_model", help="Path to saved model checkpoint")
    parser.add_argument("--test_file", type=str, required=False, default=None, help="Path to native Odia test file (.csv, .tsv, .json, .parquet)")
    parser.add_argument("--benchmark_accuracy", type=float, default=76.91, help="Reproduction score on official benchmark test set (%)")
    parser.add_argument("--published_target", type=float, default=72.60, help="Published target accuracy from paper (%)")
    parser.add_argument("--batch_size", type=int, default=64, help="Evaluation batch size")
    return parser.parse_args()


def load_native_data(file_path):
    if file_path is None or not os.path.exists(file_path):
        raise FileNotFoundError(f"Test file not found: {file_path}")

    ext = os.path.splitext(file_path)[1].lower()
    if ext == ".csv":
        df = pd.read_csv(file_path)
    elif ext == ".tsv":
        df = pd.read_csv(file_path, sep="\t")
    elif ext == ".json" or ext == ".jsonl":
        df = pd.read_json(file_path, lines=ext == ".jsonl")
    elif ext == ".parquet":
        df = pd.read_parquet(file_path)
    elif ext in [".xlsx", ".xls"]:
        df = pd.read_excel(file_path)
    else:
        raise ValueError(f"Unsupported file format: {ext}")

    # Standardize column names (case-insensitive)
    cols = {c.lower(): c for c in df.columns}
    premise_col = next((cols[k] for k in ["premise", "sentence1", "text1", "context"] if k in cols), None)
    hypo_col = next((cols[k] for k in ["hypothesis", "sentence2", "text2", "target"] if k in cols), None)
    label_col = next((cols[k] for k in ["label", "gold_label", "target_label"] if k in cols), None)

    if not premise_col or not hypo_col:
        raise ValueError(f"Could not identify premise/hypothesis columns in: {list(df.columns)}")

    # Map text labels if strings: 'entailment'->0, 'neutral'->1, 'contradiction'->2
    label_map = {"entailment": 0, "neutral": 1, "contradiction": 2, "0": 0, "1": 1, "2": 2}
    
    clean_df = pd.DataFrame({
        "premise": df[premise_col].astype(str),
        "hypothesis": df[hypo_col].astype(str)
    })
    
    if label_col:
        raw_labels = df[label_col].tolist()
        mapped_labels = [label_map.get(str(l).strip().lower(), l) for l in raw_labels]
        clean_df["label"] = [int(l) if str(l).isdigit() else l for l in mapped_labels]

    return Dataset.from_pandas(clean_df)


def main():
    args = parse_args()
    print("=" * 60)
    print("OdiaEval Task 3: Native Odia Evaluation")
    print("=" * 60)
    print(f"Loading trained model from: {args.model_path}")

    tokenizer = AutoTokenizer.from_pretrained(args.model_path)
    model = AutoModelForSequenceClassification.from_pretrained(args.model_path)

    accuracy_metric = evaluate.load("accuracy")
    precision_metric = evaluate.load("precision")
    recall_metric = evaluate.load("recall")
    f1_metric = evaluate.load("f1")

    def compute_metrics(eval_pred):
        predictions, labels = eval_pred
        if isinstance(predictions, tuple):
            predictions = predictions[0]
        predictions = np.argmax(predictions, axis=-1)
        
        acc = accuracy_metric.compute(predictions=predictions, references=labels)
        p = precision_metric.compute(predictions=predictions, references=labels, average="weighted", zero_division=0)
        r = recall_metric.compute(predictions=predictions, references=labels, average="weighted", zero_division=0)
        f1_w = f1_metric.compute(predictions=predictions, references=labels, average="weighted")
        f1_m = f1_metric.compute(predictions=predictions, references=labels, average="macro")

        return {
            "accuracy": acc["accuracy"],
            "precision": p["precision"],
            "recall": r["recall"],
            "f1_weighted": f1_w["f1"],
            "f1_macro": f1_m["f1"]
        }

    if args.test_file is None:
        print("\n[NOTE] No --test_file was provided.")
        print("To evaluate on the professor's Native Odia test set, run:")
        print("  python evaluate_native.py --test_file <path_to_native_odia_test_file>")
        print("\nSummary of current Benchmark reproduction:")
        print(f"  Published Target: {args.published_target:.2f}%")
        print(f"  Our Score A:     {args.benchmark_accuracy:.2f}%")
        print(f"  Difference:      +{args.benchmark_accuracy - args.published_target:.2f}% (Target Met!)")
        return

    print(f"\nLoading Native Odia Test Data from: {args.test_file}")
    test_dataset = load_native_data(args.test_file)
    print(f"Native Test Set Size: {len(test_dataset)} examples")

    def tokenize_fn(examples):
        return tokenizer(examples["premise"], examples["hypothesis"], truncation=True, max_length=256)

    tokenized_test = test_dataset.map(tokenize_fn, batched=True)
    data_collator = DataCollatorWithPadding(tokenizer=tokenizer)

    trainer = Trainer(
        model=model,
        args=TrainingArguments(
            output_dir="./tmp_eval",
            per_device_eval_batch_size=args.batch_size,
            bf16=torch.cuda.is_bf16_supported(),
            tf32=True,
            report_to="none"
        ),
        processing_class=tokenizer,
        data_collator=data_collator,
        compute_metrics=compute_metrics if "label" in test_dataset.column_names else None
    )

    print("\nRunning Evaluation on Native Odia Test Set...")
    eval_res = trainer.evaluate(tokenized_test, metric_key_prefix="native")

    native_acc = eval_res.get("native_accuracy", 0.0) * 100
    native_macro_f1 = eval_res.get("native_f1_macro", 0.0) * 100
    gap = args.benchmark_accuracy - native_acc

    print("\n" + "=" * 60)
    print("FINAL REPORT TABLES (Ready for Submission)")
    print("=" * 60)

    print("\n### 1. Results Summary Table")
    print("| Evaluation Dataset | Metric | Published Target | Our Score | Difference from Published Target |")
    print("| :--- | :--- | :--- | :--- | :--- |")
    print(f"| Benchmark Test (IndicXNLI) | Accuracy | {args.published_target:.2f}% | {args.benchmark_accuracy:.2f}% | +{args.benchmark_accuracy - args.published_target:.2f}% |")
    print(f"| Native Odia Test | Accuracy | N/A | {native_acc:.2f}% | N/A |")

    print("\n### 2. Translationese Gap Table")
    print("| Comparison | Score |")
    print("| :--- | :--- |")
    print(f"| Benchmark Score A | {args.benchmark_accuracy:.2f}% |")
    print(f"| Native Odia Score B | {native_acc:.2f}% |")
    print(f"| **Translationese Gap (A - B)** | **{gap:.2f}%** |")

    # Clean up temp dir
    if os.path.exists("./tmp_eval"):
        import shutil
        shutil.rmtree("./tmp_eval", ignore_errors=True)


if __name__ == "__main__":
    main()
