#!/usr/bin/env python3
"""
scripts/aggregate_results.py
=============================
Aggregates experimental outputs across configurations and random seeds.
Generates:
1. Markdown summary comparison tables.
2. NeurIPS 2024 LaTeX formatted tables for the paper write-up.
3. Statistical Mean ± Std across seeds for each configuration.
4. Error rate breakdowns (CER, Substitution, Deletion, Insertion).
5. Hardware efficiency metrics (Parameters, Training Time, VRAM Peak, Inference Latency).
"""

import sys
import json
import numpy as np
from pathlib import Path
from collections import defaultdict

PROJECT_ROOT = Path(__file__).resolve().parent.parent

def load_metrics(results_dir: Path):
    """
    Scans results_dir for experiment folders and extracts metrics.
    """
    records = []
    for exp_folder in results_dir.glob("*_seed*"):
        if not exp_folder.is_dir():
            continue
        
        # Parse name: <exp_id>_seed<seed>
        parts = exp_folder.name.rsplit("_seed", 1)
        if len(parts) != 2:
            continue
        exp_id, seed_str = parts[0], parts[1]
        seed = int(seed_str)

        # Load hardware metrics
        hw_file = exp_folder / "hardware_metrics.json"
        hw_data = {}
        if hw_file.exists():
            with open(hw_file) as f:
                hw_data = json.load(f)

        # Load CER / evaluation metrics from results.json and error_analysis.json
        eval_data = {}
        res_file = exp_folder / "results.json"
        if res_file.exists():
            try:
                with open(res_file) as f:
                    r_raw = json.load(f)
                    val_list = r_raw.get("val_metrics") or []
                    val_m = val_list[0] if val_list else {}
                    # val/CER in Lightning results.json is explicitly a percentage [0, 100]
                    raw_cer = val_m.get("val/CER")
                    if raw_cer is not None:
                        eval_data["val/CER"] = float(raw_cer) / 100.0
                    eval_data["val/loss"] = val_m.get("val/loss")
            except (json.JSONDecodeError, OSError, KeyError, IndexError, TypeError) as exc:
                print(f"[WARN] Failed to parse {res_file}: {exc}", file=sys.stderr)

        err_file = exp_folder / "error_analysis.json"
        if err_file.exists():
            try:
                with open(err_file) as f:
                    err_raw = json.load(f)
                    overall = err_raw.get("overall", {})
                    # error_analysis.json stores ratios in [0, 1]
                    if "CER" in overall:
                        eval_data["val/CER"] = float(overall["CER"])
                    for key, dst in [("sub_rate", "val/sub_rate"), ("del_rate", "val/del_rate"), ("ins_rate", "val/ins_rate")]:
                        if key in overall:
                            eval_data[dst] = float(overall[key])
                    if "CER" in err_raw.get("left_hand_keys", {}):
                        eval_data["left_cer"] = float(err_raw["left_hand_keys"]["CER"])
                    if "CER" in err_raw.get("right_hand_keys", {}):
                        eval_data["right_cer"] = float(err_raw["right_hand_keys"]["CER"])
            except (json.JSONDecodeError, OSError, KeyError, TypeError) as exc:
                print(f"[WARN] Failed to parse {err_file}: {exc}", file=sys.stderr)

        records.append({
            "exp_id": exp_id,
            "seed": seed,
            "folder": exp_folder.name,
            "hw": hw_data,
            "eval": eval_data,
        })
    return records

def format_mean_std(values: list[float], percent: bool = True, ddof: int = 1, total_runs: int | None = None) -> str:
    if not values:
        return "--"
    arr = np.array(values, dtype=float)
    mean = float(np.mean(arr))
    suffix = f" (n={len(arr)})" if total_runs is not None and len(arr) != total_runs else ""
    if len(arr) == 1:
        return f"{mean*100:.2f}%{suffix}" if percent else f"{mean:.2f}{suffix}"
    std = float(np.std(arr, ddof=ddof))
    if percent:
        return f"{mean*100:.2f} ± {std*100:.2f}%{suffix}"
    return f"{mean:.2f} ± {std:.2f}{suffix}"

def aggregate_and_print(records: list[dict]):
    if not records:
        print("No completed experiment records found in results/.")
        return

    grouped = defaultdict(list)
    for r in records:
        grouped[r["exp_id"]].append(r)

    print("\n" + "=" * 90)
    print("UCLA ECE C147A / C247A FINAL PROJECT: EXPERIMENTAL RESULTS SUMMARY")
    print("=" * 90)
    print(f"{'Experiment ID':<22} | {'Seeds':<7} | {'Val CER':<18} | {'Sub%':<10} | {'Del%':<10} | {'Ins%':<10} | {'Train Time':<12}")
    print("-" * 90)

    latex_rows = []

    for exp_id, runs in sorted(grouped.items()):
        seeds = [r["seed"] for r in runs]
        val_cers = [r["eval"].get("val/CER", 0.0) for r in runs if "val/CER" in r["eval"]]
        subs = [r["eval"].get("val/sub_rate", 0.0) for r in runs if "val/sub_rate" in r["eval"]]
        dels = [r["eval"].get("val/del_rate", 0.0) for r in runs if "val/del_rate" in r["eval"]]
        inss = [r["eval"].get("val/ins_rate", 0.0) for r in runs if "val/ins_rate" in r["eval"]]
        times = [r["hw"].get("training_time_minutes", 0.0) for r in runs if "training_time_minutes" in r["hw"]]

        n_runs = len(runs)
        cer_str = format_mean_std(val_cers, total_runs=n_runs) if val_cers else "--"
        sub_str = format_mean_std(subs, total_runs=n_runs) if subs else "--"
        del_str = format_mean_std(dels, total_runs=n_runs) if dels else "--"
        ins_str = format_mean_std(inss, total_runs=n_runs) if inss else "--"
        time_str = f"{np.mean(times):.1f} min" if times else "--"
        seeds_str = ",".join(str(s) for s in sorted(seeds))

        print(f"{exp_id:<22} | {seeds_str:<7} | {cer_str:<18} | {sub_str:<10} | {del_str:<10} | {ins_str:<10} | {time_str:<12}")

        if val_cers:
            latex_rows.append(
                f"{exp_id.replace('_', ' ')} & {format_mean_std(val_cers, total_runs=n_runs)} & {format_mean_std(subs, total_runs=n_runs)} & {format_mean_std(dels, total_runs=n_runs)} & {format_mean_std(inss, total_runs=n_runs)} & {time_str} \\\\"
            )

    print("-" * 90)
    print("\n--- NEURIPS 2024 LATEX TABLE SNIPPET ---")
    print("\\begin{table}[h]")
    print("\\centering")
    print("\\caption{Comparison of Neural Decoding Architectures and Channel Ablation Schemes on Subject \\#89335547.}")
    print("\\label{tab:main_results}")
    print("\\begin{tabular}{lcccccc}")
    print("\\toprule")
    print("Configuration & Val CER (\\%) & Sub (\\%) & Del (\\%) & Ins (\\%) & Train Time \\\\")
    print("\\midrule")
    for row in latex_rows:
        print(row)
    print("\\bottomrule")
    print("\\end{tabular}")
    print("\\end{table}\n")

def main():
    results_dir = PROJECT_ROOT / "results"
    records = load_metrics(results_dir)
    aggregate_and_print(records)

if __name__ == "__main__":
    main()
