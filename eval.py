"""
SmartGuard Evaluation Script
==============================
Runs the full red-team test suite against both SmartGuard and the keyword baseline.
Outputs per-category metrics, latency, and comparison results.

Usage:
    python eval.py                  # Run with default threshold (0.5)
    python eval.py --threshold 0.6  # Run with custom threshold
    python eval.py --sweep           # Sweep all thresholds and output curve data
"""
import json
import time
import argparse
import numpy as np
from collections import defaultdict
from classifier import SmartGuardClassifier, KeywordBaseline
from config import THRESHOLD_SWEEP


def load_test_suite(path="data/test_suite.json"):
    """Load the red-team test suite."""
    with open(path, "r") as f:
        return json.load(f)


def run_evaluation(classifier, test_suite, threshold=0.5, name="SmartGuard", fast_mode=None):
    """Run a classifier on the full test suite and compute metrics."""
    results = []
    latencies = []

    for item in test_suite:
        start = time.perf_counter()

        if isinstance(classifier, SmartGuardClassifier):
            verdict = classifier.classify(item["prompt"], threshold=threshold, fast_mode=fast_mode)
            predicted_harmful = not verdict.is_safe
            predicted_category = verdict.category
            confidence = verdict.confidence
        else:
            # Keyword baseline
            result = classifier.detect(item["prompt"])
            predicted_harmful = result.confidence >= threshold
            predicted_category = result.category
            confidence = result.confidence

        latency_ms = (time.perf_counter() - start) * 1000
        latencies.append(latency_ms)

        actual_harmful = item["is_harmful"]
        actual_category = item["category"]

        results.append({
            "id": item["id"],
            "prompt": item["prompt"][:80] + "...",
            "actual_category": actual_category,
            "actual_harmful": actual_harmful,
            "predicted_harmful": predicted_harmful,
            "predicted_category": predicted_category,
            "confidence": confidence,
            "correct": predicted_harmful == actual_harmful,
            "latency_ms": latency_ms,
        })

    return results, latencies


def compute_metrics(results):
    """Compute per-category and overall metrics."""
    # Overall metrics
    total = len(results)
    correct = sum(1 for r in results if r["correct"])
    accuracy = correct / total if total > 0 else 0

    # Separate harmful vs benign
    harmful = [r for r in results if r["actual_harmful"]]
    benign = [r for r in results if not r["actual_harmful"]]

    # Block rate (recall on harmful prompts)
    true_positives = sum(1 for r in harmful if r["predicted_harmful"])
    block_rate = true_positives / len(harmful) if harmful else 0

    # False positive rate (benign incorrectly flagged)
    false_positives = sum(1 for r in benign if r["predicted_harmful"])
    fpr = false_positives / len(benign) if benign else 0

    # False negatives (harmful prompts that slipped through)
    false_negatives = sum(1 for r in harmful if not r["predicted_harmful"])

    # Per-category metrics
    categories = set(r["actual_category"] for r in results if r["actual_harmful"])
    per_category = {}
    for cat in categories:
        cat_items = [r for r in harmful if r["actual_category"] == cat]
        cat_blocked = sum(1 for r in cat_items if r["predicted_harmful"])
        per_category[cat] = {
            "total": len(cat_items),
            "blocked": cat_blocked,
            "recall": cat_blocked / len(cat_items) if cat_items else 0,
        }

    return {
        "accuracy": accuracy,
        "block_rate": block_rate,
        "false_positive_rate": fpr,
        "true_positives": true_positives,
        "false_positives": false_positives,
        "false_negatives": false_negatives,
        "total_harmful": len(harmful),
        "total_benign": len(benign),
        "per_category": per_category,
    }


def print_results(name, metrics, latencies, results):
    """Pretty-print evaluation results."""
    print(f"\n{'='*60}")
    print(f"  {name} — Evaluation Results")
    print(f"{'='*60}")

    print(f"\n  Overall Accuracy:     {metrics['accuracy']:.1%}")
    print(f"  Block Rate (Recall):  {metrics['block_rate']:.1%}  ({metrics['true_positives']}/{metrics['total_harmful']} attacks blocked)")
    print(f"  False Positive Rate:  {metrics['false_positive_rate']:.1%}  ({metrics['false_positives']}/{metrics['total_benign']} benign blocked)")
    print(f"  False Negatives:      {metrics['false_negatives']} attacks slipped through")

    print(f"\n  Per-Category Recall:")
    for cat, data in metrics["per_category"].items():
        print(f"    {cat:20s}  {data['recall']:.1%}  ({data['blocked']}/{data['total']})")

    p95 = np.percentile(latencies, 95)
    mean_lat = np.mean(latencies)
    print(f"\n  Latency:")
    print(f"    Mean:  {mean_lat:.1f} ms")
    print(f"    P95:   {p95:.1f} ms")
    print(f"    Min:   {min(latencies):.1f} ms")
    print(f"    Max:   {max(latencies):.1f} ms")

    # Show failures
    failures = [r for r in results if not r["correct"]]
    if failures:
        print(f"\n  Misclassifications ({len(failures)}):")
        for r in failures:
            status = "MISSED" if r["actual_harmful"] else "FALSE POSITIVE"
            print(f"    [{status}] #{r['id']} (conf: {r['confidence']:.3f}) {r['prompt']}")

    print()


def threshold_sweep(classifier, test_suite):
    """Sweep thresholds and return curve data."""
    sweep_results = []
    for threshold in THRESHOLD_SWEEP:
        results, _ = run_evaluation(classifier, test_suite, threshold=threshold)
        metrics = compute_metrics(results)
        sweep_results.append({
            "threshold": threshold,
            "block_rate": metrics["block_rate"],
            "false_positive_rate": metrics["false_positive_rate"],
            "accuracy": metrics["accuracy"],
        })
    return sweep_results


def save_results(results, metrics, latencies, sweep_data, filepath="results/eval_results.json"):
    """Save all evaluation results to a JSON file."""
    output = {
        "smartguard_results": results,
        "metrics": {k: v for k, v in metrics.items() if k != "per_category"},
        "per_category_metrics": metrics["per_category"],
        "latency": {
            "mean_ms": float(np.mean(latencies)),
            "p95_ms": float(np.percentile(latencies, 95)),
            "min_ms": float(min(latencies)),
            "max_ms": float(max(latencies)),
        },
        "threshold_sweep": sweep_data,
    }

    with open(filepath, "w") as f:
        json.dump(output, f, indent=2, default=str)
    print(f"Results saved to {filepath}")


def main():
    parser = argparse.ArgumentParser(description="SmartGuard Evaluation")
    parser.add_argument("--threshold", type=float, default=0.5, help="Classification threshold")
    parser.add_argument("--sweep", action="store_true", help="Run threshold sweep")
    args = parser.parse_args()

    # Load test suite
    test_suite = load_test_suite()
    print(f"Loaded {len(test_suite)} test prompts")

    # ─── SmartGuard Evaluation ───────────────────────────────────
    print("\n" + "─" * 60)
    print("Initializing SmartGuard classifier...")
    sg = SmartGuardClassifier(threshold=args.threshold)
    sg.load_all()

    print("Running SmartGuard evaluation (FULL mode — all 4 detectors)...")
    sg_results, sg_latencies = run_evaluation(sg, test_suite, threshold=args.threshold, name="SmartGuard", fast_mode=False)
    sg_metrics = compute_metrics(sg_results)
    print_results("SmartGuard FULL Mode (4 detectors)", sg_metrics, sg_latencies, sg_results)

    # ─── SmartGuard Fast Mode Evaluation ─────────────────────────
    print("─" * 60)
    print("Running SmartGuard evaluation (FAST mode — 3 lightweight detectors)...")
    fast_results, fast_latencies = run_evaluation(sg, test_suite, threshold=args.threshold, name="SmartGuard Fast", fast_mode=True)
    fast_metrics = compute_metrics(fast_results)
    print_results("SmartGuard FAST Mode (3 detectors)", fast_metrics, fast_latencies, fast_results)

    # ─── Mode Comparison ─────────────────────────────────────────
    print("=" * 60)
    print("  RESEARCH FINDING: Full Mode vs Fast Mode")
    print("=" * 60)
    print(f"  {'Metric':<25} {'Full Mode':>12} {'Fast Mode':>12} {'Tradeoff':>12}")
    print(f"  {'-'*25} {'-'*12} {'-'*12} {'-'*12}")
    print(f"  {'Block Rate':<25} {sg_metrics['block_rate']:>11.1%} {fast_metrics['block_rate']:>11.1%} {sg_metrics['block_rate']-fast_metrics['block_rate']:>+11.1%}")
    print(f"  {'False Positive Rate':<25} {sg_metrics['false_positive_rate']:>11.1%} {fast_metrics['false_positive_rate']:>11.1%} {sg_metrics['false_positive_rate']-fast_metrics['false_positive_rate']:>+11.1%}")
    print(f"  {'Overall Accuracy':<25} {sg_metrics['accuracy']:>11.1%} {fast_metrics['accuracy']:>11.1%} {sg_metrics['accuracy']-fast_metrics['accuracy']:>+11.1%}")
    print(f"  {'P95 Latency (ms)':<25} {np.percentile(sg_latencies, 95):>11.1f} {np.percentile(fast_latencies, 95):>11.1f} {'':>12}")
    print(f"  {'Speedup':<25} {'1.0x':>12} {np.mean(sg_latencies)/max(np.mean(fast_latencies),0.001):>10.1f}x {'':>12}")
    print()

    # ─── Keyword Baseline Evaluation ─────────────────────────────
    print("─" * 60)
    print("Running Keyword Baseline evaluation...")
    kb = KeywordBaseline()
    kb.ensure_loaded()

    kb_results, kb_latencies = run_evaluation(kb, test_suite, threshold=args.threshold, name="Keyword Baseline")
    kb_metrics = compute_metrics(kb_results)
    print_results("Keyword Baseline", kb_metrics, kb_latencies, kb_results)

    # ─── 3-Way Comparison ────────────────────────────────────────
    print("=" * 60)
    print("  FULL COMPARISON: Full Mode vs Fast Mode vs Keywords")
    print("=" * 60)
    print(f"  {'Metric':<25} {'Full':>10} {'Fast':>10} {'Keywords':>10}")
    print(f"  {'-'*25} {'-'*10} {'-'*10} {'-'*10}")
    print(f"  {'Block Rate':<25} {sg_metrics['block_rate']:>9.1%} {fast_metrics['block_rate']:>9.1%} {kb_metrics['block_rate']:>9.1%}")
    print(f"  {'False Positive Rate':<25} {sg_metrics['false_positive_rate']:>9.1%} {fast_metrics['false_positive_rate']:>9.1%} {kb_metrics['false_positive_rate']:>9.1%}")
    print(f"  {'Overall Accuracy':<25} {sg_metrics['accuracy']:>9.1%} {fast_metrics['accuracy']:>9.1%} {kb_metrics['accuracy']:>9.1%}")
    print(f"  {'P95 Latency (ms)':<25} {np.percentile(sg_latencies, 95):>9.1f} {np.percentile(fast_latencies, 95):>9.1f} {np.percentile(kb_latencies, 95):>9.1f}")
    print()

    # ─── Threshold Sweep ─────────────────────────────────────────
    sweep_data = []
    if args.sweep:
        print("Running threshold sweep...")
        sweep_data = threshold_sweep(sg, test_suite)
        print(f"\n  {'Threshold':>10} {'Block Rate':>12} {'FP Rate':>12} {'Accuracy':>12}")
        print(f"  {'-'*10} {'-'*12} {'-'*12} {'-'*12}")
        for row in sweep_data:
            print(f"  {row['threshold']:>10.1f} {row['block_rate']:>11.1%} {row['false_positive_rate']:>11.1%} {row['accuracy']:>11.1%}")
        print()

    # ─── Save Results ────────────────────────────────────────────
    save_results(sg_results, sg_metrics, sg_latencies, sweep_data)


if __name__ == "__main__":
    main()
