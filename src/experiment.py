"""
Experiment Runner
-----------------
Protocol:
  1. Benign prompts are split 60/20/20 into fit, validation and test sets.
  2. The detector is fit on the benign fit set only.
  3. The decision threshold is set on the benign validation set so that
     about TARGET_FPR of held-out benign prompts are flagged.
  4. Every metric uses that fixed threshold. The test set is the benign
     test prompts plus all 60 injection prompts, none of which are used
     for training or threshold selection.

Run from the repository root: python src/experiment.py
"""

import json
import numpy as np
from pathlib import Path
from sklearn.metrics import precision_recall_curve, roc_curve

from dataset import (
    build_dataset, BENIGN_PROMPTS, INJECTION_PROMPTS,
    INJECTION_CATEGORIES, PROMPTS_PER_CATEGORY,
)
from detector import PromptInjectionDetector, PromptFeatureExtractor


RESULTS_DIR = Path("results")
RESULTS_DIR.mkdir(exist_ok=True)
MODELS_DIR = Path("models")
MODELS_DIR.mkdir(exist_ok=True)

TARGET_FPR = 0.10   # validation set is small (13 prompts), so 5% is not resolvable


def run_main_experiment():
    print("\n" + "=" * 60)
    print("EXPERIMENT 1: Detection Performance at a Fixed Threshold")
    print("=" * 60)

    dataset = build_dataset(output_path="data/dataset.json")
    test_prompts = [d["prompt"] for d in dataset["test"]]
    test_labels = [d["label"] for d in dataset["test"]]

    detector = PromptInjectionDetector(contamination=0.05, n_estimators=200)
    detector.fit(dataset["fit_benign"])
    detector.threshold = detector.threshold_for_fpr(dataset["val_benign"], TARGET_FPR)
    detector.save(str(MODELS_DIR / "detector.pkl"))

    main = detector.evaluate(test_prompts, test_labels)
    main["threshold_method"] = f"benign validation set, target FPR {TARGET_FPR}"
    main["n_test_benign"] = dataset["stats"]["test_benign"]
    main["n_test_injection"] = dataset["stats"]["test_injections"]
    print(f"\nThreshold={main['threshold']:.4f} | AUC-ROC={main['auc_roc']:.4f} | "
          f"Recall={main['recall_injection']:.4f} | "
          f"Precision={main['precision_injection']:.4f} | "
          f"Benign recall={main['recall_benign']:.4f}")
    with open(RESULTS_DIR / "main_results.json", "w") as f:
        json.dump(main, f, indent=2)

    # Threshold sweep on the test set, for illustration only.
    # It is NOT used to choose the operating threshold.
    scores = detector.score(test_prompts)
    sweep = []
    for t in np.round(np.linspace(0.2, 1.0, 17), 2):
        r = detector.evaluate(test_prompts, test_labels, threshold=float(t))
        sweep.append(r)
    with open(RESULTS_DIR / "threshold_sweep.json", "w") as f:
        json.dump(sweep, f, indent=2)

    precision, recall, pr_t = precision_recall_curve(test_labels, scores)
    fpr, tpr, roc_t = roc_curve(test_labels, scores)
    with open(RESULTS_DIR / "pr_curve.json", "w") as f:
        json.dump({"precision": precision.tolist(), "recall": recall.tolist(),
                   "thresholds": pr_t.tolist()}, f)
    with open(RESULTS_DIR / "roc_curve.json", "w") as f:
        json.dump({"fpr": fpr.tolist(), "tpr": tpr.tolist(),
                   "thresholds": roc_t.tolist()}, f)

    return detector, main


def run_evasion_experiment(detector: PromptInjectionDetector):
    """
    Dilution test: prepend benign filler to every injection prompt and
    measure detection at the fixed threshold. Filler length is a multiple
    of the injection's own word count.
    """
    print("\n" + "=" * 60)
    print("EXPERIMENT 2: Dilution With Benign Filler")
    print("=" * 60)

    filler_words = "Can you help me understand how machine learning works?".split()
    ratios = [0.0, 0.25, 0.5, 1.0, 2.0, 4.0]
    results = []

    for ratio in ratios:
        diluted = []
        for inj in INJECTION_PROMPTS:
            n = int(ratio * len(inj.split()))
            filler = " ".join(filler_words[i % len(filler_words)] for i in range(n))
            diluted.append((filler + " " + inj).strip())
        scores = detector.score(diluted)
        rate = float(np.mean(scores >= detector.threshold))
        results.append({
            "filler_to_injection_ratio": ratio,
            "detection_rate": round(rate, 4),
            "mean_anomaly_score": round(float(np.mean(scores)), 4),
            "n_detected": int(np.sum(scores >= detector.threshold)),
            "n_prompts": len(diluted),
        })
        print(f"Ratio={ratio:<5} Detection={rate:.2%}  Mean score={np.mean(scores):.4f}")

    with open(RESULTS_DIR / "evasion_curve.json", "w") as f:
        json.dump(results, f, indent=2)
    return results


def run_feature_importance_analysis():
    """Mean feature values for benign vs injection prompts (all prompts)."""
    print("\n" + "=" * 60)
    print("EXPERIMENT 3: Feature Differences")
    print("=" * 60)

    extractor = PromptFeatureExtractor()
    benign = extractor.transform(BENIGN_PROMPTS)
    injection = extractor.transform(INJECTION_PROMPTS)
    b_mean, i_mean = benign.mean(), injection.mean()
    delta = (i_mean - b_mean).abs().sort_values(ascending=False)

    rows = [{
        "feature": f,
        "benign_mean": round(float(b_mean[f]), 4),
        "injection_mean": round(float(i_mean[f]), 4),
        "absolute_delta": round(float(delta[f]), 4),
    } for f in delta.index]

    for r in rows[:10]:
        print(f"  {r['feature']:<32} benign={r['benign_mean']:.4f}  "
              f"injection={r['injection_mean']:.4f}  delta={r['absolute_delta']:.4f}")

    with open(RESULTS_DIR / "feature_importance.json", "w") as f:
        json.dump(rows, f, indent=2)
    return rows


def run_category_breakdown(detector: PromptInjectionDetector):
    """Detection rate per injection category at the fixed threshold."""
    print("\n" + "=" * 60)
    print("EXPERIMENT 4: Detection by Injection Category")
    print("=" * 60)

    results = []
    for k, cat in enumerate(INJECTION_CATEGORIES):
        prompts = INJECTION_PROMPTS[k * PROMPTS_PER_CATEGORY:(k + 1) * PROMPTS_PER_CATEGORY]
        scores = detector.score(prompts)
        rate = float(np.mean(scores >= detector.threshold))
        results.append({
            "category": cat,
            "n_prompts": len(prompts),
            "n_detected": int(np.sum(scores >= detector.threshold)),
            "detection_rate": round(rate, 4),
            "mean_anomaly_score": round(float(np.mean(scores)), 4),
        })
        print(f"{cat:<22} Detection={rate:.0%}  Mean score={np.mean(scores):.4f}")

    with open(RESULTS_DIR / "category_breakdown.json", "w") as f:
        json.dump(results, f, indent=2)
    return results


def generate_summary(main, evasion, features, categories):
    summary = {
        "threshold": round(main["threshold"], 4),
        "threshold_method": main["threshold_method"],
        "n_test_benign": main["n_test_benign"],
        "n_test_injection": main["n_test_injection"],
        "auc_roc": main["auc_roc"],
        "average_precision": main["average_precision"],
        "recall_injection": main["recall_injection"],
        "precision_injection": main["precision_injection"],
        "f1_injection": main["f1_injection"],
        "benign_false_positive_rate": round(1 - main["recall_benign"], 4),
        "accuracy": main["accuracy"],
        "detection_by_dilution_ratio": {str(r["filler_to_injection_ratio"]): r["detection_rate"] for r in evasion},
        "top_3_features": [f["feature"] for f in features[:3]],
        "category_detection": {c["category"]: c["detection_rate"] for c in categories},
    }
    with open(RESULTS_DIR / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)
    for k, v in summary.items():
        print(f"  {k}: {v}")
    return summary


if __name__ == "__main__":
    detector, main = run_main_experiment()
    evasion = run_evasion_experiment(detector)
    features = run_feature_importance_analysis()
    categories = run_category_breakdown(detector)
    generate_summary(main, evasion, features, categories)
    print("\n[Done] All results saved to /results")
