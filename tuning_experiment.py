"""Measure how contamination and n_estimators change results (uses known injected anomalies).

    python scripts/tuning_experiment.py
"""
import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.metrics import precision_recall_fscore_support, roc_auc_score

from make_examples import make_blobs, make_transactions

SEEDS = range(10)


def numeric(frame):
    return frame.select_dtypes("number")


def contamination_sweep(name, frame, truth, true_rate):
    print(f"\n{name}: true anomaly rate {true_rate:.1%}  (contamination sweep, 100 trees)")
    print("| contamination | flagged | precision | recall | F1 |\n|---|---|---|---|---|")
    X = numeric(frame)
    for c in (0.01, 0.02, true_rate, 0.10, 0.20):
        pred = IsolationForest(n_estimators=100, contamination=c, random_state=42).fit_predict(X) == -1
        p, r, f, _ = precision_recall_fscore_support(truth, pred, average="binary", zero_division=0)
        mark = " (= true rate)" if c == true_rate else ""
        print(f"| {c:.0%}{mark} | {pred.sum()} | {p:.2f} | {r:.2f} | {f:.2f} |")


def trees_sweep(name, frame, truth, top_k):
    print(f"\n{name}: effect of n_estimators over {len(SEEDS)} random seeds")
    print(f"| trees | ROC-AUC mean ± std | top-{top_k} overlap between seeds |\n|---|---|---|")
    X = numeric(frame)
    for n in (5, 10, 25, 50, 100, 300):
        scores = [-IsolationForest(n_estimators=n, random_state=s).fit(X).score_samples(X) for s in SEEDS]
        aucs = [roc_auc_score(truth, sc) for sc in scores]
        tops = [set(np.argsort(-sc)[:top_k]) for sc in scores]
        overlaps = [len(tops[i] & tops[j]) / top_k for i in range(len(tops)) for j in range(i)]
        print(f"| {n} | {np.mean(aucs):.3f} ± {np.std(aucs):.3f} | {np.mean(overlaps):.2f} |")


if __name__ == "__main__":
    blobs, blobs_truth = make_blobs()
    txns, txn_truth = make_transactions()
    contamination_sweep("Clusters + outliers", blobs, blobs_truth, 0.04)
    contamination_sweep("Card transactions", txns, txn_truth, 0.03)
    trees_sweep("Clusters + outliers", blobs, blobs_truth, top_k=20)
