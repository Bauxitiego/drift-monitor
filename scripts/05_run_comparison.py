"""The real result: static vs. periodic vs. drift-triggered, run over the identical
chronological stream with identical chunk boundaries, so the comparison is direct rather
than three separately-run experiments that happen to be compared afterward.
"""
import copy
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import pandas as pd
from sklearn.linear_model import LogisticRegression

from data import FEATURES, chronological_split, load
from pipeline import Pipeline

CHUNK_SIZE = 500


def main():
    df = load()
    train, stream = chronological_split(df, train_frac=0.2)
    initial_model = LogisticRegression(max_iter=1000).fit(train[FEATURES], train["label"])

    pipelines = {
        "static": Pipeline(policy="static", initial_model=initial_model, train_baseline=train),
        "periodic": Pipeline(policy="periodic", initial_model=initial_model, train_baseline=train),
        "drift_triggered": Pipeline(policy="drift_triggered", initial_model=initial_model,
                                     train_baseline=train),
    }
    # Independent model copies - sharing the same fitted object across pipelines would let
    # one pipeline's retrain silently mutate what another pipeline thinks its "current
    # model" is.
    for p in pipelines.values():
        p.model = copy.deepcopy(initial_model)

    seen_so_far = train.copy()

    n_chunks = len(stream) // CHUNK_SIZE
    print(f"stream: {len(stream):,} rows, {n_chunks} chunks of {CHUNK_SIZE}")
    print()

    for i in range(n_chunks):
        chunk = stream.iloc[i * CHUNK_SIZE:(i + 1) * CHUNK_SIZE]
        for name, p in pipelines.items():
            correct = p.score_chunk(chunk)
            p.observe_and_maybe_retrain(i, chunk, correct, seen_so_far)
        seen_so_far = pd.concat([seen_so_far, chunk], ignore_index=True)

        if (i + 1) % 10 == 0:
            accs = {name: p.overall_accuracy for name, p in pipelines.items()}
            print(f"chunk {i+1}/{n_chunks}  " +
                  "  ".join(f"{name}={acc:.4f}" for name, acc in accs.items()))

    print()
    print("=== final result ===")
    for name, p in pipelines.items():
        n_retrains = len(p.retrain_log)
        n_promoted = sum(r.promoted for r in p.retrain_log)
        print(f"{name:<18} overall_accuracy={p.overall_accuracy:.4f}  "
              f"retrain_attempts={n_retrains}  promoted={n_promoted}  "
              f"rejected={n_retrains - n_promoted}")

    results = {
        name: {
            "overall_accuracy": p.overall_accuracy,
            "chunk_accuracies": p.chunk_accuracies,
            "retrain_attempts": len(p.retrain_log),
            "promoted": sum(r.promoted for r in p.retrain_log),
            "retrain_log": [vars(r) for r in p.retrain_log],
        }
        for name, p in pipelines.items()
    }
    out_path = Path(__file__).resolve().parent.parent / "notes" / "results.json"
    import json
    out_path.write_text(json.dumps(results, indent=2))
    print(f"\nwrote {out_path}")


if __name__ == "__main__":
    main()
