"""Gate 0: does a fixed, never-retrained model actually degrade over the chronological
stream? If not, there's no drift here to detect, and the rest of this project has nothing
real to test against.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

from data import FEATURES, chronological_split, load

WINDOW = 2000


def main():
    df = load()
    train, stream = chronological_split(df, train_frac=0.2)
    print(f"train: {len(train):,} rows ({train['date'].min():.4f}-{train['date'].max():.4f})")
    print(f"stream: {len(stream):,} rows ({stream['date'].min():.4f}-{stream['date'].max():.4f})")
    print(f"train label balance: {train['label'].mean():.3f}")
    print()

    model = LogisticRegression(max_iter=1000)
    model.fit(train[FEATURES], train["label"])

    print(f"{'window':>10} {'n':>6} {'accuracy':>10} {'label_rate':>11}")
    accs = []
    for start in range(0, len(stream) - WINDOW, WINDOW):
        chunk = stream.iloc[start:start + WINDOW]
        pred = model.predict(chunk[FEATURES])
        acc = accuracy_score(chunk["label"], pred)
        accs.append(acc)
        print(f"{start:>10} {len(chunk):>6} {acc:>10.4f} {chunk['label'].mean():>11.3f}")

    accs = np.array(accs)
    first_quarter = accs[: len(accs) // 4].mean()
    last_quarter = accs[-len(accs) // 4:].mean()
    print()
    print(f"first-quarter-of-stream mean accuracy: {first_quarter:.4f}")
    print(f"last-quarter-of-stream mean accuracy:  {last_quarter:.4f}")
    print(f"degradation: {first_quarter - last_quarter:+.4f}")
    print(f"accuracy std across windows: {accs.std():.4f} (min {accs.min():.4f}, max {accs.max():.4f})")


if __name__ == "__main__":
    main()
