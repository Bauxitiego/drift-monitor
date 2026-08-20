"""Train the initial model on the first 20% of the chronological stream, same split Gate 0
used, and save it where the serving layer expects to find it."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import joblib
from sklearn.linear_model import LogisticRegression

from data import FEATURES, chronological_split, load

OUT = Path(__file__).resolve().parent.parent / "checkpoints" / "current_model.joblib"


def main():
    df = load()
    train, _ = chronological_split(df, train_frac=0.2)
    model = LogisticRegression(max_iter=1000)
    model.fit(train[FEATURES], train["label"])
    OUT.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, OUT)
    print(f"trained on {len(train):,} rows, saved to {OUT}")


if __name__ == "__main__":
    main()
