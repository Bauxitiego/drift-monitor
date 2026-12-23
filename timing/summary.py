"""Summary tables of the timing experiment, from timing/results/."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

import detectors
import streams
from run import RESULTS


def load() -> pd.DataFrame:
    out = []
    for path in sorted(RESULTS.glob("*.json")):
        if path.stem not in streams.REAL + streams.SYNTHETIC:
            continue
        for s in json.loads(path.read_text()):
            for d in s["detectors"]:
                out.append({**{c: s[c] for c in ("stream", "source", "model", "window", "seed", "blocks")},
                            **s["baselines"], **{c: v for c, v in d.items() if c != "times"}})
    d = pd.DataFrame(out)
    d["default"] = [detectors.PARAMETERS[n][0] == v for n, v in zip(d["detector"], d["value"])]
    d["included"] = (d["k"] >= 3) & (d["k"] <= d["k_max"] / 2)
    return d


def holm(p: pd.Series) -> pd.Series:
    order = p.sort_values().index
    adjusted = (p[order] * np.arange(len(p), 0, -1)).cummax().clip(upper=1)
    return adjusted.reindex(p.index)


def main_settings(d: pd.DataFrame) -> pd.DataFrame:
    m = d[d["default"] & (d["window"] == 1_000) & (d["seed"] == 0) & d["wait"].isin([0, 1_000])].copy()
    m["p_holm"] = m.groupby(["stream", "model", "wait"])["p_random"].transform(lambda p: holm(p.fillna(1.0)))
    m["evidence"] = (m["p_holm"] < 0.05) & (m["p_shifted"] < 0.05)
    m["type"] = np.where(m["detector"].isin(["KS", "PSI"]), "inputs", "error")
    return m


def main() -> None:
    pd.set_option("display.width", 200, "display.max_rows", 500, "display.max_columns", 30)
    d = load()
    m = main_settings(d)
    real = m[m["stream"].isin(streams.REAL)]
    used = real[real["included"]]
    print("Settings:", real.groupby("wait").size().to_dict(), " included:", used.groupby("wait").size().to_dict())
    print("\nBy wait")
    print(used.groupby("wait").agg(settings=("k", "size"), score=("timing_score", "median"),
                                   above_random=("timing_score", lambda s: (s > 0).mean()),
                                   evidence=("p_holm", lambda p: (p < 0.05).sum()),
                                   better_than_fixed=("accuracy", lambda a: (a > used.loc[a.index, "fixed_mean"]).mean()),
                                   fixed_score=("fixed_score", "median")).round(3))
    print("\nMedian timing score by source")
    print(used.pivot_table(index="source", columns="wait", values="timing_score", aggfunc=["median", "size"]).round(2))
    print("\nMedian timing score by stream")
    print(used.pivot_table(index=["stream", "model"], columns="wait", values="timing_score", aggfunc=["median", "size"]).round(2))
    print("\nMedian timing score by detector")
    print(used.pivot_table(index="detector", columns="wait", values="timing_score", aggfunc=["median", "size"]).round(2))
    print("\nBaselines")
    print(real.groupby(["stream", "model"])[["never", "every_block", "last_label", "majority"]].first().round(4))
    print("\nAll the main settings")
    cols = ["stream", "model", "detector", "wait", "k", "accuracy", "random_mean", "random_low", "random_high",
            "fixed_mean", "best", "timing_score", "p_random", "p_holm", "p_shifted"]
    print(real[cols].sort_values(["stream", "model", "wait", "detector"]).round(4).to_string(index=False))


if __name__ == "__main__":
    main()
