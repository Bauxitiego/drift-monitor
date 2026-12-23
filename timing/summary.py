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


def table(groups) -> pd.DataFrame:
    return groups.agg(settings=("k", "size"), retrainings=("k", "median"), score=("timing_score", "median"),
                      evidence=("evidence", "sum"), above_fixed=("above_fixed", "mean"),
                      fixed_score=("fixed_score", "median"), random_width=("random_width", "median")).round(2)


def waiting(real: pd.DataFrame) -> pd.DataFrame:
    """The same settings with and without the wait, when both are included."""
    keys = ["place", "type", "stream", "model", "detector"]
    a, b = (real[real["included"] & (real["wait"] == w)].set_index(keys) for w in (0, 1_000))
    j = a.join(b, lsuffix="_0", rsuffix="_1", how="inner")
    j["gain"] = j["accuracy_1"] - j["accuracy_0"]
    j["score_up"] = j["timing_score_1"] > j["timing_score_0"]
    j["accuracy_up"] = j["gain"] > 0
    return j.groupby(level=["place", "type"]).agg(
        settings=("gain", "size"), score_alarm=("timing_score_0", "median"),
        score_wait=("timing_score_1", "median"), score_up=("score_up", "mean"),
        accuracy_up=("accuracy_up", "mean"), accuracy_gain=("gain", "median")).round(3)


def main() -> None:
    pd.set_option("display.width", 200, "display.max_rows", 500, "display.max_columns", 30)
    d = load()
    m = main_settings(d)
    real = m[m["stream"].isin(streams.REAL)].copy()
    real["above_fixed"] = real["accuracy"] > real["fixed_mean"]
    real["place"] = np.where(real["source"] == "insects", "insects", "other sources")
    used = real[real["included"]]
    print("Settings by wait:", real.groupby("wait").size().to_dict(),
          " included:", used.groupby("wait").size().to_dict())
    print("\nBy type of detector\n", table(used.groupby(["type", "wait"])))
    print("\nInsects and other sources\n", table(used.groupby(["place", "type", "wait"])))
    print("\nBy stream\n", table(used.groupby(["stream", "type", "wait"])))
    print("\nThe same settings with and without the wait\n", waiting(real))
    print("\nBaselines and highest accuracy of a detector")
    base = real.groupby(["stream", "model"])[["never", "every_block", "last_label", "majority"]].first()
    print(base.join(real.groupby(["stream", "model"])["accuracy"].max().rename("best_detector")).round(4))

    other = d[d["included"] & d["stream"].isin(streams.REAL)].copy()
    other["place"] = np.where(other["source"] == "insects", "insects", "other sources")
    other["type"] = np.where(other["detector"].isin(["KS", "PSI"]), "inputs", "error")
    show = dict(values="timing_score", columns="wait", aggfunc=["median", "size"])
    print("\nOther windows, with a wait equal to the window\n", other[
        other["default"] & (other["seed"] == 0) & other["wait"].isin([0]) |
        other["default"] & (other["seed"] == 0) & (other["wait"] == other["window"])
    ].pivot_table(index=["window", "place", "type"], **show).round(2))
    print("\nSeeds of the random forest\n", other[
        other["default"] & (other["window"] == 1_000) & (other["model"] == "forest") & other["wait"].isin([0, 1_000])
    ].pivot_table(index=["seed", "type"], **show).round(2))
    print("\nParameters of the detectors\n", other[
        (other["window"] == 1_000) & (other["seed"] == 0) & other["wait"].isin([0, 1_000])
    ].pivot_table(index=["place", "detector", "value"], **show).round(2).to_string())

    cols = ["stream", "model", "detector", "wait", "k", "k_max", "included", "accuracy", "random_mean",
            "random_low", "random_high", "fixed_mean", "best", "timing_score", "p_random", "p_holm", "p_shifted"]
    out = RESULTS / "main_settings.csv"
    real[cols].sort_values(["stream", "model", "wait", "detector"]).round(5).to_csv(out, index=False)
    print(f"\nAll the main settings: {out.name}")


if __name__ == "__main__":
    main()
