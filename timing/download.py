"""Download the streams to data/timing/. The data is not included in this repository."""
from __future__ import annotations

import io
import sys
import zipfile
from pathlib import Path

import requests
from river.datasets import Insects

DRIFT_DATASETS = "https://raw.githubusercontent.com/vlosing/driftDatasets/master/realWorld"
FILES = {
    "electricity.csv": "https://maxhalford.github.io/files/datasets/electricity.zip",
    "airlines.arff": "https://api.openml.org/data/v1/download/66526/airlines.arff",
    "rialto.data": f"{DRIFT_DATASETS}/rialto/rialto.data",
    "rialto.labels": f"{DRIFT_DATASETS}/rialto/rialto.labels",
    "NEweather_data.csv": f"{DRIFT_DATASETS}/weather/NEweather_data.csv",
    "NEweather_class.csv": f"{DRIFT_DATASETS}/weather/NEweather_class.csv",
}
INSECTS = {
    "abrupt.csv": "abrupt_balanced",
    "gradual.csv": "gradual_balanced",
    "incremental.csv": "incremental_balanced",
    "incremental_abrupt.csv": "incremental_abrupt_balanced",
    "reoccurring.csv": "incremental_reoccurring_balanced",
}


def main(folder: Path) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    urls = FILES | {f: Insects.variant_configs[v]["url"] for f, v in INSECTS.items()}
    for name, url in urls.items():
        path = folder / name
        if path.exists():
            continue
        answer = requests.get(url, timeout=300)
        answer.raise_for_status()
        content = answer.content
        if url.endswith(".zip"):
            with zipfile.ZipFile(io.BytesIO(content)) as z:
                content = z.read(name)
        path.write_bytes(content)
        print(f"{name:24} {len(content):>12,} bytes")


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent.parent / "data" / "timing")
