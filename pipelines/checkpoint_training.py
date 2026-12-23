"""Train a Bosch candidate using only measurements available at its checkpoint."""

import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

from experiments.top_two.l3_mid.prepare import ARRIVAL, SCHEMA, station
from experiments.top_two.l3_mid.train import MODELS, scores_of, top_rate_threshold
from pipelines.dags.bosch_training_targets import MODEL_NAMES, TRAINING_TARGETS

CHUNK_ROWS = 8192
SPLITS = ("Train", "Validation", "Test")


def feature_columns(checkpoint: str) -> list[str]:
    columns = json.loads(SCHEMA.read_text(encoding="utf-8"))["columns"]
    if checkpoint == "l3_entry":
        columns = [name for name in columns if name.startswith(("L0_", "L1_", "L2_"))]
    if len(columns) != TRAINING_TARGETS[checkpoint][2]:
        raise ValueError(f"Unexpected feature schema for {checkpoint}.")
    return columns


def read_dates(path: Path, checkpoint: str, columns: list[str]):
    groups = {}
    for name in pd.read_csv(path, nrows=0).columns.drop("Id"):
        groups.setdefault(station(name), []).append(name)
    arrival = [name for name in groups if name.startswith("L3_")] if checkpoint == "l3_entry" else [
        name for name in ARRIVAL if name in groups
    ]
    stations = list(dict.fromkeys(station(name) for name in columns))
    if not arrival or set(stations) - groups.keys():
        raise ValueError(f"The date CSV lacks checkpoint or measurement station columns for {checkpoint}.")
    date_columns = [name for names in groups.values() for name in names]
    feature_stations = np.array([stations.index(station(name)) for name in columns])
    ids, cutoffs, station_ends = [], [], []
    for chunk in pd.read_csv(path, usecols=["Id", *date_columns], chunksize=CHUNK_ROWS,
                             dtype={"Id": "int64", **dict.fromkeys(date_columns, "float64")}):
        ids.append(chunk["Id"].to_numpy())
        # A station's first observation defines arrival; its last observation gates every feature.
        cutoffs.append(np.nanmin(chunk[[col for name in arrival for col in groups[name]]].to_numpy(),
                                axis=1, initial=np.inf))
        station_ends.append(np.column_stack([
            np.nanmax(chunk[groups[name]].to_numpy(), axis=1, initial=-np.inf) for name in stations
        ]))
    if not ids:
        raise ValueError("The date CSV contains no rows.")
    return np.concatenate(ids), np.concatenate(cutoffs), np.concatenate(station_ends), feature_stations


def prepare_matrix(numeric: Path, dates: Path, checkpoint: str, columns: list[str], work: Path):
    date_ids, cutoff, ends, feature_stations = read_dates(dates, checkpoint, columns)
    by_id = np.argsort(date_ids)
    sorted_ids = date_ids[by_id]
    if np.any(sorted_ids[1:] == sorted_ids[:-1]):
        raise ValueError("Duplicate Id in date CSV.")
    reached = np.flatnonzero(np.isfinite(cutoff))
    order = reached[np.lexsort((date_ids[reached], cutoff[reached]))]
    count = len(order)
    bounds = (0, count * 3 // 5, count * 4 // 5, count)
    if any(start == stop for start, stop in zip(bounds, bounds[1:])):
        raise ValueError(f"{checkpoint} requires enough parts to populate all three time splits.")

    position = np.full(len(date_ids), -1, dtype=np.int64)
    position[order] = np.arange(count)
    seen = np.zeros(len(date_ids), dtype=bool)
    matrix = np.lib.format.open_memmap(work / "numeric.npy", mode="w+", dtype=np.float32,
                                       shape=(count, len(columns)))
    labels = np.empty(count, dtype=np.uint8)
    masked = 0
    for chunk in pd.read_csv(numeric, usecols=["Id", *columns, "Response"], chunksize=CHUNK_ROWS,
                             dtype={"Id": "int64", "Response": "int64", **dict.fromkeys(columns, "float32")}):
        ids = chunk["Id"].to_numpy()
        found = np.searchsorted(sorted_ids, ids)
        if np.any(found == len(sorted_ids)) or np.any(sorted_ids[found] != ids):
            raise ValueError("Numeric and date CSV Ids do not match.")
        if len(np.unique(found)) != len(found) or seen[found].any():
            raise ValueError("Duplicate Id in numeric CSV.")
        seen[found] = True
        response = chunk["Response"].to_numpy()
        if not np.isin(response, (0, 1)).all():
            raise ValueError("Response must contain binary labels.")
        date_rows = by_id[found]
        selected = position[date_rows] >= 0
        date_rows = date_rows[selected]
        values = chunk[columns].to_numpy(dtype=np.float32)[selected]
        close = ends[date_rows][:, feature_stations]
        blocked = ~np.isfinite(close) | (close >= cutoff[date_rows, None])
        masked += int(np.count_nonzero(np.isfinite(values) & blocked))
        values[blocked | ~np.isfinite(values)] = np.nan
        matrix[position[date_rows]] = values
        labels[position[date_rows]] = response[selected]
    if not seen.all():
        raise ValueError("Numeric CSV is missing Ids from the date CSV.")
    if len(np.unique(labels[:bounds[1]])) != 2:
        raise ValueError(f"{checkpoint} requires both Response classes in Train.")
    matrix.flush()

    splits = {}
    for name, start, stop in zip(SPLITS, bounds, bounds[1:]):
        rows = order[start:stop]
        splits[name] = {
            "start": start, "stop": stop, "count": stop - start, "positive": int(labels[start:stop].sum()),
            "first": float(cutoff[rows[0]]), "last": float(cutoff[rows[-1]]),
            "ids_sha256": hashlib.sha256(date_ids[rows].astype("<i8").tobytes()).hexdigest(),
        }
    return matrix, labels, {
        "checkpoint": checkpoint, "input_rows": len(date_ids), "valid_time_rows": count,
        "feature_count": len(columns), "masked_values": masked, "splits": splits,
    }


def evaluation(labels: np.ndarray, scores: np.ndarray, threshold: float) -> dict:
    flags = scores >= threshold
    positive = labels == 1
    tp = int(np.count_nonzero(flags & positive))
    fp = int(np.count_nonzero(flags & ~positive))
    fn = int(positive.sum()) - tp
    tn = len(labels) - tp - fp - fn
    denominator = 2 * tp + fp + fn
    return {
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "f1": 2 * tp / denominator if denominator else None,
        "recall": tp / (tp + fn) if tp + fn else None,
        "threshold": threshold,
    }


def train(numeric: Path, dates: Path, checkpoint: str, requested: str, output: Path) -> None:
    columns = feature_columns(checkpoint)
    output.mkdir(parents=True, exist_ok=False)
    with TemporaryDirectory(dir=output, prefix="working-") as work:
        matrix, labels, split = prepare_matrix(numeric, dates, checkpoint, columns, Path(work))
        partitions = {name: slice(part["start"], part["stop"]) for name, part in split["splits"].items()}
        x_train = matrix[partitions["Train"]]
        observed = np.flatnonzero(np.isfinite(x_train).any(axis=0))
        if not observed.size:
            raise ValueError(f"{checkpoint} has no measurements available in Train.")
        metrics = {}
        for name in MODEL_NAMES if requested == "both" else (requested,):
            estimator, params = MODELS[name]
            model = Pipeline([
                ("observed_columns", ColumnTransformer([("keep", "passthrough", observed)], remainder="drop")),
                ("model", estimator(**params)),
            ]).fit(x_train, labels[partitions["Train"]])
            joblib.dump(model, output / f"{name}_retrained.joblib")
            validation = partitions["Validation"]
            val_scores = np.round(scores_of(model, matrix[validation]), 6)
            threshold = top_rate_threshold(val_scores)
            test = partitions["Test"]
            metrics[name] = {
                "Validation": evaluation(labels[validation], val_scores, threshold),
                "Test": evaluation(labels[test], np.round(scores_of(model, matrix[test]), 6), threshold),
            }
            print(f"{checkpoint} {name}: recheck_threshold={threshold:.6f}", flush=True)
        del x_train, matrix

    for name, data in (
        ("feature_columns.json", {"columns": columns}),
        ("split.json", split),
        ("metrics.json", metrics),
    ):
        (output / name).write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--numeric", type=Path, required=True)
    parser.add_argument("--dates", type=Path, required=True)
    parser.add_argument("--checkpoint", choices=TRAINING_TARGETS, required=True)
    parser.add_argument("--model", choices=(*MODEL_NAMES, "both"), required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    train(args.numeric, args.dates, args.checkpoint, args.model, args.output_dir)
