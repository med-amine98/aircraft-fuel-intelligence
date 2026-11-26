"""Entraîne un modèle kg/h à partir des consommations ACARS réelles et ADS-B."""
from __future__ import annotations

import io
import json
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
import joblib

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data" / "eurocontrol_prc_2025"
MODEL_DIR = ROOT / "models"
MODEL_PATH = MODEL_DIR / "fuel_model.joblib"
NUMERIC = ["altitude_m", "groundspeed_ms", "vertical_rate_ms", "interval_minutes"]
CATEGORICAL = ["aircraft_type"]
FEATURES = CATEGORICAL + NUMERIC
TRAJECTORY_COLUMNS = ["timestamp", "typecode", "altitude", "groundspeed", "vertical_rate"]


def timestamp_ns(value) -> int:
    stamp = pd.Timestamp(value)
    if stamp.tzinfo is None:
        stamp = stamp.tz_localize("UTC")
    else:
        stamp = stamp.tz_convert("UTC")
    return stamp.value


def read_inputs():
    flightlist_path = DATA_DIR / "flightlist_train.parquet"
    fuel_path = DATA_DIR / "fuel_train.parquet"
    zip_path = DATA_DIR / "flights_train.zip"
    for path in (flightlist_path, fuel_path, zip_path):
        if not path.is_file():
            raise FileNotFoundError(f"Fichier absent : {path}. Lance d'abord `python download_dataset.py`.")
    flightlist = pd.read_parquet(flightlist_path)
    fuel = pd.read_parquet(fuel_path)
    if "aircraft_type" not in flightlist.columns:
        if "typecode" in flightlist.columns:
            flightlist = flightlist.rename(columns={"typecode": "aircraft_type"})
        else:
            flightlist["aircraft_type"] = "UNKNOWN"
    required_flight = {"flight_id", "aircraft_type"}
    required_fuel = {"flight_id", "start", "end", "fuel_kg"}
    if missing := required_flight - set(flightlist.columns):
        raise ValueError(f"Colonnes manquantes dans flightlist_train.parquet : {sorted(missing)}")
    if missing := required_fuel - set(fuel.columns):
        raise ValueError(f"Colonnes manquantes dans fuel_train.parquet : {sorted(missing)}")
    flightlist["flight_id"] = flightlist["flight_id"].astype(str)
    fuel["flight_id"] = fuel["flight_id"].astype(str)
    flightlist["aircraft_type"] = flightlist["aircraft_type"].fillna("UNKNOWN").astype(str).str.upper()
    return flightlist, fuel, zip_path


def build_training_rows(flightlist: pd.DataFrame, fuel: pd.DataFrame, zip_path: Path) -> pd.DataFrame:
    metadata = flightlist.set_index("flight_id")["aircraft_type"].to_dict()
    labels_by_flight = {key: group for key, group in fuel.groupby("flight_id", sort=False)}
    records = []
    skipped = 0
    with zipfile.ZipFile(zip_path) as archive:
        members = {Path(info.filename).stem: info.filename for info in archive.infolist() if info.filename.lower().endswith(".parquet")}
        relevant = [fid for fid in labels_by_flight if fid in members]
        print(f"Trajectoires à parcourir : {len(relevant)}")
        for number, flight_id in enumerate(relevant, start=1):
            try:
                raw = archive.read(members[flight_id])
                track = pd.read_parquet(io.BytesIO(raw), columns=TRAJECTORY_COLUMNS)
                if track.empty:
                    skipped += len(labels_by_flight[flight_id])
                    continue
                track = track.sort_values("timestamp").reset_index(drop=True)
                timestamps = pd.to_datetime(track["timestamp"], utc=True).astype("int64").to_numpy()
                aircraft_type = metadata.get(flight_id, "UNKNOWN")
                for interval in labels_by_flight[flight_id].itertuples(index=False):
                    start_ns, end_ns = timestamp_ns(interval.start), timestamp_ns(interval.end)
                    duration_min = (end_ns - start_ns) / 60_000_000_000
                    fuel_kg = float(interval.fuel_kg)
                    if duration_min <= 0 or fuel_kg <= 0:
                        skipped += 1
                        continue
                    left = int(np.searchsorted(timestamps, start_ns, side="left"))
                    right = int(np.searchsorted(timestamps, end_ns, side="right"))
                    segment = track.iloc[left:right]
                    if segment.empty:
                        skipped += 1
                        continue
                    type_values = segment["typecode"].dropna().astype(str)
                    row_type = (type_values.mode().iloc[0].upper() if not type_values.empty else aircraft_type)
                    values = {}
                    for source, target in (("altitude", "altitude_m"), ("groundspeed", "groundspeed_ms"), ("vertical_rate", "vertical_rate_ms")):
                        values[target] = float(pd.to_numeric(segment[source], errors="coerce").mean())
                    if not all(np.isfinite(value) for value in values.values()):
                        skipped += 1
                        continue
                    records.append({
                        "flight_id": flight_id,
                        "aircraft_type": row_type or "UNKNOWN",
                        **values,
                        "interval_minutes": float(duration_min),
                        # Cible dérivée des variations de fuel-on-board ACARS.
                        "fuel_flow_kg_h": fuel_kg / (duration_min / 60.0),
                    })
            except Exception as exc:
                skipped += len(labels_by_flight[flight_id])
                print(f"Vol ignoré {flight_id}: {exc}")
            if number % 250 == 0 or number == len(relevant):
                print(f"Parcours {number}/{len(relevant)} vols · exemples utilisables {len(records)} · ignorés {skipped}")
    frame = pd.DataFrame.from_records(records)
    if frame.empty:
        raise RuntimeError("Aucun intervalle exploitable; vérifie la structure des fichiers téléchargés.")
    frame = frame.replace([np.inf, -np.inf], np.nan).dropna(subset=FEATURES + ["fuel_flow_kg_h", "flight_id"])
    frame = frame[(frame["fuel_flow_kg_h"] > 0) & (frame["fuel_flow_kg_h"] < 30000)]
    return frame


def train(frame: pd.DataFrame) -> dict:
    x = frame[FEATURES].copy()
    x["aircraft_type"] = x["aircraft_type"].fillna("UNKNOWN").astype(str).str.upper()
    y = frame["fuel_flow_kg_h"].astype(float)
    groups = frame["flight_id"].astype(str)
    train_idx, test_idx = next(GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42).split(x, y, groups))
    transform = ColumnTransformer([
        ("aircraft", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL),
        ("numeric", "passthrough", NUMERIC),
    ])
    model = Pipeline([
        ("features", transform),
        ("regressor", HistGradientBoostingRegressor(max_iter=250, max_leaf_nodes=31, l2_regularization=2.0, early_stopping=True, random_state=42)),
    ])
    print(f"Entraînement sur {len(train_idx):,} intervalles, test indépendant par vol : {len(test_idx):,} intervalles…")
    model.fit(x.iloc[train_idx], y.iloc[train_idx])
    predicted = np.maximum(model.predict(x.iloc[test_idx]), 0)
    actual = y.iloc[test_idx].to_numpy()
    abs_error = np.abs(predicted - actual)
    positive = actual > 1.0
    metrics = {
        "test_intervals": int(len(test_idx)),
        "test_flights": int(groups.iloc[test_idx].nunique()),
        "mae_kg_h": round(float(mean_absolute_error(actual, predicted)), 2),
        "rmse_kg_h": round(float(np.sqrt(mean_squared_error(actual, predicted))), 2),
        "mape_percent": round(float(np.mean(abs_error[positive] / actual[positive]) * 100), 2) if positive.any() else None,
        "absolute_error_p90_kg_h": round(float(np.quantile(abs_error, 0.90)), 2),
        "split": "GroupShuffleSplit par flight_id; les intervalles d’un vol ne fuient pas entre train et test",
    }
    bundle = {
        "pipeline": model,
        "features": FEATURES,
        "target": "fuel_kg / durée intervalle converti en kg/h; fuel_kg est dérivé des rapports ACARS fuel-on-board",
        "dataset": "EUROCONTROL PRC 2025 / Zenodo 19184662, train",
        "metrics": metrics,
        "trained_at_utc": pd.Timestamp.now(tz="UTC").isoformat(),
        "rows_used": int(len(frame)),
        "aircraft_types": sorted(frame["aircraft_type"].astype(str).unique().tolist()),
    }
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, MODEL_PATH, compress=3)
    (MODEL_DIR / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\nModèle enregistré :", MODEL_PATH)
    print(json.dumps(metrics, ensure_ascii=False, indent=2))
    return bundle


def main() -> int:
    try:
        flightlist, fuel, zip_path = read_inputs()
        frame = build_training_rows(flightlist, fuel, zip_path)
        print(f"Intervalles valides : {len(frame):,}; avions/types : {frame['aircraft_type'].nunique()}")
        train(frame)
    except Exception as exc:
        print(f"Échec de l'entraînement : {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
