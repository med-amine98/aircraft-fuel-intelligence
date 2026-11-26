"""Télécharge les fichiers d'entraînement du jeu EUROCONTROL/Zenodo (environ 3,3 Go)."""
from __future__ import annotations

import sys
from pathlib import Path

import httpx

RECORD = "https://zenodo.org/records/19184662/files/"
FILES = {
    "flightlist_train.parquet": RECORD + "flightlist_train.parquet?download=1",
    "fuel_train.parquet": RECORD + "fuel_train.parquet?download=1",
    "flights_train.zip": RECORD + "flights_train.zip?download=1",
}
OUTPUT = Path(__file__).resolve().parent / "data" / "eurocontrol_prc_2025"


def download(client: httpx.Client, name: str, url: str) -> None:
    target = OUTPUT / name
    if target.exists() and target.stat().st_size > 0:
        print(f"Déjà présent : {target.name} ({target.stat().st_size / 1e9:.2f} Go)")
        return
    partial = target.with_suffix(target.suffix + ".part")
    if partial.exists():
        partial.unlink()
    print(f"Téléchargement de {name}…")
    with client.stream("GET", url) as response:
        response.raise_for_status()
        total = int(response.headers.get("content-length", 0))
        received = 0
        with partial.open("wb") as handle:
            for chunk in response.iter_bytes(chunk_size=1024 * 1024):
                if not chunk:
                    continue
                handle.write(chunk)
                received += len(chunk)
                if total:
                    percent = received * 100 / total
                    print(f"\r{name}: {received / 1e9:.2f}/{total / 1e9:.2f} Go ({percent:.1f} %) ", end="", flush=True)
        print()
    partial.replace(target)
    print(f"Terminé : {target}")


def main() -> int:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    try:
        with httpx.Client(timeout=httpx.Timeout(120, connect=30), follow_redirects=True) as client:
            for filename, url in FILES.items():
                download(client, filename, url)
    except (httpx.HTTPError, OSError) as exc:
        print(f"Échec du téléchargement : {exc}", file=sys.stderr)
        print("Relance le script; les fichiers déjà téléchargés seront conservés.", file=sys.stderr)
        return 1
    print(f"\nDonnées d'entraînement disponibles dans : {OUTPUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
