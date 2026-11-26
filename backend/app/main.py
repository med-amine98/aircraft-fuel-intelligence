from __future__ import annotations

import asyncio
import csv
import os
import time
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from typing import Any

import httpx
import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

app = FastAPI(title="Aircraft Fuel Intelligence API", version="0.5.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=os.getenv("CORS_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173").split(","),
    allow_credentials=True, allow_methods=["*"], allow_headers=["*"],
)
OPENSKY_URL = "https://opensky-network.org/api/states/all"
# Anonyme: documentation OpenSky = 400 crédits/jour; les appels mondiaux coûtent 4 crédits.
CACHE_SECONDS = int(os.getenv("CACHE_SECONDS", "900"))
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "").strip()
GROQ_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-20b")
GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"
MODEL_PATH = Path(os.getenv("MODEL_PATH", "models/fuel_model.joblib"))
AIRCRAFT_TYPES_CSV = Path(os.getenv("AIRCRAFT_TYPES_CSV", "data/aircraft_types.csv"))
CACHE: dict[str, Any] = {"time": 0.0, "source_time": None, "states": []}
CACHE_LOCK = asyncio.Lock()

class Flight(BaseModel):
    icao24: str
    callsign: str | None = None
    origin_country: str
    aircraft_type: str | None = None
    longitude: float
    latitude: float
    altitude_m: float
    velocity_ms: float
    heading_deg: float | None = None
    vertical_rate_ms: float | None = None
    on_ground: bool
    fuel_flow_kg_h: float
    co2_kg_h: float
    estimated_total_fuel_kg: float
    phase: str
    last_contact: int | None = None

class PredictionRequest(BaseModel):
    icao24: str
    horizon_minutes: int = Field(default=60, ge=5, le=240)
    aircraft_type: str | None = Field(default=None, max_length=12)


def estimate_fuel_flow(altitude_m: float, velocity_ms: float, vertical_rate: float) -> float:
    """Fallback démonstratif seulement, en attendant un modèle ACARS entraîné."""
    speed_kmh = max(velocity_ms * 3.6, 0.0)
    if altitude_m < 1500:
        base = 900.0
    elif vertical_rate > 1.5:
        base = 2600.0
    elif vertical_rate < -1.5:
        base = 1500.0
    else:
        base = 2200.0
    return round(base * min(max(speed_kmh / 800.0, 0.5), 1.35) * (1.0 + min(max(altitude_m, 0.0) / 100_000.0, 0.15)), 1)


def phase_for(altitude: float, vertical: float, ground: bool) -> str:
    if ground: return "Au sol"
    if altitude < 1500: return "Montée / approche"
    if vertical > 1.5: return "Montée"
    if vertical < -1.5: return "Descente"
    return "Croisière"


@lru_cache(maxsize=1)
def _load_model(path_string: str, modified: float):
    path = Path(path_string)
    if not path.is_file():
        return None
    try:
        return joblib.load(path)
    except Exception:
        return None


def get_model_bundle():
    try:
        modified = MODEL_PATH.stat().st_mtime
    except OSError:
        modified = 0.0
    return _load_model(str(MODEL_PATH), modified)


@lru_cache(maxsize=8)
def _read_type_map(path_string: str, modified: float) -> dict[str, str]:
    path = Path(path_string)
    if not path.is_file():
        return {}
    output: dict[str, str] = {}
    try:
        with path.open("r", newline="", encoding="utf-8-sig") as handle:
            for row in csv.DictReader(handle):
                icao = (row.get("icao24") or "").strip().lower()
                typecode = (row.get("typecode") or "").strip().upper()
                if icao and typecode:
                    output[icao] = typecode
    except OSError:
        return {}
    return output


def aircraft_type_for(icao24: str) -> str | None:
    try:
        modified = AIRCRAFT_TYPES_CSV.stat().st_mtime
    except OSError:
        modified = 0.0
    return _read_type_map(str(AIRCRAFT_TYPES_CSV), modified).get(icao24.lower())


def fuel_flow_for(aircraft_type: str | None, altitude_m: float, velocity_ms: float, vertical_rate_ms: float) -> float:
    """Utilise le modèle entraîné quand il est installé, sinon le fallback explicitement indicatif."""
    bundle = get_model_bundle()
    if bundle:
        try:
            features = pd.DataFrame([{
                "aircraft_type": (aircraft_type or "UNKNOWN").upper(),
                "altitude_m": altitude_m,
                "groundspeed_ms": velocity_ms,
                "vertical_rate_ms": vertical_rate_ms,
                # Débit normalisé sur l’intervalle ACARS; 60 min sert de référence fixe à l’inférence.
                "interval_minutes": 60.0,
            }])
            return max(0.0, float(bundle["pipeline"].predict(features)[0]))
        except Exception:
            pass
    return estimate_fuel_flow(altitude_m, velocity_ms, vertical_rate_ms)


async def get_states() -> list[list[Any]]:
    async with CACHE_LOCK:
        now = time.time()
        if now - CACHE["time"] < CACHE_SECONDS:
            return CACHE["states"]
        try:
            async with httpx.AsyncClient(timeout=httpx.Timeout(30, connect=10)) as client:
                response = await client.get(OPENSKY_URL, headers={"User-Agent": "AircraftFuelIntelligence/0.5"})
        except httpx.RequestError as exc:
            raise HTTPException(502, f"Impossible de joindre OpenSky : {exc}") from exc
        if response.status_code == 429:
            retry = response.headers.get("X-Rate-Limit-Retry-After-Seconds", "")
            detail = "Quota anonyme OpenSky atteint. Le service réessaiera après le renouvellement indiqué."
            if retry: detail += f" Délai conseillé : {retry} secondes."
            raise HTTPException(503, detail)
        if response.status_code >= 400:
            raise HTTPException(502, f"OpenSky a répondu avec le statut {response.status_code}.")
        try:
            payload = response.json()
            states = payload.get("states") or []
        except ValueError as exc:
            raise HTTPException(502, "Réponse JSON invalide reçue d’OpenSky.") from exc
        CACHE.update(time=time.time(), source_time=payload.get("time"), states=states)
        return states


def parse_state(state: list[Any]) -> Flight | None:
    # OpenSky: ICAO24[0], callsign[1], pays[2], contact[4], longitude[5], latitude[6],
    # baro altitude m[7], on-ground[8], speed m/s[9], track[10], vertical rate m/s[11].
    if len(state) < 12 or state[5] is None or state[6] is None or not state[0]:
        return None
    altitude, velocity, vertical = float(state[7] or 0.0), float(state[9] or 0.0), float(state[11] or 0.0)
    ground = bool(state[8])
    icao24 = str(state[0]).lower()
    aircraft_type = aircraft_type_for(icao24)
    flow = fuel_flow_for(aircraft_type, altitude, velocity, vertical)
    return Flight(
        icao24=icao24, callsign=(str(state[1]).strip() or None) if state[1] else None,
        origin_country=str(state[2] or "Inconnu"), aircraft_type=aircraft_type,
        longitude=float(state[5]), latitude=float(state[6]), altitude_m=round(altitude, 1),
        velocity_ms=round(velocity, 1), heading_deg=round(float(state[10]), 1) if state[10] is not None else None,
        vertical_rate_ms=round(vertical, 2), on_ground=ground, fuel_flow_kg_h=flow,
        co2_kg_h=round(flow * 3.16, 1), estimated_total_fuel_kg=round(flow, 1),
        phase=phase_for(altitude, vertical, ground),
        last_contact=int(state[4]) if state[4] is not None else None,
    )


@app.get("/api/health")
async def health():
    return {"status": "ok", "service": "aircraft-fuel-intelligence", "data_source": "OpenSky Network", "coverage": "global"}

@app.get("/api/config")
async def config():
    bundle = get_model_bundle()
    return {"source": "OpenSky Network", "coverage": "global", "refresh_seconds": CACHE_SECONDS,
            "groq_enabled": bool(GROQ_API_KEY), "groq_model": GROQ_MODEL if GROQ_API_KEY else None,
            "fuel_model_ready": bool(bundle), "fuel_model_metrics": bundle.get("metrics") if bundle else None}

@app.get("/api/flights", response_model=list[Flight])
async def list_flights():
    flights = [f for row in await get_states() if (f := parse_state(row)) is not None and not f.on_ground]
    flights.sort(key=lambda f: f.fuel_flow_kg_h, reverse=True)
    return flights

@app.get("/api/summary")
async def summary():
    flights = await list_flights()
    fetched_at = CACHE["time"] or time.time()
    return {"generated_at": datetime.fromtimestamp(fetched_at, timezone.utc).isoformat(),
            "active_flights": len(flights), "estimated_fuel_flow_kg_h": round(sum(f.fuel_flow_kg_h for f in flights), 1),
            "estimated_co2_kg_h": round(sum(f.co2_kg_h for f in flights), 1),
            "method": "Débit issu du modèle ACARS si entraîné, sinon fallback heuristique",
            "source": "OpenSky Network — positions mondiales"}

@app.post("/api/predict")
async def predict(request: PredictionRequest):
    flight = next((f for f in await list_flights() if f.icao24.lower() == request.icao24.lower()), None)
    if flight is None:
        raise HTTPException(404, "Avion introuvable dans le dernier relevé mondial OpenSky.")
    horizon = request.horizon_minutes
    typecode = (request.aircraft_type or flight.aircraft_type or "UNKNOWN").upper()
    bundle = get_model_bundle()
    method = "fallback heuristique (modèle ACARS non installé)"
    predicted_flow = estimate_fuel_flow(flight.altitude_m, flight.velocity_ms, flight.vertical_rate_ms or 0.0)
    error_q90 = None
    if bundle:
        try:
            features = pd.DataFrame([{
                "aircraft_type": typecode,
                "altitude_m": flight.altitude_m,
                "groundspeed_ms": flight.velocity_ms,
                "vertical_rate_ms": flight.vertical_rate_ms or 0.0,
                "interval_minutes": 60.0,
            }])
            predicted_flow = max(0.0, float(bundle["pipeline"].predict(features)[0]))
            error_q90 = float(bundle.get("metrics", {}).get("absolute_error_p90_kg_h", 0.0))
            method = "modèle ML entraîné sur les intervalles ACARS du jeu EUROCONTROL"
        except Exception:
            method = "fallback heuristique (échec de prédiction du modèle entraîné)"
            predicted_flow = estimate_fuel_flow(flight.altitude_m, flight.velocity_ms, flight.vertical_rate_ms or 0.0)
    estimate = round(predicted_flow * horizon / 60.0, 1)
    if error_q90 is not None:
        margin = error_q90 * horizon / 60.0
        low, high = round(max(0.0, estimate - margin), 1), round(estimate + margin, 1)
    else:
        low, high = round(estimate * 0.75, 1), round(estimate * 1.25, 1)
    result: dict[str, Any] = {
        "icao24": flight.icao24, "callsign": flight.callsign, "aircraft_type": typecode,
        "horizon_minutes": horizon, "predicted_fuel_flow_kg_h": round(predicted_flow, 1),
        "estimated_fuel_kg": estimate, "low_estimate_kg": low, "high_estimate_kg": high,
        "confidence": "Historique — à valider sur le flux courant" if bundle and typecode != "UNKNOWN" else "Faible — type avion ou données opérationnelles manquants",
        "model": method, "model_metrics": bundle.get("metrics") if bundle else None,
        "ai_provider": "moteur local", "ai_explanation": f"{method}. Type utilisé : {typecode}. La valeur est une prédiction, pas une mesure de carburant de ce vol.",
    }
    if GROQ_API_KEY:
        prompt = (
            "Explique en français en deux phrases maximum une prédiction de carburant. Ne change aucun nombre. "
            "Précise qu'il s'agit d'une prédiction de modèle historique, pas d'une mesure du vol courant, et "
            "mentionne les limites dues au type, à la masse et aux données moteur manquants. "
            f"Vol {flight.callsign or flight.icao24}; type {typecode}; phase {flight.phase}; "
            f"débit prédit {predicted_flow:.1f} kg/h; intervalle {horizon} min : {estimate:.1f} kg; "
            f"fourchette calculée sur erreurs de validation : {low:.1f}-{high:.1f} kg."
        )
        try:
            async with httpx.AsyncClient(timeout=20) as client:
                response = await client.post(GROQ_URL, headers={"Authorization": f"Bearer {GROQ_API_KEY}", "Content-Type": "application/json"}, json={"model": GROQ_MODEL, "messages": [{"role": "user", "content": prompt}], "temperature": 0.2, "max_completion_tokens": 120})
            response.raise_for_status()
            content = response.json()["choices"][0]["message"]["content"]
            if content: result["ai_explanation"] = content.strip()
            result["ai_provider"] = "Groq"
        except (httpx.HTTPError, KeyError, IndexError, TypeError, ValueError):
            result["ai_provider"] = "modèle local (Groq indisponible)"
    return result

@app.get("/api/flights/{icao24}", response_model=Flight)
async def get_flight(icao24: str):
    for flight in await list_flights():
        if flight.icao24.lower() == icao24.lower():
            return flight
    raise HTTPException(404, "Avion introuvable dans le dernier relevé mondial.")
