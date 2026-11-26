import { useEffect, useMemo, useState } from "react";
import React from "react";
import { AlertTriangle, CircleHelp, Fuel, MapPinned, Plane, RefreshCw, Sparkles, Wind } from "lucide-react";
import { CircleMarker, MapContainer, Popup, TileLayer, Tooltip, useMap } from "react-leaflet";

type Flight = { icao24: string; callsign: string | null; origin_country: string; aircraft_type?: string | null; longitude: number; latitude: number; altitude_m: number; velocity_ms: number; heading_deg: number | null; vertical_rate_ms?: number | null; fuel_flow_kg_h: number; co2_kg_h: number; estimated_total_fuel_kg: number; phase: string };
type Metrics = { test_intervals?: number; test_flights?: number; mae_kg_h?: number; rmse_kg_h?: number; mape_percent?: number | null; absolute_error_p90_kg_h?: number; split?: string };
type Summary = { generated_at: string; active_flights: number; estimated_fuel_flow_kg_h: number; estimated_co2_kg_h: number; method: string };
type Region = { coverage: string; source: string; groq_enabled: boolean; refresh_seconds: number; fuel_model_ready?: boolean; fuel_model_metrics?: Metrics | null };
type Prediction = { callsign: string | null; aircraft_type: string; horizon_minutes: number; predicted_fuel_flow_kg_h: number; estimated_fuel_kg: number; low_estimate_kg: number; high_estimate_kg: number; confidence: string; model: string; model_metrics?: Metrics | null; ai_provider: string; ai_explanation: string };
const API_BASE = import.meta.env.VITE_API_BASE ?? "http://localhost:8000";
const fmt = (n: number) => new Intl.NumberFormat("fr-FR", { maximumFractionDigits: 0 }).format(n);

function MapController({ flights, selected, center }: { flights: Flight[]; selected: Flight | undefined; center: [number, number] }) {
  const map = useMap();
  useEffect(() => { const timer = window.setTimeout(() => map.invalidateSize(), 100); return () => window.clearTimeout(timer); }, [map]);
  useEffect(() => {
    if (selected) map.flyTo([selected.latitude, selected.longitude], Math.max(map.getZoom(), 7), { duration: 0.65 });
    else if (flights.length) map.fitBounds(flights.map(f => [f.latitude, f.longitude] as [number, number]), { padding: [36, 36], maxZoom: 6, animate: true });
    else map.setView(center, 5);
  }, [map, flights, selected, center[0], center[1]]);
  return null;
}

export default function App() {
  const [flights, setFlights] = useState<Flight[]>([]);
  const [summary, setSummary] = useState<Summary | null>(null);
  const [region, setRegion] = useState<Region>({ coverage: "global", source: "OpenSky Network", groq_enabled: false, refresh_seconds: 900 });
  const [selected, setSelected] = useState<string | null>(null);
  const [query, setQuery] = useState("");
  const [horizon, setHorizon] = useState(60);
  const [aircraftType, setAircraftType] = useState("");
  const [prediction, setPrediction] = useState<Prediction | null>(null);
  const [loading, setLoading] = useState(true);
  const [predicting, setPredicting] = useState(false);
  const [error, setError] = useState("");
  const [predictionError, setPredictionError] = useState("");

  async function refresh() {
    try {
      setError("");
      const [fr, sr, cr] = await Promise.all([fetch(`${API_BASE}/api/flights`), fetch(`${API_BASE}/api/summary`), fetch(`${API_BASE}/api/config`)]);
      if (!fr.ok) { const b = await fr.json().catch(() => ({})); throw new Error(b.detail || `Erreur API (${fr.status})`); }
      if (!sr.ok) throw new Error("Impossible de charger le résumé.");
      const [f, s, c] = await Promise.all([fr.json(), sr.json(), cr.ok ? cr.json() : Promise.resolve(null)]);
      setFlights(f); setSummary(s); if (c) setRegion(c);
      if (selected && !f.some((flight: Flight) => flight.icao24 === selected)) { setSelected(null); setPrediction(null); }
    } catch (e) { setError(e instanceof Error ? e.message : "Erreur de connexion à l’API."); }
    finally { setLoading(false); }
  }
  useEffect(() => { void refresh(); const timer = window.setInterval(() => void refresh(), 900000); return () => window.clearInterval(timer); }, []);

  const visible = useMemo(() => {
    const q = query.trim().toLowerCase();
    return q ? flights.filter(f => `${f.callsign ?? ""} ${f.icao24} ${f.origin_country}`.toLowerCase().includes(q)) : flights;
  }, [flights, query]);
  const chosen = flights.find(f => f.icao24 === selected);
  function chooseFlight(f: Flight) {
    setSelected(f.icao24); setAircraftType(f.aircraft_type ?? ""); setPrediction(null); setPredictionError("");
  }

  async function predict() {
    if (!chosen) return;
    setPredicting(true); setPredictionError(""); setPrediction(null);
    try {
      const response = await fetch(`${API_BASE}/api/predict`, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ icao24: chosen.icao24, horizon_minutes: horizon, aircraft_type: aircraftType.trim() || undefined }) });
      const body = await response.json().catch(() => ({}));
      if (!response.ok) throw new Error(body.detail || "La prédiction a échoué.");
      setPrediction(body);
    } catch (e) { setPredictionError(e instanceof Error ? e.message : "Erreur pendant la prédiction."); }
    finally { setPredicting(false); }
  }

  const center: [number, number] = [20, 0];
  const metrics = region.fuel_model_metrics;
  return <main className="app-shell">
    <header className="topbar"><div className="brand"><div className="brand-icon"><Plane size={21}/></div><div><div className="brand-title">Aircraft Fuel Intelligence</div><div className="brand-subtitle">Aviation · énergie · trafic mondial</div></div></div><div className="top-actions"><span className="live-pill"><span/> OPENSKY MONDIAL</span><button className="refresh-button" onClick={() => void refresh()}><RefreshCw size={16}/> Actualiser</button></div></header>
    <section className="intro"><div><div className="eyebrow">CENTRE DE SURVEILLANCE</div><h1>Vue énergétique du trafic aérien</h1><p>Positions ADS-B et estimation de débit. Le modèle ACARS est historique, pas une mesure du vol courant.</p></div><div className="updated">{summary ? `Mis à jour ${new Date(summary.generated_at).toLocaleTimeString("fr-FR")}` : "Connexion au flux…"}</div></section>
    <section className={`model-status ${region.fuel_model_ready ? "model-ready" : "model-missing"}`}><strong>{region.fuel_model_ready ? "Modèle ACARS entraîné chargé" : "Modèle ACARS non installé"}</strong><span>{region.fuel_model_ready ? `Validation indépendante : ${fmt(metrics?.test_flights ?? 0)} vols · MAE ${fmt(metrics?.mae_kg_h ?? 0)} kg/h · P90 erreur ${fmt(metrics?.absolute_error_p90_kg_h ?? 0)} kg/h` : "La carte utilise le fallback indicatif. Télécharge les données et entraîne le modèle selon le README."}</span></section>
    {error && <div className="error-banner"><CircleHelp size={17}/><div><strong>Le flux ADS-B n’a pas pu être chargé.</strong><span>{error} Vérifie que le backend tourne et que la connexion Internet est disponible.</span></div></div>}
    <section className="metrics"><Metric icon={<Plane/>} label="Avions détectés" value={fmt(summary?.active_flights ?? 0)} unit="positions reçues"/><Metric icon={<Fuel/>} label="Débit total estimé" value={fmt(summary?.estimated_fuel_flow_kg_h ?? 0)} unit="kg/h · prédiction"/><Metric icon={<Wind/>} label="CO₂ estimé" value={fmt(summary?.estimated_co2_kg_h ?? 0)} unit="kg/h · facteur indicatif"/><Metric icon={<MapPinned/>} label="Couverture" value="Mondiale" unit="OpenSky Network"/></section>
    <section className="content-grid">
      <div className="map-card"><div className="card-heading map-title"><div><div className="eyebrow">CARTE ADS-B MONDIALE</div><h2>Tous les avions détectés</h2><p>Vue mondiale · chaque point correspond à une position fournie par OpenSky.</p></div><span className={`count-badge ${loading ? "loading-badge" : ""}`}>{loading ? "Chargement…" : `${visible.length} avions`}</span></div>
        {error ? <div className="map-error"><AlertTriangle size={26}/><strong>Carte en attente des données</strong><span>{error}</span><button className="refresh-button" onClick={() => void refresh()}><RefreshCw size={15}/> Réessayer</button></div> : <div className="map-wrap"><MapContainer key={`${center[0]}:${center[1]}`} center={center} zoom={2} minZoom={2} scrollWheelZoom worldCopyJump preferCanvas><MapController flights={visible} selected={chosen} center={center}/><TileLayer attribution='&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a>' url="https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png"/>{visible.map(f => <CircleMarker key={f.icao24} center={[f.latitude,f.longitude]} radius={selected === f.icao24 ? 8 : 6} pathOptions={{color:selected===f.icao24?"#ffffff":"#b7ffe9",fillColor:selected===f.icao24?"#f2fff9":"#4bdbb0",fillOpacity:.95,weight:2}} eventHandlers={{click:()=>chooseFlight(f)}}><Tooltip direction="top" offset={[0,-7]}>{f.callsign || f.icao24} · {fmt(f.fuel_flow_kg_h)} kg/h estimés</Tooltip><Popup><strong>{f.callsign || f.icao24}</strong><br/>{f.origin_country}<br/>Type : {f.aircraft_type || "inconnu"}<br/>Altitude : {fmt(f.altitude_m)} m<br/>Débit estimé : {fmt(f.fuel_flow_kg_h)} kg/h</Popup></CircleMarker>)}</MapContainer>{loading && <div className="map-loading"><span className="spinner"/> Récupération des avions ADS-B…</div>}{!loading && visible.length===0 && <div className="map-empty">Aucun avion reçu dans cette zone pour le moment.</div>}</div>}
        <div className="map-legend"><span><i className="legend-dot"/> Chaque point représente un avion · clique pour sélectionner</span><span>Flux mondial · actualisation environ toutes les 15 min</span></div>
      </div>
      <aside className="side-column"><div className="card aircraft-card"><div className="card-heading"><div><div className="eyebrow">DÉTAIL DU VOL</div><h2>{chosen?.callsign || chosen?.icao24 || "Sélectionne un avion"}</h2></div><Plane className="heading-plane" size={21}/></div>{chosen ? <><div className="phase"><span/> {chosen.phase}</div><div className="detail-grid"><Detail label="Pays d’origine" value={chosen.origin_country}/><Detail label="Type connu" value={chosen.aircraft_type || "Non fourni"}/><Detail label="Altitude" value={`${fmt(chosen.altitude_m)} m`}/><Detail label="Vitesse sol" value={`${fmt(chosen.velocity_ms*3.6)} km/h`}/><Detail label="Débit estimé" value={`${fmt(chosen.fuel_flow_kg_h)} kg/h`}/><Detail label="CO₂ estimé" value={`${fmt(chosen.co2_kg_h)} kg/h`}/><Detail label="Projection à 60 min" value={`${fmt(chosen.estimated_total_fuel_kg)} kg*`}/></div><div className="coordinates">{chosen.latitude.toFixed(3)}°, {chosen.longitude.toFixed(3)}° · ICAO {chosen.icao24}</div>
        <div className="prediction-box"><div className="prediction-title"><Sparkles size={16}/><div><strong>Projection carburant</strong><small>{region.fuel_model_ready ? "Modèle supervisé sur mesures ACARS historiques" : "Fallback heuristique · entraînement requis"}</small></div></div><label className="type-label" htmlFor="typecode">Type avion (optionnel; ex. A320, B738)</label><input id="typecode" className="type-input" maxLength={12} placeholder={chosen.aircraft_type || "UNKNOWN"} value={aircraftType} onChange={e=>{setAircraftType(e.target.value.toUpperCase());setPrediction(null);}}/><div className="type-help">Le type aide le modèle si OpenSky ne le fournit pas. Correspondance ICAO24 possible via backend/data/aircraft_types.csv.</div><div className="predict-controls"><select value={horizon} onChange={e=>{setHorizon(Number(e.target.value));setPrediction(null);}}><option value={15}>15 minutes</option><option value={30}>30 minutes</option><option value={60}>60 minutes</option><option value={120}>2 heures</option></select><button className="predict-button" onClick={()=>void predict()} disabled={predicting}>{predicting ? "Calcul…" : "Prédire"}</button></div>{predictionError && <div className="prediction-error">{predictionError}</div>}{prediction && <div className="prediction-result"><div className="prediction-number">{fmt(prediction.estimated_fuel_kg)} <small>kg / {prediction.horizon_minutes} min</small></div><div className="prediction-range">Fourchette issue de l’erreur de validation : {fmt(prediction.low_estimate_kg)}–{fmt(prediction.high_estimate_kg)} kg</div><div className="prediction-range">Débit prédit : {fmt(prediction.predicted_fuel_flow_kg_h)} kg/h · type utilisé : {prediction.aircraft_type}</div><p>{prediction.ai_explanation}</p><div className="prediction-foot">{prediction.model} · {prediction.confidence} · jamais une mesure réelle</div>{prediction.model_metrics && <div className="metric-detail">Validation : {fmt(prediction.model_metrics.test_flights ?? 0)} vols de test, MAE {fmt(prediction.model_metrics.mae_kg_h ?? 0)} kg/h.</div>}</div>}</div>
      </> : <div className="empty-state">Sélectionne un avion sur la carte ou dans la liste pour voir ses estimations et demander une projection.</div>}</div>
      <div className="card list-card"><div className="card-heading list-heading"><div><h2>Avions détectés</h2><p>{visible.length} dans le relevé mondial · actualisation périodique</p></div></div><input className="search" placeholder="Chercher indicatif, ICAO ou pays…" value={query} onChange={e=>setQuery(e.target.value)}/><div className="flight-list">{visible.slice(0,50).map(f=><button className={`flight-row ${selected===f.icao24?"selected":""}`} key={f.icao24} onClick={()=>chooseFlight(f)}><span className="flight-symbol"><Plane size={15}/></span><span className="flight-main"><strong>{f.callsign||f.icao24}</strong><small>{f.origin_country} · {f.aircraft_type || "type inconnu"} · {f.phase}</small></span><span className="flight-flow">{fmt(f.fuel_flow_kg_h)}<small>kg/h est.</small></span></button>)}{!loading && visible.length===0 && <div className="empty-list">Aucun avion correspondant.</div>}</div></div></aside>
    </section>
    <footer><strong>Limites :</strong> OpenSky affiche les positions reçues, sans garantie de détecter tous les avions. Les valeurs de carburant sont des estimations. Le modèle apprend des mesures ACARS historiques, pas celles des avions suivis en direct. Une fourchette de validation n’est pas un intervalle garanti pour chaque vol. Le type inconnu peut réduire la précision. Source trafic : <a href="https://opensky-network.org/" target="_blank" rel="noreferrer">OpenSky Network</a>.</footer>
  </main>;
}
function Metric({icon,label,value,unit}:{icon:React.ReactNode;label:string;value:string;unit:string}) { return <div className="metric-card"><div className="metric-icon">{icon}</div><div className="metric-label">{label}</div><div className="metric-value">{value}<span>{unit}</span></div></div>; }
function Detail({label,value}:{label:string;value:string}) { return <div className="detail-item"><span>{label}</span><strong>{value}</strong></div>; }
