# ============================================================
# data_layer/loader.py — Carga de datos geográficos y epidemiológicos
# ============================================================

import random
import re
import unicodedata
import difflib
import urllib.request
from collections import Counter
from pathlib import Path

import geopandas as gpd
import pandas as pd

from config import (
    DATA_DIR, DEPT_CACHE, MUNI_CACHE,
    GADM_DEPT_URL, GADM_MUNI_URL, RISK_LEVELS,
    DENGUE_CSV, ENSO_COLS, ENSO_LABEL_MAP, ENSO_NO_EFFECT,
    CSV_RISK_MAP, CSV_RISK_LABEL_MAP, HISTORY_END_YEAR,
)


# ── Normalización de nombres ──────────────────────────────────

def normalizar(name: str) -> str:
    """
    Normaliza un nombre geográfico para comparación.
    Maneja CamelCase del GADM, preposiciones embebidas y acentos.
    """
    s = str(name).strip()
    s = re.sub(r"([a-záéíóúüñ])([A-ZÁÉÍÓÚÜÑ])", r"\1 \2", s)
    s = s.lower()
    s = unicodedata.normalize("NFD", s)
    s = "".join(c for c in s if unicodedata.category(c) != "Mn")
    s = re.sub(r"[^a-z0-9\s]", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    s = re.sub(r"([a-z]{2,})(de(?:l|la|los|las)?)(?=\s|$)", r"\1 \2", s)
    s = re.sub(r"\b(de)(la|las|los)\b", r"\1 \2", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


# Mapa manual para casos especiales
MAPA_DEPTS = {
    "archipielago de san andres, providencia y santa catalina": "San Andrés y Providencia",
    "bogota, d.c.": "Bogotá D.C.",
    "norte de santander": "Norte de Santander",
    "valle del cauca": "Valle del Cauca",
    "la guajira": "La Guajira",
}


# ── ENSO ─────────────────────────────────────────────────────

def enso_from_row(row) -> str:
    """Retorna la etiqueta ENSO para una fila del CSV."""
    for col in ENSO_COLS:
        if int(row.get(col, 0) or 0) == 1:
            return ENSO_LABEL_MAP[col]
    return ENSO_NO_EFFECT


# ── Riesgo mock (fallback sin datos reales) ───────────────────

def assign_risk(name: str) -> str:
    return random.Random(sum(ord(c) for c in name) * 7).choice(RISK_LEVELS)


# ── Descarga y caché GADM ─────────────────────────────────────

def _reporthook(label: str, cb):
    def hook(count, block, total):
        if total > 0 and cb:
            pct = min(100, count * block * 100 // total)
            cb(f"Descargando {label}… {pct}%")
    return hook


def load_or_download(url: str, cache: Path, label: str,
                     status_cb=None) -> gpd.GeoDataFrame:
    DATA_DIR.mkdir(exist_ok=True)
    if cache.exists():
        if status_cb:
            status_cb(f"Cargando {label} desde caché…")
        return gpd.read_file(cache)
    if status_cb:
        status_cb(f"Descargando {label} (primera vez)…")
    tmp = cache.with_suffix(".download.json")
    try:
        urllib.request.urlretrieve(
            url, tmp,
            reporthook=_reporthook(label, status_cb) if status_cb else None,
        )
        gdf = gpd.read_file(tmp)
        gdf.to_file(cache, driver="GPKG")
    finally:
        if tmp.exists():
            tmp.unlink()
    return gdf


def load_geodata(status_cb=None) -> tuple:
    """Carga departamentos y municipios de Colombia."""
    gdf_dept = load_or_download(GADM_DEPT_URL, DEPT_CACHE, "departamentos", status_cb)
    gdf_muni = load_or_download(GADM_MUNI_URL, MUNI_CACHE, "municipios", status_cb)
    return gdf_dept, gdf_muni


# ── Carga del CSV de dengue (datos reales) ────────────────────

def load_dengue_data() -> tuple[dict, dict, dict]:
    """
    Carga el CSV dengue_imputed_M5.csv y construye resúmenes
    por departamento y municipio con casos, riesgo y clima.
    Retorna (dept_summary, muni_summary, country_climate).
    """
    if not DENGUE_CSV.exists():
        return {}, {}, {}

    climate_cols = ["tempmax", "tempmin", "precipitacion"] + ENSO_COLS
    df = pd.read_csv(
        DENGUE_CSV,
        usecols=["departamento", "municipio", "year", "mes",
                 "casosconfirmados", "nivel_riesgo", "nivel_riesgo_label"]
                + climate_cols,
        dtype={
            "departamento": "category",
            "municipio":    "category",
            "nivel_riesgo_label": "category",
            "year": "int16",
            "mes":  "int8",
            "nivel_riesgo": "int8",
        },
        engine="c",
    )
    df = df[df["year"] <= HISTORY_END_YEAR].copy()
    df["nivel_riesgo_label"] = df["nivel_riesgo_label"].astype(str).str.strip()

    _TEMP_SENTINEL = -2_147_483_648
    for col in ("tempmax", "tempmin"):
        df[col] = df[col].replace(_TEMP_SENTINEL, float("nan"))
    for col in ENSO_COLS:
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0).astype(int)

    def _dom_label(series):
        mode = series.mode()
        return mode.iloc[0] if not mode.empty else "en_rango"

    def _dom_enso(series):
        mode = series.mode()
        return mode.iloc[0] if not mode.empty else ENSO_NO_EFFECT

    df["enso_label"] = df.apply(enso_from_row, axis=1)

    dept_summary: dict = {}
    muni_summary: dict = {}

    # ── Resúmenes por departamento ────────────────────────────
    dy = (df.groupby(["departamento", "year"])
            .agg(cases=("casosconfirmados", "sum"),
                 risk=("nivel_riesgo", "max"),
                 risk_label=("nivel_riesgo_label", _dom_label),
                 tempmax=("tempmax", "mean"),
                 tempmin=("tempmin", "mean"),
                 precipitacion=("precipitacion", "mean"),
                 enso=("enso_label", _dom_enso))
            .reset_index())
    dm = (df.groupby(["departamento", "year", "mes"])
            .agg(cases=("casosconfirmados", "sum"),
                 risk_label=("nivel_riesgo_label", _dom_label),
                 tempmax=("tempmax", "mean"),
                 tempmin=("tempmin", "mean"),
                 precipitacion=("precipitacion", "mean"),
                 enso=("enso_label", _dom_enso))
            .reset_index())

    for dept_key, grp_y in dy.groupby("departamento"):
        year_cases   = {int(r["year"]): int(r["cases"]) for _, r in grp_y.iterrows()}
        year_risks   = {int(r["year"]): CSV_RISK_LABEL_MAP.get(r["risk_label"], "En Rango") for _, r in grp_y.iterrows()}
        year_climate = {int(r["year"]): {"tempmax": round(r["tempmax"], 1), "tempmin": round(r["tempmin"], 1),
                        "precipitacion": round(r["precipitacion"], 1), "enso": r["enso"]} for _, r in grp_y.iterrows()}
        ref_row  = grp_y[grp_y["year"] == HISTORY_END_YEAR]
        risk_num = int(ref_row["risk"].iloc[0]) if not ref_row.empty else 0

        grp_m         = dm[dm["departamento"] == dept_key]
        month_cases   = {(int(r["year"]), int(r["mes"])): int(r["cases"])  for _, r in grp_m.iterrows()}
        month_risks   = {(int(r["year"]), int(r["mes"])): CSV_RISK_LABEL_MAP.get(r["risk_label"], "En Rango") for _, r in grp_m.iterrows()}
        month_climate = {(int(r["year"]), int(r["mes"])): {"tempmax": round(r["tempmax"], 1), "tempmin": round(r["tempmin"], 1),
                         "precipitacion": round(r["precipitacion"], 1), "enso": r["enso"]} for _, r in grp_m.iterrows()}

        mode_counts = Counter(year_risks.values())
        mode_label  = mode_counts.most_common(1)[0][0] if mode_counts else "En Rango"
        norm_key    = normalizar(dept_key)
        dept_summary[norm_key] = {
            "display": dept_key.title(), "risk": CSV_RISK_MAP.get(risk_num, "None"),
            "mode_label": mode_label, "years": year_cases, "year_risks": year_risks,
            "year_climate": year_climate, "months": month_cases,
            "month_risks": month_risks, "month_climate": month_climate,
        }

    # ── Resúmenes por municipio ───────────────────────────────
    my_ = (df.groupby(["departamento", "municipio", "year"])
             .agg(cases=("casosconfirmados", "sum"), risk=("nivel_riesgo", "max"),
                  risk_label=("nivel_riesgo_label", _dom_label),
                  tempmax=("tempmax", "mean"), tempmin=("tempmin", "mean"),
                  precipitacion=("precipitacion", "mean"), enso=("enso_label", _dom_enso))
             .reset_index())
    mm_ = (df.groupby(["departamento", "municipio", "year", "mes"])
             .agg(cases=("casosconfirmados", "sum"), risk_label=("nivel_riesgo_label", _dom_label),
                  tempmax=("tempmax", "mean"), tempmin=("tempmin", "mean"),
                  precipitacion=("precipitacion", "mean"), enso=("enso_label", _dom_enso))
             .reset_index())

    for (dept_key, muni_key), grp_y in my_.groupby(["departamento", "municipio"]):
        year_cases   = {int(r["year"]): int(r["cases"]) for _, r in grp_y.iterrows()}
        year_risks   = {int(r["year"]): CSV_RISK_LABEL_MAP.get(r["risk_label"], "En Rango") for _, r in grp_y.iterrows()}
        year_climate = {int(r["year"]): {"tempmax": round(r["tempmax"], 1), "tempmin": round(r["tempmin"], 1),
                        "precipitacion": round(r["precipitacion"], 1), "enso": r["enso"]} for _, r in grp_y.iterrows()}
        ref_row  = grp_y[grp_y["year"] == HISTORY_END_YEAR]
        risk_num = int(ref_row["risk"].iloc[0]) if not ref_row.empty else 0

        grp_m         = mm_[(mm_["departamento"] == dept_key) & (mm_["municipio"] == muni_key)]
        month_cases   = {(int(r["year"]), int(r["mes"])): int(r["cases"]) for _, r in grp_m.iterrows()}
        month_risks   = {(int(r["year"]), int(r["mes"])): CSV_RISK_LABEL_MAP.get(r["risk_label"], "En Rango") for _, r in grp_m.iterrows()}
        month_climate = {(int(r["year"]), int(r["mes"])): {"tempmax": round(r["tempmax"], 1), "tempmin": round(r["tempmin"], 1),
                         "precipitacion": round(r["precipitacion"], 1), "enso": r["enso"]} for _, r in grp_m.iterrows()}

        mode_counts_m = Counter(year_risks.values())
        mode_label_m  = mode_counts_m.most_common(1)[0][0] if mode_counts_m else "En Rango"
        composite_key = f"{normalizar(dept_key)}|{normalizar(muni_key)}"
        muni_summary[composite_key] = {
            "display": muni_key.title(), "dept_key": dept_key,
            "risk": CSV_RISK_MAP.get(risk_num, "None"), "mode_label": mode_label_m,
            "years": year_cases, "year_risks": year_risks, "year_climate": year_climate,
            "months": month_cases, "month_risks": month_risks, "month_climate": month_climate,
        }

    # ── Clima a nivel país ────────────────────────────────────
    cy = (df.groupby("year").agg(tempmax=("tempmax", "mean"), tempmin=("tempmin", "mean"),
          precipitacion=("precipitacion", "mean"), enso=("enso_label", _dom_enso)).reset_index())
    cm = (df.groupby(["year", "mes"]).agg(tempmax=("tempmax", "mean"), tempmin=("tempmin", "mean"),
          precipitacion=("precipitacion", "mean"), enso=("enso_label", _dom_enso)).reset_index())
    country_climate = {
        "by_year":  {int(r["year"]): {"tempmax": round(r["tempmax"], 1), "tempmin": round(r["tempmin"], 1),
                     "precipitacion": round(r["precipitacion"], 1), "enso": r["enso"]} for _, r in cy.iterrows()},
        "by_month": {(int(r["year"]), int(r["mes"])): {"tempmax": round(r["tempmax"], 1), "tempmin": round(r["tempmin"], 1),
                     "precipitacion": round(r["precipitacion"], 1), "enso": r["enso"]} for _, r in cm.iterrows()},
    }
    return dept_summary, muni_summary, country_climate


# ── Fuzzy lookup de municipios ────────────────────────────────

def build_muni_lookup(gdf_muni, muni_summary: dict) -> dict:
    """
    Construye un índice de correspondencia GADM ↔ CSV usando fuzzy matching.
    Retorna {dept_norm: {gadm_muni_norm: csv_muni_norm_o_None}}
    """
    muni_key_map = {}
    csv_by_dept: dict[str, list[str]] = {}
    for composite in muni_summary:
        dept_n, muni_n = composite.split("|", 1)
        csv_by_dept.setdefault(dept_n, []).append(muni_n)

    gdf = gdf_muni[["NAME_1", "NAME_2"]].drop_duplicates()
    for _, row in gdf.iterrows():
        dept_norm = normalizar(str(row["NAME_1"]))
        muni_norm = normalizar(str(row["NAME_2"]))
        composite = f"{dept_norm}|{muni_norm}"
        dept_map  = muni_key_map.setdefault(dept_norm, {})
        if composite in muni_summary:
            dept_map[muni_norm] = muni_norm
        elif muni_norm not in dept_map:
            candidates = csv_by_dept.get(dept_norm, [])
            matches = difflib.get_close_matches(muni_norm, candidates, n=1, cutoff=0.72)
            dept_map[muni_norm] = matches[0] if matches else None
    return muni_key_map
