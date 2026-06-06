# ============================================================
# config.py — Constantes globales de APP AEDES
# Colores, rutas, niveles de riesgo y períodos de tiempo.
# ============================================================

import math
from pathlib import Path

# ── Rutas ────────────────────────────────────────────────────
BASE_DIR          = Path(__file__).parent
DATA_DIR          = BASE_DIR / "data"
STATIC_DIR        = BASE_DIR / "static"
DEPT_CACHE        = DATA_DIR / "col_departments.gpkg"
MUNI_CACHE        = DATA_DIR / "col_municipalities.gpkg"
DENGUE_CSV        = DATA_DIR / "dengue_imputed_M5.csv"
MODEL_METRICS_CSV = DATA_DIR / "experiment_technical_log.csv"
MODEL_PKL         = DATA_DIR / "M4_lgbm_best.pkl"

_GADM         = "https://geodata.ucdavis.edu/gadm/gadm4.1/json"
GADM_DEPT_URL = f"{_GADM}/gadm41_COL_1.json"
GADM_MUNI_URL = f"{_GADM}/gadm41_COL_2.json"

# ── Features del modelo ──────────────────────────────────────
MODEL_FEATURES = [
    'year', 'mes', 'longitud', 'latitud', 'elevacion',
    'precipitacion_lag1', 'precipitacion_lag2', 'precipitacion_lag3',
    'nivel_endemico', 'mes_sin', 'mes_cos',
    'fenomeno_lag1_nina_mod', 'fenomeno_lag1_nina_sev',
    'fenomeno_lag1_nino_mod', 'fenomeno_lag1_nino_sev',
    'fenomeno_lag2_nina_mod', 'fenomeno_lag2_nina_sev',
    'fenomeno_lag2_nino_mod', 'fenomeno_lag2_nino_sev',
    'fenomeno_lag3_nina_mod', 'fenomeno_lag3_nina_sev',
    'fenomeno_lag3_nino_mod', 'fenomeno_lag3_nino_sev',
    'pca_dew_point_1', 'pca_casos_lags_1', 'pca_riesgo_lags_1',
    'pca_temp_avg_1', 'pca_ndvi_1',
]

# Grupos PCA: (columna_salida, [columnas_entrada])
PCA_GROUPS = [
    ('pca_dew_point_1',   ['dew_point_lag1',  'dew_point_lag2',  'dew_point_lag3']),
    ('pca_casos_lags_1',  ['casos_lag1',       'casos_lag2',      'casos_lag3']),
    ('pca_riesgo_lags_1', ['riesgo_lag1',      'riesgo_lag2',     'riesgo_lag3']),
    ('pca_temp_avg_1',    ['temp_avg_lag1',    'temp_avg_lag2',   'temp_avg_lag3']),
    ('pca_ndvi_1',        ['ndvi_lag1',        'ndvi_lag2',       'ndvi_lag3']),
]

# Mapeo nivel de riesgo → entero (para inputs del modelo)
RIESGO_INPUT_MAP = {'Éxito': 0, 'En Rango': 1, 'Brote': 2}

# Opciones ENSO → (nina_mod, nina_sev, nino_mod, nino_sev)
ENSO_INPUT_OPTIONS = {
    'No afectación': (0, 0, 0, 0),
    'Niña moderada':  (1, 0, 0, 0),
    'Niña severa':    (0, 1, 0, 0),
    'Niño moderado':  (0, 0, 1, 0),
    'Niño severo':    (0, 0, 0, 1),
}

# ── Datos históricos ─────────────────────────────────────────
HISTORY_END_YEAR = 2024
HIST_YEARS       = list(range(2020, 2025))

MONTH_NAMES = {
    1: "Enero",    2: "Febrero",   3: "Marzo",     4: "Abril",
    5: "Mayo",     6: "Junio",     7: "Julio",      8: "Agosto",
    9: "Septiembre", 10: "Octubre", 11: "Noviembre", 12: "Diciembre",
}
TF_HISTORICO = "Histórico"
TF_LAST5     = "Últimos 5 años"
TF_LAST_YEAR = "Último año"
TIMEFRAMES   = (
    [TF_HISTORICO, TF_LAST5, TF_LAST_YEAR]
    + [f"{MONTH_NAMES[m]} {HISTORY_END_YEAR}" for m in range(1, 13)]
)

# ── ENSO ─────────────────────────────────────────────────────
ENSO_COLS = ["fenomeno_nina_sev", "fenomeno_nina_mod",
             "fenomeno_nino_sev", "fenomeno_nino_mod"]
ENSO_LABEL_MAP = {
    "fenomeno_nina_mod": "Disminución moderada entre -0.5° a -1.5°",
    "fenomeno_nina_sev": "Disminución severa menos de -1.5°",
    "fenomeno_nino_mod": "Aumento moderado entre +0.5° a +1.5°",
    "fenomeno_nino_sev": "Aumento severo más de +1.5°",
}
ENSO_NO_EFFECT = "No afectación"

# ── Mapeos de riesgo ─────────────────────────────────────────
CSV_RISK_MAP = {0: "None", 1: "Normal", 2: "High Risk"}
CSV_RISK_LABEL_MAP = {
    "epidemia": "Brote",
    "en_rango": "En Rango",
    "exito":    "Éxito",
}
RISK_LABEL_TAG = {
    "Brote":    "high",
    "En Rango": "normal",
    "Éxito":    "none",
}
RISK_LABEL_FG = {
    "Brote":    "#dc2626",
    "En Rango": "#b45309",
    "Éxito":    "#16a34a",
}
RISK_LABEL_COLORS = {
    "Brote":    "#ef4444",
    "En Rango": "#fde047",
    "Éxito":    "#86efac",
}
RISK_COLORS = {
    "None":      "#86efac",
    "Normal":    "#fde047",
    "High Risk": "#ef4444",
}
RISK_LEVELS = ["None", "Normal", "High Risk"]

# ── Tokens de diseño ─────────────────────────────────────────
C_BG        = "#f0f6ff"
C_PANEL     = "#ffffff"
C_SIDEBAR   = "#0c1a3a"
C_SIDEBAR_2 = "#162950"
C_SIDEBAR_3 = "#2d4a7a"
C_ACCENT    = "#2563eb"
C_ACCENT_H  = "#1d4ed8"
C_DARK      = "#0f172a"
C_MID       = "#4a6fa5"
C_LIGHT     = "#3a5a8a"
C_BORDER    = "#dbeafe"
FONT        = "Segoe UI"
