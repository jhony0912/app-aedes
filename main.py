"""
APP AEDES — Dashboard de Riesgo Epidemiológico · Colombia
─────────────────────────────────────────────────────────
Para ejecutar:  python main.py

Estructura:
    main.py               ← Punto de entrada + clase principal
    config.py             ← Constantes, colores y rutas
    data_layer/
        loader.py         ← Carga GADM, CSV dengue, fuzzy lookup
    ui/
        sidebar.py        ← Panel lateral
        map_tab.py        ← Mapa + KPIs + tabla histórica
        prediction_tab.py ← Predicción real con LightGBM (Sergio)
        metrics_tab.py    ← Métricas del modelo + análisis CSV
        evaluation_tab.py ← Matriz de confusión
    static/
        final_logo.PNG
"""

import math
import threading
import tkinter as tk
from tkinter import filedialog, messagebox
from pathlib import Path
from collections import Counter

import customtkinter as ctk
import matplotlib
matplotlib.use("TkAgg")
import numpy as np
import pandas as pd
from shapely.geometry import Point

from config import (
    C_BG, C_PANEL, C_SIDEBAR, C_ACCENT, C_ACCENT_H,
    C_DARK, C_MID, C_BORDER, FONT,
    RISK_LABEL_COLORS, RISK_LABEL_TAG, RISK_LABEL_FG,
    RIESGO_INPUT_MAP, ENSO_INPUT_OPTIONS, MODEL_FEATURES,
    PCA_GROUPS, TF_HISTORICO, TF_LAST5, TF_LAST_YEAR,
    MONTH_NAMES, HISTORY_END_YEAR, TIMEFRAMES,
    DENGUE_CSV, MODEL_PKL,
)
from data_layer import (
    load_geodata, load_dengue_data,
    build_muni_lookup, normalizar, assign_risk,
)
from ui import (
    build_sidebar, build_map_tab, build_prediction_tab,
    build_metrics_tab, build_evaluation_tab,
    update_table, update_kpis, show_tooltip, hide_tooltip, mock_cases,
    _render_dataset_analysis,
)

ctk.set_appearance_mode("Light")
ctk.set_default_color_theme("blue")


class DengueDashboard(ctk.CTk):

    def __init__(self):
        super().__init__()
        self.title("APP AEDES — Dashboard de Riesgo Epidemiológico · Colombia")
        self.configure(fg_color=C_BG)
        self.state("zoomed")
        self.minsize(1200, 820)

        # ── Estado de datos geográficos ───────────────────────
        self.var_dept    = tk.StringVar(value="Todos")
        self.var_time    = tk.StringVar(value=TF_HISTORICO)
        self.gdf_dept    = None
        self.gdf_muni    = None
        self.data_ready  = False
        self.view_mode   = "departments"
        self.active_dept: str | None = None
        self.active_muni: str | None = None
        self._dept_summary: dict  = {}
        self._muni_summary: dict  = {}
        self._country_climate: dict = {}
        self._muni_key_map: dict  = {}
        self.var_dept.trace_add("write", self._on_dept_select)
        self.var_time.trace_add("write", self._on_timeframe_change)

        # ── Estado del modelo ML (Sergio) ─────────────────────
        self.user_data: pd.DataFrame | None = None
        self._model        = None
        self._model_pca    = {}
        self._model_scaler = None
        self._muni_geo     = {}

        # ── Pan/zoom ──────────────────────────────────────────
        self._home_xlim     = None
        self._home_ylim     = None
        self._pan_start_px  = None
        self._pan_start_lim = None
        self._did_drag      = False

        self._build_layout()
        self._build_loading_overlay()
        threading.Thread(target=self._load_data, daemon=True).start()

    # ── Loading overlay ───────────────────────────────────────

    def _build_loading_overlay(self):
        ov = ctk.CTkFrame(self, fg_color=C_SIDEBAR, corner_radius=0)
        ov.place(relx=0, rely=0, relwidth=1, relheight=1)
        ov.lift()
        self._overlay = ov

        center = ctk.CTkFrame(ov, fg_color="transparent", corner_radius=0, width=520)
        center.place(relx=0.5, rely=0.5, anchor="center")

        badge = ctk.CTkFrame(center, fg_color=C_ACCENT, corner_radius=999,
                              width=68, height=68)
        badge.pack(pady=(0, 24))
        badge.pack_propagate(False)
        ctk.CTkLabel(badge, text="⚕", font=ctk.CTkFont(FONT, 28, "bold"),
                     text_color="white").place(relx=0.5, rely=0.5, anchor="center")

        ctk.CTkLabel(center, text="APP AEDES — Dashboard de Riesgo Epidemiológico",
                     font=ctk.CTkFont(FONT, 22, "bold"),
                     text_color="white").pack()
        ctk.CTkLabel(center, text="Colombia",
                     font=ctk.CTkFont(FONT, 14),
                     text_color="#8ab0da").pack(pady=(4, 32))

        card = ctk.CTkFrame(center, fg_color=C_SIDEBAR_2 if hasattr(self, 'C_SIDEBAR_2') else "#162950",
                            corner_radius=18, border_width=1,
                            border_color="#2d4a7a")
        card.pack(fill="x")
        card_inner = ctk.CTkFrame(card, fg_color="transparent", corner_radius=0)
        card_inner.pack(fill="x", padx=28, pady=24)

        status_row = ctk.CTkFrame(card_inner, fg_color="transparent", corner_radius=0)
        status_row.pack(fill="x", pady=(0, 10))

        self._load_msg_lbl = ctk.CTkLabel(status_row, text="Iniciando…",
                                           font=ctk.CTkFont(FONT, 13),
                                           text_color="#a0c4f0", anchor="w")
        self._load_msg_lbl.pack(side="left")
        self._load_pct_lbl = ctk.CTkLabel(status_row, text="0%",
                                           font=ctk.CTkFont(FONT, 13, "bold"),
                                           text_color="white", anchor="e")
        self._load_pct_lbl.pack(side="right")

        track = tk.Frame(card_inner, bg="#2d4a7a", height=12, bd=0,
                         relief="flat", highlightthickness=0)
        track.pack(fill="x", pady=(0, 4))
        track.pack_propagate(False)
        self._bar_fill = tk.Frame(track, bg=C_ACCENT, height=12, bd=0,
                                   relief="flat", highlightthickness=0)
        self._bar_fill.place(x=0, y=0, relheight=1, relwidth=0.0)

        self._load_step_lbl = ctk.CTkLabel(card_inner, text="Cargando datos…",
                                            font=ctk.CTkFont(FONT, 10),
                                            text_color="#2d4a7a", anchor="w")
        self._load_step_lbl.pack(fill="x", pady=(6, 0))

    def _set_progress(self, value: float, message: str, step: str = ""):
        value = max(0.0, min(1.0, value))
        pct   = f"{int(value * 100)}%"
        def _update():
            if not hasattr(self, "_overlay"):
                return
            self._bar_fill.place_configure(relwidth=value)
            self._load_pct_lbl.configure(text=pct)
            self._load_msg_lbl.configure(text=message)
            if step:
                self._load_step_lbl.configure(text=step)
        self.after(0, _update)

    def _hide_loading_overlay(self):
        if hasattr(self, "_overlay"):
            self._overlay.destroy()
            del self._overlay

    # ── Layout ───────────────────────────────────────────────

    def _build_layout(self):
        sidebar = ctk.CTkFrame(self, fg_color=C_SIDEBAR,
                               corner_radius=0, width=290)
        sidebar.pack(side="left", fill="y")
        sidebar.pack_propagate(False)

        self.dept_combo, self.lbl_file_status = build_sidebar(
            sidebar, self.var_dept, self.var_time,
            on_run_prediction=self._run_prediction_map,
            on_load_data=self._import_user_data,
        )

        main = ctk.CTkFrame(self, fg_color=C_BG, corner_radius=0)
        main.pack(side="right", fill="both", expand=True)
        self._build_main(main)

    def _build_main(self, p):
        # Encabezado
        ph = ctk.CTkFrame(p, fg_color=C_PANEL, corner_radius=0, height=76)
        ph.pack(fill="x")
        ph.pack_propagate(False)
        ph_inner = ctk.CTkFrame(ph, fg_color="transparent", corner_radius=0)
        ph_inner.place(relx=0, rely=0.5, anchor="w", x=28)
        ctk.CTkLabel(ph_inner,
                     text="APP AEDES — Dashboard de Riesgo Epidemiológico",
                     font=ctk.CTkFont(FONT, 21, "bold"),
                     text_color=C_DARK).pack(anchor="w")
        ctk.CTkLabel(ph_inner,
                     text="Evaluación Municipal · Colombia  ·  Pasa el cursor sobre un departamento para ver su riesgo",
                     font=ctk.CTkFont(FONT, 12),
                     text_color=C_MID).pack(anchor="w")

        ctk.CTkFrame(p, fg_color=C_BORDER, corner_radius=0, height=1).pack(fill="x")

        # Tab bar
        tab_bar = ctk.CTkFrame(p, fg_color=C_PANEL, corner_radius=0, height=64)
        tab_bar.pack(fill="x")
        tab_bar.pack_propagate(False)
        ctk.CTkFrame(p, fg_color=C_BORDER, corner_radius=0, height=1).pack(fill="x")

        btn_row = ctk.CTkFrame(tab_bar, fg_color="transparent", corner_radius=0)
        btn_row.place(relx=0, rely=0.5, anchor="w", x=24)

        content_area = ctk.CTkFrame(p, fg_color=C_BG, corner_radius=0)
        content_area.pack(fill="both", expand=True)

        tab_map_frame  = ctk.CTkFrame(content_area, fg_color="transparent", corner_radius=0)
        tab_pred_frame = ctk.CTkFrame(content_area, fg_color="transparent", corner_radius=0)
        tab_metrics_frame = ctk.CTkFrame(content_area, fg_color="transparent", corner_radius=0)
        tab_map_frame.pack(fill="both", expand=True)

        _TAB_BTN = dict(font=ctk.CTkFont(FONT, 13, "bold"),
                        corner_radius=20, height=38, border_width=0)

        all_btns   = []
        all_frames = [tab_map_frame, tab_pred_frame, tab_metrics_frame]

        def _activate(idx):
            for i, (b, f) in enumerate(zip(all_btns, all_frames)):
                if i == idx:
                    b.configure(fg_color=C_ACCENT, hover_color=C_ACCENT_H,
                                text_color="white")
                    f.pack(fill="both", expand=True)
                else:
                    b.configure(fg_color="#dbeafe", hover_color=C_BORDER,
                                text_color=C_MID)
                    f.pack_forget()

        btn_map = ctk.CTkButton(
            btn_row, text="  🗺   Mapa de Riesgo  ",
            fg_color=C_ACCENT, hover_color=C_ACCENT_H, text_color="white",
            command=lambda: _activate(0), **_TAB_BTN)
        btn_map.pack(side="left", padx=(0, 10))

        btn_pred = ctk.CTkButton(
            btn_row, text="  🔬   Predicción y Evaluación  ",
            fg_color="#dbeafe", hover_color=C_BORDER, text_color=C_MID,
            command=lambda: _activate(1), **_TAB_BTN)
        btn_pred.pack(side="left", padx=(0, 10))

        btn_metrics = ctk.CTkButton(
            btn_row, text="  📈   Métricas del Modelo  ",
            fg_color="#dbeafe", hover_color=C_BORDER, text_color=C_MID,
            command=lambda: _activate(2), **_TAB_BTN)
        btn_metrics.pack(side="left")

        all_btns.extend([btn_map, btn_pred, btn_metrics])
        self._btn_pred = btn_pred

        # Construir contenido de pestañas
        build_map_tab(tab_map_frame, self)
        build_prediction_tab(tab_pred_frame, self)
        build_metrics_tab(tab_metrics_frame, self)

    # ── Carga de datos ────────────────────────────────────────

    def _load_data(self):
        try:
            self._set_progress(0.05, "Verificando datos geográficos…",
                               "Paso 1 de 4 — Departamentos")
            gdf_d = load_geodata(self._set_status)[0]

            self._set_progress(0.28, "Cargando municipios…",
                               "Paso 2 de 4 — Municipios")
            gdf_d, gdf_m = load_geodata(self._set_status)
            self.gdf_dept = gdf_d
            self.gdf_muni = gdf_m

            self._set_progress(0.55, "Procesando datos históricos de dengue…",
                               "Paso 3 de 4 — Datos epidemiológicos")
            dept_summary, muni_summary, country_climate = load_dengue_data()
            self._dept_summary    = dept_summary
            self._muni_summary    = muni_summary
            self._country_climate = country_climate

            self._set_progress(0.88, "Indexando municipios…",
                               "Paso 4 de 4 — Índice de búsqueda")
            self.data_ready = True
            self.after(0, self._on_data_ready)

        except Exception as exc:
            self._set_status(f"❌  Error al cargar datos: {exc}")
            self._set_progress(0.0, f"Error: {exc}", "Fallo al cargar datos")

    def _on_data_ready(self):
        self._set_progress(0.92, "Construyendo índice de municipios…",
                           "Paso 4 de 4 — Índice de búsqueda")
        self.update_idletasks()
        self._muni_key_map = build_muni_lookup(self.gdf_muni, self._muni_summary)

        depts = sorted(self.gdf_dept["NAME_1"].unique())
        self.dept_combo.configure(values=["Todos"] + depts)

        self._set_progress(1.0, "¡Datos cargados correctamente!", "Listo")
        self.update_idletasks()
        self.status_lbl.configure(text="")
        self.after(600, self._finish_loading)
        threading.Thread(target=self._prepare_model_transforms, daemon=True).start()

    def _finish_loading(self):
        self._hide_loading_overlay()
        self._render_departments()
        # Auto-cargar el CSV del dataset para mostrar análisis en Métricas
        try:
            from config import DENGUE_CSV
            if DENGUE_CSV.exists():
                import pandas as pd
                self.user_data = pd.read_csv(
                    DENGUE_CSV,
                    usecols=["departamento", "municipio", "year",
                             "casosconfirmados", "nivel_riesgo", "nivel_riesgo_label"],
                    engine="c",
                )
                # Usar nivel_riesgo numérico como fuente principal
                # y mapear a etiquetas Bortman
                self.user_data["nivel_riesgo_label"] = (
                    self.user_data["nivel_riesgo"]
                    .map({0: "exito", 1: "en_rango", 2: "epidemia"})
                    .fillna("en_rango")
                )
                self.lbl_file_status.configure(
                    text=f"Dataset activo: M5 ({len(self.user_data):,} registros)",
                    text_color="#22c55e")
                from ui.metrics_tab import _render_dataset_analysis
                _render_dataset_analysis(self)
        except Exception as e:
            print(f"Auto-load dataset error: {e}")

    # ── Modelo ML (Sergio) ────────────────────────────────────

    def _prepare_model_transforms(self):
        """Carga el modelo .pkl y ajusta PCA + Scaler desde el CSV."""
        try:
            from sklearn.decomposition import PCA
            from sklearn.preprocessing import StandardScaler
            import joblib as jl

            lag_cols = [
                'departamento', 'municipio', 'year', 'latitud', 'longitud',
                'elevacion', 'nivel_endemico', 'mes', 'mes_sin', 'mes_cos',
                'precipitacion_lag1', 'precipitacion_lag2', 'precipitacion_lag3',
                'dew_point_lag1', 'dew_point_lag2', 'dew_point_lag3',
                'casos_lag1', 'casos_lag2', 'casos_lag3',
                'riesgo_lag1', 'riesgo_lag2', 'riesgo_lag3',
                'tempmax_lag1', 'tempmin_lag1', 'tempmax_lag2', 'tempmin_lag2',
                'tempmax_lag3', 'tempmin_lag3', 'ndvi_lag1', 'ndvi_lag2', 'ndvi_lag3',
                'fenomeno_lag1_nina_mod', 'fenomeno_lag1_nina_sev',
                'fenomeno_lag1_nino_mod', 'fenomeno_lag1_nino_sev',
                'fenomeno_lag2_nina_mod', 'fenomeno_lag2_nina_sev',
                'fenomeno_lag2_nino_mod', 'fenomeno_lag2_nino_sev',
                'fenomeno_lag3_nina_mod', 'fenomeno_lag3_nina_sev',
                'fenomeno_lag3_nino_mod', 'fenomeno_lag3_nino_sev',
            ]
            df = pd.read_csv(DENGUE_CSV, usecols=lag_cols)
            _SENT = -2_147_483_648
            for c in ['tempmax_lag1','tempmin_lag1','tempmax_lag2','tempmin_lag2',
                      'tempmax_lag3','tempmin_lag3']:
                df[c] = df[c].replace(_SENT, float('nan'))
            for i in [1, 2, 3]:
                df[f'temp_avg_lag{i}'] = (df[f'tempmax_lag{i}'] + df[f'tempmin_lag{i}']) / 2

            pca_dict = {}
            for pca_col, src_cols in PCA_GROUPS:
                sub = df[src_cols].dropna()
                pca = PCA(n_components=1)
                pca.fit(sub)
                pca_dict[pca_col] = (pca, src_cols)
            self._model_pca = pca_dict

            df_cv = df[df['year'] <= 2020].copy()
            for pca_col, (pca, src_cols) in pca_dict.items():
                valid = df_cv[src_cols].notna().all(axis=1)
                vals  = np.zeros(len(df_cv))
                if valid.any():
                    vals[valid.values] = pca.transform(df_cv.loc[valid, src_cols]).ravel()
                df_cv[pca_col] = vals

            scale_cols = [c for c in MODEL_FEATURES if c != 'year']
            scaler = StandardScaler()
            scaler.fit(df_cv[scale_cols].fillna(0))
            self._model_scaler = scaler

            geo = (df[['departamento','municipio','latitud','longitud','elevacion','nivel_endemico']]
                   .drop_duplicates(subset=['departamento','municipio']))
            geo_lookup = {}
            for _, row in geo.iterrows():
                key = f"{normalizar(str(row['departamento']))}|{normalizar(str(row['municipio']))}"
                geo_lookup[key] = {
                    'lat':   float(row['latitud']),
                    'lon':   float(row['longitud']),
                    'elev':  float(row['elevacion']),
                    'nivel_endemico': float(row['nivel_endemico']) if pd.notna(row['nivel_endemico']) else 0.0,
                }
            self._muni_geo = geo_lookup
            self._model    = jl.load(MODEL_PKL)
            self.after(0, self._on_model_ready)

        except Exception as exc:
            self.after(0, lambda e=exc: self._on_model_error(str(e)))

    def _on_model_ready(self):
        if hasattr(self, '_pred_status_lbl'):
            self._pred_status_lbl.configure(
                text="✅  Modelo listo — complete el formulario y presione Predecir",
                text_color="#16a34a")
        if hasattr(self, '_pred_btn'):
            self._pred_btn.configure(state="normal")
        if hasattr(self, '_pred_dept_var') and self._muni_geo:
            self._muni_display_map = {}
            self._dept_muni_map    = {}
            self._dept_norm_map    = {}
            for key in self._muni_geo:
                dept_norm, muni_norm = key.split('|', 1)
                dept_display = dept_norm.replace('_', ' ').title()
                muni_display = muni_norm.replace('_', ' ').title()
                self._muni_display_map.setdefault(muni_display, []).append(key)
                self._dept_muni_map.setdefault(dept_display, set()).add(muni_display)
                self._dept_norm_map[dept_display] = dept_norm
            for dept in self._dept_muni_map:
                self._dept_muni_map[dept] = sorted(self._dept_muni_map[dept])
            dept_list = sorted(self._dept_muni_map.keys())
            if hasattr(self, '_pred_dept_box') and dept_list:
                self._pred_dept_var.set(dept_list[0])
                self._pred_dept_box.configure(values=dept_list)
                self._on_dept_selected()

    def _on_model_error(self, msg: str):
        if hasattr(self, '_pred_status_lbl'):
            self._pred_status_lbl.configure(
                text=f"⚠ Error cargando modelo: {msg[:80]}",
                text_color="#dc2626")

    def _on_dept_selected(self, *_):
        if not hasattr(self, '_pred_dept_var') or not hasattr(self, '_dept_muni_map'):
            return
        dept_display = self._pred_dept_var.get()
        munis = self._dept_muni_map.get(dept_display, [])
        if munis and hasattr(self, '_pred_muni_box'):
            self._pred_muni_box.configure(values=munis)
            self._pred_muni_var.set(munis[0])
            self._on_muni_selected()

    def _on_muni_selected(self, *_):
        if not hasattr(self, '_pred_muni_var') or not self._muni_geo:
            return
        muni_display = self._pred_muni_var.get()
        dept_display = self._pred_dept_var.get() if hasattr(self, '_pred_dept_var') else ''
        dept_norm    = getattr(self, '_dept_norm_map', {}).get(dept_display, '')
        keys = getattr(self, '_muni_display_map', {}).get(muni_display, [])
        if not keys:
            return
        key = next((k for k in keys if k.startswith(dept_norm + '|')), keys[0])
        geo = self._muni_geo[key]
        if hasattr(self, '_pred_lat_var'):  self._pred_lat_var.set(str(round(geo['lat'], 5)))
        if hasattr(self, '_pred_lon_var'):  self._pred_lon_var.set(str(round(geo['lon'], 5)))
        if hasattr(self, '_pred_elev_var'): self._pred_elev_var.set(str(int(geo['elev'])))
        if hasattr(self, '_pred_endemico_var'): self._pred_endemico_var.set(str(round(geo['nivel_endemico'], 2)))

    def _run_prediction(self):
        """Ejecuta el modelo ML real con los datos del formulario."""
        if self._model is None or self._model_scaler is None:
            return
        try:
            year = int(self._pred_year_var.get())
            mes  = int(self._pred_mes_var.get())
            mes_sin = math.sin(2 * math.pi * mes / 12)
            mes_cos = math.cos(2 * math.pi * mes / 12)
            lat  = float(self._pred_lat_var.get())
            lon  = float(self._pred_lon_var.get())
            elev = float(self._pred_elev_var.get())
            nivel_end = float(self._pred_endemico_var.get())
            prec  = [float(self._pred_prec_vars[i].get())  for i in range(3)]
            dew   = [float(self._pred_dew_vars[i].get())   for i in range(3)]
            casos = [float(self._pred_casos_vars[i].get()) for i in range(3)]
            riesgo_raw = [self._pred_riesgo_vars[i].get() for i in range(3)]
            riesgo_fix_map = {'Éxito': 0, 'En Rango': 1, 'Brote': 2, 
                              'Sin Riesgo': 0, 'Riesgo': 2}
            riesgo= [riesgo_fix_map.get(r, 0) for r in riesgo_raw]
            tmax  = [float(self._pred_tmax_vars[i].get())  for i in range(3)]
            tmin  = [float(self._pred_tmin_vars[i].get())  for i in range(3)]
            ndvi  = [float(self._pred_ndvi_vars[i].get())  for i in range(3)]
            temp_avg = [(tmax[i] + tmin[i]) / 2 for i in range(3)]
            enso_vals = [ENSO_INPUT_OPTIONS[self._pred_enso_vars[i].get()] for i in range(3)]

            raw_map = {
                'dew_point_lag1': dew[0],   'dew_point_lag2': dew[1],   'dew_point_lag3': dew[2],
                'casos_lag1':     casos[0], 'casos_lag2':     casos[1], 'casos_lag3':     casos[2],
                'riesgo_lag1':    riesgo[0],'riesgo_lag2':    riesgo[1],'riesgo_lag3':    riesgo[2],
                'temp_avg_lag1':  temp_avg[0],'temp_avg_lag2':temp_avg[1],'temp_avg_lag3':temp_avg[2],
                'ndvi_lag1':      ndvi[0],  'ndvi_lag2':      ndvi[1],  'ndvi_lag3':      ndvi[2],
            }
            pca_out = {}
            for pca_col, (pca, src_cols) in self._model_pca.items():
                vals = np.array([[raw_map[c] for c in src_cols]])
                pca_out[pca_col] = float(pca.transform(vals)[0, 0])

            def _enso(lag_idx, which):
                return enso_vals[lag_idx][which]

            row = {
                'year': year, 'mes': mes, 'longitud': lon, 'latitud': lat,
                'elevacion': elev, 'nivel_endemico': nivel_end,
                'mes_sin': mes_sin, 'mes_cos': mes_cos,
                'precipitacion_lag1': prec[0], 'precipitacion_lag2': prec[1], 'precipitacion_lag3': prec[2],
                'fenomeno_lag1_nina_mod': _enso(0,0), 'fenomeno_lag1_nina_sev': _enso(0,1),
                'fenomeno_lag1_nino_mod': _enso(0,2), 'fenomeno_lag1_nino_sev': _enso(0,3),
                'fenomeno_lag2_nina_mod': _enso(1,0), 'fenomeno_lag2_nina_sev': _enso(1,1),
                'fenomeno_lag2_nino_mod': _enso(1,2), 'fenomeno_lag2_nino_sev': _enso(1,3),
                'fenomeno_lag3_nina_mod': _enso(2,0), 'fenomeno_lag3_nina_sev': _enso(2,1),
                'fenomeno_lag3_nino_mod': _enso(2,2), 'fenomeno_lag3_nino_sev': _enso(2,3),
                **pca_out,
            }
            X = pd.DataFrame([row])[MODEL_FEATURES]
            X_scaled = X.copy()
            scale_cols = [c for c in MODEL_FEATURES if c != 'year']
            X_scaled[scale_cols] = self._model_scaler.transform(X[scale_cols])
            pred  = int(self._model.predict(X_scaled)[0])
            proba = self._model.predict_proba(X_scaled)[0]
            label_map = {0: 'Éxito', 1: 'En Rango', 2: 'Brote'}
            label = label_map.get(pred, 'En Rango')
            conf  = float(proba[pred]) * 100
            self.after(0, lambda: self._show_prediction_result(label, conf, proba))
        except Exception as exc:
            self.after(0, lambda e=exc: self._show_prediction_error(str(e)))

    def _show_prediction_result(self, label: str, conf: float, proba):
        fg = RISK_LABEL_FG.get(label, C_DARK)
        bg = {"Éxito": "#f0fdf4", "En Rango": "#fefce8", "Brote": "#fff1f2"}.get(label, "#f8faff")
        self._pred_result_card.configure(fg_color=bg)
        self._pred_result_icon.configure(text_color=fg)
        self._pred_result_lbl.configure(text=label, text_color=fg)
        self._pred_result_conf.configure(text=f"Confianza: {conf:.1f}%", text_color=fg)
        self._pred_result_proba.configure(
            text=f"Éxito {proba[0]*100:.1f}%  ·  En Rango {proba[1]*100:.1f}%  ·  Brote {proba[2]*100:.1f}%",
            text_color=C_MID)

    def _show_prediction_error(self, msg: str):
        self._pred_result_card.configure(fg_color="#fff1f2")
        self._pred_result_icon.configure(text_color="#dc2626")
        self._pred_result_lbl.configure(text="Error", text_color="#dc2626")
        self._pred_result_conf.configure(text=msg[:120], text_color="#dc2626")
        self._pred_result_proba.configure(text="", text_color=C_MID)

    # ── Módulo de ingesta (Laura) ─────────────────────────────

    def _import_user_data(self):
        file_path = filedialog.askopenfilename(
            title="Seleccionar datos (M1-M5)",
            filetypes=[("CSV", "*.csv"), ("Excel", "*.xlsx *.xls")])
        if not file_path:
            return
        try:
            path = Path(file_path)
            df   = pd.read_csv(file_path) if path.suffix == ".csv" else pd.read_excel(file_path)
            required_es = ["municipio", "departamento", "nivel_riesgo"]
            if not all(c in df.columns for c in required_es):
                messagebox.showwarning("Columnas faltantes",
                    f"El archivo no tiene las columnas esperadas: {required_es}")
            self.user_data = df
            self.lbl_file_status.configure(
                text=f"✅ Cargado: {path.name} ({len(df):,} filas)",
                text_color="#22c55e")
            # Refrescar análisis en métricas
            _render_dataset_analysis(self)
            messagebox.showinfo("Datos cargados",
                f"✅ {path.name} cargado ({len(df):,} filas).\nVe a la pestaña Métricas para ver el análisis.")
        except Exception as e:
            messagebox.showerror("Error de ingesta", f"No se pudo leer el archivo:\n{e}")

    def _run_prediction_map(self):
        """Actualiza el mapa con los datos del CSV cargado."""
        if not self.data_ready:
            return
        if self.view_mode == "municipalities" and self.active_dept:
            self._render_municipalities(self.active_dept)
        else:
            self._render_departments()
        # Refrescar análisis en pestaña de métricas
        try:
            from ui.metrics_tab import _render_dataset_analysis
            _render_dataset_analysis(self)
        except Exception:
            pass

    # ── Renderizado del mapa ──────────────────────────────────

    def _label_for_period(self, entry: dict, tf: str) -> str:
        if not entry:
            return "En Rango"
        yr = entry.get("year_risks", {})
        mr = entry.get("month_risks", {})
        if tf == TF_HISTORICO:
            return entry.get("mode_label", "En Rango")
        if tf == TF_LAST5:
            start  = HISTORY_END_YEAR - 4
            labels = [yr[y] for y in range(start, HISTORY_END_YEAR + 1) if y in yr]
            return Counter(labels).most_common(1)[0][0] if labels else entry.get("mode_label", "En Rango")
        if tf == TF_LAST_YEAR:
            labels = [mr[(HISTORY_END_YEAR, m)] for m in range(1, 13) if (HISTORY_END_YEAR, m) in mr]
            return Counter(labels).most_common(1)[0][0] if labels else yr.get(HISTORY_END_YEAR, "En Rango")
        for m_num, m_name in MONTH_NAMES.items():
            if tf == f"{m_name} {HISTORY_END_YEAR}":
                return mr.get((HISTORY_END_YEAR, m_num), "En Rango")
        return entry.get("mode_label", "En Rango")

    def _render_departments(self):
        if not self.data_ready:
            return
        tf  = self.var_time.get()
        gdf = self.gdf_dept.copy()

        def dept_risk_label(gadm_name: str) -> str:
            entry = self._dept_summary.get(normalizar(gadm_name))
            return self._label_for_period(entry, tf)

        gdf["color"] = gdf["NAME_1"].apply(
            lambda n: RISK_LABEL_COLORS.get(dept_risk_label(n), "#fde047"))

        self.ax.clear()
        self.ax.set_facecolor("white")
        self.fig.patch.set_facecolor("white")
        gdf.plot(ax=self.ax, color=gdf["color"].tolist(),
                 alpha=0.88, edgecolor="#64748b", linewidth=0.75)
        self.ax.set_aspect("equal", adjustable="datalim")
        self.ax.set_axis_off()
        self.fig.subplots_adjust(left=0, right=1, top=1, bottom=0)
        self.canvas.draw()

        if self._home_xlim is None:
            self._home_xlim = self.ax.get_xlim()
            self._home_ylim = self.ax.get_ylim()

        self.view_mode   = "departments"
        self.active_dept = None
        self.active_muni = None
        self.back_btn.pack_forget()
        self.map_title.configure(text="Distribución Geográfica — Departamentos")
        self.map_sub.configure(text="Pasa el cursor · Clic para explorar municipios")
        self.status_lbl.configure(text="")

        risk_labels = gdf["NAME_1"].apply(dept_risk_label)
        update_kpis(self, len(gdf),
                    int((risk_labels == "Brote").sum()),
                    int((risk_labels == "En Rango").sum()))
        self._update_table(sorted(gdf["NAME_1"].tolist()), "Colombia", "department")

    def _render_municipalities(self, dept_name: str):
        if not self.data_ready:
            return
        hide_tooltip(self)
        tf  = self.var_time.get()
        gdf = self.gdf_muni[self.gdf_muni["NAME_1"] == dept_name].copy()
        if gdf.empty:
            return
        dept_norm = normalizar(dept_name)

        def muni_risk_label(gadm_name: str) -> str:
            entry = self._get_muni_entry(dept_norm, gadm_name)
            return self._label_for_period(entry, tf)

        gdf["color"] = gdf["NAME_2"].apply(
            lambda n: RISK_LABEL_COLORS.get(muni_risk_label(n), "#fde047"))

        self.ax.clear()
        self.ax.set_facecolor("white")
        self.fig.patch.set_facecolor("white")
        gdf.plot(ax=self.ax, color=gdf["color"].tolist(),
                 alpha=0.88, edgecolor="#64748b", linewidth=0.5)
        self.ax.set_aspect("equal", adjustable="datalim")
        # Sin etiquetas fijas — el tooltip reemplaza esta función
        # (evita nombres sobrepuestos en municipios pequeños)
        self.ax.set_axis_off()
        self.fig.subplots_adjust(left=0, right=1, top=1, bottom=0)
        self.canvas.draw()

        self.view_mode   = "municipalities"
        self.active_dept = dept_name
        self.back_btn.pack(side="right", padx=4)
        self.map_title.configure(text=f"Municipios — {dept_name}")
        self.map_sub.configure(text="Haz clic en cualquier parte para volver a departamentos")
        self.status_lbl.configure(text="")

        risk_labels = gdf["NAME_2"].apply(muni_risk_label)
        update_kpis(self, len(gdf),
                    int((risk_labels == "Brote").sum()),
                    int((risk_labels == "En Rango").sum()))
        self._update_table(sorted(gdf["NAME_2"].tolist()), dept_name, "municipality")

    def _get_muni_entry(self, dept_norm: str, gadm_muni_name: str):
        muni_norm = normalizar(gadm_muni_name)
        entry = self._muni_summary.get(f"{dept_norm}|{muni_norm}")
        if entry:
            return entry
        mapped = self._muni_key_map.get(dept_norm, {}).get(muni_norm)
        if mapped:
            return self._muni_summary.get(f"{dept_norm}|{mapped}")
        return None

    def _update_table(self, names: list[str], scope: str, level: str = "department"):
        """Actualiza la tabla usando datos reales del CSV."""
        from config import TF_HISTORICO, TF_LAST5, TF_LAST_YEAR, HISTORY_END_YEAR, MONTH_NAMES
        tf = self.var_time.get()
        self.table_title.configure(text=f"Vista de datos — {scope}  ({tf})")
        self._rebuild_tree(tf)

        def get_entry(name: str):
            if level == "department":
                return self._dept_summary.get(normalizar(name))
            dept_norm = normalizar(self.active_dept) if self.active_dept else ""
            return self._get_muni_entry(dept_norm, name)

        for i, name in enumerate(names):
            parity = "even" if i % 2 == 0 else "odd"
            entry  = get_entry(name)
            yr  = entry.get("year_risks", {}) if entry else {}
            yc  = entry.get("years", {})       if entry else {}
            mr  = entry.get("month_risks", {}) if entry else {}
            mc  = entry.get("months", {})       if entry else {}

            if tf == TF_HISTORICO:
                years  = list(range(2010, HISTORY_END_YEAR + 1))
                cases  = [yc.get(y, 0) for y in years]
                trend_str, trend_tag = self._compute_trend(cases)
                end_risk = yr.get(HISTORY_END_YEAR, "En Rango")
                row_tag  = f"{parity}_{RISK_LABEL_TAG.get(end_risk, 'normal')}"
                tags     = (row_tag, trend_tag) if trend_tag else (row_tag,)
                values   = (name, *[f"{c:,}" for c in cases], trend_str)
            elif tf == TF_LAST5:
                years  = list(range(HISTORY_END_YEAR - 4, HISTORY_END_YEAR + 1))
                cases  = [yc.get(y, 0) for y in years]
                trend_str, trend_tag = self._compute_trend(cases)
                end_risk = yr.get(HISTORY_END_YEAR, "En Rango")
                row_tag  = f"{parity}_{RISK_LABEL_TAG.get(end_risk, 'normal')}"
                tags     = (row_tag, trend_tag) if trend_tag else (row_tag,)
                interleaved = []
                for y, c in zip(years, cases):
                    interleaved += [yr.get(y, "En Rango"), f"{c:,}"]
                values = (name, *interleaved, trend_str)
            elif tf == TF_LAST_YEAR:
                cases = [mc.get((HISTORY_END_YEAR, m), 0) for m in range(1, 13)]
                trend_str, trend_tag = self._compute_trend(cases)
                end_risk = yr.get(HISTORY_END_YEAR, "En Rango")
                row_tag  = f"{parity}_{RISK_LABEL_TAG.get(end_risk, 'normal')}"
                tags     = (row_tag, trend_tag) if trend_tag else (row_tag,)
                interleaved = []
                for m, c in enumerate(cases, 1):
                    interleaved += [mr.get((HISTORY_END_YEAR, m), "En Rango"), f"{c:,}"]
                values = (name, *interleaved, trend_str)
            else:
                m_num = next((mn for mn, mname in MONTH_NAMES.items()
                              if tf == f"{mname} {HISTORY_END_YEAR}"), None)
                risk_lbl  = mr.get((HISTORY_END_YEAR, m_num), "En Rango") if m_num else "En Rango"
                cases_val = mc.get((HISTORY_END_YEAR, m_num), 0) if m_num else 0
                row_tag   = f"{parity}_{RISK_LABEL_TAG.get(risk_lbl, 'normal')}"
                tags      = (row_tag,)
                values    = (name, risk_lbl, f"{cases_val:,}")

            self.tree.insert("", "end", values=values, tags=tags)

    @staticmethod
    def _compute_trend(cases: list[int]) -> tuple[str, str]:
        valid = [c for c in cases if c > 0]
        if len(valid) < 2:
            return "— N/A", ""
        ratio = valid[-1] / valid[0] if valid[0] > 0 else 1.0
        if ratio > 1.15:   return "▲ Aumentando", "trend_up"
        elif ratio < 0.85: return "▼ Disminuyendo", "trend_dn"
        else:              return "→ Estable", "trend_st"

    def _rebuild_tree(self, tf: str):
        """Reconstruye las columnas de la tabla según el período seleccionado."""
        from config import TF_HISTORICO, TF_LAST5, TF_LAST_YEAR, HISTORY_END_YEAR, MONTH_NAMES
        if tf == TF_HISTORICO:
            years = list(range(2010, HISTORY_END_YEAR + 1))
            cols  = {"region": ("Región", 160), **{str(y): (str(y), 70) for y in years},
                     "trend": ("Tendencia", 100)}
        elif tf == TF_LAST5:
            years = list(range(HISTORY_END_YEAR - 4, HISTORY_END_YEAR + 1))
            cols  = {"region": ("Región", 160)}
            for y in years:
                cols[f"r{y}"] = (f"R {y}", 55)
                cols[f"c{y}"] = (f"Casos {y}", 70)
            cols["trend"] = ("Tendencia", 100)
        elif tf == TF_LAST_YEAR:
            cols = {"region": ("Región", 160)}
            for m in range(1, 13):
                cols[f"r{m}"] = (MONTH_NAMES[m][:3], 45)
                cols[f"c{m}"] = (f"C{m}", 50)
            cols["trend"] = ("Tendencia", 100)
        else:
            cols = {"region": ("Región", 160), "risk": ("Riesgo", 100),
                    "cases": ("Casos", 80)}

        for item in self.tree.get_children():
            self.tree.delete(item)
        col_keys = list(cols.keys())
        self.tree.configure(columns=col_keys)
        for col, (label, width) in cols.items():
            self.tree.heading(col, text=label)
            self.tree.column(col, width=width,
                             anchor="w" if col == "region" else "center",
                             stretch=(col == "region"))

    # ── Interacción con el mapa ───────────────────────────────

    def _on_dept_select(self, *_):
        if not self.data_ready:
            return
        dept = self.var_dept.get()
        if dept and dept != "Todos":
            self._render_municipalities(dept)
        else:
            self._render_departments()

    def _on_timeframe_change(self, *_):
        if not self.data_ready:
            return
        if self.view_mode == "municipalities" and self.active_dept:
            self._render_municipalities(self.active_dept)
        else:
            self._render_departments()

    def _on_mpl_resize(self, event):
        self.fig.subplots_adjust(left=0, right=1, top=1, bottom=0)

    def _on_map_press(self, event):
        if event.inaxes != self.ax or event.xdata is None:
            return
        self._pan_start_px  = (event.x, event.y)
        self._pan_start_lim = (self.ax.get_xlim(), self.ax.get_ylim())
        self._did_drag      = False

    def _on_map_motion(self, event):
        if self._pan_start_px is not None and event.button == 1:
            if event.xdata is None:
                return
            dx_px = event.x - self._pan_start_px[0]
            dy_px = event.y - self._pan_start_px[1]
            if abs(dx_px) < 3 and abs(dy_px) < 3:
                return
            self._did_drag = True
            xlim0, ylim0 = self._pan_start_lim
            bbox    = self.ax.get_window_extent()
            dx_data = -dx_px / bbox.width  * (xlim0[1] - xlim0[0])
            dy_data = -dy_px / bbox.height * (ylim0[1] - ylim0[0])
            self.ax.set_xlim(xlim0[0] + dx_data, xlim0[1] + dx_data)
            self.ax.set_ylim(ylim0[0] + dy_data, ylim0[1] + dy_data)
            self.canvas.draw_idle()
            return

        if not self.data_ready or event.xdata is None or event.inaxes != self.ax:
            hide_tooltip(self)
            return

        # Tooltip en vista de municipios
        if self.view_mode == "municipalities":
            click_pt   = Point(event.xdata, event.ydata)
            gdf        = self.gdf_muni[self.gdf_muni["NAME_1"] == self.active_dept]
            candidates = list(gdf.sindex.intersection(click_pt.bounds))
            muni_name  = None
            if candidates:
                hits = gdf.iloc[candidates]
                hits = hits[hits.geometry.contains(click_pt)]
                if not hits.empty:
                    muni_name = hits.iloc[0]["NAME_2"]
            if muni_name is None:
                hide_tooltip(self)
                return
            if muni_name != self._tt_last:
                dept_norm = normalizar(self.active_dept)
                entry     = self._get_muni_entry(dept_norm, muni_name)
                risk_lbl  = self._label_for_period(entry, self.var_time.get()) if entry else "En Rango"
                cases_val = entry.get("years", {}).get(HISTORY_END_YEAR, 0) if entry else 0
                cw        = self.canvas.get_tk_widget()
                x_screen  = cw.winfo_rootx() + int(event.x)
                y_screen  = cw.winfo_rooty() + int(cw.winfo_height() - event.y)
                show_tooltip(self, muni_name, risk_lbl, cases_val, x_screen, y_screen)
            return

        if self.view_mode != "departments":
            hide_tooltip(self)
            return

        click_pt   = Point(event.xdata, event.ydata)
        gdf        = self.gdf_dept
        candidates = list(gdf.sindex.intersection(click_pt.bounds))
        dept_name  = None
        if candidates:
            hits = gdf.iloc[candidates]
            hits = hits[hits.geometry.contains(click_pt)]
            if not hits.empty:
                dept_name = hits.iloc[0]["NAME_1"]

        if dept_name is None:
            hide_tooltip(self)
            return

        if dept_name != self._tt_last:
            entry    = self._dept_summary.get(normalizar(dept_name))
            risk_lbl = self._label_for_period(entry, self.var_time.get()) if entry else "En Rango"
            cases_23 = entry.get("years", {}).get(HISTORY_END_YEAR, 0) if entry else 0
            cw       = self.canvas.get_tk_widget()
            x_screen = cw.winfo_rootx() + int(event.x)
            y_screen = cw.winfo_rooty() + int(cw.winfo_height() - event.y)
            show_tooltip(self, dept_name, risk_lbl, cases_23, x_screen, y_screen)

    def _on_map_release(self, event):
        if not self.data_ready or event.inaxes != self.ax or event.xdata is None:
            self._pan_start_px = None
            return
        if not self._did_drag:
            if self.view_mode == "municipalities":
                self._render_departments()
            else:
                click_pt   = Point(event.xdata, event.ydata)
                gdf        = self.gdf_dept
                candidates = list(gdf.sindex.intersection(click_pt.bounds))
                if candidates:
                    hits = gdf.iloc[candidates]
                    hits = hits[hits.geometry.contains(click_pt)]
                    if not hits.empty:
                        self._render_municipalities(hits.iloc[0]["NAME_1"])
        self._pan_start_px = None

    def _on_map_scroll(self, event):
        if event.inaxes != self.ax:
            return
        factor = 0.80 if event.button == "up" else 1.25
        self._zoom_around(event.xdata, event.ydata, factor)

    # ── Zoom ─────────────────────────────────────────────────

    def _zoom_around(self, cx, cy, factor):
        xlim = self.ax.get_xlim()
        ylim = self.ax.get_ylim()
        self.ax.set_xlim(cx + (xlim[0] - cx) * factor, cx + (xlim[1] - cx) * factor)
        self.ax.set_ylim(cy + (ylim[0] - cy) * factor, cy + (ylim[1] - cy) * factor)
        self.canvas.draw_idle()

    def _zoom_in(self):
        cx, cy = sum(self.ax.get_xlim())/2, sum(self.ax.get_ylim())/2
        self._zoom_around(cx, cy, 0.70)

    def _zoom_out(self):
        cx, cy = sum(self.ax.get_xlim())/2, sum(self.ax.get_ylim())/2
        self._zoom_around(cx, cy, 1.40)

    def _zoom_reset(self):
        if self._home_xlim is not None:
            self.ax.set_xlim(self._home_xlim)
            self.ax.set_ylim(self._home_ylim)
            self.canvas.draw_idle()

    def _go_back(self):
        self._render_departments()

    def _set_status(self, msg: str):
        def _update():
            if hasattr(self, 'status_lbl'):
                self.status_lbl.configure(text=msg)
            if hasattr(self, "_load_msg_lbl"):
                self._load_msg_lbl.configure(text=msg)
        self.after(0, _update)


if __name__ == "__main__":
    app = DengueDashboard()
    app.mainloop()
