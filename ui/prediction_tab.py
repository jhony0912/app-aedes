# ============================================================
# ui/prediction_tab.py — Pestaña "Predicción y Evaluación"
# Contiene: formulario de predicción real con modelo LightGBM
# y tabla de métricas por clase.
# Integrado desde el app.py de Sergio Salas.
# ============================================================

import math
import tkinter as tk

import customtkinter as ctk
import numpy as np
import pandas as pd

from config import (
    C_BG, C_PANEL, C_BORDER, C_ACCENT, C_ACCENT_H,
    C_DARK, C_MID, C_LIGHT, FONT,
    RIESGO_INPUT_MAP, ENSO_INPUT_OPTIONS,
    MODEL_METRICS_CSV, MODEL_FEATURES,
)


def build_prediction_tab(parent, dashboard) -> None:
    """Construye la pestaña de Predicción y Evaluación."""
    # Leer métricas del mejor modelo desde el CSV
    _m = _load_best_metrics()

    def _field(parent, label, var, row, col, width=90, readonly=False):
        ctk.CTkLabel(parent, text=label, font=ctk.CTkFont(FONT, 10),
                     text_color=C_MID, anchor="w").grid(
            row=row, column=col, sticky="w", padx=(0, 8), pady=(6, 0))
        e = ctk.CTkEntry(parent, textvariable=var, width=width,
                         fg_color=C_PANEL if not readonly else C_BG,
                         text_color=C_DARK, border_color=C_BORDER,
                         corner_radius=8, height=30,
                         state="normal" if not readonly else "readonly",
                         font=ctk.CTkFont(FONT, 11))
        e.grid(row=row+1, column=col, sticky="ew", padx=(0, 8), pady=(2, 0))
        return e

    def _combo(parent, label, var, values, row, col, width=90):
        ctk.CTkLabel(parent, text=label, font=ctk.CTkFont(FONT, 10),
                     text_color=C_MID, anchor="w").grid(
            row=row, column=col, sticky="w", padx=(0, 8), pady=(6, 0))
        cb = ctk.CTkComboBox(parent, variable=var, values=values,
                             state="readonly", width=width,
                             fg_color=C_PANEL, border_color=C_BORDER,
                             button_color=C_BORDER, button_hover_color=C_ACCENT,
                             text_color=C_DARK, dropdown_fg_color=C_PANEL,
                             dropdown_text_color=C_DARK, dropdown_hover_color=C_BG,
                             corner_radius=8, font=ctk.CTkFont(FONT, 11))
        cb.grid(row=row+1, column=col, sticky="ew", padx=(0, 8), pady=(2, 0))
        return cb

    def _section_hdr(parent, text, row_start):
        ctk.CTkFrame(parent, fg_color=C_BORDER, corner_radius=0,
                     height=1).grid(row=row_start, column=0, columnspan=4,
                                    sticky="ew", pady=(10, 4))
        ctk.CTkLabel(parent, text=text, font=ctk.CTkFont(FONT, 11, "bold"),
                     text_color=C_ACCENT, anchor="w").grid(
            row=row_start+1, column=0, columnspan=4,
            sticky="w", padx=2, pady=(0, 4))

    # ── Layout exterior ───────────────────────────────────────
    outer = ctk.CTkFrame(parent, fg_color="transparent", corner_radius=0)
    outer.pack(fill="both", expand=True, padx=24, pady=(8, 8))
    outer.grid_rowconfigure(0, weight=0)
    outer.grid_rowconfigure(1, weight=1)
    outer.grid_columnconfigure(0, weight=1)

    metric_row = None  # métricas globales eliminadas de esta pestaña

    # ── Encabezado del modelo ─────────────────────────────────
    info_card = ctk.CTkFrame(outer, fg_color=C_PANEL, corner_radius=12,
                             border_width=1, border_color=C_BORDER, height=48)
    info_card.grid(row=0, column=0, sticky="ew", pady=(0, 12))
    info_card.pack_propagate(False)

    info_inner = ctk.CTkFrame(info_card, fg_color="transparent", corner_radius=0)
    info_inner.place(relx=0.5, rely=0.5, anchor="center", relwidth=1)

    ctk.CTkLabel(info_inner,
                 text=f"🔬  Modelo: {_m.get('modelo','—')}  ·  Imputación: {_m.get('metodo','—')}  ·  Modo: {_m.get('modo','—')}",
                 font=ctk.CTkFont(FONT, 13, "bold"),
                 text_color=C_DARK).pack(side="left", padx=16)
    ctk.CTkLabel(info_inner,
                 text=f"Entrenado: {_m.get('timestamp','—')}  ·  Duración: {_m.get('duracion',0):.1f}s",
                 font=ctk.CTkFont(FONT, 11),
                 text_color=C_MID).pack(side="right", padx=16)

    # ── Split: formulario | resultado + métricas ──────────────
    split = ctk.CTkFrame(outer, fg_color="transparent", corner_radius=0)
    split.grid(row=1, column=0, sticky="nsew")
    split.grid_rowconfigure(0, weight=1)
    split.grid_columnconfigure(0, weight=2)
    split.grid_columnconfigure(1, weight=3)

    # ── Formulario de predicción ──────────────────────────────
    form_card = ctk.CTkFrame(split, fg_color=C_PANEL, corner_radius=16,
                             border_width=1, border_color=C_BORDER)
    form_card.grid(row=0, column=0, sticky="nsew", padx=(0, 10))

    form_hdr = ctk.CTkFrame(form_card, fg_color="transparent", corner_radius=0)
    form_hdr.pack(fill="x", padx=20, pady=(16, 4))
    ctk.CTkLabel(form_hdr, text="📋  Formulario de Predicción",
                 font=ctk.CTkFont(FONT, 15, "bold"),
                 text_color=C_DARK).pack(side="left")

    dashboard._pred_status_lbl = ctk.CTkLabel(
        form_card,
        text="⏳  Cargando modelo — espere un momento…",
        font=ctk.CTkFont(FONT, 10, slant="italic"),
        text_color=C_MID)
    dashboard._pred_status_lbl.pack(anchor="w", padx=20, pady=(0, 6))
    ctk.CTkFrame(form_card, fg_color=C_BORDER, corner_radius=0, height=1).pack(fill="x")

    form_scroll = ctk.CTkScrollableFrame(form_card, fg_color="transparent",
                                         corner_radius=0,
                                         scrollbar_button_color=C_BORDER,
                                         scrollbar_button_hover_color=C_ACCENT)
    form_scroll.pack(fill="both", expand=True, padx=8, pady=8)

    fg = form_scroll
    for ci in range(4):
        fg.grid_columnconfigure(ci, weight=1)

    # Ubicación
    ctk.CTkLabel(fg, text="📍  Ubicación", font=ctk.CTkFont(FONT, 11, "bold"),
                 text_color=C_ACCENT, anchor="w").grid(
        row=0, column=0, columnspan=4, sticky="w", padx=2, pady=(8, 4))

    ctk.CTkLabel(fg, text="Departamento", font=ctk.CTkFont(FONT, 10),
                 text_color=C_MID, anchor="w").grid(
        row=1, column=0, columnspan=2, sticky="w", padx=(0, 8), pady=(4, 0))
    ctk.CTkLabel(fg, text="Municipio", font=ctk.CTkFont(FONT, 10),
                 text_color=C_MID, anchor="w").grid(
        row=1, column=2, columnspan=2, sticky="w", pady=(4, 0))

    dashboard._pred_dept_var = tk.StringVar(value="Cargando…")
    dashboard._pred_dept_box = ctk.CTkComboBox(
        fg, variable=dashboard._pred_dept_var, values=["Cargando…"],
        state="readonly", fg_color=C_PANEL, border_color=C_BORDER,
        button_color=C_BORDER, button_hover_color=C_ACCENT,
        text_color=C_DARK, dropdown_fg_color=C_PANEL,
        dropdown_text_color=C_DARK, dropdown_hover_color=C_BG,
        corner_radius=8, font=ctk.CTkFont(FONT, 11),
        command=dashboard._on_dept_selected)
    dashboard._pred_dept_box.grid(row=2, column=0, columnspan=2, sticky="ew",
                                   padx=(0, 8), pady=(2, 0))

    dashboard._pred_muni_var = tk.StringVar(value="Cargando…")
    dashboard._pred_muni_box = ctk.CTkComboBox(
        fg, variable=dashboard._pred_muni_var, values=["Cargando…"],
        state="readonly", fg_color=C_PANEL, border_color=C_BORDER,
        button_color=C_BORDER, button_hover_color=C_ACCENT,
        text_color=C_DARK, dropdown_fg_color=C_PANEL,
        dropdown_text_color=C_DARK, dropdown_hover_color=C_BG,
        corner_radius=8, font=ctk.CTkFont(FONT, 11),
        command=dashboard._on_muni_selected)
    dashboard._pred_muni_box.grid(row=2, column=2, columnspan=2, sticky="ew",
                                   pady=(2, 0))

    dashboard._pred_lat_var      = tk.StringVar(value="0")
    dashboard._pred_lon_var      = tk.StringVar(value="0")
    dashboard._pred_elev_var     = tk.StringVar(value="0")
    dashboard._pred_endemico_var = tk.StringVar(value="0")

    _field(fg, "Latitud",        dashboard._pred_lat_var,      3, 0, readonly=True)
    _field(fg, "Longitud",       dashboard._pred_lon_var,      3, 1, readonly=True)
    _field(fg, "Elevación (m)",  dashboard._pred_elev_var,     3, 2, readonly=True)
    _field(fg, "Nivel endémico", dashboard._pred_endemico_var, 3, 3)

    # Período
    _section_hdr(fg, "🗓  Período de Predicción", 5)
    dashboard._pred_year_var = tk.StringVar(value="2025")
    dashboard._pred_mes_var  = tk.StringVar(value="6")
    _field(fg, "Año", dashboard._pred_year_var, 7, 0, width=80)
    _combo(fg, "Mes", dashboard._pred_mes_var, [str(m) for m in range(1, 13)], 7, 1, width=80)

    # Lags
    dashboard._pred_casos_vars  = []
    dashboard._pred_riesgo_vars = []
    dashboard._pred_prec_vars   = []
    dashboard._pred_tmax_vars   = []
    dashboard._pred_tmin_vars   = []
    dashboard._pred_dew_vars    = []
    dashboard._pred_ndvi_vars   = []
    dashboard._pred_enso_vars   = []

    base_row = 9
    for lag_i, lag_label in enumerate(
            ["Mes anterior (lag 1)", "2 meses atrás (lag 2)", "3 meses atrás (lag 3)"]):

        r0 = base_row + lag_i * 6
        _section_hdr(fg, f"📊  {lag_label}", r0)

        casos_v  = tk.StringVar(value="0")
        riesgo_v = tk.StringVar(value="Éxito")
        prec_v   = tk.StringVar(value="0")
        tmax_v   = tk.StringVar(value="25")
        tmin_v   = tk.StringVar(value="18")
        dew_v    = tk.StringVar(value="15")
        ndvi_v   = tk.StringVar(value="0.3")
        enso_v   = tk.StringVar(value="No afectación")

        dashboard._pred_casos_vars.append(casos_v)
        dashboard._pred_riesgo_vars.append(riesgo_v)
        dashboard._pred_prec_vars.append(prec_v)
        dashboard._pred_tmax_vars.append(tmax_v)
        dashboard._pred_tmin_vars.append(tmin_v)
        dashboard._pred_dew_vars.append(dew_v)
        dashboard._pred_ndvi_vars.append(ndvi_v)
        dashboard._pred_enso_vars.append(enso_v)

        inner_r = r0 + 2
        _field(fg, "Casos confirmados",   casos_v,  inner_r, 0)
        _combo(fg, "Nivel de riesgo",     riesgo_v,
               ['Éxito', 'En Rango', 'Brote'], inner_r, 1)
        _field(fg, "Precipitación (mm)",  prec_v,   inner_r, 2)
        _combo(fg, "ENSO",               enso_v,
               list(ENSO_INPUT_OPTIONS.keys()), inner_r, 3)

        inner_r2 = inner_r + 2
        _field(fg, "Temp. máx (°C)",      tmax_v,  inner_r2, 0)
        _field(fg, "Temp. mín (°C)",      tmin_v,  inner_r2, 1)
        _field(fg, "Punto de rocío (°C)", dew_v,   inner_r2, 2)
        _field(fg, "NDVI",                ndvi_v,  inner_r2, 3)

    # Botón predecir
    btn_row = base_row + 3 * 6
    dashboard._pred_btn = ctk.CTkButton(
        fg, text="⚡  Predecir",
        font=ctk.CTkFont(FONT, 13, "bold"),
        fg_color=C_ACCENT, hover_color=C_ACCENT_H,
        text_color="white", corner_radius=10, height=40,
        state="disabled",
        command=dashboard._run_prediction)
    dashboard._pred_btn.grid(row=btn_row, column=0, columnspan=4,
                              sticky="ew", pady=(16, 8))

    # ── Panel derecho: resultado + métricas por clase ─────────
    right_panel = ctk.CTkFrame(split, fg_color="transparent", corner_radius=0)
    right_panel.grid(row=0, column=1, sticky="nsew")
    right_panel.grid_rowconfigure(0, weight=0)
    right_panel.grid_rowconfigure(1, weight=1)
    right_panel.grid_columnconfigure(0, weight=1)

    # Tarjeta de resultado
    dashboard._pred_result_card = ctk.CTkFrame(
        right_panel, fg_color=C_BG, corner_radius=16,
        border_width=1, border_color=C_BORDER, height=140)
    dashboard._pred_result_card.grid(row=0, column=0, sticky="ew", pady=(0, 10))
    dashboard._pred_result_card.pack_propagate(False)

    res_inner = ctk.CTkFrame(dashboard._pred_result_card,
                              fg_color="transparent", corner_radius=0)
    res_inner.place(relx=0.5, rely=0.5, anchor="center", relwidth=1)

    dashboard._pred_result_icon = ctk.CTkLabel(
        res_inner, text="⚡", font=ctk.CTkFont(FONT, 38), text_color=C_MID)
    dashboard._pred_result_icon.pack(side="left", padx=(24, 12))

    res_text = ctk.CTkFrame(res_inner, fg_color="transparent", corner_radius=0)
    res_text.pack(side="left", fill="x", expand=True)
    ctk.CTkLabel(res_text, text="PREDICCIÓN DE RIESGO",
                 font=ctk.CTkFont(FONT, 10, "bold"), text_color=C_LIGHT).pack(anchor="w")
    dashboard._pred_result_lbl = ctk.CTkLabel(
        res_text, text="Complete el formulario",
        font=ctk.CTkFont(FONT, 26, "bold"), text_color=C_MID)
    dashboard._pred_result_lbl.pack(anchor="w")
    dashboard._pred_result_conf = ctk.CTkLabel(
        res_text, text="y presione Predecir para obtener el resultado",
        font=ctk.CTkFont(FONT, 11), text_color=C_MID)
    dashboard._pred_result_conf.pack(anchor="w")
    dashboard._pred_result_proba = ctk.CTkLabel(
        res_text, text="", font=ctk.CTkFont(FONT, 10), text_color=C_MID)
    dashboard._pred_result_proba.pack(anchor="w")

    # Tarjeta de métricas por clase
    _build_class_metrics(right_panel, _m)


def _build_class_metrics(right_panel, _m):
    """Construye la tabla de métricas por clase y las tarjetas globales."""
    cls_card = ctk.CTkFrame(right_panel, fg_color=C_PANEL, corner_radius=16,
                             border_width=1, border_color=C_BORDER)
    cls_card.grid(row=1, column=0, sticky="nsew")

    cls_hdr = ctk.CTkFrame(cls_card, fg_color="transparent", corner_radius=0)
    cls_hdr.pack(fill="x", padx=20, pady=(16, 8))
    ctk.CTkLabel(cls_hdr, text="📊  Rendimiento por Clase",
                 font=ctk.CTkFont(FONT, 15, "bold"),
                 text_color=C_DARK).pack(side="left")
    ctk.CTkLabel(cls_hdr, text="Validación 2022–2023",
                 font=ctk.CTkFont(FONT, 11), text_color=C_MID).pack(side="right")
    ctk.CTkFrame(cls_card, fg_color=C_BORDER, corner_radius=0, height=1).pack(fill="x")

    tbl = ctk.CTkFrame(cls_card, fg_color="transparent", corner_radius=0)
    tbl.pack(fill="both", expand=True, padx=16, pady=16)
    tbl.grid_columnconfigure(0, weight=1)
    for ci in range(1, 4):
        tbl.grid_columnconfigure(ci, weight=0, minsize=70)

    headers = ["Clase", "Precisión", "Recall", "Tasa FP"]
    hdr_row = ctk.CTkFrame(tbl, fg_color=C_BG, corner_radius=8, height=34)
    hdr_row.grid(row=0, column=0, columnspan=4, sticky="ew", pady=(0, 8))
    hdr_row.grid_propagate(False)
    hdr_row.grid_columnconfigure(0, weight=1)
    for ci in range(1, 4):
        hdr_row.grid_columnconfigure(ci, weight=0, minsize=70)
    for ci, h in enumerate(headers):
        anchor = "w" if ci == 0 else "center"
        padx   = (12, 4) if ci == 0 else (4, 4)
        ctk.CTkLabel(hdr_row, text=h, font=ctk.CTkFont(FONT, 10, "bold"),
                     text_color=C_MID, anchor=anchor).grid(
            row=0, column=ci, sticky="ew", padx=padx)

    class_rows = [
        ("Éxito",    "exito",    "#16a34a"),
        ("En Rango", "en_rango", "#b45309"),
        ("Brote",    "epidemia", "#dc2626"),
    ]
    for ri, (label, key, fg_col) in enumerate(class_rows, 1):
        p = f"{_m.get(f'precision_{key}_val', 0)*100:.1f}%"
        r = f"{_m.get(f'sensibilidad_{key}_val', 0)*100:.1f}%"
        fp = f"{_m.get(f'tasa_fp_{key}_val', 0)*100:.1f}%"
        bg = C_BG if ri % 2 == 0 else C_PANEL
        row_fr = ctk.CTkFrame(tbl, fg_color=bg, corner_radius=8, height=44)
        row_fr.grid(row=ri, column=0, columnspan=4, sticky="ew", pady=2)
        row_fr.grid_propagate(False)
        row_fr.grid_columnconfigure(0, weight=1)
        for ci2 in range(1, 4):
            row_fr.grid_columnconfigure(ci2, weight=0, minsize=70)
        ctk.CTkLabel(row_fr, text=label, font=ctk.CTkFont(FONT, 13, "bold"),
                     text_color=fg_col, anchor="w").grid(
            row=0, column=0, sticky="ew", padx=(12, 4), pady=10)
        for ci2, val in enumerate([p, r, fp], 1):
            ctk.CTkLabel(row_fr, text=val, font=ctk.CTkFont(FONT, 13),
                         text_color=C_DARK, anchor="center").grid(
                row=0, column=ci2, sticky="ew", pady=10)




def _load_best_metrics() -> dict:
    """Carga las métricas del mejor modelo M4+lgbm desde el CSV de experimentos."""
    try:
        df = pd.read_csv(MODEL_METRICS_CSV)
        m4 = df[(df["metodo_imputacion"] == "M4") & (df["modelo"] == "lgbm")]
        if m4.empty:
            return {}
        best = m4.loc[m4["macro_f1_score_val"].idxmax()]
        return best.to_dict()
    except Exception:
        return {}
