# ============================================================
# ui/metrics_tab.py — Pestaña "Métricas del Modelo" de APP AEDES
#
# Sección 1: Dashboard fijo con métricas reales del mejor modelo
#            (LightGBM M4 — validación hold-out 2024)
# Sección 2: Análisis dinámico del archivo cargado (M1-M5)
# ============================================================

import tkinter as tk
from tkinter import ttk

import customtkinter as ctk
import matplotlib
matplotlib.use("TkAgg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import numpy as np

from config import C_PANEL, C_BG, C_DARK, C_MID, C_LIGHT, C_BORDER, C_ACCENT, FONT

# ── Métricas reales del mejor modelo (LightGBM M4, hold-out 2024) ──
# Fuente: documentacion_metodologica.md — Tabla de resultados Sprint 5
# TODO: actualizar si se entrena una versión mejorada del modelo

METRICAS_GLOBALES = [
    ("F1",  "MACRO F1-SCORE",  "0.729", "#2563eb", "#eff6ff",
     "Métrica principal · promedio no ponderado por clase"),
    ("Acc", "EXACTITUD",       "73.9%", "#16a34a", "#f0fdf4",
     "Predicciones correctas sobre el total"),
    ("MAE", "MAE ORDINAL",     "0.275", "#ea580c", "#fff7ed",
     "Error medio entre categorías ordinales (0=perfecto, 2=peor)"),
    ("κ",   "KAPPA DE COHEN",  "0.584", "#9333ea", "#fdf4ff",
     "Concordancia ajustada por azar"),
]

# Métricas por clase: (clase, precision, sensibilidad, tasa_fp, color)
METRICAS_CLASE = [
    ("Éxito",    "57.1%", "69.7%", "11.2%", "#16a34a"),
    ("En rango", "67.4%", "72.8%", "23.1%", "#ca8a04"),
    ("Epidemia", "91.7%", "76.6%", " 5.2%", "#dc2626"),
]

# Perfil de alerta epidémica
PERFIL_ALERTA = [
    ("Sensibilidad (epidemia)",          "76.6%", "Detecta 77 de cada 100 epidemias reales"),
    ("Especificidad (no-epidemia)",      "94.8%", "Descarta correctamente 95 de cada 100 no-epidemias"),
    ("Valor Predictivo Positivo (VPP)",  "91.7%", "Cuando alerta epidemia, acierta 92% de las veces"),
    ("Valor Predictivo Negativo (VPN)",  "84.4%", "Cuando dice 'no epidemia', acierta 84% de las veces"),
    ("Error catastrófico",               " 1.4%", "Solo 1.4% confunde éxito con epidemia"),
]


def build_metrics_tab(parent, dashboard) -> None:
    """
    Construye la pestaña de Métricas del Modelo dentro de `parent`.
    dashboard.user_data se usa para el análisis dinámico del archivo cargado.
    """
    # Scroll externo para toda la pestaña
    scroll = ctk.CTkScrollableFrame(parent, fg_color=C_BG, corner_radius=0,
                                    scrollbar_button_color=C_BORDER,
                                    scrollbar_button_hover_color=C_ACCENT)
    scroll.pack(fill="both", expand=True, padx=0, pady=0)

    _build_model_section(scroll)
    _build_dataset_section(scroll, dashboard)


# ═══════════════════════════════════════════════════════════════════
# Sección 1 — Métricas fijas del modelo LightGBM M4
# ═══════════════════════════════════════════════════════════════════

def _build_model_section(parent):
    # Encabezado
    hdr = ctk.CTkFrame(parent, fg_color="transparent", corner_radius=0)
    hdr.pack(fill="x", padx=24, pady=(20, 0))
    ctk.CTkLabel(hdr,
                 text="📊  Desempeño del Modelo — LightGBM M4",
                 font=ctk.CTkFont(FONT, 17, "bold"), text_color=C_DARK).pack(side="left")
    ctk.CTkLabel(hdr,
                 text="Validación externa hold-out · año 2024 · Método de imputación: EWM (α=0.3)",
                 font=ctk.CTkFont(FONT, 11), text_color=C_MID).pack(side="right", pady=6)

    ctk.CTkFrame(parent, fg_color=C_BORDER, corner_radius=0, height=1).pack(
        fill="x", padx=24, pady=(8, 16))

    # Tarjetas de métricas globales
    card_row = ctk.CTkFrame(parent, fg_color="transparent", corner_radius=0)
    card_row.pack(fill="x", padx=24, pady=(0, 16))
    for i, (icon, title, val, fg, bg, desc) in enumerate(METRICAS_GLOBALES):
        card_row.grid_columnconfigure(i, weight=1)

    for i, (icon, title, val, fg, bg, desc) in enumerate(METRICAS_GLOBALES):
        pad = (0, 12) if i < len(METRICAS_GLOBALES) - 1 else (0, 0)
        card = ctk.CTkFrame(card_row, fg_color=C_PANEL, corner_radius=14,
                            border_width=1, border_color=C_BORDER, height=105)
        card.grid(row=0, column=i, sticky="ew", padx=pad)
        card.pack_propagate(False)

        inner = ctk.CTkFrame(card, fg_color="transparent", corner_radius=0)
        inner.place(relx=0.5, rely=0.5, anchor="center", relwidth=1)

        badge = ctk.CTkFrame(inner, fg_color=bg, corner_radius=999,
                             width=46, height=46)
        badge.pack(side="left", padx=(14, 0))
        badge.pack_propagate(False)
        ctk.CTkLabel(badge, text=icon, font=ctk.CTkFont(FONT, 14, "bold"),
                     text_color=fg).place(relx=0.5, rely=0.5, anchor="center")

        tf = ctk.CTkFrame(inner, fg_color="transparent", corner_radius=0)
        tf.pack(side="left", padx=12)
        ctk.CTkLabel(tf, text=title, font=ctk.CTkFont(FONT, 10, "bold"),
                     text_color=C_LIGHT).pack(anchor="w")
        ctk.CTkLabel(tf, text=val, font=ctk.CTkFont(FONT, 26, "bold"),
                     text_color=fg).pack(anchor="w")
        ctk.CTkLabel(tf, text=desc, font=ctk.CTkFont(FONT, 10),
                     text_color=C_LIGHT).pack(anchor="w")

    # Fila inferior: tabla por clase + perfil de alerta
    bottom = ctk.CTkFrame(parent, fg_color="transparent", corner_radius=0)
    bottom.pack(fill="x", padx=24, pady=(0, 20))
    bottom.grid_columnconfigure(0, weight=3)
    bottom.grid_columnconfigure(1, weight=2)

    _build_class_table(bottom)
    _build_alert_profile(bottom)


def _build_class_table(parent):
    card = ctk.CTkFrame(parent, fg_color=C_PANEL, corner_radius=14,
                        border_width=1, border_color=C_BORDER)
    card.grid(row=0, column=0, sticky="nsew", padx=(0, 12))

    ctk.CTkLabel(card, text="Métricas por Clase de Riesgo",
                 font=ctk.CTkFont(FONT, 14, "bold"),
                 text_color=C_DARK).pack(anchor="w", padx=18, pady=(14, 4))
    ctk.CTkLabel(card, text="Fuente: documentacion_metodologica.md — Tabla §6",
                 font=ctk.CTkFont(FONT, 10), text_color=C_LIGHT).pack(anchor="w", padx=18)
    ctk.CTkFrame(card, fg_color=C_BORDER, corner_radius=0, height=1).pack(
        fill="x", pady=(8, 0))

    style = ttk.Style()
    style.theme_use("clam")
    style.configure("Metrics.Treeview",
                    background=C_PANEL, fieldbackground=C_PANEL,
                    foreground=C_DARK, rowheight=36,
                    font=(FONT, 12), borderwidth=0)
    style.configure("Metrics.Treeview.Heading",
                    background="#e8f0fe", foreground="#1e3a5f",
                    font=(FONT, 12, "bold"), relief="flat",
                    borderwidth=0, padding=(6, 6))
    style.map("Metrics.Treeview",
              background=[("selected", "#dbeafe")],
              foreground=[("selected", C_DARK)])
    style.layout("Metrics.Treeview", [("Treeview.treearea", {"sticky": "nswe"})])

    cols = ("clase", "precision", "sensibilidad", "tasa_fp")
    tf = tk.Frame(card, bg=C_PANEL, bd=0)
    tf.pack(fill="x", padx=14, pady=(4, 14))

    tree = ttk.Treeview(tf, columns=cols, show="headings",
                        style="Metrics.Treeview", height=3)
    tree.pack(fill="x")

    heads = {
        "clase":        ("Clase",         140),
        "precision":    ("Precisión",     100),
        "sensibilidad": ("Sensibilidad",  110),
        "tasa_fp":      ("Tasa FP",        90),
    }
    for col, (label, width) in heads.items():
        tree.heading(col, text=label)
        tree.column(col, width=width,
                    anchor="w" if col == "clase" else "center",
                    stretch=(col == "clase"))

    COLORS = {"Éxito": "#16a34a", "En rango": "#b45309", "Epidemia": "#dc2626"}
    for clase, prec, sens, fp, _ in METRICAS_CLASE:
        tree.insert("", "end", values=(clase, prec, sens, fp),
                    tags=(clase,))
        tree.tag_configure(clase, foreground=COLORS.get(clase, C_DARK))


def _build_alert_profile(parent):
    card = ctk.CTkFrame(parent, fg_color=C_PANEL, corner_radius=14,
                        border_width=1, border_color=C_BORDER)
    card.grid(row=0, column=1, sticky="nsew")

    ctk.CTkLabel(card, text="🚨  Perfil como Sistema de Alerta",
                 font=ctk.CTkFont(FONT, 14, "bold"),
                 text_color=C_DARK).pack(anchor="w", padx=18, pady=(14, 4))
    ctk.CTkLabel(card, text="Epidemia vs. no-epidemia",
                 font=ctk.CTkFont(FONT, 10), text_color=C_LIGHT).pack(anchor="w", padx=18)
    ctk.CTkFrame(card, fg_color=C_BORDER, corner_radius=0, height=1).pack(
        fill="x", pady=(8, 4))

    for metric, val, desc in PERFIL_ALERTA:
        row = ctk.CTkFrame(card, fg_color="transparent", corner_radius=0)
        row.pack(fill="x", padx=16, pady=4)

        val_color = "#dc2626" if "catastrófico" in metric.lower() else "#2563eb"
        ctk.CTkLabel(row, text=val,
                     font=ctk.CTkFont(FONT, 15, "bold"),
                     text_color=val_color, width=55, anchor="e").pack(side="left")
        txt = ctk.CTkFrame(row, fg_color="transparent", corner_radius=0)
        txt.pack(side="left", padx=(10, 0))
        ctk.CTkLabel(txt, text=metric,
                     font=ctk.CTkFont(FONT, 12, "bold"),
                     text_color=C_DARK).pack(anchor="w")
        ctk.CTkLabel(txt, text=desc,
                     font=ctk.CTkFont(FONT, 10),
                     text_color=C_LIGHT).pack(anchor="w")


# ═══════════════════════════════════════════════════════════════════
# Sección 2 — Análisis dinámico del archivo cargado
# ═══════════════════════════════════════════════════════════════════

def _build_dataset_section(parent, dashboard):
    ctk.CTkFrame(parent, fg_color=C_BORDER, corner_radius=0, height=1).pack(
        fill="x", padx=24, pady=(0, 16))

    hdr = ctk.CTkFrame(parent, fg_color="transparent", corner_radius=0)
    hdr.pack(fill="x", padx=24, pady=(0, 12))
    ctk.CTkLabel(hdr, text="📂  Análisis del Dataset Cargado",
                 font=ctk.CTkFont(FONT, 17, "bold"), text_color=C_DARK).pack(side="left")

    # Frame que se actualiza cuando hay datos
    dashboard._metrics_dataset_frame = ctk.CTkFrame(
        parent, fg_color="transparent", corner_radius=0)
    dashboard._metrics_dataset_frame.pack(fill="x", padx=24, pady=(0, 24))

    _render_dataset_analysis(dashboard)


def _render_dataset_analysis(dashboard):
    """Renderiza el análisis del dataset o un placeholder si no hay datos."""
    frame = dashboard._metrics_dataset_frame

    # Limpiar contenido anterior
    for w in frame.winfo_children():
        w.destroy()

    if dashboard.user_data is None:
        # Placeholder — sin datos cargados
        ph = ctk.CTkFrame(frame, fg_color=C_PANEL, corner_radius=14,
                          border_width=1, border_color=C_BORDER, height=120)
        ph.pack(fill="x")
        ph.pack_propagate(False)
        ctk.CTkLabel(ph,
                     text="📁  Carga un archivo M1–M5 desde el Panel de Control para ver el análisis del dataset",
                     font=ctk.CTkFont(FONT, 13), text_color=C_MID).place(
            relx=0.5, rely=0.5, anchor="center")
        return

    df = dashboard.user_data

    # Validar que tenga las columnas necesarias
    if "nivel_riesgo_label" not in df.columns and "nivel_riesgo" not in df.columns:
        ctk.CTkLabel(frame,
                     text="⚠  El archivo no contiene columna 'nivel_riesgo' o 'nivel_riesgo_label'.",
                     font=ctk.CTkFont(FONT, 12), text_color="#dc2626").pack(anchor="w")
        return

    # Usar nivel_riesgo_label si existe, si no mapear desde nivel_riesgo
    if "nivel_riesgo_label" in df.columns:
        risk_col = df["nivel_riesgo_label"].str.strip().str.lower()
        label_map = {"exito": "Éxito", "éxito": "Éxito",
                     "en_rango": "En rango", "en rango": "En rango",
                     "epidemia": "Epidemia"}
        risk_col = risk_col.map(label_map).fillna("En rango")
    else:
        risk_col = df["nivel_riesgo"].map({0: "Éxito", 1: "En rango", 2: "Epidemia"})

    # ── Tarjetas de resumen ───────────────────────────────────
    summary_row = ctk.CTkFrame(frame, fg_color="transparent", corner_radius=0)
    summary_row.pack(fill="x", pady=(0, 16))

    total      = len(df)
    n_exito    = int((risk_col == "Éxito").sum())
    n_rango    = int((risk_col == "En rango").sum())
    n_epidemia = int((risk_col == "Brote").sum())
    n_munis    = df["municipio"].nunique() if "municipio" in df.columns else "—"
    n_depts    = df["departamento"].nunique() if "departamento" in df.columns else "—"

    summary_cards = [
        ("📋", "REGISTROS TOTALES",  f"{total:,}",     "#2563eb", "#eff6ff"),
        ("🟢", "ÉXITO",             f"{n_exito:,}",   "#16a34a", "#f0fdf4"),
        ("🟡", "EN RANGO",          f"{n_rango:,}",   "#ca8a04", "#fefce8"),
        ("🔴", "BROTE",             f"{n_epidemia:,}","#dc2626", "#fef2f2"),
        ("🏙", "MUNICIPIOS",        f"{n_munis}",     "#7c3aed", "#f5f3ff"),
        ("🗺", "DEPARTAMENTOS",     f"{n_depts}",     "#0891b2", "#ecfeff"),
    ]

    for i, (icon, title, val, fg, bg) in enumerate(summary_cards):
        summary_row.grid_columnconfigure(i, weight=1)

    for i, (icon, title, val, fg, bg) in enumerate(summary_cards):
        pad = (0, 10) if i < len(summary_cards) - 1 else (0, 0)
        card = ctk.CTkFrame(summary_row, fg_color=C_PANEL, corner_radius=12,
                            border_width=1, border_color=C_BORDER, height=80)
        card.grid(row=0, column=i, sticky="ew", padx=pad)
        card.pack_propagate(False)
        inner = ctk.CTkFrame(card, fg_color="transparent", corner_radius=0)
        inner.place(relx=0.5, rely=0.5, anchor="center")
        ctk.CTkLabel(inner, text=title, font=ctk.CTkFont(FONT, 9, "bold"),
                     text_color=C_LIGHT).pack(anchor="center")
        ctk.CTkLabel(inner, text=val, font=ctk.CTkFont(FONT, 20, "bold"),
                     text_color=fg).pack(anchor="center")

    # ── Gráficas ──────────────────────────────────────────────
    charts_row = ctk.CTkFrame(frame, fg_color="transparent", corner_radius=0)
    charts_row.pack(fill="x", pady=(0, 16))
    charts_row.grid_columnconfigure(0, weight=1)
    charts_row.grid_columnconfigure(1, weight=1)
    charts_row.grid_columnconfigure(2, weight=1)

    _chart_distribucion(charts_row, risk_col, n_exito, n_rango, n_epidemia)
    _chart_top_municipios(charts_row, df, risk_col)
    _chart_tendencia_anual(charts_row, df, risk_col)


def _chart_distribucion(parent, risk_col, n_exito, n_rango, n_epidemia):
    """Gráfico de barras: distribución de clases."""
    card = ctk.CTkFrame(parent, fg_color=C_PANEL, corner_radius=14,
                        border_width=1, border_color=C_BORDER)
    card.grid(row=0, column=0, sticky="nsew", padx=(0, 12))

    ctk.CTkLabel(card, text="Distribución de Clases",
                 font=ctk.CTkFont(FONT, 13, "bold"),
                 text_color=C_DARK).pack(anchor="w", padx=14, pady=(12, 4))

    fig, ax = plt.subplots(figsize=(3.5, 2.8))
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")

    clases  = ["Éxito", "En rango", "Epidemia"]
    valores = [n_exito, n_rango, n_epidemia]
    colors  = ["#86efac", "#fde047", "#ef4444"]

    bars = ax.bar(clases, valores, color=colors, edgecolor="white",
                  linewidth=1.5, width=0.55)
    for bar, val in zip(bars, valores):
        ax.text(bar.get_x() + bar.get_width() / 2,
                bar.get_height() + max(valores) * 0.02,
                f"{val:,}", ha="center", va="bottom",
                fontsize=9, fontweight="bold", color=C_DARK)

    ax.set_ylabel("Registros", fontsize=9, color=C_MID)
    ax.tick_params(colors=C_DARK, labelsize=9)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.yaxis.grid(True, color="#e2e8f0", linewidth=0.5)
    ax.set_axisbelow(True)
    fig.tight_layout(pad=1.2)

    _embed_chart(card, fig)


def _chart_top_municipios(parent, df, risk_col):
    """Gráfico horizontal: top 8 municipios con más registros de Epidemia."""
    card = ctk.CTkFrame(parent, fg_color=C_PANEL, corner_radius=14,
                        border_width=1, border_color=C_BORDER)
    card.grid(row=0, column=1, sticky="nsew", padx=(0, 12))

    ctk.CTkLabel(card, text="Top Municipios — Brote",
                 font=ctk.CTkFont(FONT, 13, "bold"),
                 text_color=C_DARK).pack(anchor="w", padx=14, pady=(12, 4))

    fig, ax = plt.subplots(figsize=(3.5, 2.8))
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")

    if "municipio" in df.columns:
        ep_df   = df[risk_col == "Brote"]
        top     = ep_df["municipio"].value_counts().head(8)
        nombres = [n.title()[:14] for n in top.index]
        valores = top.values

        ax.barh(nombres[::-1], valores[::-1],
                color="#ef4444", alpha=0.85, edgecolor="white", linewidth=1)
        ax.set_xlabel("Registros", fontsize=9, color=C_MID)
        ax.tick_params(colors=C_DARK, labelsize=8)
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.xaxis.grid(True, color="#e2e8f0", linewidth=0.5)
        ax.set_axisbelow(True)
    else:
        ax.text(0.5, 0.5, "Sin columna 'municipio'",
                ha="center", va="center", color=C_MID, fontsize=10)
        ax.set_axis_off()

    fig.tight_layout(pad=1.2)
    _embed_chart(card, fig)


def _chart_tendencia_anual(parent, df, risk_col):
    """Gráfico de líneas: epidemias por año."""
    card = ctk.CTkFrame(parent, fg_color=C_PANEL, corner_radius=14,
                        border_width=1, border_color=C_BORDER)
    card.grid(row=0, column=2, sticky="nsew")

    ctk.CTkLabel(card, text="Brotes por Año",
                 font=ctk.CTkFont(FONT, 13, "bold"),
                 text_color=C_DARK).pack(anchor="w", padx=14, pady=(12, 4))

    fig, ax = plt.subplots(figsize=(3.5, 2.8))
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")

    if "year" in df.columns:
        df_tmp = df.copy()
        df_tmp["_risk"] = risk_col.values
        anual = df_tmp[df_tmp["_risk"] == "Brote"].groupby("year").size()

        ax.plot(anual.index, anual.values, color="#2563eb",
                linewidth=2, marker="o", markersize=4, markerfacecolor="white",
                markeredgewidth=1.5)
        ax.fill_between(anual.index, anual.values,
                        color="#2563eb", alpha=0.08)
        ax.set_xlabel("Año", fontsize=9, color=C_MID)
        ax.set_ylabel("Registros Epidemia", fontsize=9, color=C_MID)
        ax.tick_params(colors=C_DARK, labelsize=8)
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.yaxis.grid(True, color="#e2e8f0", linewidth=0.5)
        ax.set_axisbelow(True)
    else:
        ax.text(0.5, 0.5, "Sin columna 'year'",
                ha="center", va="center", color=C_MID, fontsize=10)
        ax.set_axis_off()

    fig.tight_layout(pad=1.2)
    _embed_chart(card, fig)


def _embed_chart(parent, fig):
    """Embebe una figura matplotlib dentro de un frame CTk."""
    holder = tk.Frame(parent, bg=C_PANEL, bd=0, highlightthickness=0)
    holder.pack(fill="both", expand=True, padx=8, pady=(0, 8))
    canvas = FigureCanvasTkAgg(fig, master=holder)
    cw = canvas.get_tk_widget()
    cw.pack(fill="both", expand=True)
    cw.configure(bg="white", highlightthickness=0)
    canvas.draw()
    plt.close(fig)
