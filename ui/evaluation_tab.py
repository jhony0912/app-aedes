# ============================================================
# ui/evaluation_tab.py — Pestaña "Evaluación del Modelo"
# Muestra la matriz de confusión y tarjetas de métricas.
# Reemplazar los valores mock con los reales del XGBoost Sprint 5.
# ============================================================

import tkinter as tk

import customtkinter as ctk
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.colors import LinearSegmentedColormap

from config import C_PANEL, C_DARK, C_MID, C_BORDER, C_LIGHT, FONT


# ── Datos del modelo — REEMPLAZAR con resultados reales del Sprint 5 ──
# Matriz de confusión (filas = real, columnas = predicho)
CM = np.array([
    [85,  8,  2],   # Real: Sin riesgo
    [ 6, 72, 12],   # Real: Moderado
    [ 1,  9, 105],  # Real: Alto riesgo
])
CLASES = ["Sin riesgo", "Moderado", "Alto riesgo"]

# Métricas: (ícono, nombre, valor_str, score_0_a_1, color_fg, color_bg, descripción)
METRICAS = [
    ("A",  "EXACTITUD",      "87.3%", 0.873, "#2563eb", "#eff6ff", "Predicciones correctas totales"),
    ("P",  "PRECISIÓN",      "87.2%", 0.872, "#16a34a", "#f0fdf4", "Precisión promedio macro"),
    ("R",  "EXHAUSTIVIDAD",  "86.9%", 0.869, "#ea580c", "#fff7ed", "Recall promedio macro"),
    ("F₁", "F1-SCORE",       "87.0%", 0.870, "#9333ea", "#fdf4ff", "Media armónica P & R"),
]
# ─────────────────────────────────────────────────────────────


def build_evaluation_tab(parent) -> None:
    """Construye la pestaña de Evaluación del Modelo dentro de `parent`."""

    outer = ctk.CTkFrame(parent, fg_color="transparent", corner_radius=0)
    outer.pack(fill="both", expand=True, padx=24, pady=(16, 0))

    metric_row = ctk.CTkFrame(parent, fg_color="transparent", corner_radius=0)
    metric_row.pack(fill="x", padx=24, pady=(12, 20))

    _build_confusion_matrix(outer)
    _build_metric_cards(metric_row)


# ── Matriz de confusión ──────────────────────────────────────

def _build_confusion_matrix(parent):
    cm_card = ctk.CTkFrame(parent, fg_color=C_PANEL, corner_radius=16,
                           border_width=1, border_color=C_BORDER)
    cm_card.pack(fill="both", expand=True)

    # Encabezado
    hdr = ctk.CTkFrame(cm_card, fg_color="transparent", corner_radius=0)
    hdr.pack(fill="x", padx=24, pady=(20, 10))

    ctk.CTkLabel(hdr,
                 text="Matriz de Confusión — Clasificación de Nivel de Riesgo",
                 font=ctk.CTkFont(FONT, 16, "bold"),
                 text_color=C_DARK).pack(side="left")
    ctk.CTkLabel(hdr,
                 text="Datos de evaluación (mock)  ·  filas = Real  ·  columnas = Predicho",
                 font=ctk.CTkFont(FONT, 11),
                 text_color=C_MID).pack(side="right", pady=4)

    ctk.CTkFrame(cm_card, fg_color=C_BORDER,
                 corner_radius=0, height=1).pack(fill="x")

    # Heatmap matplotlib
    fig_holder = tk.Frame(cm_card, bg=C_PANEL, bd=0,
                          relief="flat", highlightthickness=0)
    fig_holder.pack(fill="both", expand=True, padx=24, pady=16)

    fig, ax = plt.subplots(figsize=(7, 4))
    fig.patch.set_facecolor("white")

    cmap = LinearSegmentedColormap.from_list("dash_cm", ["#eff6ff", "#1d4ed8"])
    ax.imshow(CM, cmap=cmap, aspect="auto", vmin=0, vmax=CM.max())

    for i in range(3):
        for j in range(3):
            val  = CM[i, j]
            pct  = val / CM[i].sum() * 100
            dark = val > CM.max() * 0.45
            ax.text(j, i, f"{val}\n({pct:.1f}%)",
                    ha="center", va="center",
                    fontsize=12, fontweight="bold",
                    color="white" if dark else C_DARK)

    ax.set_xticks([0, 1, 2])
    ax.set_yticks([0, 1, 2])
    ax.set_xticklabels(CLASES, fontsize=12, color=C_DARK)
    ax.set_yticklabels(CLASES, fontsize=12, color=C_DARK)
    ax.set_xlabel("Etiqueta Predicha", fontsize=13,
                  labelpad=12, color=C_DARK, fontweight="bold")
    ax.set_ylabel("Etiqueta Real",     fontsize=13,
                  labelpad=12, color=C_DARK, fontweight="bold")
    ax.tick_params(colors=C_DARK, length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)

    fig.tight_layout(pad=1.5)
    canvas = FigureCanvasTkAgg(fig, master=fig_holder)
    cw = canvas.get_tk_widget()
    cw.pack(fill="both", expand=True)
    cw.configure(bg="white", highlightthickness=0)
    canvas.draw()


# ── Tarjetas de métricas ─────────────────────────────────────

def _build_metric_cards(metric_row):
    for col, (icon, title, val_str, _, fg, bg, desc) in enumerate(METRICAS):
        metric_row.grid_columnconfigure(col, weight=1)

    for col, (icon, title, val_str, _, fg, bg, desc) in enumerate(METRICAS):
        pad_left = 0 if col == 0 else 12
        card = ctk.CTkFrame(metric_row, fg_color=C_PANEL, corner_radius=14,
                            border_width=1, border_color=C_BORDER, height=110)
        card.grid(row=0, column=col, sticky="ew", padx=(pad_left, 0))
        card.pack_propagate(False)

        inner = ctk.CTkFrame(card, fg_color="transparent", corner_radius=0)
        inner.place(relx=0.5, rely=0.5, anchor="center", relwidth=1)

        badge = ctk.CTkFrame(inner, fg_color=bg, corner_radius=999,
                             width=48, height=48)
        badge.pack(side="left", padx=(16, 0))
        badge.pack_propagate(False)
        ctk.CTkLabel(badge, text=icon,
                     font=ctk.CTkFont(FONT, 15, "bold"),
                     text_color=fg).place(relx=0.5, rely=0.5, anchor="center")

        tf = ctk.CTkFrame(inner, fg_color="transparent", corner_radius=0)
        tf.pack(side="left", padx=14)
        ctk.CTkLabel(tf, text=title,
                     font=ctk.CTkFont(FONT, 10, "bold"),
                     text_color=C_LIGHT).pack(anchor="w")
        ctk.CTkLabel(tf, text=val_str,
                     font=ctk.CTkFont(FONT, 26, "bold"),
                     text_color=fg).pack(anchor="w")
        ctk.CTkLabel(tf, text=desc,
                     font=ctk.CTkFont(FONT, 11),
                     text_color=C_LIGHT).pack(anchor="w")
