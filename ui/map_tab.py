# ============================================================
# ui/map_tab.py — Pestaña "Mapa de Riesgo" de APP AEDES
# Contiene: mapa interactivo, KPIs climáticos y tabla histórica.
# ============================================================

import random
import tkinter as tk
from tkinter import ttk

import customtkinter as ctk
import matplotlib
matplotlib.use("TkAgg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from shapely.geometry import Point

from config import (
    RISK_COLORS, C_BG, C_PANEL, C_ACCENT, C_ACCENT_H,
    C_DARK, C_MID, C_LIGHT, C_BORDER, FONT,
)
from data_layer import assign_risk


def build_map_tab(parent, dashboard) -> None:
    content = ctk.CTkFrame(parent, fg_color="transparent", corner_radius=0)
    content.pack(fill="both", expand=True, padx=24, pady=20)
    content.grid_rowconfigure(0, weight=1, minsize=520)
    content.grid_rowconfigure(1, weight=0)
    content.grid_columnconfigure(0, weight=1)
    content.grid_columnconfigure(1, weight=0)

    _build_map_card(content, dashboard)
    _build_kpi_panel(content, dashboard)
    _build_table(content, dashboard)


# ── Mapa ─────────────────────────────────────────────────────

def _build_map_card(content, dashboard):
    map_card = ctk.CTkFrame(content, fg_color=C_PANEL,
                            corner_radius=16,
                            border_width=1, border_color=C_BORDER)
    map_card.grid(row=0, column=0, sticky="nsew", pady=(0, 16), padx=(0, 16))

    # Barra de herramientas del mapa
    tb = ctk.CTkFrame(map_card, fg_color="transparent", corner_radius=0)
    tb.pack(fill="x", padx=20, pady=(18, 6))

    left_tb = ctk.CTkFrame(tb, fg_color="transparent", corner_radius=0)
    left_tb.pack(side="left", fill="x", expand=True)

    dashboard.map_title = ctk.CTkLabel(
        left_tb, text="Distribución Geográfica — Departamentos",
        font=ctk.CTkFont(FONT, 16, "bold"), text_color=C_DARK)
    dashboard.map_title.pack(anchor="w")

    dashboard.map_sub = ctk.CTkLabel(
        left_tb,
        text="Haz clic en un departamento para explorar sus municipios",
        font=ctk.CTkFont(FONT, 12), text_color=C_MID)
    dashboard.map_sub.pack(anchor="w")

    dashboard.back_btn = ctk.CTkButton(
        tb, text="← Volver a Departamentos",
        font=ctk.CTkFont(FONT, 12, "bold"),
        fg_color="#f1f5f9", hover_color=C_BORDER,
        text_color=C_DARK, corner_radius=10,
        height=36, width=210,
        command=dashboard._go_back,
    )

    # Controles de zoom
    zoom_bar = ctk.CTkFrame(tb, fg_color="transparent", corner_radius=0)
    zoom_bar.pack(side="right", padx=(8, 0))

    _btn_cfg = dict(
        font=ctk.CTkFont(FONT, 15, "bold"),
        fg_color="#f1f5f9", hover_color=C_BORDER,
        text_color=C_DARK, corner_radius=8,
        height=32, width=36,
    )
    ctk.CTkButton(zoom_bar, text="−", command=dashboard._zoom_out,
                  **_btn_cfg).pack(side="left", padx=(0, 4))
    ctk.CTkButton(zoom_bar, text="+", command=dashboard._zoom_in,
                  **_btn_cfg).pack(side="left", padx=(0, 4))
    ctk.CTkButton(zoom_bar, text="⊞", command=dashboard._zoom_reset,
                  width=40, **{k: v for k, v in _btn_cfg.items()
                               if k != "width"}).pack(side="left")

    # Etiqueta de estado
    dashboard.status_lbl = ctk.CTkLabel(
        map_card,
        text="⏳  Cargando datos geográficos — puede tardar un momento en el primer inicio…",
        font=ctk.CTkFont(FONT, 11, slant="italic"),
        text_color="#6366f1")
    dashboard.status_lbl.pack(anchor="w", padx=20, pady=(0, 4))

    # Canvas matplotlib
    fig_holder = tk.Frame(map_card, bg=C_PANEL, bd=0, relief="flat",
                          highlightthickness=0)
    fig_holder.pack(fill="both", expand=True, padx=4, pady=(0, 4))

    dashboard.fig, dashboard.ax = plt.subplots(figsize=(9, 8))
    dashboard.fig.patch.set_facecolor("white")
    dashboard.fig.subplots_adjust(left=0, right=1, top=1, bottom=0)

    dashboard.canvas = FigureCanvasTkAgg(dashboard.fig, master=fig_holder)
    cw = dashboard.canvas.get_tk_widget()
    cw.pack(fill="both", expand=True)
    cw.configure(cursor="hand2", bg="white", highlightthickness=0)

    # ── Tooltip flotante ──────────────────────────────────────
    tooltip = tk.Toplevel(dashboard)
    tooltip.withdraw()
    tooltip.overrideredirect(True)
    tooltip.configure(bg="#0c1a3a")

    tt_frame = tk.Frame(tooltip, bg="#0c1a3a", padx=12, pady=8)
    tt_frame.pack()

    dashboard._tt_window = tooltip
    # Nombre del departamento
    dashboard._tt_name = tk.Label(tt_frame, text="", bg="#0c1a3a",
                                  fg="white", font=(FONT, 12, "bold"))
    dashboard._tt_name.pack(anchor="w")
    # Fila de riesgo: punto de color tkinter + texto (sin emojis)
    dashboard._tt_risk_row = tk.Frame(tt_frame, bg="#0c1a3a")
    dashboard._tt_risk_row.pack(anchor="w", pady=(2, 0))
    dashboard._tt_dot = tk.Frame(dashboard._tt_risk_row, bg="#86efac",
                                 width=11, height=11)
    dashboard._tt_dot.pack(side="left", pady=3)
    dashboard._tt_dot.pack_propagate(False)
    dashboard._tt_risk = tk.Label(dashboard._tt_risk_row, text="",
                                  bg="#0c1a3a", fg="#8ab0da", font=(FONT, 11))
    dashboard._tt_risk.pack(side="left", padx=(6, 0))
    # Casos y pista
    dashboard._tt_cases = tk.Label(tt_frame, text="", bg="#0c1a3a",
                                   fg="#8ab0da", font=(FONT, 11))
    dashboard._tt_cases.pack(anchor="w")
    dashboard._tt_hint = tk.Label(tt_frame, text="Clic para ver municipios →",
                                  bg="#0c1a3a", fg="#4a6fa5", font=(FONT, 10))
    dashboard._tt_hint.pack(anchor="w", pady=(4, 0))
    dashboard._tt_last = None   # último dept sobre el cursor

    # ── Eventos del mapa ──────────────────────────────────────
    dashboard.canvas.mpl_connect("resize_event",        dashboard._on_mpl_resize)
    dashboard.canvas.mpl_connect("button_press_event",  dashboard._on_map_press)
    dashboard.canvas.mpl_connect("motion_notify_event", dashboard._on_map_motion)
    dashboard.canvas.mpl_connect("button_release_event",dashboard._on_map_release)
    dashboard.canvas.mpl_connect("scroll_event",        dashboard._on_map_scroll)


# ── Panel KPI ────────────────────────────────────────────────

def _build_kpi_panel(content, dashboard):
    kpi_panel = ctk.CTkScrollableFrame(
        content, fg_color="transparent",
        corner_radius=0, width=240,
        scrollbar_button_color=C_BORDER,
        scrollbar_button_hover_color=C_ACCENT)
    kpi_panel.grid(row=0, column=1, sticky="nsew", pady=(0, 16))

    dashboard.lbl_total = _kpi_card(
        kpi_panel, "#",  "TOTAL EVALUADOS",
        "regiones evaluadas", "#eff6ff", C_ACCENT)
    dashboard.lbl_high = _kpi_card(
        kpi_panel, "▲", "ALTO RIESGO",
        "alta aptitud vectorial", "#fef2f2", "#ef4444")
    dashboard.lbl_norm = _kpi_card(
        kpi_panel, "◆", "RIESGO MODERADO",
        "aptitud moderada", "#fefce8", "#ca8a04")

    ctk.CTkFrame(kpi_panel, fg_color=C_BORDER,
                 corner_radius=0, height=1).pack(fill="x", pady=(4, 8))
    ctk.CTkLabel(kpi_panel, text="INDICADORES CLIMÁTICOS",
                 font=ctk.CTkFont(FONT, 11, "bold"),
                 text_color=C_LIGHT).pack(anchor="w", padx=4, pady=(0, 6))

    dashboard.lbl_temp = _climate_card(
        kpi_panel, "◉", "TEMPERATURA",    "temp. superficial prom.", "#fff7ed", "#ea580c", "28.4 °C")
    dashboard.lbl_prec = _climate_card(
        kpi_panel, "▼", "PRECIPITACIÓN",  "lluvia mensual",          "#eff6ff", "#2563eb", "142 mm")
    dashboard.lbl_enso = _climate_card(
        kpi_panel, "≈", "ANOMALÍA ENSO",  "Δ°C sup. del mar",        "#fdf4ff", "#9333ea", "+2.5 °C")


def _kpi_card(parent, icon, title, subtitle, icon_bg, icon_fg):
    card = ctk.CTkFrame(parent, fg_color=C_PANEL, corner_radius=14,
                        border_width=1, border_color=C_BORDER, height=90)
    card.pack(fill="x", pady=(0, 8))
    card.pack_propagate(False)

    inner = ctk.CTkFrame(card, fg_color="transparent", corner_radius=0)
    inner.place(relx=0.5, rely=0.5, anchor="center", relwidth=1)

    badge = ctk.CTkFrame(inner, fg_color=icon_bg, corner_radius=999,
                         width=40, height=40)
    badge.pack(side="left", padx=(14, 0))
    badge.pack_propagate(False)
    ctk.CTkLabel(badge, text=icon, font=ctk.CTkFont(FONT, 17, "bold"),
                 text_color=icon_fg).place(relx=0.5, rely=0.5, anchor="center")

    tf = ctk.CTkFrame(inner, fg_color="transparent", corner_radius=0)
    tf.pack(side="left", padx=10)
    ctk.CTkLabel(tf, text=title,
                 font=ctk.CTkFont(FONT, 11, "bold"),
                 text_color=C_LIGHT).pack(anchor="w")
    val = ctk.CTkLabel(tf, text="—",
                       font=ctk.CTkFont(FONT, 23, "bold"),
                       text_color=C_DARK, width=55, anchor="w")
    val.pack(anchor="w")
    ctk.CTkLabel(tf, text=subtitle,
                 font=ctk.CTkFont(FONT, 11),
                 text_color=C_LIGHT).pack(anchor="w")
    return val


def _climate_card(parent, icon, title, subtitle, icon_bg, icon_fg, mock_val):
    card = ctk.CTkFrame(parent, fg_color=C_PANEL, corner_radius=14,
                        border_width=1, border_color=C_BORDER, height=82)
    card.pack(fill="x", pady=(0, 8))
    card.pack_propagate(False)

    inner = ctk.CTkFrame(card, fg_color="transparent", corner_radius=0)
    inner.place(relx=0.5, rely=0.5, anchor="center", relwidth=1)

    badge = ctk.CTkFrame(inner, fg_color=icon_bg, corner_radius=999,
                         width=36, height=36)
    badge.pack(side="left", padx=(14, 0))
    badge.pack_propagate(False)
    ctk.CTkLabel(badge, text=icon, font=ctk.CTkFont(FONT, 16, "bold"),
                 text_color=icon_fg).place(relx=0.5, rely=0.5, anchor="center")

    tf = ctk.CTkFrame(inner, fg_color="transparent", corner_radius=0)
    tf.pack(side="left", padx=10)
    ctk.CTkLabel(tf, text=title,
                 font=ctk.CTkFont(FONT, 11, "bold"),
                 text_color=C_LIGHT).pack(anchor="w")
    val = ctk.CTkLabel(tf, text=mock_val,
                       font=ctk.CTkFont(FONT, 20, "bold"),
                       text_color=C_DARK, width=70, anchor="w")
    val.pack(anchor="w")
    ctk.CTkLabel(tf, text=subtitle,
                 font=ctk.CTkFont(FONT, 11),
                 text_color=C_LIGHT).pack(anchor="w")
    return val


# ── Tabla histórica ──────────────────────────────────────────

def _build_table(content, dashboard):
    table_card = ctk.CTkFrame(content, fg_color=C_PANEL, corner_radius=16,
                              border_width=1, border_color=C_BORDER)
    table_card.grid(row=1, column=0, columnspan=2, sticky="ew")

    th = ctk.CTkFrame(table_card, fg_color="transparent", corner_radius=0)
    th.pack(fill="x", padx=20, pady=(16, 8))
    dashboard.table_title = ctk.CTkLabel(
        th, text="Resumen Histórico — Colombia",
        font=ctk.CTkFont(FONT, 15, "bold"), text_color=C_DARK)
    dashboard.table_title.pack(side="left")
    ctk.CTkLabel(th, text="Datos mock · se actualiza con la selección del mapa",
                 font=ctk.CTkFont(FONT, 11), text_color=C_LIGHT).pack(side="right", pady=4)

    ctk.CTkFrame(table_card, fg_color=C_BORDER,
                 corner_radius=0, height=1).pack(fill="x")

    style = ttk.Style()
    style.theme_use("clam")
    style.configure("Dash.Treeview",
                    background=C_PANEL, fieldbackground=C_PANEL,
                    foreground=C_DARK, rowheight=38,
                    font=(FONT, 12), borderwidth=0)
    style.configure("Dash.Treeview.Heading",
                    background="#e8f0fe", foreground="#1e3a5f",
                    font=(FONT, 12, "bold"), relief="flat",
                    borderwidth=0, padding=(6, 8))
    style.map("Dash.Treeview",
              background=[("selected", "#dbeafe")],
              foreground=[("selected", C_DARK)])
    style.layout("Dash.Treeview", [("Treeview.treearea", {"sticky": "nswe"})])

    # Columnas ampliadas con variables climáticas WorldClim
    cols = ("region", "risk", "tmin", "tmax", "precip", "altura",
            "casos2023", "trend")
    tree_frame = tk.Frame(table_card, bg=C_PANEL, bd=0)
    tree_frame.pack(fill="x", padx=16, pady=(6, 16))

    hsb = ttk.Scrollbar(tree_frame, orient="horizontal")
    vsb = ttk.Scrollbar(tree_frame, orient="vertical")
    dashboard.tree = ttk.Treeview(
        tree_frame, columns=cols, show="headings",
        style="Dash.Treeview", height=5,
        yscrollcommand=vsb.set,
        xscrollcommand=hsb.set,
    )
    vsb.configure(command=dashboard.tree.yview)
    hsb.configure(command=dashboard.tree.xview)
    vsb.pack(side="right", fill="y")
    hsb.pack(side="bottom", fill="x")
    dashboard.tree.pack(side="left", fill="both", expand=True)

    heads = {
        "region":    ("Región / Municipio",  150),
        "risk":      ("Nivel de Riesgo",      110),
        "tmin":      ("Temp. Mín (°C)",        95),
        "tmax":      ("Temp. Máx (°C)",        95),
        "precip":    ("Precipitación (mm)",   115),
        "altura":    ("Altura (m.s.n.m.)",    115),
        "casos2023": ("Casos 2023",            90),
        "trend":     ("Tendencia",             110),
    }
    for col, (label, width) in heads.items():
        dashboard.tree.heading(col, text=label)
        dashboard.tree.column(col, width=width,
                              anchor="w" if col == "region" else "center",
                              stretch=False)

    BG_EVEN, BG_ODD = "#f0f7ff", C_PANEL
    RISK_FG = {"Éxito": "#16a34a", "En Rango": "#b45309", "Brote": "#dc2626"}
    for parity, bg in (("even", BG_EVEN), ("odd", BG_ODD)):
        dashboard.tree.tag_configure(f"{parity}_none",   background=bg, foreground=RISK_FG["Éxito"])
        dashboard.tree.tag_configure(f"{parity}_normal", background=bg, foreground=RISK_FG["En Rango"])
        dashboard.tree.tag_configure(f"{parity}_high",   background=bg, foreground=RISK_FG["Brote"])
    dashboard.tree.tag_configure("trend_up", foreground="#dc2626")
    dashboard.tree.tag_configure("trend_dn", foreground="#16a34a")


# ── Tooltip — lógica llamada desde main.py ───────────────────

def show_tooltip(dashboard, dept_name: str, risk: str, cases_2023: int, x_screen: int, y_screen: int):
    """Muestra el tooltip flotante con info del departamento."""
    RISK_DOT_COLOR = {"Éxito": "#86efac", "En Rango": "#fde047", "Brote": "#ef4444"}
    dashboard._tt_name.configure(text=f"  {dept_name}")
    # Actualizar color del punto según el nivel de riesgo
    dot_color = RISK_DOT_COLOR.get(risk, "#94a3b8")
    dashboard._tt_dot.configure(bg=dot_color)
    dashboard._tt_risk.configure(text=f"Riesgo: {risk}")
    dashboard._tt_cases.configure(text=f"   Casos 2023: {cases_2023:,}")
    dashboard._tt_window.deiconify()
    dashboard._tt_window.geometry(f"+{x_screen + 18}+{y_screen - 10}")
    dashboard._tt_last = dept_name


def hide_tooltip(dashboard):
    """Oculta el tooltip flotante."""
    dashboard._tt_window.withdraw()
    dashboard._tt_last = None


# ── Helpers públicos ─────────────────────────────────────────

def mock_cases(name: str, year: int) -> int:
    """Genera casos simulados determinísticos por nombre y año."""
    seed = sum(ord(c) for c in name) * 31 + year
    rng  = random.Random(seed)
    risk = assign_risk(name)
    base = {"Sin riesgo": 120, "Moderado": 650, "Alto riesgo": 2400}[risk]
    return int(base * rng.uniform(0.7, 1.4))


def mock_climate(name: str) -> dict:
    """
    Genera variables climáticas mock coherentes por nombre de región.
    Basado en rangos reales de Colombia (WorldClim 2.1).
    TODO: reemplazar con datos reales del pipeline cuando estén disponibles.
    """
    rng   = random.Random(sum(ord(c) for c in name) * 13)
    risk  = assign_risk(name)

    # Rango de temperatura según nivel de riesgo
    # (zonas de alto riesgo dengue suelen ser más cálidas y bajas)
    if risk == "Alto riesgo":
        tmin   = round(rng.uniform(20.0, 24.0), 1)
        tmax   = round(rng.uniform(30.0, 35.0), 1)
        altura = int(rng.uniform(0, 600))
        precip = int(rng.uniform(1500, 3500))
    elif risk == "Moderado":
        tmin   = round(rng.uniform(15.0, 21.0), 1)
        tmax   = round(rng.uniform(24.0, 30.0), 1)
        altura = int(rng.uniform(500, 1800))
        precip = int(rng.uniform(800, 2000))
    else:  # Sin riesgo
        tmin   = round(rng.uniform(6.0, 15.0), 1)
        tmax   = round(rng.uniform(14.0, 24.0), 1)
        altura = int(rng.uniform(1500, 4000))
        precip = int(rng.uniform(500, 1200))

    return {"tmin": tmin, "tmax": tmax, "precip": precip, "altura": altura}


def update_table(dashboard, names: list, scope: str):
    """
    Actualiza la tabla histórica.
    Si hay datos reales cargados (dashboard.user_data), los usa.
    Si no, usa datos mock coherentes.
    """
    dashboard.table_title.configure(text=f"Resumen Histórico — {scope}")
    for item in dashboard.tree.get_children():
        dashboard.tree.delete(item)

    RISK_TAG   = {"Éxito": "none", "En Rango": "normal", "Brote": "high"}
    RISK_LABEL = {0: "Éxito", 1: "En Rango", 2: "Brote",
                  "exito": "Éxito", "éxito": "Éxito",
                  "en_rango": "En Rango", "en rango": "En Rango",
                  "epidemia": "Brote"}

    df = getattr(dashboard, "user_data", None)
    tiene_datos = df is not None and "municipio" in df.columns

    for i, name in enumerate(names):
        parity = "even" if i % 2 == 0 else "odd"

        if tiene_datos:
            # ── Datos reales del CSV ──────────────────────────────
            import unicodedata
            def norm(t):
                t = str(t).strip().lower()
                t = unicodedata.normalize("NFD", t)
                return "".join(c for c in t if unicodedata.category(c) != "Mn")

            match = df[df["municipio"].apply(norm) == norm(name)]

            if not match.empty:
                row = match.sort_values(["year","mes"]).iloc[-1] if "year" in match.columns else match.iloc[-1]

                # Riesgo
                if "nivel_riesgo_label" in row.index:
                    risk = RISK_LABEL.get(str(row["nivel_riesgo_label"]).strip().lower(), "Moderado")
                elif "nivel_riesgo" in row.index:
                    risk = RISK_LABEL.get(int(row["nivel_riesgo"]) if str(row["nivel_riesgo"]).isdigit() else 1, "Moderado")
                else:
                    risk = assign_risk(name)

                tmin   = f"{row['tempmin']:.1f} °C"   if "tempmin"        in row.index else "—"
                tmax   = f"{row['tempmax']:.1f} °C"   if "tempmax"        in row.index else "—"
                precip = f"{int(row['precipitacion'])} mm" if "precipitacion" in row.index else "—"
                altura = f"{int(row['elevacion'])} m"  if "elevacion"      in row.index else "—"
                casos  = int(row["casosconfirmados"])  if "casosconfirmados" in row.index else "—"

                # Tendencia basada en lag1
                if "casos_lag1" in row.index and "casosconfirmados" in row.index:
                    trend = "▲ Aumentando" if row["casosconfirmados"] > row["casos_lag1"] else "▼ Disminuyendo"
                else:
                    trend = "—"
            else:
                # Nombre no encontrado en CSV — usar mock
                risk   = assign_risk(name)
                clima  = mock_climate(name)
                tmin   = f"{clima['tmin']} °C"
                tmax   = f"{clima['tmax']} °C"
                precip = f"{clima['precip']} mm"
                altura = f"{clima['altura']} m"
                casos  = mock_cases(name, 2023)
                trend  = "—"
        else:
            # ── Datos mock ────────────────────────────────────────
            risk   = assign_risk(name)
            clima  = mock_climate(name)
            tmin   = f"{clima['tmin']} °C"
            tmax   = f"{clima['tmax']} °C"
            precip = f"{clima['precip']} mm"
            altura = f"{clima['altura']} m"
            casos  = mock_cases(name, 2023)
            casos22 = mock_cases(name, 2022)
            trend  = "▲ Aumentando" if casos > casos22 else "▼ Disminuyendo"

        risk_key = RISK_TAG.get(risk, "normal")
        dashboard.tree.insert("", "end",
                              values=(name, risk, tmin, tmax, precip, altura, casos, trend),
                              tags=(f"{parity}_{risk_key}",))


def update_kpis(dashboard, total: int, high: int, norm: int):
    """Actualiza las tarjetas KPI con los conteos actuales."""
    dashboard.lbl_total.configure(text=str(total))
    dashboard.lbl_high.configure(text=str(high))
    dashboard.lbl_norm.configure(text=str(norm))
