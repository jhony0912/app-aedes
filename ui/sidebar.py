# ============================================================
# ui/sidebar.py — Panel lateral de APP AEDES
# Contiene: logo, módulo de carga de datos (Laura),
# controles de filtro y leyenda de riesgo.
# ============================================================

import customtkinter as ctk
from PIL import Image

from config import (
    STATIC_DIR, TIMEFRAMES,
    C_SIDEBAR_2, C_SIDEBAR_3,
    C_ACCENT, C_ACCENT_H, FONT,
)


def build_sidebar(parent, var_dept: ctk.StringVar,
                  var_time: ctk.StringVar,
                  on_run_prediction,
                  on_load_data) -> tuple:
    """
    Construye el sidebar completo y lo empaqueta en `parent`.
    Retorna (dept_combo, lbl_file_status) para actualizarlos externamente.
    
    Parámetros:
        on_run_prediction  — callback del botón Ejecutar Predicción
        on_load_data       — callback del botón Cargar Datos (módulo de Laura)
    """
    # ── Logo / Marca ─────────────────────────────────────────
    brand = ctk.CTkFrame(parent, fg_color="transparent", corner_radius=0)
    brand.pack(fill="x", padx=16, pady=(20, 0))

    logo_path = STATIC_DIR / "final_logo.PNG"
    if logo_path.exists():
        pil_img = Image.open(logo_path)
        max_w, max_h = 260, 130
        ratio = min(max_w / pil_img.width, max_h / pil_img.height)
        lw = int(pil_img.width  * ratio)
        lh = int(pil_img.height * ratio)
        brand._logo_img = ctk.CTkImage(light_image=pil_img,
                                       dark_image=pil_img, size=(lw, lh))
        ctk.CTkLabel(brand, image=brand._logo_img, text="").pack(anchor="center")
    else:
        badge = ctk.CTkFrame(brand, fg_color=C_ACCENT, corner_radius=12,
                             width=46, height=46)
        badge.pack(side="left")
        badge.pack_propagate(False)
        ctk.CTkLabel(badge, text="⚕", font=(FONT, 20),
                     text_color="white").place(relx=0.5, rely=0.5, anchor="center")
        tf = ctk.CTkFrame(brand, fg_color="transparent", corner_radius=0)
        tf.pack(side="left", padx=12)
        ctk.CTkLabel(tf, text="APP AEDES",
                     font=ctk.CTkFont(FONT, 16, "bold"),
                     text_color="white").pack(anchor="w")

    _sidebar_sep(parent, top=20, bottom=16)

    # ── Controles ────────────────────────────────────────────
    ctrl = ctk.CTkFrame(parent, fg_color="transparent", corner_radius=0)
    ctrl.pack(fill="x", padx=20)

    ctk.CTkLabel(ctrl, text="⚙   PANEL DE CONTROL",
                 font=ctk.CTkFont(FONT, 11, "bold"),
                 text_color="#8ab0da").pack(anchor="w", pady=(0, 14))

    # ── Módulo de Ingesta de Datos (Laura) ───────────────────
    _sidebar_label(ctrl, "📥   Módulo de Ingesta de Datos")
    ctk.CTkButton(
        ctrl, text="📁  Cargar otro método de imputación (M1–M4)",
        font=ctk.CTkFont(FONT, 12, "bold"),
        fg_color=C_SIDEBAR_3, hover_color="#3b5f9a",
        text_color="white", corner_radius=10, height=35,
        command=on_load_data,
    ).pack(fill="x", pady=(6, 6))

    lbl_file_status = ctk.CTkLabel(
        ctrl,
        text="Dataset activo: M5 (EWM). Carga M1–M4 para comparar.",
        font=ctk.CTkFont(FONT, 10, slant="italic"),
        text_color="#94a3b8",
        wraplength=240,
    )
    lbl_file_status.pack(anchor="w", pady=(0, 14))

    # ── Filtros ──────────────────────────────────────────────
    _sidebar_label(ctrl, "📍   Departamento")
    dept_combo = ctk.CTkComboBox(
        ctrl, variable=var_dept,
        values=["Todos"], state="readonly", width=250,
        fg_color=C_SIDEBAR_2, border_color=C_SIDEBAR_3,
        button_color=C_SIDEBAR_3, button_hover_color="#475569",
        text_color="white", dropdown_fg_color=C_SIDEBAR_2,
        dropdown_text_color="white", dropdown_hover_color=C_SIDEBAR_3,
        corner_radius=10, font=(FONT, 13),
    )
    dept_combo.pack(fill="x", pady=(6, 14))

    _sidebar_label(ctrl, "📅   Período de tiempo")
    ctk.CTkComboBox(
        ctrl, variable=var_time,
        values=TIMEFRAMES, state="readonly", width=250,
        fg_color=C_SIDEBAR_2, border_color=C_SIDEBAR_3,
        button_color=C_SIDEBAR_3, button_hover_color="#475569",
        text_color="white", dropdown_fg_color=C_SIDEBAR_2,
        dropdown_text_color="white", dropdown_hover_color=C_SIDEBAR_3,
        corner_radius=10, font=(FONT, 13),
    ).pack(fill="x", pady=(6, 20))

    ctk.CTkButton(
        ctrl, text="▶   Ejecutar Predicción IA",
        font=ctk.CTkFont(FONT, 14, "bold"),
        fg_color=C_ACCENT, hover_color=C_ACCENT_H,
        text_color="white", corner_radius=12, height=44,
        command=on_run_prediction,
    ).pack(fill="x")

    _sidebar_sep(parent, top=22, bottom=18)

    # ── Leyenda ──────────────────────────────────────────────
    leg = ctk.CTkFrame(parent, fg_color="transparent", corner_radius=0)
    leg.pack(fill="x", padx=20)

    ctk.CTkLabel(leg, text="LEYENDA DE NIVEL DE RIESGO",
                 font=ctk.CTkFont(FONT, 11, "bold"),
                 text_color="#8ab0da").pack(anchor="w", pady=(0, 12))

    for label, clr, desc in [
        ("Éxito",    "#86efac", "Casos por debajo del nivel endémico"),
        ("En Rango", "#fde047", "Dentro del canal endémico normal"),
        ("Brote",    "#ef4444", "Casos superan el canal endémico"),
    ]:
        row = ctk.CTkFrame(leg, fg_color="transparent", corner_radius=0)
        row.pack(anchor="w", pady=5, fill="x")

        dot = ctk.CTkFrame(row, fg_color=clr, corner_radius=5,
                           width=16, height=16)
        dot.pack(side="left", pady=2)
        dot.pack_propagate(False)

        txt = ctk.CTkFrame(row, fg_color="transparent", corner_radius=0)
        txt.pack(side="left", padx=12)
        ctk.CTkLabel(txt, text=label,
                     font=ctk.CTkFont(FONT, 13, "bold"),
                     text_color="#e2e8f0").pack(anchor="w")
        ctk.CTkLabel(txt, text=desc,
                     font=ctk.CTkFont(FONT, 11),
                     text_color="#8ab0da").pack(anchor="w")

    return dept_combo, lbl_file_status


# ── Helpers internos ─────────────────────────────────────────

def _sidebar_label(parent, text: str):
    ctk.CTkLabel(parent, text=text,
                 font=ctk.CTkFont(FONT, 13, "bold"),
                 text_color="#cbd5e1").pack(anchor="w")


def _sidebar_sep(parent, top=16, bottom=16):
    ctk.CTkFrame(parent, fg_color=C_SIDEBAR_2,
                 corner_radius=0, height=1).pack(
        fill="x", pady=(top, bottom))
