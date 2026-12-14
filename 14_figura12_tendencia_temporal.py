#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Figura 12 - Tendencia temporal do uso de medicamentos selecionados por semestre
de internacao (% dos pacientes expostos), HCFMRP-USP, 2020-2022 (n = 508).

Le a aba "Por_paciente" da planilha Tendencia_temporal_n508.xlsx e gera, em
600 dpi (TIFF LZW + PDF vetorial + PNG):
  - Fig12_Tendencia_temporal   figura completa (2 x 3 paineis)
  - Fig12a ... Fig12f           um arquivo por painel
  - Fig12_paineis.json          caixas (px) de cada painel na figura completa,
                                usadas para o zoom (Morph) da apresentacao

Regras (iguais a Figura 12 da tese):
  - semestre pela Data de entrada (S1 = jan-jun; S2 = jul-dez);
  - excluidos os 11 pacientes "Reclassificado (vacinado c/ data 2020)" = Sim;
  - adultos = idade >= 18 anos; n no eixo = adultos/todos no semestre;
  - linha vertical pontilhada = divulgacao do estudo-chave.

Uso:
    python 14_figura12_tendencia_temporal.py --xlsx Tendencia_temporal_n508.xlsx --outdir figuras
"""
import argparse
import json
import os
import unicodedata

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd

COLOR_ADULT = "#1D9E75"
COLOR_ALL = "#8A94A0"
COLOR_TEXT = "#222222"
COLOR_AXIS = "#5B6470"
plt.rcParams["font.family"] = "DejaVu Sans"

SEMS = ["2020 S1", "2020 S2", "2021 S1", "2021 S2", "2022 S1", "2022 S2"]
ANTICOAG = "Anticoagulante dose terapêutica provável"

# (coluna na planilha, titulo do painel, marco (rotulo, data) ou None)
PANELS = [
    ("Dexametasona", "Dexametasona", ("RECOVERY dexa", "2020-06-16")),
    ("Metilprednisolona", "Metilprednisolona", None),
    ("Azitromicina", "Azitromicina", ("RECOVERY azitro", "2020-12-14")),
    ("Hidroxicloroquina/cloroquina", "Hidroxicloroquina/cloroquina", ("RECOVERY HCQ", "2020-06-05")),
    (ANTICOAG, "Anticoagulante dose terapêutica (provável)", ("ATTACC/REMAP-CAP", "2021-08-26")),
    ("Antibacteriano Watch", "Antibacteriano Watch", None),
]
LETTERS = "abcdef"


def load(xlsx):
    df = pd.read_excel(xlsx, sheet_name="Por_paciente")
    anticoag = [c for c in df.columns if c.startswith("Anticoagulante dose")][0]
    df = df.rename(columns={anticoag: ANTICOAG})
    df = df[df["Reclassificado (vacinado c/ data 2020)"] != "Sim"].copy()
    dt = pd.to_datetime(df["Data de entrada"])
    df["sem"] = dt.dt.year.astype(str) + " S" + ((dt.dt.month > 6) + 1).astype(str)
    df["adulto"] = df["Idade"] >= 18
    return df


def series(df, col):
    out = {}
    for g, sub in (("adultos", df[df.adulto]), ("todos", df)):
        grp = sub.groupby("sem")
        out[g] = [100 * (grp.get_group(s)[col] == "Sim").mean() if s in grp.groups else np.nan for s in SEMS]
        out["n_" + g] = [len(grp.get_group(s)) if s in grp.groups else 0 for s in SEMS]
    return out


def date_to_x(date):
    """Posicao no eixo: centro de cada semestre = indice 0..5 (meio do semestre)."""
    d = pd.Timestamp(date)
    months = (d.year - 2020) * 12 + (d.month - 1) + (d.day - 1) / 30.5
    return months / 6 - 0.5


def draw(ax, df, col, title, marco, xlabels, legend):
    s = series(df, col)
    x = np.arange(len(SEMS))
    ax.plot(x, s["todos"], color=COLOR_ALL, lw=2.0, ls=(0, (4, 2.5)), marker="o", ms=5, label="Todos", zorder=3)
    ax.plot(x, s["adultos"], color=COLOR_ADULT, lw=2.8, marker="o", ms=8, label="Adultos (≥18 anos)", zorder=4)
    for xi, v in zip(x, s["adultos"]):
        if not np.isnan(v):
            ax.annotate(f"{v:.0f}", (xi, v), textcoords="offset points", xytext=(0, 7), ha="center",
                        fontsize=10, color=COLOR_TEXT)
    if marco:
        xm = date_to_x(marco[1])
        ax.axvline(xm, color="black", lw=1.2, ls=(0, (2, 1.5)), zorder=2)
        ax.text(xm + 0.04, 98, marco[0], fontsize=10, color=COLOR_TEXT, va="top", ha="left")
    ax.set_ylim(0, 105)
    ax.set_xlim(-0.35, len(SEMS) - 0.65)
    ax.yaxis.set_major_formatter(PercentFormatter(decimals=0))
    ax.set_yticks(range(0, 101, 20))
    ax.tick_params(axis="y", labelsize=11, colors=COLOR_AXIS, length=0)
    ax.set_xticks(x)
    if xlabels:
        ax.set_xticklabels([f"{sm}\n(n={a}/{t})" for sm, a, t in zip(SEMS, s["n_adultos"], s["n_todos"])],
                           fontsize=8.8, color=COLOR_AXIS)
    else:
        ax.set_xticklabels([])
    ax.grid(axis="y", color="#E6E6E6", lw=0.9)
    for sp in ("top", "right", "left"):
        ax.spines[sp].set_visible(False)
    ax.spines["bottom"].set_color("#BBBBBB")
    ax.set_title(title, loc="left", fontsize=13, fontweight="bold", color=COLOR_TEXT, pad=8)
    if legend:
        ax.legend(loc="upper left", bbox_to_anchor=(0.02, 0.90), frameon=False, fontsize=11)


def save(fig, base, dpi):
    fig.savefig(base + ".tiff", dpi=dpi, format="tiff", pil_kwargs={"compression": "tiff_lzw"})
    fig.savefig(base + ".pdf", format="pdf")
    fig.savefig(base + ".png", dpi=dpi)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--xlsx", required=True)
    ap.add_argument("--outdir", default="figuras")
    ap.add_argument("--dpi", type=int, default=600)
    args = ap.parse_args()
    os.makedirs(args.outdir, exist_ok=True)
    df = load(args.xlsx)

    # ---------------- figura completa (rotulos de semestre em todos os paineis,
    # para que cada painel seja legivel sozinho no zoom da apresentacao)
    fig, axes = plt.subplots(2, 3, figsize=(16, 9.2), dpi=args.dpi)
    fig.subplots_adjust(left=0.045, right=0.99, top=0.90, bottom=0.12, hspace=0.42, wspace=0.22)
    for i, (ax, (col, title, marco)) in enumerate(zip(axes.flat, PANELS)):
        draw(ax, df, col, title, marco, xlabels=True, legend=(i == 0))
    fig.text(0.008, 0.975, "Uso por semestre de internação (% dos pacientes expostos)", fontsize=16,
             fontweight="bold", color=COLOR_TEXT, va="top")
    fig.text(0.008, 0.012, "n = adultos/todos no semestre. Linha tracejada vertical: divulgação do estudo-chave. "
             "Excluídos 11 pacientes vacinados com data de 2020 (data incerta).", fontsize=10.5, color="#666666")
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    H = fig.bbox.height
    boxes = {}
    for i, ax in enumerate(axes.flat):
        bb = ax.get_tightbbox(r)
        pad = 0.03 * args.dpi
        boxes[f"Fig12{LETTERS[i]}"] = [int(max(bb.x0 - pad, 0)), int(max(H - bb.y1 - pad, 0)),
                                       int(min(bb.x1 + pad, fig.bbox.width)), int(min(H - bb.y0 + pad, H))]
    boxes["__size__"] = [int(fig.bbox.width), int(H)]
    save(fig, os.path.join(args.outdir, "Fig12_Tendencia_temporal"), args.dpi)
    plt.close(fig)
    with open(os.path.join(args.outdir, "Fig12_paineis.json"), "w") as f:
        json.dump(boxes, f, indent=1)

    # ---------------- um arquivo por painel
    for i, (col, title, marco) in enumerate(PANELS):
        fig, ax = plt.subplots(figsize=(6.4, 4.6), dpi=args.dpi)
        fig.subplots_adjust(left=0.11, right=0.98, top=0.90, bottom=0.17)
        draw(ax, df, col, title, marco, xlabels=True, legend=True)
        slug = unicodedata.normalize("NFKD", title.split(" (")[0]).encode("ascii", "ignore").decode()
        slug = slug.replace("/", "_").replace(" ", "_")
        save(fig, os.path.join(args.outdir, f"Fig12{LETTERS[i]}_{slug}"), args.dpi)
        plt.close(fig)
        print("salvo:", f"Fig12{LETTERS[i]}_{slug}")


if __name__ == "__main__":
    main()
