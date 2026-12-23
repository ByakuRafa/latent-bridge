#!/usr/bin/env python3
"""Generate publication-grade architecture diagram (fig00_architecture.{png,pdf})."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "outputs" / "figures" / "pt"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def draw_box(ax, x, y, w, h, title, subtitle, fc, ec, title_col="#111111",
             sub_col="#2A2A2A", lw=1.0, badge=None, badge_fc="#555555", badge_w=1.85):
    box = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.05,rounding_size=0.14",
        facecolor=fc, edgecolor=ec, linewidth=lw, zorder=3,
    )
    ax.add_patch(box)
    cy = y + h * (0.68 if subtitle else 0.50)
    ax.text(x + w / 2, cy, title, ha="center", va="center",
            fontsize=6.7, fontweight="bold", color=title_col, zorder=4)
    if subtitle:
        ax.text(x + w / 2, y + h * 0.31, subtitle, ha="center", va="center",
                fontsize=5.55, color=sub_col, linespacing=1.28, zorder=4)
    if badge:
        bw = min(w * 0.86, badge_w)
        bh = 0.25
        bx = x + (w - bw) / 2
        by = y + h - bh * 0.42
        bd = FancyBboxPatch(
            (bx, by), bw, bh,
            boxstyle="round,pad=0.02,rounding_size=0.09",
            facecolor=badge_fc, edgecolor="white", linewidth=0.6, zorder=5,
        )
        ax.add_patch(bd)
        ax.text(bx + bw / 2, by + bh / 2, badge, ha="center", va="center",
                fontsize=4.95, fontweight="bold", color="white", zorder=6)


def draw_arrow(ax, x1, y1, x2, y2, color="#333333", ls="-", lw=1.0):
    arr = FancyArrowPatch(
        (x1, y1), (x2, y2),
        arrowstyle="-|>,head_length=4.2,head_width=2.6",
        color=color, linestyle=ls, linewidth=lw, zorder=4,
    )
    ax.add_patch(arr)


def main():
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Liberation Sans", "Nimbus Sans", "Arial", "DejaVu Sans"],
        "mathtext.fontset": "dejavusans",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })

    fig, ax = plt.subplots(figsize=(7.16, 3.25), dpi=300)
    ax.set_xlim(0, 14.2)
    ax.set_ylim(0, 5.55)
    ax.axis("off")

    # Background lane containers
    slow_lane = FancyBboxPatch(
        (0.15, 3.05), 13.90, 2.35,
        boxstyle="round,pad=0.04,rounding_size=0.16",
        facecolor="#F4F8FB", edgecolor="#B8D0E4", linewidth=0.8, linestyle="--", zorder=1,
    )
    fast_lane = FancyBboxPatch(
        (0.15, 0.15), 13.90, 2.35,
        boxstyle="round,pad=0.04,rounding_size=0.16",
        facecolor="#F6FAF7", edgecolor="#B7D9C8", linewidth=0.8, linestyle="--", zorder=1,
    )
    ax.add_patch(slow_lane)
    ax.add_patch(fast_lane)

    ax.text(0.35, 5.18, "Estágio Lento (Sistema 2) — atualizado a cada R = 50 passos",
            fontsize=6.8, fontweight="bold", color="#005280", va="center", zorder=2)
    ax.text(7.35, 2.30, "Estágio Rápido (Sistema 1) — 20 Hz fixo no simulador",
            fontsize=6.8, fontweight="bold", color="#006B4D", va="center", zorder=2)

    # Top row boxes (Slow stage)
    y_top = 3.28
    h_top = 1.52
    draw_box(ax, 0.35, y_top, 2.25, h_top,
             "Entrada Multimodal",
             "Câmera agentview\n(256×256 RGB)\n+ instrução textual",
             fc="#FFFFFF", ec="#777777", lw=0.9)

    draw_box(ax, 3.02, y_top, 2.55, h_top,
             "Emissor Qwen3-VL",
             "8B ou 4B (BF16)\nPrefill único (36 c.) ou\nSaída Antecipada (18 c.)",
             fc="#E9EEF5", ec="#4A6B8A", lw=1.1,
             badge="CONGELADO (0 grad.)", badge_fc="#4A6B8A", badge_w=2.05)

    draw_box(ax, 5.99, y_top, 2.20, h_top,
             "Extração e Filtro",
             "Remoção Token-0\n(attention sink)\nMistura L18 / L36",
             fc="#FFFFFF", ec="#0072B2", lw=0.95)

    draw_box(ax, 8.61, y_top, 2.55, h_top,
             "Ponte Latente",
             "XAttn ou MLP-Pool\n12,05M–16,27M parâm.\n" + r"Norm. $\ell_2 \times \gamma\sqrt{960}$",
             fc="#FFF5E0", ec="#D55E00", lw=1.25,
             badge="TREINÁVEL (fp32)", badge_fc="#D55E00", badge_w=1.85)

    draw_box(ax, 11.58, y_top, 2.28, h_top,
             "Pacote Latente Z",
             r"$K$ tokens $\in \mathbb{R}^{K\times 960}$" + "\n7,50 KiB p/ K=4 (BF16)\nCache por R passos",
             fc="#E6F4FA", ec="#0072B2", lw=1.1)

    ym_top = y_top + h_top / 2
    draw_arrow(ax, 2.65, ym_top, 2.97, ym_top)
    draw_arrow(ax, 5.62, ym_top, 5.94, ym_top)
    draw_arrow(ax, 8.24, ym_top, 8.56, ym_top)
    draw_arrow(ax, 11.21, ym_top, 11.53, ym_top)

    # Bottom row boxes (Fast stage)
    y_bot = 0.38
    h_bot = 1.56
    draw_box(ax, 0.35, y_bot, 2.35, h_bot,
             "Estado de Cena (t)",
             "Imagem agentview (o_t)\n+ propriocepção 8-DoF\n+ prefixo VL preservado",
             fc="#FFFFFF", ec="#777777", lw=0.9)

    draw_box(ax, 3.15, y_bot, 4.30, h_bot,
             "ProtectedSmolVLALatentWrapper",
             "dual_pass: 16 c. VLM + Action Expert\n"
             + r"$(1 - \alpha)\,a_{\mathrm{nat}} + \alpha\,a_Z$  |  gate $\alpha$ treinável" + "\n"
             + r"Fail-closed exato em $\alpha = 0$ ($\max|\Delta v| = 0{,}0$)",
             fc="#FFF5E0", ec="#D55E00", lw=1.25,
             badge="GATE α TREINÁVEL", badge_fc="#D55E00", badge_w=1.95)

    draw_box(ax, 7.90, y_bot, 3.10, h_bot,
             "Receptor SmolVLA",
             "SmolVLM2 (16 c., d = 960)\nAction Expert (Flow Matching)\nPré-treinado em LIBERO",
             fc="#E9EEF5", ec="#4A6B8A", lw=1.1,
             badge="CONGELADO (0 grad.)", badge_fc="#4A6B8A", badge_w=2.05)

    draw_box(ax, 11.45, y_bot, 2.41, h_bot,
             "Controle Motor",
             "Ações contínuas 7-DoF\nchunk = 50, exec. = 10\n5 chunks / janela R = 50",
             fc="#E4F5EC", ec="#009E73", lw=1.1)

    ym_bot = y_bot + h_bot / 2
    draw_arrow(ax, 2.75, ym_bot, 3.10, ym_bot)
    draw_arrow(ax, 7.50, ym_bot, 7.85, ym_bot)
    draw_arrow(ax, 11.05, ym_bot, 11.40, ym_bot)

    # Cross-tier latent injection arrow: Z -> Wrapper (routed cleanly in the gap y=2.76)
    zx = 12.72
    zy = y_top - 0.05
    wx = 6.75
    wy = y_bot + h_bot + 0.05
    ymid = 2.77
    ax.plot([zx, zx, wx], [zy, ymid, ymid], color="#0072B2", lw=1.25, ls="-", zorder=4)
    draw_arrow(ax, wx, ymid, wx, wy, color="#0072B2", lw=1.25)
    ax.text(9.75, ymid,
            "Injeção latente contínua Z (cache reutilizado por 5 chunks rápidos)",
            ha="center", va="center", fontsize=5.75, fontweight="bold", color="#005280",
            bbox=dict(boxstyle="round,pad=0.16", fc="white", ec="#B8D0E4", lw=0.55), zorder=5)

    # Observation feed down to fast stage (left edge, cleanly clear of lane header)
    draw_arrow(ax, 1.48, y_top - 0.05, 1.48, y_bot + h_bot + 0.05, color="#777777", ls=":", lw=0.95)

    for ext in ("png", "pdf"):
        out_path = OUT_DIR / f"fig00_architecture.{ext}"
        fig.savefig(out_path, bbox_inches="tight", pad_inches=0.06, dpi=300)
        print(f"Saved {out_path} ({out_path.stat().st_size} B)")
    plt.close(fig)


if __name__ == "__main__":
    main()
