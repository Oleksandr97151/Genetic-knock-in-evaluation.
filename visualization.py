"""
Benchling-style alignment and sequence map visualization.
"""

from __future__ import annotations
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
from typing import Optional

# ── Constants ─────────────────────────────────────────────────────────────────

BASES_PER_ROW = 60   # bases per display row
MAX_ROWS      = 30   # safety cap

# Benchling-inspired base palette
BASE_COLORS = {
    "A": "#3EC52F",  # green
    "T": "#FF4444",  # red
    "G": "#F7941E",  # orange
    "C": "#4B8BF5",  # blue
    "N": "#999999",  # grey
    "-": "#E4E4E4",  # gap (very light)
}

# Feature annotation palette
FEAT = {
    "grna":         "#7C3AED",  # violet
    "primer":       "#D97706",  # amber
    "knock_in":     "#059669",  # emerald
    "cut_site":     "#DC2626",  # red
    "insertion":    "#DC2626",
    "deletion":     "#2563EB",
    "substitution": "#D97706",
}

# Row layout — y coordinates within each subplot  (ylim = 0 … ROW_H)
ROW_H     = 5.8
ANN_TOP   = 5.1    # top annotation arrow y-centre
REF_Y     = 4.1    # reference sequence boxes y-centre
MATCH_Y   = 3.35   # match-indicator line y
SAN_Y     = 2.55   # sanger sequence boxes y-centre
ANN_BOT   = 1.55   # bottom annotation arrow y-centre
RULER_Y   = 0.75   # position numbers y

BOX_W     = 0.88   # base box width  (data units = 1 per base)
BOX_H     = 0.74   # base box height
FONT_BASE = 6.2    # pt  – base letter
FONT_ANN  = 5.6    # pt  – annotation label inside arrow
FONT_RULE = 5.0    # pt  – position numbers


# ── Low-level drawing helpers ─────────────────────────────────────────────────

def _draw_base(ax, x: float, y: float, base: str,
               highlight: Optional[str] = None,
               border: Optional[str] = None):
    """Draw one coloured base rectangle with letter."""
    base = base.upper()
    bg = highlight or BASE_COLORS.get(base, "#CCCCCC")
    fg = "white" if base not in ("-", "N") else "#999"

    rect = mpatches.FancyBboxPatch(
        (x - BOX_W / 2, y - BOX_H / 2), BOX_W, BOX_H,
        boxstyle="round,pad=0.04",
        facecolor=bg,
        edgecolor=border or "none",
        linewidth=0.8 if border else 0,
        zorder=2,
    )
    ax.add_patch(rect)
    ax.text(x, y, base,
            ha="center", va="center",
            fontsize=FONT_BASE, fontweight="bold",
            color=fg, zorder=3,
            fontfamily="monospace")


def _draw_arrow_feature(ax, x0: float, x1: float, y: float,
                        color: str, label: str,
                        strand: str = "+", height: float = 0.42):
    """
    Benchling-style annotation arrow.
    Arrow body is a coloured polygon with a pointed tip indicating strand.
    """
    if x1 <= x0:
        x1 = x0 + 0.4
    span = x1 - x0
    h2   = height / 2
    tip  = min(0.55, span * 0.22)

    if strand == "+":
        verts = [
            (x0,        y - h2),
            (x1 - tip,  y - h2),
            (x1,        y      ),
            (x1 - tip,  y + h2),
            (x0,        y + h2),
        ]
    else:
        verts = [
            (x1,        y - h2),
            (x0 + tip,  y - h2),
            (x0,        y      ),
            (x0 + tip,  y + h2),
            (x1,        y + h2),
        ]

    poly = plt.Polygon(
        verts, closed=True,
        facecolor=color, edgecolor="white",
        linewidth=0.4, zorder=4, alpha=0.92,
    )
    ax.add_patch(poly)

    mid = (x0 + x1) / 2
    if span >= 3.5:
        ax.text(mid, y, label,
                ha="center", va="center",
                fontsize=FONT_ANN, fontweight="bold",
                color="white", zorder=5, clip_on=True)
    elif span >= 1.0:
        # short feature: label above
        ax.text(mid, y + h2 + 0.06, label,
                ha="center", va="bottom",
                fontsize=FONT_ANN - 0.5, color=color,
                fontweight="bold", zorder=5, clip_on=True)


def _draw_cut_marker(ax, x: float):
    """Red dashed vertical line + scissors icon spanning ref–sanger tracks."""
    y_top = REF_Y + BOX_H / 2 + 0.12
    y_bot = SAN_Y - BOX_H / 2 - 0.12
    ax.plot([x, x], [y_bot, y_top],
            color=FEAT["cut_site"], lw=1.6, ls="--", zorder=6)
    ax.text(x, MATCH_Y, "✂", ha="center", va="center",
            fontsize=7.5, color=FEAT["cut_site"], zorder=7)


def _draw_indel_tick(ax, x: float, event_type: str, on_top: bool = False):
    """Small coloured triangle marking an indel on an annotation track."""
    y    = ANN_TOP - 0.05 if on_top else ANN_BOT + 0.05
    sym  = "▼" if on_top else "▲"
    col  = FEAT.get(event_type, "#888")
    ax.text(x, y, sym, ha="center", va="center",
            fontsize=5.5, color=col, zorder=6)


def _match_symbol(r: str, s: str) -> tuple[str, str]:
    if r == "-" or s == "-":
        return " ", "#bbb"
    if r == s:
        return "|", "#555"
    return "·", "#D97706"


# ── Row renderer ──────────────────────────────────────────────────────────────

def _render_row(ax,
                ref_chunk: str,
                san_chunk: str,
                aln_offset: int,    # alignment column of first base in chunk
                ref_start_bp: int,  # reference base-pair index at start of row
                san_start_bp: int,  # sanger   base-pair index at start of row
                *,
                cut_aln: Optional[int],
                ki_aln_start: Optional[int],
                ki_aln_end: Optional[int],
                indel_aln_pos: set,
                grna_aln_start: Optional[int],
                grna_aln_end: Optional[int],
                grna_strand: str,
                primer_aln_start: Optional[int],
                primer_aln_end: Optional[int],
                ):

    n = len(ref_chunk)
    xlim_end = n + 0.5
    ax.set_xlim(-0.5, xlim_end + 2.5)
    ax.set_ylim(0.2, ROW_H)
    ax.axis("off")
    ax.set_facecolor("#F9F9F9")

    # ── Row labels ────────────────────────────────────────────────────────────
    ax.text(-0.4, REF_Y, "Ref",    ha="right", va="center",
            fontsize=5, color="#555", fontfamily="monospace")
    ax.text(-0.4, SAN_Y, "Sanger", ha="right", va="center",
            fontsize=5, color="#555", fontfamily="monospace")

    # ── Base boxes ────────────────────────────────────────────────────────────
    ref_bp = ref_start_bp
    san_bp = san_start_bp

    for j in range(n):
        pos = aln_offset + j
        r   = ref_chunk[j]
        s   = san_chunk[j]

        is_cut   = cut_aln is not None and pos == cut_aln
        is_indel = pos in indel_aln_pos
        is_ki    = (ki_aln_start is not None and ki_aln_end is not None
                    and ki_aln_start <= pos < ki_aln_end)

        # Ref box highlight
        if is_cut:
            ref_hl = "#FFE066"
            san_hl = "#FFE066"
        elif is_indel and not is_ki:
            ref_hl = "#FFBBBB" if r != "-" else None
            san_hl = "#FFBBBB" if s != "-" else None
        else:
            ref_hl = None
            san_hl = "#B8F5C8" if is_ki else None

        _draw_base(ax, j, REF_Y, r, highlight=ref_hl,
                   border="#DC2626" if is_cut else None)
        _draw_base(ax, j, SAN_Y, s, highlight=san_hl,
                   border="#059669" if is_ki else (
                   "#DC2626" if is_cut else None))

        # Match track
        sym, col = _match_symbol(r, s)
        ax.text(j, MATCH_Y, sym,
                ha="center", va="center",
                fontsize=5.5, color=col, zorder=2)

        # Ruler (every 10 bases, using ref coords)
        if r != "-":
            if ref_bp % 10 == 0:
                ax.text(j, RULER_Y, str(ref_bp + 1),
                        ha="center", va="center",
                        fontsize=FONT_RULE - 0.3, color="#777")
            ref_bp += 1
        if s != "-":
            san_bp += 1

    # End-of-row position numbers
    ax.text(n + 0.0, REF_Y, str(ref_bp),
            ha="left", va="center", fontsize=4.8, color="#666")
    ax.text(n + 0.0, SAN_Y, str(san_bp),
            ha="left", va="center", fontsize=4.8, color="#666")

    # ── Cut site vertical marker ───────────────────────────────────────────────
    if cut_aln is not None and aln_offset <= cut_aln < aln_offset + n:
        _draw_cut_marker(ax, cut_aln - aln_offset)

    # ── Helper: clamp annotation to this row's x range ────────────────────────
    def _row_x(a_aln: int) -> float:
        return float(a_aln - aln_offset)

    def _visible(a_start: int, a_end: int) -> bool:
        return not (a_end <= aln_offset or a_start >= aln_offset + n)

    def _clamped(a_start: int, a_end: int) -> tuple[float, float]:
        x0 = max(_row_x(a_start), -0.4)
        x1 = min(_row_x(a_end),   n - 0.1)
        return x0, x1

    # ── Top annotation track: gRNA ────────────────────────────────────────────
    if (grna_aln_start is not None and grna_aln_end is not None
            and _visible(grna_aln_start, grna_aln_end)):
        x0, x1 = _clamped(grna_aln_start, grna_aln_end)
        _draw_arrow_feature(ax, x0, x1, ANN_TOP,
                            FEAT["grna"], "gRNA", strand=grna_strand)

    # ── Top annotation track: primer ──────────────────────────────────────────
    if (primer_aln_start is not None and primer_aln_end is not None
            and _visible(primer_aln_start, primer_aln_end)):
        x0, x1 = _clamped(primer_aln_start, primer_aln_end)
        y_off = ANN_TOP - 0.55 if (grna_aln_start is not None
                                    and _visible(grna_aln_start, grna_aln_end)
                                    and abs(x0 - _row_x(grna_aln_start)) < 10) else ANN_TOP
        _draw_arrow_feature(ax, x0, x1, y_off,
                            FEAT["primer"], "Primer", strand="+")

    # ── Bottom annotation track: knock-in ─────────────────────────────────────
    if (ki_aln_start is not None and ki_aln_end is not None
            and _visible(ki_aln_start, ki_aln_end)):
        x0, x1 = _clamped(ki_aln_start, ki_aln_end)
        _draw_arrow_feature(ax, x0, x1, ANN_BOT,
                            FEAT["knock_in"], "Knock-in", strand="+")

    # ── Indel ticks ───────────────────────────────────────────────────────────
    # (indel markers drawn below Sanger sequence)


# ── Public: alignment figure ──────────────────────────────────────────────────

def plot_benchling_alignment(
    ref_aln: str,
    san_aln: str,
    *,
    cut_aln_pos: Optional[int] = None,
    ki_aln_start: Optional[int] = None,
    ki_aln_end: Optional[int] = None,
    indel_aln_positions: set | None = None,
    grna_aln_start: Optional[int] = None,
    grna_aln_end: Optional[int] = None,
    grna_strand: str = "+",
    primer_aln_start: Optional[int] = None,
    primer_aln_end: Optional[int] = None,
    title: str = "Pairwise Alignment",
) -> plt.Figure:
    """
    Multi-row Benchling-style base-level alignment figure.
    All position arguments are in *alignment column* coordinates.
    """
    indel_aln_positions = indel_aln_positions or set()
    total   = len(ref_aln)
    n_rows  = min(MAX_ROWS, (total + BASES_PER_ROW - 1) // BASES_PER_ROW)

    row_h_in  = 1.95   # inches per row
    fig_w     = 16.0
    fig_h     = n_rows * row_h_in + 0.5

    fig, axes = plt.subplots(n_rows, 1, figsize=(fig_w, fig_h),
                             squeeze=False)
    fig.patch.set_facecolor("white")
    fig.subplots_adjust(hspace=0.08, left=0.04, right=0.97,
                        top=0.96, bottom=0.01)
    fig.suptitle(title, fontsize=10, fontweight="bold", y=0.99)

    ref_bp = 0
    san_bp = 0

    for row_i, ax in enumerate(axes[:, 0]):
        start = row_i * BASES_PER_ROW
        end   = min(start + BASES_PER_ROW, total)

        _render_row(
            ax,
            ref_aln[start:end],
            san_aln[start:end],
            aln_offset   = start,
            ref_start_bp = ref_bp,
            san_start_bp = san_bp,
            cut_aln       = cut_aln_pos,
            ki_aln_start  = ki_aln_start,
            ki_aln_end    = ki_aln_end,
            indel_aln_pos = indel_aln_positions,
            grna_aln_start  = grna_aln_start,
            grna_aln_end    = grna_aln_end,
            grna_strand     = grna_strand,
            primer_aln_start = primer_aln_start,
            primer_aln_end   = primer_aln_end,
        )

        ref_bp += sum(1 for c in ref_aln[start:end] if c != "-")
        san_bp += sum(1 for c in san_aln[start:end] if c != "-")

    if total > MAX_ROWS * BASES_PER_ROW:
        axes[-1, 0].text(0, 0.3,
                         f"[Alignment truncated – showing first "
                         f"{MAX_ROWS * BASES_PER_ROW} of {total} columns]",
                         fontsize=6.5, color="#888")

    # ── Legend ────────────────────────────────────────────────────────────────
    legend_patches = [
        mpatches.Patch(color=BASE_COLORS["A"],   label="A"),
        mpatches.Patch(color=BASE_COLORS["T"],   label="T"),
        mpatches.Patch(color=BASE_COLORS["G"],   label="G"),
        mpatches.Patch(color=BASE_COLORS["C"],   label="C"),
        mpatches.Patch(color="#E4E4E4",          label="gap (−)"),
        mpatches.Patch(color="#FFE066",          label="Cut site"),
        mpatches.Patch(color="#FFBBBB",          label="Indel / mismatch"),
        mpatches.Patch(color="#B8F5C8",          label="Knock-in region"),
        mpatches.Patch(color=FEAT["grna"],       label="gRNA"),
        mpatches.Patch(color=FEAT["primer"],     label="Primer"),
        mpatches.Patch(color=FEAT["knock_in"],   label="Knock-in annot."),
    ]
    fig.legend(handles=legend_patches, loc="lower center",
               ncol=6, fontsize=6.0, framealpha=0.85,
               bbox_to_anchor=(0.5, -0.005))

    return fig


# ── Public: linear sequence map ───────────────────────────────────────────────

def plot_sequence_map(
    ref_len: int,
    sanger_len: int,
    *,
    guide,
    indels: list,
    ki,
    primer_pos: Optional[int],
    primer_end: Optional[int],
) -> plt.Figure:
    """
    Benchling-style linear overview map showing both sequences and annotations.
    """
    fig, axes = plt.subplots(2, 1, figsize=(14, 3.6),
                             gridspec_kw={"hspace": 0.55})
    fig.patch.set_facecolor("white")

    for ax, seq_len, label in zip(axes, [ref_len, sanger_len],
                                  ["Reference", "Sanger read"]):
        ax.set_xlim(0, seq_len)
        ax.set_ylim(-0.8, 2.5)
        ax.axis("off")

        # Backbone bar
        ax.barh(0.7, seq_len, left=0, height=0.28,
                color="#C7D8F0", edgecolor="#5585B5", linewidth=0.8, zorder=1)
        ax.text(-seq_len * 0.01, 0.7, label,
                ha="right", va="center", fontsize=8, fontweight="bold")

        # Tick marks every 50 bp
        for tick in range(0, seq_len + 1, max(50, (seq_len // 10 // 50) * 50)):
            ax.plot([tick, tick], [0.56, 0.84], color="#5585B5", lw=0.5)
            ax.text(tick, 0.42, str(tick), ha="center", va="top",
                    fontsize=5, color="#555")

    # ── Reference annotations ─────────────────────────────────────────────────
    ax_ref = axes[0]
    ax_ref.set_xlim(0, ref_len)

    if primer_pos is not None and primer_end is not None:
        _draw_arrow_feature(ax_ref, primer_pos, primer_end, 1.55,
                            FEAT["primer"], "Primer")

    if guide.found:
        _draw_arrow_feature(ax_ref, guide.grna_start, guide.grna_end, 1.55,
                            FEAT["grna"], "gRNA", strand=guide.strand)
        # Cut site
        cs = guide.cut_site
        ax_ref.annotate("", xy=(cs, 0.56), xytext=(cs, 1.10),
                        arrowprops=dict(arrowstyle="-|>",
                                        color=FEAT["cut_site"], lw=1.4))
        ax_ref.text(cs, 1.15, f"Cut\n{cs}", ha="center", va="bottom",
                    fontsize=5.5, color=FEAT["cut_site"], fontweight="bold")

    for ev in indels:
        rp   = ev.ref_position
        col  = FEAT.get(ev.type, "#888")
        ax_ref.plot([rp, rp], [0.56, 0.84], color=col, lw=1.8, zorder=4)

    # ── Sanger annotations ────────────────────────────────────────────────────
    ax_san = axes[1]
    ax_san.set_xlim(0, sanger_len)

    if ki.found:
        ks, ke = ki.sanger_start, ki.sanger_end
        _draw_arrow_feature(ax_san, ks, ke, 1.55,
                            FEAT["knock_in"], "Knock-in")
        mm_note = f"({ki.mismatches} mm)" if ki.mismatches else "(exact)"
        ax_san.text((ks + ke) / 2, 1.00, mm_note,
                    ha="center", va="top", fontsize=5.5, color=FEAT["knock_in"])

    # Legend
    legend_patches = [
        mpatches.Patch(color=FEAT["grna"],      label="gRNA"),
        mpatches.Patch(color=FEAT["primer"],    label="Primer"),
        mpatches.Patch(color=FEAT["cut_site"],  label="Cut site"),
        mpatches.Patch(color=FEAT["insertion"], label="Insertion"),
        mpatches.Patch(color=FEAT["deletion"],  label="Deletion"),
        mpatches.Patch(color=FEAT["knock_in"],  label="Knock-in"),
    ]
    fig.legend(handles=legend_patches, loc="lower center", ncol=6,
               fontsize=6.5, framealpha=0.85, bbox_to_anchor=(0.5, -0.04))

    fig.suptitle("Sequence Map", fontsize=9, fontweight="bold")
    return fig
