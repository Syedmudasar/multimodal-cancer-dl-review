"""
Figure 5 - Scale and evaluation breadth of computational-pathology foundation models.
(a) whole-slide images used for pretraining (log scale)
(b) downstream tasks or benchmarks reported in the original paper

Every value is taken from the original publication (see the reference list):
  UNI (Chen et al., Nat Med 2024): 100,426 WSIs (Mass-100K); 34 tasks
  CONCH (Lu et al., Nat Med 2024): 1.17M image-caption pairs (no WSI count); 14 benchmarks
  Virchow (Vorontsov et al., Nat Med 2024): ~1.5M WSIs
  Prov-GigaPath (Xu et al., Nature 2024): 171,189 slides; 26 tasks
  CHIEF (Wang et al., Nature 2024): 60,530 WSIs
  TITAN (Ding et al., Nat Med 2025): 335,645 WSIs
  MUSK (Xiang et al., Nature 2025): 50M images + 1B text tokens (no WSI count); 23 benchmarks
Hatched bars = vision-language models; solid bars = vision-only models.

Run:  python fig_foundation_models.py   (from the figures/ folder)
Out:  ../output/fig_foundation_models.png (600 dpi), .pdf (vector), .tiff (600 dpi)
"""
import logging
import os
import matplotlib
matplotlib.use("Agg")
logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)
import matplotlib.pyplot as plt
from style import OUT
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Liberation Serif", "Times New Roman", "Nimbus Roman", "DejaVu Serif"],
    "pdf.fonttype": 42, "ps.fonttype": 42, "hatch.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": "black", "axes.linewidth": 0.8,
    "xtick.labelsize": 8, "ytick.labelsize": 8,
})
INK, MUTED, GRID = "black", "#333333", "#dddddd"
VIS_ONLY, VIS_ONLY_E = "#3A6FD8", "#28468C"      # vision-only = blue
VIS_LANG, VIS_LANG_E = "#2E8B4A", "#1C5A30"      # vision-language = green (hatched)

# (name, year, value, vision-language?)
SLIDES = [("CHIEF", 2024, 60_530, False), ("UNI", 2024, 100_426, False),
          ("Prov-GigaPath", 2024, 171_189, False), ("TITAN", 2025, 335_645, True),
          ("Virchow", 2024, 1_500_000, False)]
TASKS = [("CONCH", 2024, 14, True), ("MUSK", 2025, 23, True),
         ("Prov-GigaPath", 2024, 26, False), ("UNI", 2024, 34, False)]

fig, axs = plt.subplots(2, 1, figsize=(6.0, 4.6), gridspec_kw=dict(hspace=1.0, height_ratios=[5, 4]))

def title(ax, letter, text, sub):
    ax.text(0, 1.10, f"({letter})  {text}", transform=ax.transAxes, fontsize=9,
            fontweight="bold", color=INK, va="bottom")
    ax.text(0, 1.02, sub, transform=ax.transAxes, fontsize=8, color=MUTED, va="bottom")

def bars(ax, rows, fmt):
    y = range(len(rows))
    for i, (n, yr, v, vl) in enumerate(rows):
        ax.barh(i, v, height=0.62, color=VIS_LANG if vl else VIS_ONLY,
                edgecolor=VIS_LANG_E if vl else VIS_ONLY_E,
                hatch="////" if vl else None, linewidth=0.7, zorder=3)
        ax.text(v * (1.06 if ax.get_xscale() == "log" else 1) + (0 if ax.get_xscale() == "log" else 0.6),
                i, fmt(v), va="center", fontsize=8, color=INK)
    ax.set_yticks(list(y)); ax.set_yticklabels([f"{n} ({yr})" for n, yr, _, _ in rows])
    ax.grid(axis="x", color=GRID, linewidth=0.7, zorder=0); ax.tick_params(axis="y", length=0)

ax = axs[0]; ax.set_xscale("log"); ax.set_xlim(2e4, 6e6)
bars(ax, SLIDES, lambda v: "≈1.5M" if v >= 1e6 else f"{v:,}")
ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{int(v):,}"))
ax.set_xlabel("Whole-slide images used for pretraining (log scale)", fontsize=8)
title(ax, "a", "Pretraining scale", "models that report a whole-slide count")

ax = axs[1]; ax.set_xlim(0, 40)
bars(ax, TASKS, lambda v: f"{v}")
ax.set_xlabel("Downstream tasks or benchmarks evaluated", fontsize=8)
title(ax, "b", "Evaluation breadth", "as reported in each original paper")

fig.legend(handles=[Patch(facecolor=VIS_ONLY, edgecolor=VIS_ONLY_E, label="Vision only"),
                    Patch(facecolor=VIS_LANG, edgecolor=VIS_LANG_E, hatch="////", label="Vision–language")],
           loc="lower center", ncol=2, frameon=False, fontsize=8, bbox_to_anchor=(0.5, -0.07))

for ext, kw in (("png", dict(dpi=600)), ("pdf", {}), ("tiff", dict(dpi=600, pil_kwargs={"compression": "tiff_lzw"}))):
    fig.savefig(os.path.join(OUT, f"fig_foundation_models.{ext}"), facecolor="white", bbox_inches="tight", pad_inches=0.1, **kw)
print("saved fig_foundation_models.png / .pdf / .tiff")
