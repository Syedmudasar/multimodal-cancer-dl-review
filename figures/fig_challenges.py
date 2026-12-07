"""
Figure 6 - Challenges, opportunities and future prospects for multimodal deep learning in oncology.
Each row links one recurring challenge identified in the review to the opportunity that
addresses it and the longer-term prospect it opens. Plain black-and-white block diagram.

Run:  python fig_challenges.py   (from the figures/ folder)
Out:  ../output/fig_challenges.png (600 dpi), .pdf (vector), .tiff (600 dpi)
"""
import logging
import os
import matplotlib
matplotlib.use("Agg")
logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)
import matplotlib.pyplot as plt
from style import OUT
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

plt.rcParams.update({"font.family": "serif",
                     "font.serif": ["Liberation Serif", "Times New Roman", "Nimbus Roman", "DejaVu Serif"],
                     "pdf.fonttype": 42, "ps.fonttype": 42})
INK = "black"
HEAD_FILL = ["#F6CFCB", "#FBE6A6", "#CBE8D3"]  # challenges, opportunities, prospects

ROWS = [
    ("Limited external validation",
     "Multi-centre and federated\ncohorts; common test sets",
     "Prospective clinical\nevaluation"),
    ("Missing modalities shrink\ncomplete-case cohorts",
     "Missingness-aware fusion;\nmodality masking",
     "Models that accept any\nsubset of modalities"),
    ("Fusion mechanisms compared\nunder different protocols",
     "Benchmarks with fixed encoders,\nsplits and metrics",
     "Standardised fusion\nbenchmarks"),
    ("Black-box fusion stage",
     "Inspectable gates and attention;\nexplainable AI methods",
     "Clinically validated\nexplanations"),
    ("Scarce annotated data;\nprivacy constraints",
     "Foundation models, self-supervision,\nfederated learning",
     "Shared, privacy-preserving\ndata infrastructure"),
    ("Demographic bias in\ntraining cohorts",
     "Diverse cohorts; subgroup\nperformance audits",
     "Equitable deployment\nacross populations"),
]
HEADS = ["Challenges", "Opportunities", "Future prospects"]

W, H, GAP_X, GAP_Y = 3.6, 0.78, 0.95, 0.24
xs = [0, W + GAP_X, 2 * (W + GAP_X)]
fig, ax = plt.subplots(figsize=(10.5, 6.6))
ax.set_xlim(-0.1, xs[2] + W + 0.1); ax.axis("off")

top = len(ROWS) * (H + GAP_Y) + 0.15
for x, head, hf in zip(xs, HEADS, HEAD_FILL):
    ax.add_patch(FancyBboxPatch((x, top), W, 0.55, boxstyle="square,pad=0", fc=hf, ec=INK, lw=0.9))
    ax.text(x + W / 2, top + 0.275, head, ha="center", va="center", fontsize=11.5, fontweight="bold")

for r, row in enumerate(ROWS):
    y = top - 0.25 - (r + 1) * H - r * GAP_Y
    for c, (x, txt) in enumerate(zip(xs, row)):
        ax.add_patch(FancyBboxPatch((x, y), W, H, boxstyle="round,pad=0,rounding_size=0.06",
                                    fc="white", ec=INK, lw=0.9, ls="-" if c < 2 else (0, (4, 2))))
        ax.text(x + W / 2, y + H / 2, txt, ha="center", va="center", fontsize=9.6, linespacing=1.25)
        if c < 2:
            ax.add_patch(FancyArrowPatch((x + W + 0.08, y + H / 2), (x + W + GAP_X - 0.08, y + H / 2),
                                         arrowstyle="-|>", mutation_scale=11, lw=0.9, color=INK))
ax.set_ylim(y - 0.1, top + 0.65)
ax.set_aspect("equal")

for ext, kw in (("png", dict(dpi=600)), ("pdf", {}), ("tiff", dict(dpi=600, pil_kwargs={"compression": "tiff_lzw"}))):
    fig.savefig(os.path.join(OUT, f"fig_challenges.{ext}"), facecolor="white", bbox_inches="tight", pad_inches=0.05, **kw)
print("saved fig_challenges.png / .pdf / .tiff")
