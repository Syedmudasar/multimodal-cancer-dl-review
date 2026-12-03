"""
Figure 2 - Scope of the review (block diagram).
Data modalities -> encoder families -> fusion mechanisms -> clinical tasks.

Run:  python fig2_overview.py   (from the figures/ folder)
Out:  ../output/fig2_overview.png (600 dpi), fig2_overview.pdf (vector), fig2_overview.tiff (600 dpi)
Requires: matplotlib >= 3.5
"""
import logging
import os
import matplotlib
matplotlib.use("Agg")
logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyArrowPatch
from style import MODALITY, OUT

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Liberation Serif", "Times New Roman", "Nimbus Roman", "DejaVu Serif"],
    "pdf.fonttype": 42, "ps.fonttype": 42,
})
K = "black"
HEAD = "#d9d9d9"          # header fill
LW = 0.8

DATA = ["Histopathology (WSI)", "Radiology (CT, MRI,\nmammography)", "Genomics and\ntranscriptomics",
        "Clinical variables", "Clinical text\n(reports, notes)"]
ENC = ["CNN", "RNN / LSTM / GRU", "Transformer", "Autoencoder", "GNN", "LLM"]
FUS = ["Concatenation", "Attention /\ncross-attention", "Gated fusion"]
TASK = ["Diagnosis\n(type, subtype, grade)", "Prognosis\n(survival, recurrence)"]
# modality index -> encoder indices most often paired with it in the reviewed studies
DATA_FILL = [MODALITY[k]["tint"] for k in ("histopathology", "radiology", "omics", "clinical", "clinical")]
LINKS = {0: [0, 2], 1: [0], 2: [2, 3, 4], 3: [1], 4: [5]}

W, H = 7.2, 4.35                      # inches: fits a full-width journal column
fig = plt.figure(figsize=(W, H))
ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis("off")

TOP, BOT = 3.72, 1.02                 # vertical extent of the box stacks
X = [0.10, 2.20, 4.05, 5.62]          # left edge of each column
BW = [1.50, 1.25, 1.12, 1.48]         # box width of each column
HEADS = ["Data modalities", "Encoder families", "Fusion mechanisms", "Clinical tasks"]

def rect(x, y, w, h, fc="white", ls="-", lw=LW, z=2):
    ax.add_patch(Rectangle((x, y), w, h, fc=fc, ec=K, lw=lw, ls=ls, zorder=z))

def stack(col, items, bh, fills=None):
    n = len(items)
    gap = min((TOP - BOT - n * bh) / (n - 1), 0.30) if n > 1 else 0
    total = n * bh + (n - 1) * gap
    y = (TOP + BOT) / 2 + total / 2 - bh
    mids = []
    for k, t in enumerate(items):
        rect(X[col], y, BW[col], bh, fc=fills[k] if fills else "white")
        ax.text(X[col] + BW[col] / 2, y + bh / 2, t, ha="center", va="center", fontsize=8.6,
                linespacing=1.2, zorder=3)
        mids.append(y + bh / 2); y -= bh + gap
    return mids, (mids[0] + bh / 2, mids[-1] - bh / 2)

for c, h in enumerate(HEADS):                         # column headers
    rect(X[c], TOP + 0.16, BW[c], 0.26, fc=HEAD)
    ax.text(X[c] + BW[c] / 2, TOP + 0.29, h, ha="center", va="center", fontsize=8.8,
            fontweight="bold")

m_d, _ = stack(0, DATA, 0.40, DATA_FILL)
m_e, e_ext = stack(1, ENC, 0.33)
m_f, f_ext = stack(2, FUS, 0.40)
m_t, t_ext = stack(3, TASK, 0.44)

# modality -> encoder pairings (straight lines)
for i, js in LINKS.items():
    for j in js:
        ax.plot([X[0] + BW[0], X[1]], [m_d[i], m_e[j]], color=K, lw=0.6, zorder=1)

def bus(col_from, ext_from, col_to, ext_to, label):
    """Bracket on the right of one column, arrow, bracket on the left of the next."""
    xa = X[col_from] + BW[col_from] + 0.09
    xb = X[col_to] - 0.09
    ym = (TOP + BOT) / 2
    for x, (ya, yb), s in ((xa, ext_from, -1), (xb, ext_to, 1)):
        ax.plot([x + s * 0.05, x, x, x + s * 0.05], [ya, ya, yb, yb], color=K, lw=LW, zorder=1)
    ax.add_patch(FancyArrowPatch((xa, ym), (xb, ym), arrowstyle="-|>", mutation_scale=9,
                                 lw=LW, color=K, shrinkA=0, shrinkB=0, zorder=4))
    ax.text((xa + xb) / 2, ym + 0.07, label, ha="center", va="bottom", fontsize=8, style="italic")

bus(1, e_ext, 2, f_ext, "features")
bus(2, f_ext, 3, t_ext, "fused")

# recurring gaps
rect(0.10, 0.06, W - 0.20, 0.78, ls=(0, (4, 3)))
ax.text(0.22, 0.68, "Recurring gaps:", fontsize=8.8, fontweight="bold", va="center")
ax.text(0.22, 0.34,
        "(i) external validation;  (ii) controlled comparison of fusion mechanisms;\n"
        "(iii) interpretability at the fusion stage;  (iv) demographic bias in public cohorts",
        fontsize=8.2, va="center", linespacing=1.3)
for c in range(4):                                    # dotted ties to the gaps box
    xc = X[c] + BW[c] / 2
    ax.plot([xc, xc], [0.84, BOT - 0.10], color=K, lw=0.5, ls=(0, (1, 2)), zorder=0)

for ext, kw in (("png", dict(dpi=600)), ("pdf", {}),
                ("tiff", dict(dpi=600, pil_kwargs={"compression": "tiff_lzw"}))):
    fig.savefig(os.path.join(OUT, f"fig2_overview.{ext}"), facecolor="white", bbox_inches="tight", pad_inches=0.03, **kw)
print("saved fig2_overview.png / .pdf / .tiff")
