"""Overview of the review process (replaces the PRISMA-style flow diagram).

Plain journal style, same serif font as the other box diagram in the paper.
Run:  python fig_process.py   ->  writes fig_process.pdf/.png/.tiff
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import FancyBboxPatch
from style import save

for _f in font_manager.findSystemFonts():
    if "LiberationSerif" in _f:
        font_manager.fontManager.addfont(_f)
plt.rcParams.update({"font.family": "Liberation Serif", "pdf.fonttype": 42})

W, H = 6.6, 2.75
fig = plt.figure(figsize=(W, H))
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, W)
ax.set_ylim(0, H)
ax.axis("off")

margin, gap = 0.06, 0.36
col_w = (W - 2 * margin - 2 * gap) / 3
xs = [margin + i * (col_w + gap) for i in range(3)]
head_y, head_h = H - 0.38, 0.30
box_h, step = 0.42, 0.56
top = head_y - 0.14

columns = [
    ("Planning", [
        "Research questions\n(RQ1-RQ3)",
        "Search string; inclusion\nand exclusion criteria",
    ]),
    ("Conducting", [
        "Database search and reference\nlists of earlier reviews",
        "Duplicates removed; titles\nand abstracts screened",
        "Full texts read; landmark\nmodels added by hand",
        "Data charted; landmark\nmodels appraised",
    ]),
    ("Reporting", [
        "152 sources included",
        "50 charted models (32 + 10 + 8)\nand 5 public datasets",
        "Qualitative synthesis\n(results not pooled)",
        "Research gaps and the\nproposed model (HexaFuse)",
    ]),
]

def box(x, y, w, h, fc="white", lw=0.8):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.05",
                                fc=fc, ec="black", lw=lw))

def arrow(x0, y0, x1, y1):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                arrowprops=dict(arrowstyle="-|>", lw=0.8, color="black",
                                shrinkA=0, shrinkB=0, mutation_scale=8))

for i, (title, items) in enumerate(columns):
    x = xs[i]
    box(x, head_y, col_w, head_h, fc="#e8e8e8")
    ax.text(x + col_w / 2, head_y + head_h / 2, title, ha="center", va="center",
            fontsize=9.5, fontweight="bold")
    for k, label in enumerate(items):
        y = top - box_h - k * step
        box(x, y, col_w, box_h)
        ax.text(x + col_w / 2, y + box_h / 2, label, ha="center", va="center",
                fontsize=8, linespacing=1.15)
        if k:
            arrow(x + col_w / 2, y + box_h + (step - box_h), x + col_w / 2, y + box_h)
    if i < 2:
        arrow(x + col_w + 0.05, head_y + head_h / 2, xs[i + 1] - 0.05, head_y + head_h / 2)

save(fig, "fig_process")
