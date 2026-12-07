"""Shared plotting style for all figures of the review.

* Output goes to ../output (or the folder in the FIG_OUT environment variable).
* Figures are drawn at their printed width (TEXTWIDTH_IN x fraction used in the paper), so the
  font sizes set here are the sizes on the printed page (8 pt text, never below 7 pt).
* One fixed colour per data type (MODALITY), used in every figure that shows modalities.
* Clinical tasks use a separate purple scale (TASK), and single-series charts a neutral colour,
  so no colour carries two meanings. Each scale differs in lightness, and bars also carry
  hatching, so the figures stay readable when printed in black and white.
"""
import csv, logging, os
import matplotlib
matplotlib.use("Agg")
logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data")
OUT = os.environ.get("FIG_OUT", os.path.join(HERE, "..", "output"))
os.makedirs(OUT, exist_ok=True)
TEXTWIDTH_IN = 6.5          # \textwidth of the manuscript (468 pt)

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Liberation Sans", "Helvetica", "DejaVu Sans"],
    "font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
    "legend.fontsize": 7.5, "axes.titlesize": 8.5,
    "pdf.fonttype": 42, "ps.fonttype": 42, "hatch.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": "#888888", "axes.linewidth": 0.7,
    "xtick.color": "#333333", "ytick.color": "#333333",
    "axes.labelcolor": "#222222", "legend.frameon": False,
})

# ---- data types: the same colour in every figure (fill, light tint for diagram boxes, hatch)
MODALITY = {
    "histopathology": dict(c="#D9483B", tint="#F6CFCB", hatch="",     label="Histopathology / microscopy"),
    "omics":          dict(c="#3A6FD8", tint="#CFDDF7", hatch="////", label="Genomics / omics"),
    "radiology":      dict(c="#E8A800", tint="#FBE6A6", hatch="....", label="Radiology"),
    "clinical":       dict(c="#2E8B4A", tint="#CBE8D3", hatch="\\\\\\\\", label="Clinical variables / text"),
    "other_imaging":  dict(c="#8C5A2B", tint="#E8D6C4", hatch="xx",   label="Other imaging"),
}
# ---- clinical tasks: purple scale, dark to light (distinct in greyscale)
TASK_ORDER = ["Diagnosis/classification", "Prognosis/survival", "Diagnosis and prognosis",
              "Treatment response/planning", "Biomarker discovery"]
TASK_LABEL = ["Diagnosis or classification", "Prognosis or survival", "Diagnosis and prognosis",
              "Treatment response or planning", "Biomarker discovery"]
TASK_COLOUR = ["#3A6FD8", "#2E8B4A", "#6A51A3", "#E8A800", "#D9483B"]
TASK_TEXT = ["white", "white", "white", "black", "white"]
NEUTRAL = "#3C4A5A"          # single-series bars
GRID = "#D9D9D9"
ACCENT = "#3A6FD8"           # primary coloured bars
ACCENT2 = "#2E8B4A"          # secondary coloured bars
FAMILY_COLOUR = {
    "CNN": "#D9483B", "RNN": "#3A6FD8", "Transformer": "#2E8B4A",
    "Autoencoder": "#E8A800", "GNN": "#6A51A3", "LLM": "#0C9CA3",
    "Landmark fusion": "#8C5A2B", "Foundation model": "#C44E9A",
}

FAMILY_ORDER = ["CNN", "RNN", "Transformer", "Autoencoder", "GNN", "LLM",
                "Landmark fusion", "Foundation model"]


def width(frac):
    return TEXTWIDTH_IN * frac


def load_models():
    with open(os.path.join(DATA, "models_coded.csv"), newline="") as f:
        return list(csv.DictReader(f))


def grid_y(ax):
    ax.yaxis.grid(True, color=GRID, linewidth=0.6, zorder=0); ax.set_axisbelow(True)


def grid_x(ax):
    ax.xaxis.grid(True, color=GRID, linewidth=0.6, zorder=0); ax.set_axisbelow(True)


def save(fig, name):
    for ext, kw in (("pdf", {}), ("png", dict(dpi=600)),
                    ("tiff", dict(dpi=600, pil_kwargs={"compression": "tiff_lzw"}))):
        fig.savefig(os.path.join(OUT, f"{name}.{ext}"), facecolor="white",
                    bbox_inches="tight", pad_inches=0.03, **kw)
    plt.close(fig)
    print("saved", name)
