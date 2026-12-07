"""
Figure 3 - The six architecture families reviewed (block diagrams).
(a) CNN (imaging)  (b) RNN (LSTM/GRU)  (c) Transformer  (d) Autoencoder-based fusion
(e) Graph neural network  (f) Large-language-model pipeline

Run:  python fig3_architectures.py   (from the figures/ folder)
Out:  ../output/fig3_architectures.png (600 dpi), .pdf (vector), .tiff (600 dpi)
Requires: matplotlib >= 3.5
"""
import logging
import os
import matplotlib
matplotlib.use("Agg")
logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from style import MODALITY, OUT
T_HIS, T_OMI, T_RAD, T_CLI = (MODALITY[k]["tint"] for k in ("histopathology", "omics", "radiology", "clinical"))

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Liberation Serif", "Times New Roman", "Nimbus Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "pdf.fonttype": 42, "ps.fonttype": 42,
})
K, LW, FS = "black", 0.8, 8.3
GREY = "#e6e6e6"                       # inputs and outputs

W, H = 7.6, 7.9
fig = plt.figure(figsize=(W, H))
ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(2.45, 10.35); ax.axis("off")

class Box:
    def __init__(self, cx, cy, w, h, text, fc="white"):
        self.cx, self.cy, self.w, self.h = cx, cy, w, h
        ax.add_patch(Rectangle((cx - w / 2, cy - h / 2), w, h, fc=fc, ec=K, lw=LW, zorder=3))
        ax.text(cx, cy, text, ha="center", va="center", fontsize=FS, linespacing=1.15, zorder=4)
    L = property(lambda s: (s.cx - s.w / 2, s.cy)); R = property(lambda s: (s.cx + s.w / 2, s.cy))
    T = property(lambda s: (s.cx, s.cy + s.h / 2)); B = property(lambda s: (s.cx, s.cy - s.h / 2))

def line(*pts):
    ax.plot([p[0] for p in pts], [p[1] for p in pts], color=K, lw=LW, zorder=2,
            solid_capstyle="butt", solid_joinstyle="miter")

def arrow(*pts):
    """Polyline through pts with one arrowhead at the last point."""
    if len(pts) > 2:
        line(*pts[:-1])
    ax.annotate("", xy=pts[-1], xytext=pts[-2], zorder=2,
                arrowprops=dict(arrowstyle="-|>", color=K, lw=LW, mutation_scale=7,
                                shrinkA=0, shrinkB=0))

def title(y, text):
    ax.text(0.08, y, text, fontsize=9, fontweight="bold", va="center")

def row(y, labels, x0, widths, gap, h=0.36, grey_ends=True):
    boxes, x = [], x0
    for i, (t, w) in enumerate(zip(labels, widths)):
        fc = GREY if grey_ends and i in (0, len(labels) - 1) else "white"
        boxes.append(Box(x + w / 2, y, w, h, t, fc)); x += w + gap
    for a, b in zip(boxes, boxes[1:]):
        arrow(a.R, b.L)
    return boxes

def merge(sources, target, xbus):
    """Join several boxes on a vertical bus, then one arrow into target."""
    ys = [s.cy for s in sources]
    for s in sources:
        line(s.R, (xbus, s.cy))
    line((xbus, min(ys)), (xbus, max(ys)))
    arrow((xbus, target.cy), target.L)

OUTW = 1.7
def splitout(src, diag_label, prog_label, cx_out):
    """Replace a single output with two stacked grey boxes: Diagnosis (upper), Prognosis (lower)."""
    y = src.cy
    xb = src.R[0] + 0.16
    diag = Box(cx_out, y + 0.26, OUTW, 0.34, diag_label, GREY)
    prog = Box(cx_out, y - 0.26, OUTW, 0.34, prog_label, GREY)
    line(src.R, (xb, y))
    line((xb, diag.cy), (xb, prog.cy))
    arrow((xb, diag.cy), diag.L)
    arrow((xb, prog.cy), prog.L)
    return diag, prog

# ------------------------------------------------------------------ (a) CNN (imaging)
title(10.00, "(a) Convolutional neural network (imaging)")
ya = 9.57
a_in = Box(0.98, ya, 1.55, 0.40, "Histopathology or\nCT / MRI image", T_HIS)
a1   = Box(3.00, ya, 1.55, 0.40, "Convolution +\npooling blocks")
a2   = Box(4.75, ya, 1.30, 0.40, "Fully connected\nlayer")
arrow(a_in.R, a1.L); arrow(a1.R, a2.L)
splitout(a2, "Diagnosis:\ntumour, subtype", "Prognosis:\nrisk, survival", 6.5)

# ------------------------------------------------------------------ (b) Recurrent network
title(8.82, "(b) Recurrent network (LSTM / GRU)")
yb = 8.39
b_in = Box(0.98, yb, 1.55, 0.40, "Expression series /\nclinical time-series", T_OMI)
b1   = Box(3.00, yb, 1.45, 0.40, "LSTM / GRU\nlayers")
b2   = Box(4.75, yb, 1.30, 0.40, "Sequence\nrepresentation")
arrow(b_in.R, b1.L); arrow(b1.R, b2.L)
splitout(b2, "Diagnosis:\ntype / subtype", "Prognosis:\nrecurrence, survival", 6.5)

# ------------------------------------------------------------------ (c) Transformer
title(7.64, "(c) Transformer (self-attention)")
yc = 7.21
c_in = Box(0.98, yc, 1.55, 0.40, "WSI patches or\ngene-set tokens", T_HIS)
c1   = Box(3.00, yc, 1.55, 0.40, "Self-attention\nencoder ($\\times N$)")
c2   = Box(4.75, yc, 1.30, 0.40, "Pooled [CLS]\ntoken")
arrow(c_in.R, c1.L); arrow(c1.R, c2.L)
splitout(c2, "Diagnosis:\nsubtype", "Prognosis:\nrisk score", 6.5)

# ------------------------------------------------------------------ (d) Autoencoder fusion
title(6.58, "(d) Autoencoder-based fusion")
yd = 6.03
d_in = [Box(0.90, yd + 0.24, 1.25, 0.34, "Histopathology\nimage", T_HIS),
        Box(0.90, yd - 0.24, 1.25, 0.34, "Gene\nexpression", T_OMI)]
d_en = [Box(2.70, yd + 0.24, 1.25, 0.34, "Image encoder"),
        Box(2.70, yd - 0.24, 1.25, 0.34, "VAE encoder")]
for a, b in zip(d_in, d_en):
    arrow(a.R, b.L)
d_f = Box(4.45, yd, 1.20, 0.38, "Attention\nfusion")
merge(d_en, d_f, 3.55)
splitout(d_f, "Diagnosis\n(subtype)", "Prognosis\n(risk, survival)", 6.5)

# ------------------------------------------------------------------ (e) GNN
title(5.40, "(e) Graph neural network")
ye = 4.85
e_in = [Box(0.82, ye + 0.24, 1.05, 0.34, "Gene\nexpression", T_OMI),
        Box(0.82, ye - 0.24, 1.05, 0.34, "Histology\npatches", T_HIS)]
e_g = Box(2.45, ye, 1.45, 0.44, "Graph construction\n(similarity, prior\nknowledge)")
merge(e_in, e_g, 1.55)
e_c = Box(4.45, ye, 1.55, 0.44, "Graph convolution\n+ global readout")
arrow(e_g.R, e_c.L)
splitout(e_c, "Diagnosis:\nsubtype", "Prognosis:\nrisk", 6.5)

# ------------------------------------------------------------------ (f) LLM pipeline
title(4.22, "(f) Large-language-model pipeline")
yf = 3.30
fy = [yf + 0.48, yf, yf - 0.48]
f_in = [Box(0.85, y, 1.25, 0.34, t, c) for y, t, c in zip(fy, [
    "Clinical text\n(EHR, notes)", "Genomic data", "Imaging data"], [T_CLI, T_OMI, T_RAD])]
f_en = [Box(2.55, y, 1.35, 0.34, t) for y, t in zip(fy, [
    "Tokenization +\nembedding", "Gene encoder", "Image feature\nextractor"])]
for a, b in zip(f_in, f_en):
    arrow(a.R, b.L)
f_m = Box(4.55, yf, 1.80, 0.44, "Multimodal fusion +\nfine-tuned LLM")
merge(f_en, f_m, 3.42)
splitout(f_m, "Diagnosis", "Prognosis", 6.5)

for ext, kw in (("png", dict(dpi=600)), ("pdf", {}),
                ("tiff", dict(dpi=600, pil_kwargs={"compression": "tiff_lzw"}))):
    fig.savefig(os.path.join(OUT, f"fig3_architectures.{ext}"), facecolor="white", bbox_inches="tight",
                pad_inches=0.03, **kw)
print("saved fig3_architectures.png / .pdf / .tiff")
