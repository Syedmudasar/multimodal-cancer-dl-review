"""
Figure 3 - The six architecture families reviewed (block diagrams).
(a) CNN  (b) LSTM cell  (c) Transformer encoder  (d) Autoencoder-based fusion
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

W, H = 7.2, 9.0
fig = plt.figure(figsize=(W, H))
ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis("off")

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

# ------------------------------------------------------------------ (a) CNN
title(8.80, "(a) Convolutional neural network")
row(8.42, ["Input image /\ngenomic signal", "Convolution\nlayers", "Pooling\nlayers",
           "Fully connected\nlayer", "Prediction\noutput"], 0.30, [1.15] * 5, 0.22)

# ------------------------------------------------------------------ (b) LSTM
title(7.86, "(b) LSTM cell")
ys = [7.50, 7.10, 6.70, 6.30]
inp = Box(0.75, 6.90, 0.95, 0.36, r"$x_t,\ h_{t-1}$", GREY)
gates = [Box(2.45, y, 1.30, 0.30, t) for y, t in zip(ys, [
    r"Forget gate  $f_t$", r"Input gate  $i_t$", r"Candidate  $\tilde{C}_t$", r"Output gate  $o_t$"])]
xb = 1.50                                           # distributor from the inputs
line(inp.R, (xb, inp.cy)); line((xb, ys[0]), (xb, ys[-1]))
for g in gates:
    arrow((xb, g.cy), g.L)
cell = Box(4.60, ys[1], 1.95, 0.36, r"$C_t = f_t \odot C_{t-1} + i_t \odot \tilde{C}_t$")
merge(gates[:3], cell, 3.35)
hid = Box(6.35, ys[1], 1.30, 0.36, r"$h_t = o_t \odot \tanh(C_t)$", GREY)
arrow(cell.R, hid.L)
arrow(gates[3].R, (hid.cx, ys[3]), hid.B)
ax.text(4.60, ys[1] + 0.50, r"$C_{t-1}$", fontsize=FS, ha="center", va="bottom")
arrow((4.60, ys[1] + 0.48), cell.T)
ax.text(4.60, ys[1] - 0.26, "cell state", fontsize=8, style="italic", ha="center", va="top")
ax.text(6.35, ys[1] + 0.24, "hidden state", fontsize=8, style="italic", ha="center", va="bottom")

# ------------------------------------------------------------------ (c) Transformer
title(5.86, "(c) Transformer encoder")
tb = row(5.46, ["Input\nembedding", "Positional\nencoding", "Multi-head\nself-attention", "Add &\nNorm",
                "Feed-forward\nnetwork", "Add &\nNorm", "Encoder\noutput"],
         0.16, [0.82, 0.82, 0.98, 0.62, 0.98, 0.62, 0.82], 0.20)
x0 = tb[2].cx - tb[2].w / 2 - 0.08; x1 = tb[5].cx + tb[5].w / 2 + 0.08
ax.add_patch(Rectangle((x0, 5.46 - 0.27), x1 - x0, 0.54, fc="none", ec=K, lw=0.6,
                       ls=(0, (4, 3)), zorder=1))
ax.text((x0 + x1) / 2, 5.46 - 0.31, r"repeated $N$ times", fontsize=8, style="italic",
        ha="center", va="top")

# ------------------------------------------------------------------ (d) Autoencoder fusion
title(4.72, "(d) Autoencoder-based fusion")
d_in = [Box(0.85, 4.34, 1.15, 0.34, "Histopathology\nimage", T_HIS),
        Box(0.85, 3.86, 1.15, 0.34, "Gene\nexpression", T_OMI)]
d_en = [Box(2.65, 4.34, 1.15, 0.34, "Image encoder"), Box(2.65, 3.86, 1.15, 0.34, "VAE encoder")]
for a, b in zip(d_in, d_en):
    arrow(a.R, b.L)
d_f = Box(4.60, 4.10, 1.15, 0.36, "Attention\nfusion")
merge(d_en, d_f, 3.60)
d_o = Box(6.35, 4.10, 1.30, 0.36, "Diagnosis and\nprognosis", GREY)
arrow(d_f.R, d_o.L)

# ------------------------------------------------------------------ (e) GNN
title(3.30, "(e) Graph neural network")
e_in = [Box(0.75, 2.92, 0.95, 0.34, "Gene\nexpression", T_OMI),
        Box(0.75, 2.44, 0.95, 0.34, "Histology\npatches", T_HIS)]
e_g = Box(2.40, 2.68, 1.35, 0.50, "Graph construction\n(similarity, prior\nknowledge)")
merge(e_in, e_g, 1.48)
e_c = Box(4.00, 2.68, 1.25, 0.40, "Graph convolution\n" + r"layers ($\times 3$)")
e_r = Box(5.38, 2.68, 1.00, 0.40, "Global readout\n/ pooling")
e_o = Box(6.56, 2.68, 1.10, 0.40, "Classifier\n(subtype, risk)", GREY)
for a, b in ((e_g, e_c), (e_c, e_r), (e_r, e_o)):
    arrow(a.R, b.L)

# ------------------------------------------------------------------ (f) LLM pipeline
title(1.86, "(f) Large-language-model pipeline")
fy = [1.48, 1.00, 0.52]
f_in = [Box(0.80, y, 1.05, 0.34, t, c) for y, t, c in zip(fy, [
    "Clinical text\n(EHR, notes)", "Genomic data", "Imaging data"], [T_CLI, T_OMI, T_RAD])]
f_en = [Box(2.45, y, 1.20, 0.34, t) for y, t in zip(fy, [
    "Tokenization and\nembedding", "Gene encoder", "Image feature\nextractor"])]
for a, b in zip(f_in, f_en):
    arrow(a.R, b.L)
f_f = Box(4.15, fy[1], 1.25, 0.40, "Multimodal fusion\n(concat. / attention)")
merge(f_en, f_f, 3.28)
f_l = Box(5.53, fy[1], 1.00, 0.40, "Fine-tuned LLM\n(transformer)")
f_o = Box(6.62, fy[1], 0.90, 0.40, "Diagnosis and\nprognosis", GREY)
arrow(f_f.R, f_l.L); arrow(f_l.R, f_o.L)

for ext, kw in (("png", dict(dpi=600)), ("pdf", {}),
                ("tiff", dict(dpi=600, pil_kwargs={"compression": "tiff_lzw"}))):
    fig.savefig(os.path.join(OUT, f"fig3_architectures.{ext}"), facecolor="white", bbox_inches="tight",
                pad_inches=0.03, **kw)
print("saved fig3_architectures.png / .pdf / .tiff")
