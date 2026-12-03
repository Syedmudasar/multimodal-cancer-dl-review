"""
Figure 4 - Architecture and training objective of the proposed model (HexaFuse).
inputs -> modality encoders -> shared latent space -> masked gated fusion
       -> diagnosis / prognosis heads -> joint objective J, minimised with AdamW.

Run:  python fig4_hexafuse.py   (from the figures/ folder)
Out:  ../output/fig4_hexafuse.png (600 dpi), .pdf (vector), .tiff (600 dpi)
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

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Liberation Serif", "Times New Roman", "Nimbus Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "pdf.fonttype": 42, "ps.fonttype": 42,
})
K, LW, FS = "black", 0.8, 8.3
GREY = "#e6e6e6"

W, H = 7.2, 6.05
fig = plt.figure(figsize=(W, H))
ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis("off")

class Box:
    def __init__(self, cx, cy, w, h, text, fc="white", ls="-", fs=FS):
        self.cx, self.cy, self.w, self.h = cx, cy, w, h
        ax.add_patch(Rectangle((cx - w / 2, cy - h / 2), w, h, fc=fc, ec=K, lw=LW, ls=ls, zorder=3))
        ax.text(cx, cy, text, ha="center", va="center", fontsize=fs, linespacing=1.25, zorder=4)
    L = property(lambda s: (s.cx - s.w / 2, s.cy)); R = property(lambda s: (s.cx + s.w / 2, s.cy))
    T = property(lambda s: (s.cx, s.cy + s.h / 2)); B = property(lambda s: (s.cx, s.cy - s.h / 2))

def line(*pts, ls="-"):
    ax.plot([p[0] for p in pts], [p[1] for p in pts], color=K, lw=LW, ls=ls, zorder=2,
            solid_capstyle="butt")

def arrow(*pts, ls="-"):
    if len(pts) > 2:
        line(*pts[:-1], ls=ls)
    ax.annotate("", xy=pts[-1], xytext=pts[-2], zorder=2,
                arrowprops=dict(arrowstyle="-|>", color=K, lw=LW, mutation_scale=7,
                                shrinkA=0, shrinkB=0, ls=ls))

def stage(y, text):
    ax.text(0.06, y, text, fontsize=8, style="italic", va="center", ha="left")

DASH = (0, (4, 2.5))
XL, XR = 1.08, 6.52                        # left/right centre of the six-column grid
xs = [XL + i * (XR - XL) / 5 for i in range(6)]
BWD = 0.98

INPUTS = ["WSI\n(histology)", "Clinical\nvariables", "RNA-seq\n(Hallmark genes)", "CNV\nprofile",
          "Co-expression\ngraph (train fold)", "Pathology\ntext"]
ENCODERS = ["ViT (Phikon)", "MLP", "Pathway\ntransformer", "MLP", "GNN", "LLM (BioMistral)"]
FROZEN = {0, 5}

y_in, y_enc, y_lat, y_fus, y_head, y_loss, y_obj = 5.72, 5.02, 4.18, 3.28, 2.28, 1.48, 0.52
stage(y_in + 0.30, "Inputs  $x^{(m)}$")
stage(y_enc + 0.30, "Encoders  $f_m(\\cdot\\,;\\theta_m)$")

IN_FILL = [MODALITY[k]["tint"] for k in ("histopathology", "clinical", "omics", "omics", "omics", "clinical")]
ins = [Box(x, y_in, BWD, 0.42, t, c) for x, t, c in zip(xs, INPUTS, IN_FILL)]
encs = [Box(x, y_enc, BWD, 0.34, t, ls=DASH if i in FROZEN else "-")
        for i, (x, t) in enumerate(zip(xs, ENCODERS))]
for a, b in zip(ins, encs):
    arrow(a.B, b.T)

lat = Box((XL + XR) / 2, y_lat, XR - XL + BWD, 0.44,
          r"Shared latent space:   $h^{(m)} = f_m(x^{(m)};\theta_m) \in \mathbb{R}^{32}$,   $m = 1,\dots,6$")
for e in encs:
    arrow(e.B, (e.cx, y_lat + 0.22))

fus = Box(4.15, y_fus, 4.70, 0.66, "")
ax.text(fus.cx, y_fus + 0.17, "Masked, normalised gated fusion (one fused vector per task $t$)", fontsize=FS, ha="center", va="center", zorder=4)
ax.text(fus.cx, y_fus - 0.13,
        r"$\alpha^{(m)} = \sigma(w_m^{\top} h^{(m)} + b_m)$,     $z^{(t)} = \sum_{m} \mu^{(m)}\tau_t^{(m)}\alpha^{(m)} h^{(m)} \,/\, \sum_{m} \mu^{(m)}\tau_t^{(m)}\alpha^{(m)}$",
        fontsize=FS, ha="center", va="center", zorder=4)
arrow((fus.cx, y_lat - 0.22), fus.T)
mask = Box(0.80, y_fus, 1.36, 0.62, "Availability mask " + r"$\mu^{(m)}$" + "\nTask mask " + r"$\tau_t^{(m)}$", GREY)
arrow(mask.R, fus.L)

dx = Box(2.35, y_head, 2.30, 0.50, "Diagnosis head\n" + r"$\hat{y} = \mathrm{softmax}(g_{\mathrm{dx}}(z^{(\mathrm{dx})}))$")
px = Box(5.20, y_head, 2.30, 0.50, "Prognosis head\n" + r"$r = g_{\mathrm{px}}(z^{(\mathrm{px})})$  (risk score)")
ysplit = (y_fus - 0.33 + y_head + 0.25) / 2
line(fus.B, (fus.cx, ysplit)); line((dx.cx, ysplit), (px.cx, ysplit))
arrow((dx.cx, ysplit), dx.T); arrow((px.cx, ysplit), px.T)
ax.text(dx.cx - 1.12, ysplit + 0.05, "$z^{(\\mathrm{dx})}$: WSI, clinical, CNV, text", fontsize=7.9, style="italic", va="bottom")
ax.text(px.cx + 1.12, ysplit + 0.05, "$z^{(\\mathrm{px})}$: all six", fontsize=7.9, style="italic", va="bottom", ha="right")

lce = Box(2.35, y_loss, 2.30, 0.40, r"Cross-entropy loss  $\mathcal{L}_{\mathrm{CE}}(y,\hat{y})$")
lcx = Box(5.20, y_loss, 2.30, 0.40, r"Cox loss, sampled risk sets  $\mathcal{L}_{\mathrm{Cox}}^{\mathrm{cc}}$")
arrow(dx.B, lce.T); arrow(px.B, lcx.T)

obj = Box(3.775, y_obj, 5.15, 0.50,
          r"Joint objective:   $J(\Theta) = \mathcal{L}_{\mathrm{CE}} + \mathcal{L}_{\mathrm{Cox}}^{\mathrm{cc}}$,"
          r"      $\Theta^{\ast} = \arg\min_{\Theta} J(\Theta)$   (AdamW)", GREY)
arrow(lce.B, (lce.cx, y_obj + 0.25)); arrow(lcx.B, (lcx.cx, y_obj + 0.25))

# gradient feedback (dashed) up the right-hand side to the trainable parts
xg = 7.08
arrow(obj.R, (xg, y_obj), (xg, y_lat), (XR + BWD / 2, y_lat), ls=(0, (2, 2)))
ax.text(xg - 0.05, (y_obj + y_lat) / 2, r"gradient  $\nabla_{\Theta} J$  updates heads, gates, and trainable encoders",
        fontsize=8, style="italic", rotation=90, ha="right", va="center")

# legend
ax.add_patch(Rectangle((0.10, 0.06), 0.30, 0.13, fc="white", ec=K, lw=LW, ls=DASH))
ax.text(0.46, 0.125, "frozen pretrained encoder", fontsize=8, va="center")
ax.add_patch(Rectangle((2.05, 0.06), 0.30, 0.13, fc=GREY, ec=K, lw=LW))
ax.text(2.41, 0.125, "data, mask, or objective", fontsize=8, va="center")

for ext, kw in (("png", dict(dpi=600)), ("pdf", {}),
                ("tiff", dict(dpi=600, pil_kwargs={"compression": "tiff_lzw"}))):
    fig.savefig(os.path.join(OUT, f"fig4_hexafuse.{ext}"), facecolor="white", bbox_inches="tight", pad_inches=0.03, **kw)
print("saved fig4_hexafuse.png / .pdf / .tiff")
