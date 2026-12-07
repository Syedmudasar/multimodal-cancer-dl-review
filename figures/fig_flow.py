"""Review flow diagram in the PRISMA 2020 style (identification, screening, included),
drawn at printed width. Record-level counts at identification and screening were not
kept for this methodological review, so those boxes describe the step and the inclusion
stage is the only one quantified.
"""
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from style import save

N_INCLUDED = 152
N_MODELS, N_FUSION, N_FM, N_DATA = 32, 10, 8, 5
N_CODE = "17 of 18"

# soft, print-friendly colours matching the paper
BLUE_B, BLUE_F = "#3A6FD8", "#E7EEFB"      # identification
GREEN_B, GREEN_F = "#2E8B4A", "#E6F3EB"    # screening
PURPLE_B, PURPLE_F = "#6A51A3", "#EEEAF5"  # included
AMBER_B, AMBER_F = "#C98A00", "#FBF1D6"    # excluded / criteria
INK = "#222222"

W, H = 6.6, 5.0
fig = plt.figure(figsize=(W, H)); ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis("off")

def box(x, y, w, h, text, fc, ec, fs=7.4, bold=False, align="center"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.06",
                                fc=fc, ec=ec, lw=1.0))
    ha = {"center": "center", "left": "left"}[align]
    tx = x + w / 2 if align == "center" else x + 0.1
    ax.text(tx, y + h / 2, text, ha=ha, va="center", fontsize=fs, color=INK,
            linespacing=1.3, fontweight="bold" if bold else "normal")

def band(y, h, lab, color):
    ax.add_patch(FancyBboxPatch((0.05, y), 0.42, h, boxstyle="round,pad=0,rounding_size=0.05",
                                fc=color, ec="none"))
    ax.text(0.26, y + h / 2, lab, rotation=90, ha="center", va="center",
            fontsize=8.5, color="white", fontweight="bold")

def varrow(x, y0, y1):
    ax.annotate("", xy=(x, y1), xytext=(x, y0),
                arrowprops=dict(arrowstyle="-|>", color=INK, lw=1.1, mutation_scale=11, shrinkA=0, shrinkB=0))

def harrow(x0, x1, y):
    ax.annotate("", xy=(x1, y), xytext=(x0, y),
                arrowprops=dict(arrowstyle="-|>", color=INK, lw=1.1, mutation_scale=11, shrinkA=0, shrinkB=0))

XC, CW = 0.90, 3.35       # central spine column
XR, RW = 4.55, 1.95       # right-hand column (sources in / exclusions / criteria)

# phase bands
band(3.72, 1.18, "Identification", BLUE_B)
band(1.78, 1.80, "Screening", GREEN_B)
band(0.08, 1.52, "Included", PURPLE_B)

# identification
box(XC, 3.95, CW, 0.78,
    "Records identified from 12 bibliographic\ndatabases (IEEE Xplore, ScienceDirect,\nSpringerLink, PubMed/PMC, Wiley, MDPI,\nNature Portfolio, Frontiers, PLOS, ACM DL,\narXiv, and other journals)", BLUE_F, BLUE_B, fs=7.1)
box(XR, 4.10, RW, 0.55, "Records added by\nbackward citation\nsearching of reviews", BLUE_F, BLUE_B, fs=7.1)
harrow(XR, XC + CW, 4.34)

# screening
box(XC, 2.95, CW, 0.55, "Records screened on title and abstract\nafter duplicates were removed\n(count not recorded)", GREEN_F, GREEN_B, fs=7.2)
box(XR, 3.00, RW, 0.50, "Records excluded:\noff topic, not deep\nlearning, not cancer", AMBER_F, AMBER_B, fs=7.1)
harrow(XC + CW, XR, 3.22)

box(XC, 1.90, CW, 0.52, "Full-text articles assessed against\nthe eligibility criteria\n(count not recorded)", GREEN_F, GREEN_B, fs=7.2)
crit = ("Eligibility criteria:\n"
        "1. DL for cancer diagnosis,\n   subtyping, prognosis, survival\n"
        "2. Imaging, omics, clinical, or text\n"
        "3. Journal, conference, or preprint\n"
        "4. English language\n"
        "5. Enough detail to chart the model\n"
        "6. Not a duplicate")
ax.add_patch(FancyBboxPatch((XR, 1.74), RW, 1.05, boxstyle="round,pad=0.03,rounding_size=0.06",
                            fc=AMBER_F, ec=AMBER_B, lw=1.0))
ax.text(XR + 0.1, 2.75, crit, ha="left", va="top", fontsize=6.8, color=INK, linespacing=1.28)
harrow(XC + CW, XR, 2.16)

# included
box(XC, 1.00, CW, 0.52, "Studies included in the review\n(n = {})".format(N_INCLUDED),
    PURPLE_F, PURPLE_B, fs=8.2, bold=True)
box(XC, 0.10, 1.60, 0.72, "Models charted in the\nsix paradigm tables\n(n = {})".format(N_MODELS),
    PURPLE_F, PURPLE_B, fs=7.1)
box(XC + 1.75, 0.10, 1.60, 0.72, "Landmark fusion (n = {}),\nfoundation models (n = {}),\ndatasets (n = {})".format(N_FUSION, N_FM, N_DATA),
    PURPLE_F, PURPLE_B, fs=7.1)
box(XR, 0.95, RW, 0.50, "Public code or weights\nfor {} landmark models".format(N_CODE),
    PURPLE_F, PURPLE_B, fs=7.1)
harrow(XC + CW, XR, 1.20)

# vertical spine
xm = XC + CW / 2
varrow(xm, 3.95, 3.50)
varrow(xm, 2.95, 2.42)
varrow(xm, 1.90, 1.52)
varrow(XC + 0.80, 1.00, 0.82)
varrow(XC + 2.55, 1.00, 0.82)

save(fig, "fig_flow")
