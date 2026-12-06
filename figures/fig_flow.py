"""Review flow diagram (identification -> screening -> inclusion), drawn at printed size
(6.5 in wide, text 7-8 pt).

Record-level counts at identification and screening were not kept for this review, so
those boxes show the procedure only. If the search is re-run and counts are recorded,
fill in N_IDENTIFIED / N_AFTER_DEDUP / N_FULLTEXT below and re-run this script.
"""
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyBboxPatch
from style import save

N_IDENTIFIED = None
N_AFTER_DEDUP = None
N_FULLTEXT = None
N_INCLUDED = 145
N_MODELS, N_FUSION, N_FM, N_DATA = 32, 10, 8, 5
N_CODE = "17 of 18"

def n(v):
    return "(n = {})".format(v) if v is not None else "(n not recorded)"

W, H = 6.5, 4.55
fig = plt.figure(figsize=(W, H)); ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis("off")

def box(x, y, w, h, text, fs=7.5, lw=0.8):
    ax.add_patch(Rectangle((x, y), w, h, fc="white", ec="black", lw=lw))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, linespacing=1.3)

def arrow(x0, y0, x1, y1):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                arrowprops=dict(arrowstyle="-|>", color="black", lw=0.8, mutation_scale=8, shrinkA=0, shrinkB=0))

for y, h, lab in ((3.45, 1.05, "Identification"), (1.95, 1.40, "Screening"), (0.05, 1.80, "Inclusion")):
    ax.add_patch(FancyBboxPatch((0.04, y), 0.26, h, boxstyle="round,pad=0,rounding_size=0.05",
                                fc="#E6E6E6", ec="#888888", lw=0.6))
    ax.text(0.17, y + h / 2, lab, rotation=90, ha="center", va="center", fontsize=8)

X0, CW = 0.42, 2.95          # main column
box(X0, 3.50, CW, 0.95, "Records from 12 bibliographic sources\n(IEEE Xplore, ScienceDirect, SpringerLink,\n"
    "PubMed/PMC, Wiley, MDPI, Nature Portfolio, Frontiers,\nPLOS, ACM DL, arXiv, other journals) " + n(N_IDENTIFIED), fs=7.4)
box(3.55, 3.70, 1.20, 0.60, "Backward citation\nsearching of\nincluded reviews", fs=7.4)
box(X0, 2.75, CW, 0.50, "Records screened on title and abstract\nafter removing duplicates " + n(N_AFTER_DEDUP))
box(X0, 2.02, CW, 0.45, "Full texts assessed for eligibility\n" + n(N_FULLTEXT))
box(X0, 1.12, CW, 0.50, "Sources included in the review\n(n = {})".format(N_INCLUDED), fs=8, lw=1.1)
box(X0, 0.10, 1.40, 0.72, "Models charted in the\nsix paradigm tables\n(n = {})".format(N_MODELS), fs=7.4)
box(X0 + 1.55, 0.10, 1.40, 0.72, "Landmark fusion (n = {}),\nfoundation models\n(n = {}), datasets (n = {})".format(N_FUSION, N_FM, N_DATA), fs=7.4)
box(3.80, 1.12, 2.62, 0.50, "Landmark models with public\ncode or weights ({})".format(N_CODE), fs=7.5, lw=1.1)

xm = X0 + CW / 2
arrow(xm, 3.50, xm, 3.25); arrow(3.55, 3.95, X0 + CW, 3.10)
arrow(xm, 2.75, xm, 2.47); arrow(xm, 2.02, xm, 1.62)
arrow(X0 + 0.70, 1.12, X0 + 0.70, 0.82); arrow(X0 + 2.25, 1.12, X0 + 2.25, 0.82); arrow(X0 + CW, 1.37, 3.80, 1.37)

crit = ("Eligibility criteria\n"
        "1. Deep learning applied to, or reviewed\n    for, cancer diagnosis, subtyping,\n    prognosis, or survival\n"
        "2. Imaging, omics, clinical, or text data\n"
        "3. Journal article, conference paper,\n    or preprint\n"
        "4. English language\n"
        "5. Enough detail to chart modality,\n    architecture, task, and evaluation\n"
        "6. Not a duplicate of an included study")
ax.add_patch(Rectangle((3.80, 2.20), 2.62, 1.40, fc="white", ec="black", lw=0.8))
ax.text(3.90, 3.53, crit, ha="left", va="top", fontsize=7.4, linespacing=1.25)
save(fig, "fig_flow")
