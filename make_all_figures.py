"""
Generate every figure of the review
"Multimodal deep learning for cancer diagnosis and prognosis: A methodological review of
architectures, fusion strategies, and foundation models".

One self-contained file: the coded model table is embedded below, nothing else is needed.

    pip install matplotlib numpy pillow
    python make_all_figures.py              # writes ./figures_out/
    python make_all_figures.py my_folder    # writes ./my_folder/

For every figure it writes <name>.pdf (vector; upload these to Overleaf, the file names match
\includegraphics in main.tex), <name>.png (600 dpi), and <name>.tiff (600 dpi, for submission).
It also writes Fig1.tif ... Fig14.tif in the order the figures appear in the paper.

Figures are drawn at their printed width, so text is 7-8 pt on the page; data types have one
fixed colour in every figure, and all figures remain readable in black and white.
"""
import collections
import csv
import io
import logging
import os
import shutil
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Patch, Rectangle
from matplotlib.ticker import FuncFormatter

OUT = os.path.abspath(sys.argv[1] if len(sys.argv) > 1 else "figures_out")
os.makedirs(OUT, exist_ok=True)
TEXTWIDTH_IN = 6.5          # \textwidth of the manuscript (468 pt)

BASE_RC = {
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Liberation Sans", "Helvetica", "DejaVu Sans"],
    "font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
    "legend.fontsize": 7.5, "axes.titlesize": 8.5,
    "pdf.fonttype": 42, "ps.fonttype": 42, "hatch.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": "#888888", "axes.linewidth": 0.7,
    "xtick.color": "#333333", "ytick.color": "#333333",
    "axes.labelcolor": "#222222", "legend.frameon": False,
}


def reset_style():
    """Start every figure from the same settings (some diagram figures change the font)."""
    matplotlib.rcdefaults()
    plt.rcParams.update(BASE_RC)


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
    return list(csv.DictReader(io.StringIO(MODELS_CSV)))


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


# =============================================================================
# Coded data: one row per charted model (34 paradigm-table models, 10 landmark
# fusion models, 8 pathology foundation models). The statistics figures are
# computed from this table.
# =============================================================================
MODELS_CSV = """id,source_table,model,citation_key,year,family,task,genomics_omics,histopathology,radiology,clinical_text,other_imaging,data_source_named_in_table
1,CNN,1D-CNN (gene expression),r67,2020,CNN,Diagnosis/classification,1,0,0,0,0,TCGA
2,CNN,2D CNN via DeepInsight / 2D transform,r86,2019,CNN,Diagnosis/classification,1,0,0,0,0,not named
3,CNN,Hybrid 1D-2D CNNs,r67,2020,CNN,Diagnosis/classification,1,0,0,0,0,not named
4,CNN,DeepGx,r25,2019,CNN,Diagnosis/classification,1,0,0,0,0,not named
5,CNN,PSO + DT + CNN,r69,2024,CNN,Diagnosis/classification,1,0,0,0,0,not named
6,CNN,CNN for leukemia microscopy,r5,2019,CNN,Diagnosis/classification,0,1,0,0,0,ALL-IDB; ASH Image Bank
7,CNN,SPGGAN-augmented CNN (melanoma),r1,2020,CNN,Diagnosis/classification,0,0,0,0,1,not named
8,CNN,Graph CNNs on molecular networks,r21,2021,CNN,Diagnosis and prognosis,1,0,0,0,0,not named
9,RNN,GRU-RNN,r14,2023,RNN,Diagnosis/classification,1,0,0,0,0,not named
10,RNN,Hybrid CNN-LSTM-VGG16 (Gleason),r77,2019,RNN,Diagnosis/classification,0,1,0,0,0,not named
11,RNN,CNN-RNN (thermography),r68,2024,RNN,Diagnosis/classification,0,0,0,0,1,not named
12,RNN,"1D-CNN + RNN (GRU, BiLSTM)",r2,2024,RNN,Diagnosis/classification,1,0,0,0,0,CuMiDa (GEO microarray)
13,Transformer,T-GEM,r114,2022,Transformer,Diagnosis/classification,1,0,0,0,0,not named
14,Transformer,ViT-HER2,r103,2025,Transformer,Treatment response/planning,1,1,0,0,0,not named
15,Transformer,Multi-Scale transformer,r116,2025,Transformer,Treatment response/planning,1,0,1,1,0,not named
16,Transformer,CanNS,r30,2025,Transformer,Diagnosis/classification,0,0,1,0,0,not named
17,Autoencoder,Multi-omics autoencoder,r18,2018,Autoencoder,Prognosis/survival,1,0,0,0,0,not named
18,Autoencoder,VAE anomaly detector,r84,2024,Autoencoder,Diagnosis/classification,1,0,0,0,0,TCGA; GTEx
19,Autoencoder,Self-organising AE,r76,2020,Autoencoder,Diagnosis/classification,1,0,0,0,0,not named
20,Autoencoder,RN-Autoencoder,r12,2023,Autoencoder,Prognosis/survival,1,0,0,0,0,not named
21,Autoencoder,IGDACA,r24,2024,Autoencoder,Prognosis/survival,1,0,1,0,0,not named
22,Autoencoder,Prognosis DL (including VAE),r60,2024,Autoencoder,Prognosis/survival,1,0,0,1,0,not named
23,Autoencoder,Tybalt VAE,r107,2018,Autoencoder,Diagnosis/classification,1,0,0,0,0,TCGA
24,Autoencoder,Integrative VAE,r88,2019,Autoencoder,Diagnosis and prognosis,1,0,0,0,0,METABRIC
25,GNN,M-GNN,r100,2025,GNN,Diagnosis/classification,1,0,0,1,0,not named
26,GNN,CDA-GNN,r17,2025,GNN,Diagnosis/classification,0,1,0,0,0,BACH
27,GNN,Multimodal GNN framework,r51,2024,GNN,Diagnosis/classification,1,0,0,0,0,not named
28,GNN,Hierarchical GNN (protein communities),r115,2025,GNN,Biomarker discovery,1,0,0,0,0,not named
29,GNN,GNNMutation,r74,2025,GNN,Diagnosis/classification,1,0,0,0,0,not named
30,GNN,GCN (ALNM),r4,2025,GNN,Diagnosis/classification,0,1,1,0,0,not named
31,LLM,VLM for endometrial cancer,r92,2024,LLM,Diagnosis/classification,0,0,1,1,0,not named
32,LLM,Bladder cancer CRD model,r93,2024,LLM,Prognosis/survival,0,0,1,1,0,not named
33,Fusion,GSCNN,nMobadersany,2018,Landmark fusion,Prognosis/survival,1,1,0,0,0,TCGA
34,Fusion,MultiSurv,nMultiSurv,2021,Landmark fusion,Prognosis/survival,1,1,0,1,0,TCGA
35,Fusion,MCAT,r19,2021,Landmark fusion,Prognosis/survival,1,1,0,0,0,TCGA
36,Fusion,Pathomic Fusion,nPathomic,2022,Landmark fusion,Diagnosis and prognosis,1,1,0,0,0,TCGA
37,Fusion,PORPOISE,nPORPOISE,2022,Landmark fusion,Prognosis/survival,1,1,0,0,0,TCGA
38,Fusion,Boehm et al.,nBoehm,2022,Landmark fusion,Prognosis/survival,1,1,1,1,0,TCGA; institutional (MSKCC)
39,Fusion,DyAM (Vanguri et al.),nVanguri,2022,Landmark fusion,Treatment response/planning,1,1,1,0,0,institutional
40,Fusion,MOTCat,nMOTCat,2023,Landmark fusion,Prognosis/survival,1,1,0,0,0,TCGA
41,Fusion,SurvPath,nSurvPath,2024,Landmark fusion,Prognosis/survival,1,1,0,0,0,TCGA
42,Fusion,HECTOR,nHECTOR,2024,Landmark fusion,Prognosis/survival,0,1,0,1,0,institutional (8 cohorts)
43,FM,Phikon,nPhikon,2023,Foundation model,Encoder (pretraining),0,1,0,0,0,TCGA
44,FM,UNI,nUNI,2024,Foundation model,Encoder (pretraining),0,1,0,0,0,not named
45,FM,CONCH,nCONCH,2024,Foundation model,Encoder (pretraining),0,1,0,1,0,not named
46,FM,Virchow,nVirchow,2024,Foundation model,Encoder (pretraining),0,1,0,0,0,not named
47,FM,Prov-GigaPath,nGigaPath,2024,Foundation model,Encoder (pretraining),0,1,0,0,0,not named
48,FM,CHIEF,nCHIEF,2024,Foundation model,Encoder (pretraining),0,1,0,0,0,not named
49,FM,MUSK,nMUSK,2025,Foundation model,Encoder (pretraining),0,1,0,1,0,not named
50,FM,TITAN,nTITAN,2025,Foundation model,Encoder (pretraining),0,1,0,1,0,not named
"""

# =============================================================================
# Figure 1: fig_flow
# =============================================================================
def make_fig_flow():
    """Review flow diagram in the PRISMA 2020 style (identification, screening, included),
    drawn at printed width. Record-level counts at identification and screening were not
    kept for this methodological review, so those boxes describe the step and the inclusion
    stage is the only one quantified."""
    reset_style()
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


# =============================================================================
# Figure 2: fig_sources
# =============================================================================
def make_fig_sources():
    """Sources reviewed: (a) by publication year, (b) by publisher (DOI prefix).
    n = 152 = reference list (160) minus 8 methodological references
    (PRISMA-ScR, SANRA, TRIPOD+AI, Saibene et al., Kvamme et al., Goldstein & Langholz, Hallmark gene sets, PAM50)."""
    reset_style()
    YEARS = {"≤2015": 5, "2016": 5, "2017": 4, "2018": 5, "2019": 8, "2020": 7, "2021": 10,
             "2022": 12, "2023": 26, "2024": 47, "2025": 18, "2026": 4, "n.d.": 1}
    PUBLISHERS = {"Nature Portfolio": 37, "Springer / BMC": 23, "MDPI": 20, "Elsevier": 14, "IEEE": 15,
                  "Oxford Univ. Press": 6, "arXiv": 6, "ACM": 4, "bioRxiv / medRxiv": 2, "Wiley": 1,
                  "Other or no DOI": 24}
    assert sum(YEARS.values()) == 152 and sum(PUBLISHERS.values()) == 152

    fig, (a, b) = plt.subplots(1, 2, figsize=(width(1), 2.9), gridspec_kw=dict(width_ratios=[1.1, 1], wspace=0.55))
    bars = a.bar(list(YEARS), list(YEARS.values()), color=ACCENT, width=0.62, zorder=3)
    a.bar_label(bars, padding=1.5, fontsize=7.5)
    a.set_xlabel("Year"); a.set_ylabel("Number of reviewed sources"); a.set_ylim(0, 54); grid_y(a)
    a.tick_params(axis="x", length=0)
    plt.setp(a.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")
    a.set_title("(a)", y=-0.42)

    items = sorted(PUBLISHERS.items(), key=lambda kv: (kv[0] != "Other or no DOI", kv[1]))
    bars = b.barh([k for k, _ in items], [v for _, v in items], color=ACCENT2, height=0.62, zorder=3)
    b.bar_label(bars, padding=1.5, fontsize=7.5)
    b.set_xlabel("Number of reviewed sources"); b.set_xlim(0, 38); grid_x(b)
    b.tick_params(axis="y", length=0)
    b.set_title("(b)", y=-0.42)
    save(fig, "fig_sources")


# =============================================================================
# Figure 3: fig_datasets
# =============================================================================
def make_fig_datasets():
    """Public datasets (Table 'Public datasets') and the data used by the ten landmark fusion models.
    (a) modalities provided by each public dataset, coloured by data type;
    (b) validation design of the ten landmark multimodal fusion models."""
    reset_style()
    DATASETS = ["TCGA", "METABRIC", "CAMELYON16/17", "PANDA", "TCIA"]
    MODS = [("WSI", "histopathology"), ("Genomics", "omics"), ("Transcriptomics", "omics"),
            ("Epigenomics", "omics"), ("Proteomics", "omics"), ("Clinical", "clinical"), ("Radiology", "radiology")]
    HAS = {"TCGA": [1, 1, 1, 1, 1, 1, 0], "METABRIC": [0, 1, 1, 0, 0, 1, 0], "CAMELYON16/17": [1, 0, 0, 0, 0, 0, 0],
           "PANDA": [1, 0, 0, 0, 0, 0, 0], "TCIA": [0, 0, 0, 0, 0, 0, 1]}
    VALIDATION = {
        "Internal split, TCGA": ["GSCNN", "MultiSurv", "MCAT", "PORPOISE", "MOTCat", "SurvPath"],
        "Cross-validation, TCGA": ["Pathomic Fusion"],
        "Internal, single institution": ["DyAM"],
        "Two cohorts (MSKCC, TCGA-OV)": ["Boehm et al."],
        "External test cohorts": ["HECTOR"],
    }
    assert sum(len(v) for v in VALIDATION.values()) == 10

    fig, (a, b) = plt.subplots(2, 1, figsize=(width(1), 4.6), gridspec_kw=dict(height_ratios=[1, 1], hspace=0.75))
    for i, d in enumerate(DATASETS):
        for j, (m, key) in enumerate(MODS):
            if HAS[d][j]:
                a.scatter(j, i, s=110, color=MODALITY[key]["c"], edgecolor="black", linewidth=0.5, zorder=3)
            else:
                a.scatter(j, i, s=22, facecolor="white", edgecolor="#AAAAAA", linewidth=0.6, zorder=3)
    a.set_xticks(range(len(MODS))); a.set_xticklabels([m for m, _ in MODS])
    a.set_yticks(range(len(DATASETS))); a.set_yticklabels(DATASETS)
    a.set_xlim(-0.5, len(MODS) - 0.5); a.set_ylim(len(DATASETS) - 0.5, -0.5)
    for s in ("left", "bottom"): a.spines[s].set_visible(False)
    a.tick_params(length=0)
    a.set_title("(a)", y=-0.32)

    labels = list(VALIDATION)[::-1]
    vals = [len(VALIDATION[k]) for k in labels]
    bars = b.barh(labels, vals, color=NEUTRAL, height=0.6, zorder=3)
    b.bar_label(bars, labels=[", ".join(VALIDATION[k]) for k in labels], padding=3, fontsize=7.5)
    b.set_xlim(0, 13.2); b.set_xticks(range(0, 7)); grid_x(b)
    b.set_xlabel("Number of landmark fusion models (of 10)"); b.tick_params(axis="y", length=0)
    b.set_title("(b)", y=-0.55)
    save(fig, "fig_datasets")


# =============================================================================
# Figure 4: fig2_overview
# =============================================================================
def make_fig2_overview():
    """Figure 2 - Scope of the review (block diagram).
    Data modalities -> encoder families -> fusion mechanisms -> clinical tasks.

    Run:  python fig2_overview.py   (from the figures/ folder)
    Out:  ../output/fig2_overview.png (600 dpi), fig2_overview.pdf (vector), fig2_overview.tiff (600 dpi)
    Requires: matplotlib >= 3.5"""
    reset_style()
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


# =============================================================================
# Figure 5: fig3_architectures
# =============================================================================
def make_fig3_architectures():
    """Figure 3 - The six architecture families reviewed (block diagrams).
    (a) CNN (imaging)  (b) RNN (LSTM/GRU)  (c) Transformer  (d) Autoencoder-based fusion
    (e) Graph neural network  (f) Large-language-model pipeline

    Run:  python fig3_architectures.py   (from the figures/ folder)
    Out:  ../output/fig3_architectures.png (600 dpi), .pdf (vector), .tiff (600 dpi)
    Requires: matplotlib >= 3.5"""
    reset_style()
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


# =============================================================================
# Figure 6: fig_foundation_models
# =============================================================================
def make_fig_foundation_models():
    """Figure 5 - Scale and evaluation breadth of computational-pathology foundation models.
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
    Out:  ../output/fig_foundation_models.png (600 dpi), .pdf (vector), .tiff (600 dpi)"""
    reset_style()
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


# =============================================================================
# Figure 7: fig4_hexafuse
# =============================================================================
def make_fig4_hexafuse():
    """Figure 4 - Architecture and training objective of the proposed model (HexaFuse).
    inputs -> modality encoders -> shared latent space -> masked gated fusion
           -> diagnosis / prognosis heads -> joint objective J, minimised with AdamW.

    Run:  python fig4_hexafuse.py   (from the figures/ folder)
    Out:  ../output/fig4_hexafuse.png (600 dpi), .pdf (vector), .tiff (600 dpi)
    Requires: matplotlib >= 3.5"""
    reset_style()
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


# =============================================================================
# Figure 8: fig_tasks
# =============================================================================
def make_fig_tasks():
    """Clinical task addressed by the 42 models charted in the review
    (32 models in the six paradigm tables + 10 landmark fusion models). Read from models_coded.csv."""
    reset_style()
    R = [r for r in load_models() if r["family"] != "Foundation model"]
    assert len(R) == 42
    c = collections.Counter(r["task"] for r in R)
    vals = [c[k] for k in TASK_ORDER]
    fig, ax = plt.subplots(figsize=(width(0.78), 2.5))
    w, _ = ax.pie(vals, colors=TASK_COLOUR, startangle=90, counterclock=False,
                  wedgeprops=dict(edgecolor="black", linewidth=0.6))
    for wedge, v, tc in zip(w, vals, TASK_TEXT):
        ang = np.deg2rad((wedge.theta2 + wedge.theta1) / 2)
        r = 0.66 if v >= 5 else 1.14
        ax.text(r * np.cos(ang), r * np.sin(ang), str(v), ha="center", va="center", fontsize=8.5,
                fontweight="bold", color=tc if v >= 5 else "black")
    ax.legend(w, [f"{l}: {v} ({v / sum(vals):.1%})" for l, v in zip(TASK_LABEL, vals)], loc="center left",
              bbox_to_anchor=(1.05, 0.5), fontsize=8, handlelength=1.2)
    ax.set_aspect("equal")
    save(fig, "fig_tasks")


# =============================================================================
# Figure 9: fig_task_family
# =============================================================================
def make_fig_task_family():
    """Clinical task per architecture family (stacked bars), 42 models: 32 paradigm-table models
    + 10 landmark fusion models. Read from models_coded.csv."""
    reset_style()
    R = [r for r in load_models() if r["family"] != "Foundation model"]
    FAM = ["CNN", "RNN", "Transformer", "Autoencoder", "GNN", "LLM", "Landmark fusion"]
    cnt = {f: collections.Counter(r["task"] for r in R if r["family"] == f) for f in FAM}
    fig, ax = plt.subplots(figsize=(width(0.9), 2.9))
    y = np.arange(len(FAM))[::-1]
    left = np.zeros(len(FAM))
    for t, lab, col, tc in zip(TASK_ORDER, TASK_LABEL, TASK_COLOUR, TASK_TEXT):
        v = np.array([cnt[f][t] for f in FAM])
        bars = ax.barh(y, v, left=left, color=col, height=0.62, label=lab, edgecolor="black", linewidth=0.5, zorder=3)
        ax.bar_label(bars, labels=[str(x) if x else "" for x in v], label_type="center", fontsize=7.5, color=tc)
        left += v
    ax.set_yticks(y); ax.set_yticklabels(FAM)
    ax.set_xlabel("Number of models"); ax.set_xlim(0, 10.5); grid_x(ax); ax.tick_params(axis="y", length=0)
    ax.legend(loc="upper center", bbox_to_anchor=(0.45, -0.2), ncol=3, fontsize=7.5, handlelength=1.2)
    save(fig, "fig_task_family")


# =============================================================================
# Figure 10: fig_arch_pie
# =============================================================================
def make_fig_arch_pie():
    """Deep-learning architecture types of the 50 models charted in the review (six paradigm tables,
    landmark fusion models, pathology foundation models). Horizontal bars, one neutral colour.
    (File name kept from the earlier pie-chart version.) Read from models_coded.csv."""
    reset_style()
    R = load_models(); assert len(R) == 50
    c = collections.Counter(r["family"] for r in R)
    labels = {"Landmark fusion": "Landmark multimodal fusion model", "Foundation model": "Pathology foundation model"}
    fams = FAMILY_ORDER[::-1]
    fig, ax = plt.subplots(figsize=(width(0.8), 2.5))
    bars = ax.barh([labels.get(f, f) for f in fams], [c[f] for f in fams], color=[FAMILY_COLOUR[f] for f in fams], height=0.62, zorder=3)
    ax.bar_label(bars, labels=[f"{c[f]} ({c[f] / len(R):.0%})" for f in fams], padding=2, fontsize=7.5)
    ax.set_xlabel("Number of models (n = 50)"); ax.set_xlim(0, 12); grid_x(ax); ax.tick_params(axis="y", length=0)
    save(fig, "fig_arch_pie")


# =============================================================================
# Figure 11: fig_arch_year
# =============================================================================
def make_fig_arch_year():
    """Models charted in the review by publication year: (a) all 50 models; (b) per architecture family,
    as a table-style heat map with the count in every cell (readable in black and white).
    Year = year of the cited source or the year given in the landmark/foundation-model tables."""
    reset_style()
    R = load_models()
    years = [str(y) for y in range(2018, 2026)]
    tot = collections.Counter(r["year"] for r in R)
    fig, (a, b) = plt.subplots(2, 1, figsize=(width(1), 4.9), gridspec_kw=dict(height_ratios=[1, 1.45], hspace=0.5))
    bars = a.bar(years, [tot[y] for y in years], color=ACCENT, width=0.55, zorder=3)
    a.bar_label(bars, padding=1.5, fontsize=7.5); a.set_ylim(0, 20); grid_y(a)
    a.set_ylabel("Number of models"); a.tick_params(axis="x", length=0)
    a.set_title("(a)", y=-0.34)

    M = np.array([[sum(1 for r in R if r["family"] == f and r["year"] == y) for y in years] for f in FAMILY_ORDER])
    cmap = LinearSegmentedColormap.from_list("g", ["#FFFFFF", "#3A6FD8"])
    b.imshow(M, cmap=cmap, vmin=0, vmax=M.max() * 1.15, aspect="auto")
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            if M[i, j]:
                b.text(j, i, str(M[i, j]), ha="center", va="center", fontsize=7.5,
                       color="white" if M[i, j] >= 3 else "black")
    b.set_xticks(range(len(years))); b.set_xticklabels(years)
    b.set_yticks(range(len(FAMILY_ORDER))); b.set_yticklabels(FAMILY_ORDER)
    b.set_xticks(np.arange(-0.5, len(years)), minor=True); b.set_yticks(np.arange(-0.5, len(FAMILY_ORDER)), minor=True)
    b.grid(which="minor", color="#CCCCCC", linewidth=0.6); b.tick_params(which="both", length=0)
    for s in b.spines.values(): s.set_visible(False)
    b.set_title("(b)", y=-0.22)
    save(fig, "fig_arch_year")


# =============================================================================
# Figure 12: fig_modality_family
# =============================================================================
def make_fig_modality_family():
    """Input modalities per architecture family, 42 models (32 paradigm-table models + 10 landmark
    fusion models). A model is counted once for every modality category it uses.
    Bars use the fixed data-type colours and hatching of style.MODALITY. Read from models_coded.csv."""
    reset_style()
    R = [r for r in load_models() if r["family"] != "Foundation model"]
    FAM = ["CNN", "RNN", "Transformer", "Autoencoder", "GNN", "LLM", "Landmark fusion"]
    COLS = [("genomics_omics", "omics"), ("histopathology", "histopathology"), ("radiology", "radiology"),
            ("clinical_text", "clinical"), ("other_imaging", "other_imaging")]
    fig, ax = plt.subplots(figsize=(width(1), 3.0))
    x = np.arange(len(FAM)); wd = 0.16
    for i, (col, key) in enumerate(COLS):
        v = [sum(int(r[col]) for r in R if r["family"] == f) for f in FAM]
        m = MODALITY[key]
        bars = ax.bar(x - 0.4 + wd * (i + 0.5), v, width=wd, color=m["c"], hatch=m["hatch"], edgecolor="black",
                      linewidth=0.4, label=m["label"], zorder=3)
        ax.bar_label(bars, labels=[str(t) if t else "" for t in v], padding=1, fontsize=7)
    multi = [sum(1 for r in R if r["family"] == f and sum(int(r[c]) for c, _ in COLS) > 1) for f in FAM]
    n = [sum(1 for r in R if r["family"] == f) for f in FAM]
    ax.set_xticks(x)
    ax.set_xticklabels([f"{f.replace(' ', chr(10))}\nn = {k}; multi: {mm}" for f, k, mm in zip(FAM, n, multi)], fontsize=7.5)
    ax.tick_params(axis="x", length=0); ax.set_ylabel("Models using the data type")
    ax.set_ylim(0, 11.5); grid_y(ax)
    ax.legend(loc="upper left", ncol=3, fontsize=7.5, handlelength=1.6, handleheight=1.0)
    save(fig, "fig_modality_family")


# =============================================================================
# Figure 13: fig_landmark_repro
# =============================================================================
def make_fig_landmark_repro():
    """Reproducibility and validation indicators of the ten landmark multimodal fusion models.
    Code repositories checked with `git ls-remote` on 17 November 2026; other indicators are taken
    from the landmark-model table and the text of the review."""
    reset_style()
    IND = [
        ("Public code repository (full)", 9), ("Public code (feature processing only)", 1),
        ("Evaluated on TCGA", 8), ("More than two modality categories", 3),
        ("Designed for missing modalities", 1), ("Evaluated on an external test cohort", 1),
    ]
    fig, ax = plt.subplots(figsize=(width(0.9), 2.3))
    labs = [k for k, _ in IND][::-1]; v = [n for _, n in IND][::-1]
    bars = ax.barh(labs, v, color=ACCENT, height=0.6, zorder=3)
    ax.bar_label(bars, labels=[f"{n}/10" for n in v], padding=2, fontsize=7.5)
    ax.set_xlim(0, 10.8); ax.set_xticks(range(0, 11)); grid_x(ax)
    ax.set_xlabel("Number of landmark fusion models (of 10)"); ax.tick_params(axis="y", length=0)
    save(fig, "fig_landmark_repro")


# =============================================================================
# Figure 14: fig_challenges
# =============================================================================
def make_fig_challenges():
    """Figure 6 - Challenges, opportunities and future prospects for multimodal deep learning in oncology.
    Each row links one recurring challenge identified in the review to the opportunity that
    addresses it and the longer-term prospect it opens. Plain black-and-white block diagram.

    Run:  python fig_challenges.py   (from the figures/ folder)
    Out:  ../output/fig_challenges.png (600 dpi), .pdf (vector), .tiff (600 dpi)"""
    reset_style()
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


ORDER = ['fig_flow', 'fig_sources', 'fig_datasets', 'fig2_overview', 'fig3_architectures', 'fig_foundation_models', 'fig4_hexafuse', 'fig_tasks', 'fig_task_family', 'fig_arch_pie', 'fig_arch_year', 'fig_modality_family', 'fig_landmark_repro', 'fig_challenges']


def main():
    for i, name in enumerate(ORDER, 1):
        globals()["make_" + name]()
        shutil.copy(os.path.join(OUT, name + ".tiff"), os.path.join(OUT, f"Fig{i}.tif"))
    print("All figures written to", OUT)


if __name__ == "__main__":
    main()
