"""Public datasets (Table 'Public datasets') and the data used by the ten landmark fusion models.
(a) modalities provided by each public dataset, coloured by data type;
(b) validation design of the ten landmark multimodal fusion models."""
import matplotlib.pyplot as plt
from style import save, grid_x, width, MODALITY, NEUTRAL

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
