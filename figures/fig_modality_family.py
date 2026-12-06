"""Input modalities per architecture family, 42 models (32 paradigm-table models + 10 landmark
fusion models). A model is counted once for every modality category it uses.
Bars use the fixed data-type colours and hatching of style.MODALITY. Read from models_coded.csv."""
import numpy as np
import matplotlib.pyplot as plt
from style import save, load_models, grid_y, width, MODALITY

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
