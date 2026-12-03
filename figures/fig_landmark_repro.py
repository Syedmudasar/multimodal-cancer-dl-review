"""Reproducibility and validation indicators of the ten landmark multimodal fusion models.
Code repositories checked with `git ls-remote` on 17 November 2026; other indicators are taken
from the landmark-model table and the text of the review."""
import matplotlib.pyplot as plt
from style import save, grid_x, width, NEUTRAL

IND = [
    ("Public code repository (full)", 9), ("Public code (feature processing only)", 1),
    ("Evaluated on TCGA", 8), ("More than two modality categories", 3),
    ("Designed for missing modalities", 1), ("Evaluated on an external test cohort", 1),
]
fig, ax = plt.subplots(figsize=(width(0.9), 2.3))
labs = [k for k, _ in IND][::-1]; v = [n for _, n in IND][::-1]
bars = ax.barh(labs, v, color=NEUTRAL, height=0.6, zorder=3)
ax.bar_label(bars, labels=[f"{n}/10" for n in v], padding=2, fontsize=7.5)
ax.set_xlim(0, 10.8); ax.set_xticks(range(0, 11)); grid_x(ax)
ax.set_xlabel("Number of landmark fusion models (of 10)"); ax.tick_params(axis="y", length=0)
save(fig, "fig_landmark_repro")
