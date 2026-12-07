"""Deep-learning architecture types of the 50 models charted in the review (six paradigm tables,
landmark fusion models, pathology foundation models). Horizontal bars, one neutral colour.
(File name kept from the earlier pie-chart version.) Read from models_coded.csv."""
import collections
import matplotlib.pyplot as plt
from style import save, load_models, grid_x, width, FAMILY_ORDER, FAMILY_COLOUR

R = load_models(); assert len(R) == 50
c = collections.Counter(r["family"] for r in R)
labels = {"Landmark fusion": "Landmark multimodal fusion model", "Foundation model": "Pathology foundation model"}
fams = FAMILY_ORDER[::-1]
fig, ax = plt.subplots(figsize=(width(0.8), 2.5))
bars = ax.barh([labels.get(f, f) for f in fams], [c[f] for f in fams], color=[FAMILY_COLOUR[f] for f in fams], height=0.62, zorder=3)
ax.bar_label(bars, labels=[f"{c[f]} ({c[f] / len(R):.0%})" for f in fams], padding=2, fontsize=7.5)
ax.set_xlabel("Number of models (n = 50)"); ax.set_xlim(0, 12); grid_x(ax); ax.tick_params(axis="y", length=0)
save(fig, "fig_arch_pie")
