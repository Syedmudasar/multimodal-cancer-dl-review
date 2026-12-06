"""Models charted in the review by publication year: (a) all 50 models; (b) per architecture family,
as a table-style heat map with the count in every cell (readable in black and white).
Year = year of the cited source or the year given in the landmark/foundation-model tables."""
import collections
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from style import save, load_models, grid_y, width, FAMILY_ORDER, NEUTRAL

R = load_models()
years = [str(y) for y in range(2018, 2026)]
tot = collections.Counter(r["year"] for r in R)
fig, (a, b) = plt.subplots(2, 1, figsize=(width(1), 4.9), gridspec_kw=dict(height_ratios=[1, 1.45], hspace=0.5))
bars = a.bar(years, [tot[y] for y in years], color=NEUTRAL, width=0.55, zorder=3)
a.bar_label(bars, padding=1.5, fontsize=7.5); a.set_ylim(0, 20); grid_y(a)
a.set_ylabel("Number of models"); a.tick_params(axis="x", length=0)
a.set_title("(a)", y=-0.34)

M = np.array([[sum(1 for r in R if r["family"] == f and r["year"] == y) for y in years] for f in FAMILY_ORDER])
cmap = LinearSegmentedColormap.from_list("g", ["#FFFFFF", "#3C4A5A"])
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
