"""Sources reviewed: (a) by publication year, (b) by publisher (DOI prefix).
n = 149 = reference list (156) minus 7 methodological references
(PRISMA-ScR, SANRA, Saibene et al., Kvamme et al., Goldstein & Langholz, Hallmark gene sets, PAM50)."""
import matplotlib.pyplot as plt
from style import save, grid_y, grid_x, width, NEUTRAL

YEARS = {"≤2015": 5, "2016": 5, "2017": 4, "2018": 5, "2019": 8, "2020": 7, "2021": 10,
         "2022": 12, "2023": 25, "2024": 47, "2025": 17, "2026": 3, "n.d.": 1}
PUBLISHERS = {"Nature Portfolio": 35, "Springer / BMC": 22, "MDPI": 20, "Elsevier": 14, "IEEE": 15,
              "Oxford Univ. Press": 6, "arXiv": 6, "ACM": 4, "bioRxiv / medRxiv": 2, "Wiley": 1,
              "Other or no DOI": 24}
assert sum(YEARS.values()) == 149 and sum(PUBLISHERS.values()) == 149

fig, (a, b) = plt.subplots(1, 2, figsize=(width(1), 2.9), gridspec_kw=dict(width_ratios=[1.1, 1], wspace=0.55))
bars = a.bar(list(YEARS), list(YEARS.values()), color=NEUTRAL, width=0.62, zorder=3)
a.bar_label(bars, padding=1.5, fontsize=7.5)
a.set_xlabel("Year"); a.set_ylabel("Number of reviewed sources"); a.set_ylim(0, 54); grid_y(a)
a.tick_params(axis="x", length=0)
plt.setp(a.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")
a.set_title("(a)", y=-0.42)

items = sorted(PUBLISHERS.items(), key=lambda kv: (kv[0] != "Other or no DOI", kv[1]))
bars = b.barh([k for k, _ in items], [v for _, v in items], color=NEUTRAL, height=0.62, zorder=3)
b.bar_label(bars, padding=1.5, fontsize=7.5)
b.set_xlabel("Number of reviewed sources"); b.set_xlim(0, 38); grid_x(b)
b.tick_params(axis="y", length=0)
b.set_title("(b)", y=-0.42)
save(fig, "fig_sources")
