"""Clinical task per architecture family (stacked bars), 44 models: 34 paradigm-table models
+ 10 landmark fusion models. Read from models_coded.csv."""
import collections
import numpy as np
import matplotlib.pyplot as plt
from style import save, load_models, grid_x, width, TASK_ORDER, TASK_LABEL, TASK_COLOUR, TASK_TEXT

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
