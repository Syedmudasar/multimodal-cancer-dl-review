"""Clinical task addressed by the 42 models charted in the review
(32 models in the six paradigm tables + 10 landmark fusion models). Read from models_coded.csv."""
import collections
import numpy as np
import matplotlib.pyplot as plt
from style import save, load_models, width, TASK_ORDER, TASK_LABEL, TASK_COLOUR, TASK_TEXT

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
