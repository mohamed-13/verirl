"""Draw the README figures from report/final_numbers.json.

    python scripts/plot_results.py
"""
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = os.path.join(os.path.dirname(__file__), "..")
OUT = os.path.join(ROOT, "assets")
os.makedirs(OUT, exist_ok=True)
nums = json.load(open(os.path.join(ROOT, "report", "final_numbers.json")))

GREY, BLUE, ORANGE = "#6b7280", "#1f5fa8", "#b5500e"

# 1. Strict pass@1 on VerilogEval, baselines -> GRPO variants -> final recipe
rows = [(r["name"], r["strict"], GREY if "GRPO" not in r["name"] else BLUE) for r in nums["ladder"]]
rows.append(("GRPO: partial (3 seeds)", nums["recipes"]["E1_partial"]["test_strict"]["mean"], BLUE))
rows.append(("GRPO: binary (3 seeds, final)", nums["recipes"]["R0"]["test_strict"]["mean"], ORANGE))
rows.sort(key=lambda r: r[1])
fig, ax = plt.subplots(figsize=(8, 4.2))
ax.barh([r[0] for r in rows], [r[1] for r in rows], color=[r[2] for r in rows])
for i, r in enumerate(rows):
    ax.text(r[1] + 0.4, i, f"{r[1]:.1f}%", va="center", fontsize=9)
ax.set_xlabel("Strict pass@1 on VerilogEval v2 (152 problems, %)")
ax.set_xlim(0, 30)
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "pass_at_1.png"), dpi=150)

# 2. pass@k: RL wins at k=1 but the base model reaches more problems at k=64
fig, ax = plt.subplots(figsize=(6.5, 4))
colors = {"Base": ORANGE, "GRPO binary": BLUE, "GRPO partial": GREY}
for name, ys in nums["passk"].items():
    ax.plot(nums["ks"], ys, marker="o", label=f"{name}: {ys[-1]:.1f}% at k=64", color=colors[name])
ax.set_xscale("log", base=2)
ax.set_xticks(nums["ks"], [str(k) for k in nums["ks"]])
ax.set_xlabel("Samples per problem (k)")
ax.set_ylabel("pass@k (%)")
ax.legend(frameon=False)
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "pass_at_k.png"), dpi=150)
print("wrote", OUT)
