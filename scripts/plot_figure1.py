import os, csv, json, warnings
warnings.filterwarnings("ignore", category=RuntimeWarning)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "figures")
rows = list(csv.DictReader(open(os.path.join(OUT, "rcs_points_design.csv"), encoding="utf-8")))
x = np.array([float(r["phq9"]) for r in rows]); OR = np.array([float(r["OR"]) for r in rows])
lo = np.log(np.array([float(r["lcl"]) for r in rows])); hi = np.log(np.array([float(r["ucl"]) for r in rows])); y = np.log(OR)
meta = json.load(open(os.path.join(OUT, "meta.json"), encoding="utf8"))
REF = 3.0; X_MAX = float(max(x))
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": "#333333", "axes.linewidth": 0.9, "xtick.color": "#333333", "ytick.color": "#333333", "text.color": "#111111", "mathtext.fontset": "dejavusans"})
W_IN, H_IN = 7.6, 4.2
fig, ax = plt.subplots(figsize=(W_IN, H_IN), dpi=300)
fig.subplots_adjust(left=0.105, right=0.885, bottom=0.145, top=0.875)
ax.fill_between(x, lo, hi, color="#cfe0fb", alpha=0.85, linewidth=0, zorder=1, label="95% confidence interval")
ax.plot(x, y, color="#1f6feb", linewidth=2.2, zorder=3, label="Adjusted RCS estimate")
ax.axhline(0.0, color="#444444", linewidth=1.0, linestyle=(0, (5, 4)), zorder=2)
ax.axvline(REF, color="#444444", linewidth=1.0, linestyle=(0, (5, 4)), zorder=2)
ax.set_xlim(0, X_MAX)
ax.set_ylim(np.log(0.25), np.log(45.0))
ax.set_xticks(range(0, 28, 5))
yticks = [-1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5]
ax.set_yticks(yticks); ax.set_yticklabels([f"{v:.1f}" for v in yticks])
for side in ("top", "right"):
    ax.spines[side].set_visible(False)
ax.set_xlabel("PHQ-9 score", fontsize=11, labelpad=7)
ax.set_ylabel("Log odds ratio for frailty", fontsize=11, labelpad=8)
ax.set_title("PHQ-9 score and frailty (FI \u2265 0.25): restricted cubic spline", fontsize=11.5, pad=12)
sec = ax.secondary_yaxis("right", functions=(np.exp, np.log))
or_ticks = [0.25, 0.5, 1, 2, 4, 8, 16, 32]
sec.set_yticks(or_ticks); sec.set_yticklabels([f"{v:g}" for v in or_ticks], fontsize=9, color="#6b7280")
sec.set_ylabel("Odds ratio", fontsize=9.5, color="#6b7280", labelpad=9)
sec.spines["right"].set_visible(False); sec.tick_params(length=0, colors="#6b7280")
ax.annotate("Reference (PHQ-9 = 3)", xy=(REF, 0.0), xytext=(4.1, -0.62), fontsize=8.5, color="#444444", ha="left", va="center", arrowprops=dict(arrowstyle="-", color="#9aa3ad", linewidth=0.7, shrinkA=3, shrinkB=5))
ax.text(0.215, 0.025, "Shaded band: 95% CI (design-based)", transform=ax.transAxes, fontsize=8.5, color="#6b7280", ha="left", va="bottom")
ax.text(0.985, 0.025, r"$P_{\mathrm{nonlinearity}} = 3.2 \times 10^{-15}$", transform=ax.transAxes, fontsize=9.2, color="#333333", ha="right", va="bottom")
png = os.path.join(OUT, "Figure1_revised.png"); tif = os.path.join(OUT, "Figure1_revised.tif")
fig.savefig(png, dpi=300, facecolor="white"); fig.savefig(tif, dpi=300, facecolor="white", pil_kwargs={"compression": "tiff_lzw"}); plt.close(fig)
for f in (png, tif):
    im = Image.open(f)
    if im.mode != "RGB":
        bg = Image.new("RGB", im.size, "white"); bg.paste(im, mask=im.split()[-1] if im.mode in ("RGBA", "LA") else None); im = bg
    if f.endswith(".tif"): im.save(f, "TIFF", dpi=(300,300), compression="tiff_lzw")
    else: im.save(f, "PNG", dpi=(300,300))
print("written", png, os.path.getsize(png), tif, os.path.getsize(tif))
