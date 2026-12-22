import os, json, warnings
warnings.filterwarnings("ignore")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
REV = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(REV, "figures"); os.makedirs(OUT, exist_ok=True)
rows = json.load(open(os.path.join(REV,"results","rev_marginal_results.json"),encoding="utf8"))["rows"]
rows = [r for r in rows if r["PHQ9"] in [0,1,3,5,8,10,12,15,20]]
x = np.array([r["PHQ9"] for r in rows]); y = np.array([r["std_prev_percent"] for r in rows]); lo = y - np.array([r["prev_lo"] for r in rows]); hi = np.array([r["prev_hi"] for r in rows]) - y
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10,"axes.edgecolor":"#333333","axes.linewidth":0.9,"xtick.color":"#333333","ytick.color":"#333333","text.color":"#111111"})
fig, ax = plt.subplots(figsize=(7.6,4.2), dpi=300)
fig.subplots_adjust(left=0.11, right=0.97, bottom=0.15, top=0.88)
# bars with CI whiskers, reference PHQ=3 highlighted
colors = ["#b9d3fa" if int(v)!=3 else "#f3c98b" for v in x]
bars = ax.bar(np.arange(len(x)), y, color=colors, edgecolor="#1f4e8c" if False else "none", width=0.66, zorder=2)
ax.errorbar(np.arange(len(x)), y, yerr=[lo,hi], fmt="none", ecolor="#333333", elinewidth=1.1, capsize=3.5, zorder=3)
for i,(yy,ll,hh) in enumerate(zip(y,lo,hi)):
    ax.text(i, yy+hh+0.9, f"{yy:.1f}%", ha="center", va="bottom", fontsize=8.3, color="#222222")
ax.set_xticks(np.arange(len(x))); ax.set_xticklabels([str(int(v)) for v in x])
ax.set_xlabel("PHQ-9 score (covariates fixed at observed values; survey-weighted standardisation)", fontsize=10.2, labelpad=8)
ax.set_ylabel("Adjusted marginal prevalence of frailty, %", fontsize=10.5, labelpad=8)
ax.set_title("Model-standardised frailty prevalence across the PHQ-9 symptom continuum", fontsize=11.3, pad=12)
ax.set_ylim(0, 68)
ax.axvline(2, color="#9a6a1f", linestyle=(0,(4,3)), linewidth=0.9, zorder=1)
ax.text(2.08, 63.5, "Reference PHQ-9 = 3", fontsize=8.3, color="#7a5317", ha="left", va="top")
ax.text(0.0, 63.5, "Error bars: 95% CI", fontsize=8.3, color="#555555", ha="left", va="top", transform=ax.transData)
for side in ("top","right"): ax.spines[side].set_visible(False)
ax.grid(axis="y", color="#e4e8ee", linewidth=0.7, zorder=0)
ax.set_axisbelow(True)
png=os.path.join(OUT,"Figure2_standardised_prevalence.png"); tif=os.path.join(OUT,"Figure2_standardised_prevalence.tif")
fig.savefig(png,dpi=300,facecolor="white"); fig.savefig(tif,dpi=300,facecolor="white",pil_kwargs={"compression":"tiff_lzw"}); plt.close(fig)
for f in (png,tif):
    im=Image.open(f)
    if im.mode!="RGB": im=im.convert("RGB")
    if f.endswith(".tif"): im.save(f,"TIFF",dpi=(300,300),compression="tiff_lzw")
    else: im.save(f,"PNG",dpi=(300,300))
print("written",png,os.path.getsize(png),tif,os.path.getsize(tif))
