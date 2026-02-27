"""
================================================================
Day 03 — Differential Abundance Analysis (REAL DATA)
Author  : Subhadip Jana
Dataset : peerj32 — LGG Probiotic vs Placebo
          44 samples × 130 real gut taxa

Methods:
  • Mann-Whitney U Test (non-parametric, per taxa)
  • Log2 Fold Change
  • Benjamini-Hochberg FDR correction (manual)
  • LEfSe-style LDA score approximation
  • Volcano Plot, Bubble Plot, Heatmap
================================================================
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
from scipy.stats import mannwhitneyu
import warnings
warnings.filterwarnings("ignore")

np.random.seed(42)

# ─────────────────────────────────────────────────────────────
# SECTION 1: LOAD DATA
# ─────────────────────────────────────────────────────────────

print("🔬 Loading peerj32 dataset...")
otu_raw = pd.read_csv("data/otu_table.csv", index_col=0)
meta    = pd.read_csv("data/metadata.csv",  index_col=0)

otu_df  = otu_raw.T.astype(float)
taxa    = otu_df.columns.tolist()
rel_df  = otu_df.div(otu_df.sum(axis=1), axis=0) * 100

group       = meta["group"]
lgg_samples = rel_df[group == "LGG"]
plc_samples = rel_df[group == "Placebo"]

print(f"✅ {len(otu_df)} samples × {len(taxa)} taxa")
print(f"   LGG: {len(lgg_samples)} | Placebo: {len(plc_samples)}")

# ─────────────────────────────────────────────────────────────
# SECTION 2: BH FDR CORRECTION
# ─────────────────────────────────────────────────────────────

def bh_fdr(pvals):
    n    = len(pvals)
    idx  = np.argsort(pvals)
    fdr  = np.minimum(1, np.array(pvals)[idx] * n / np.arange(1, n+1))
    for i in range(n-2, -1, -1):
        fdr[i] = min(fdr[i], fdr[i+1])
    result      = np.empty(n)
    result[idx] = fdr
    return result

# ─────────────────────────────────────────────────────────────
# SECTION 3: DIFFERENTIAL ABUNDANCE TESTING
# ─────────────────────────────────────────────────────────────

print("\n📊 Running differential abundance tests...")

results = []
for taxon in taxa:
    lgg_v = lgg_samples[taxon].values
    plc_v = plc_samples[taxon].values
    stat, p_val = mannwhitneyu(lgg_v, plc_v, alternative="two-sided")
    lgg_mean = np.mean(lgg_v)
    plc_mean = np.mean(plc_v)
    eps      = 0.001
    log2fc   = np.log2((lgg_mean + eps) / (plc_mean + eps))
    n1, n2   = len(lgg_v), len(plc_v)
    effect   = 1 - (2 * stat) / (n1 * n2)
    results.append({
        "Taxon"        : taxon,
        "LGG_mean"     : round(lgg_mean, 4),
        "Placebo_mean" : round(plc_mean, 4),
        "Log2FC"       : round(log2fc, 4),
        "p_value"      : p_val,
        "Effect_size"  : round(effect, 4),
        "Prev_LGG"     : round(np.mean(lgg_v > 0) * 100, 1),
        "Prev_Placebo" : round(np.mean(plc_v > 0) * 100, 1),
    })

res_df               = pd.DataFrame(results)
res_df["FDR"]        = bh_fdr(res_df["p_value"].values)
res_df["neg_log10_p"]= -np.log10(res_df["p_value"]  + 1e-10)
res_df["neg_log10_fdr"]= -np.log10(res_df["FDR"]    + 1e-10)

def classify(row):
    if row["FDR"] < 0.05     and row["Log2FC"] >  0.5: return "Enriched in LGG"
    if row["FDR"] < 0.05     and row["Log2FC"] < -0.5: return "Enriched in Placebo"
    if row["p_value"] < 0.05:                           return "Nominal sig."
    return "Not significant"

res_df["Status"] = res_df.apply(classify, axis=1)
res_df = res_df.sort_values("p_value").reset_index(drop=True)
res_df.to_csv("outputs/differential_abundance_results.csv", index=False)
print("✅ Saved → outputs/differential_abundance_results.csv")

print("\n" + "="*55)
print("SUMMARY"); print("="*55)
print(res_df["Status"].value_counts().to_string())
print(f"\nTop 10 taxa:\n{res_df[['Taxon','Log2FC','p_value','FDR']].head(10).to_string(index=False)}")

# ─────────────────────────────────────────────────────────────
# SECTION 4: LDA SCORE
# ─────────────────────────────────────────────────────────────

def lda_score(lgg_v, plc_v):
    lgg_v   = np.array(lgg_v) + 0.001
    plc_v   = np.array(plc_v) + 0.001
    grand   = np.concatenate([lgg_v, plc_v]).mean()
    lm, pm  = lgg_v.mean(), plc_v.mean()
    within  = (np.var(lgg_v)*len(lgg_v) + np.var(plc_v)*len(plc_v)) / (len(lgg_v)+len(plc_v))
    between = (len(lgg_v)*(lm-grand)**2 + len(plc_v)*(pm-grand)**2) / (len(lgg_v)+len(plc_v))
    score   = np.log10(1 + abs(between / (within + 1e-10)))
    return round(score * (1 if lm > pm else -1), 4)

res_df["LDA_score"] = res_df["Taxon"].apply(
    lambda t: lda_score(lgg_samples[t].values, plc_samples[t].values))

top_lgg  = res_df[res_df["LDA_score"] >  0].nlargest(15,  "LDA_score")
top_plc  = res_df[res_df["LDA_score"] <= 0].nsmallest(15, "LDA_score")
lefse_df = pd.concat([top_lgg, top_plc]).sort_values("LDA_score")

# ─────────────────────────────────────────────────────────────
# SECTION 5: DASHBOARD
# ─────────────────────────────────────────────────────────────

print("\n🎨 Generating dashboard...")

PAL = {
    "Enriched in LGG"     : "#E74C3C",
    "Enriched in Placebo" : "#3498DB",
    "Nominal sig."        : "#F39C12",
    "Not significant"     : "#BDC3C7",
}

fig = plt.figure(figsize=(22, 18))
fig.suptitle(
    "Differential Abundance Analysis — REAL DATA\n"
    "LGG Probiotic vs Placebo | peerj32 dataset\n"
    "44 samples × 130 gut taxa | Mann-Whitney U + BH FDR",
    fontsize=15, fontweight="bold", y=0.99
)

# ── Plot 1: Volcano raw p ──
ax1 = fig.add_subplot(3, 3, 1)
for status, color in PAL.items():
    sub = res_df[res_df["Status"] == status]
    ax1.scatter(sub["Log2FC"], sub["neg_log10_p"], c=color, label=status,
                alpha=0.8, s=70 if "Not" not in status else 30,
                edgecolors="white", linewidth=0.3)
ax1.axvline( 0.5, color="gray", lw=1, linestyle="--", alpha=0.6)
ax1.axvline(-0.5, color="gray", lw=1, linestyle="--", alpha=0.6)
ax1.axhline(-np.log10(0.05), color="gray", lw=1, linestyle="--", alpha=0.6)
for _, row in res_df.head(8).iterrows():
    ax1.annotate(row["Taxon"].replace("et rel.","").strip()[:18],
                 (row["Log2FC"], row["neg_log10_p"]),
                 fontsize=6, xytext=(0, 5), textcoords="offset points", ha="center")
ax1.set_xlabel("Log2 Fold Change (LGG / Placebo)")
ax1.set_ylabel("-log10(p-value)")
ax1.set_title("Volcano Plot (raw p)", fontweight="bold", fontsize=10)
ax1.legend(fontsize=7, loc="upper left")

# ── Plot 2: LEfSe LDA bar ──
ax2 = fig.add_subplot(3, 3, 2)
colors_lda = ["#E74C3C" if v > 0 else "#3498DB" for v in lefse_df["LDA_score"]]
ax2.barh(range(len(lefse_df)), lefse_df["LDA_score"].values,
         color=colors_lda, edgecolor="black", linewidth=0.4)
ax2.set_yticks(range(len(lefse_df)))
ax2.set_yticklabels([t.replace("et rel.","").strip()[:25]
                     for t in lefse_df["Taxon"]], fontsize=7)
ax2.axvline(0, color="black", lw=1)
ax2.set_xlabel("LDA Score (log10)")
ax2.set_title("LEfSe-style LDA Scores\n(Top 15 per group)", fontweight="bold", fontsize=10)
ax2.legend(handles=[
    mpatches.Patch(color="#E74C3C", label="LGG enriched"),
    mpatches.Patch(color="#3498DB", label="Placebo enriched")], fontsize=8)

# ── Plot 3: FDR Volcano ──
ax3 = fig.add_subplot(3, 3, 3)
for status, color in PAL.items():
    sub = res_df[res_df["Status"] == status]
    ax3.scatter(sub["Log2FC"], sub["neg_log10_fdr"], c=color, label=status,
                alpha=0.8, s=70 if "Not" not in status else 30,
                edgecolors="white", linewidth=0.3)
ax3.axvline( 0.5, color="gray", lw=1, linestyle="--", alpha=0.6)
ax3.axvline(-0.5, color="gray", lw=1, linestyle="--", alpha=0.6)
ax3.axhline(-np.log10(0.05), color="gray", lw=1, linestyle="--", alpha=0.6)
ax3.set_xlabel("Log2 Fold Change")
ax3.set_ylabel("-log10(FDR)")
ax3.set_title("Volcano Plot (FDR — BH)", fontweight="bold", fontsize=10)
ax3.legend(fontsize=7, loc="upper left")

# ── Plot 4: Bubble plot top 20 ──
ax4 = fig.add_subplot(3, 3, 4)
top20 = res_df.head(20).copy()
top20["short"] = top20["Taxon"].apply(lambda x: x.replace("et rel.","").strip()[:22])
sc = ax4.scatter(top20["Log2FC"], range(len(top20)),
                 s=top20["neg_log10_p"] * 25,
                 c=top20["Log2FC"], cmap="RdBu_r", vmin=-2, vmax=2,
                 edgecolors="black", linewidth=0.5, alpha=0.85)
ax4.set_yticks(range(len(top20)))
ax4.set_yticklabels(top20["short"], fontsize=7)
ax4.axvline(0, color="black", lw=0.8)
ax4.set_xlabel("Log2 Fold Change")
ax4.set_title("Bubble Plot — Top 20 Taxa\n(size = -log10 p)", fontweight="bold", fontsize=10)
plt.colorbar(sc, ax=ax4, label="Log2FC", shrink=0.6)

# ── Plot 5: Heatmap ──
ax5 = fig.add_subplot(3, 3, 5)
sig_taxa = res_df[res_df["p_value"] < 0.1]["Taxon"].tolist()
if len(sig_taxa) < 5:
    sig_taxa = res_df.head(25)["Taxon"].tolist()
sorted_cols = group.sort_values().index
heat_data   = rel_df[sig_taxa].T[sorted_cols]
heat_z      = heat_data.sub(heat_data.mean(axis=1), axis=0).div(
              heat_data.std(axis=1) + 1e-9, axis=0)
n_lgg       = int((group.sort_values() == "LGG").sum())
sns.heatmap(heat_z, ax=ax5, cmap="RdBu_r", center=0,
            xticklabels=False,
            yticklabels=[t.replace("et rel.","").strip()[:20] for t in sig_taxa],
            cbar_kws={"label": "Z-score", "shrink": 0.8})
ax5.tick_params(axis="y", labelsize=6)
ax5.axvline(n_lgg, color="black", lw=2)
ax5.set_title("Heatmap — Significant Taxa\n(Z-score, sorted by group)",
              fontweight="bold", fontsize=10)
ax5.text(n_lgg/2,            -1.5, "LGG",     ha="center",
         fontsize=9, fontweight="bold", color="#E74C3C")
ax5.text(n_lgg+(44-n_lgg)/2, -1.5, "Placebo", ha="center",
         fontsize=9, fontweight="bold", color="#3498DB")

# ── Plot 6: Top 6 boxplots ──
top6 = res_df.head(6)["Taxon"].tolist()
for i, taxon in enumerate(top6):
    ax = fig.add_subplot(3, 6, 13+i)
    plot_data = pd.DataFrame({
        "Abundance": list(lgg_samples[taxon]) + list(plc_samples[taxon]),
        "Group"    : ["LGG"]*len(lgg_samples) + ["Placebo"]*len(plc_samples)
    })
    sns.boxplot(data=plot_data, x="Group", y="Abundance",
                palette={"LGG":"#E74C3C","Placebo":"#3498DB"},
                width=0.5, ax=ax, linewidth=1.2,
                flierprops={"marker":"o","markersize":3})
    p   = res_df[res_df["Taxon"]==taxon]["p_value"].values[0]
    sig = "***" if p<0.001 else "**" if p<0.01 else "*" if p<0.05 else "ns"
    ax.set_title(f"{taxon.replace('et rel.','').strip()[:16]}\np={p:.3f} {sig}",
                 fontsize=7, fontweight="bold")
    ax.set_xlabel(""); ax.tick_params(labelsize=7)
    ax.set_ylabel("Rel. Abund. (%)" if i == 0 else "")

# ── Plot 7: Effect size ──
ax7 = fig.add_subplot(3, 3, 7)
top30 = res_df.head(30).copy()
colors_eff = ["#E74C3C" if v > 0 else "#3498DB" for v in top30["Effect_size"]]
ax7.barh(range(len(top30)), top30["Effect_size"].values[::-1],
         color=colors_eff[::-1], edgecolor="black", linewidth=0.3)
ax7.set_yticks(range(len(top30)))
ax7.set_yticklabels([t.replace("et rel.","").strip()[:22]
                     for t in top30["Taxon"][::-1]], fontsize=6)
ax7.axvline(0, color="black", lw=1)
ax7.set_xlabel("Effect Size (rank-biserial r)")
ax7.set_title("Effect Size — Top 30 Taxa", fontweight="bold", fontsize=10)

# ── Plot 8: p-value histogram ──
ax8 = fig.add_subplot(3, 3, 8)
ax8.hist(res_df["p_value"], bins=20, color="#9B59B6",
         edgecolor="black", linewidth=0.5, alpha=0.8)
ax8.axvline(0.05, color="red", lw=2, linestyle="--", label="p=0.05")
ax8.set_xlabel("p-value"); ax8.set_ylabel("Count")
ax8.set_title("p-value Distribution", fontweight="bold", fontsize=10)
ax8.legend(fontsize=9)

# ── Plot 9: Summary table ──
ax9 = fig.add_subplot(3, 3, 9)
ax9.axis("off")
vc   = res_df["Status"].value_counts()
rows = [[s, str(vc.get(s, 0))] for s in PAL.keys()]
rows += [
    ["Total taxa",     str(len(res_df))],
    ["p<0.05",         str((res_df["p_value"]<0.05).sum())],
    ["FDR<0.05",       str((res_df["FDR"]<0.05).sum())],
    ["Test",           "Mann-Whitney U"],
    ["FDR method",     "Benjamini-Hochberg"],
]
tbl = ax9.table(cellText=rows, colLabels=["Category","Count"],
                cellLoc="center", loc="center")
tbl.auto_set_font_size(False); tbl.set_fontsize(9); tbl.scale(1.4, 2.0)
tbl[(0,0)].set_facecolor("#BDC3C7"); tbl[(0,1)].set_facecolor("#BDC3C7")
for i, (status, _) in enumerate(rows[:4], 1):
    c = PAL.get(status, "white")
    tbl[(i,0)].set_facecolor(c)
    if c not in ["white","#BDC3C7"]:
        tbl[(i,0)].set_text_props(color="white")
ax9.set_title("Analysis Summary", fontweight="bold", fontsize=11, pad=20)

plt.tight_layout(rect=[0,0,1,0.96])
plt.savefig("outputs/differential_abundance_dashboard.png", dpi=150, bbox_inches="tight")
plt.close()
print("✅ Dashboard saved → outputs/differential_abundance_dashboard.png")

# ─────────────────────────────────────────────────────────────
# EXPORTS
# ─────────────────────────────────────────────────────────────

res_df[res_df["Log2FC"] > 0].head(10)[
    ["Taxon","LGG_mean","Placebo_mean","Log2FC","p_value","FDR","LDA_score"]
].to_csv("outputs/enriched_in_LGG.csv", index=False)

res_df[res_df["Log2FC"] < 0].head(10)[
    ["Taxon","LGG_mean","Placebo_mean","Log2FC","p_value","FDR","LDA_score"]
].to_csv("outputs/enriched_in_Placebo.csv", index=False)

print("\n" + "="*55)
print("ENRICHED IN LGG (top 5):")
print(res_df[res_df["Log2FC"]>0].head(5)[["Taxon","Log2FC","p_value"]].to_string(index=False))
print("\nENRICHED IN PLACEBO (top 5):")
print(res_df[res_df["Log2FC"]<0].head(5)[["Taxon","Log2FC","p_value"]].to_string(index=False))
print("\n✅ All done!")
