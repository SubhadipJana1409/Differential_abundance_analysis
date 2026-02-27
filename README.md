# Day 03 — Differential Abundance Analysis
### 🧬 30 Days of Bioinformatics | Subhadip Jana

![Python](https://img.shields.io/badge/Python-3.8+-blue?logo=python)
![License](https://img.shields.io/badge/License-MIT-yellow)

> Which gut bacteria are significantly enriched or depleted in LGG probiotic vs Placebo? Non-parametric testing + FDR correction + LEfSe-style LDA scoring.

---

## 📊 Dashboard
![Dashboard](outputs/differential_abundance_dashboard.png)

---

## 🔬 Dataset — peerj32
| Feature | Value |
|---------|-------|
| Samples | 44 (LGG=16, Placebo=28) |
| Taxa tested | 130 gut bacteria |
| Source | microbiome R package (Lahti et al.) |

---

## 📈 Methods
| Method | Purpose |
|--------|---------|
| **Mann-Whitney U** | Non-parametric test per taxon |
| **Log2 Fold Change** | Direction and magnitude of difference |
| **BH FDR correction** | Multiple testing correction |
| **LDA Score** | LEfSe-style effect size |
| **Volcano Plot** | Visualize significance vs fold change |

---

## 📊 Key Results

| Status | Count |
|--------|-------|
| FDR < 0.05 enriched in Placebo | 1 |
| Nominal sig. (p<0.05) | 6 |
| Not significant | 123 |

**Top finding:** *Uncultured Bacteroidetes* significantly enriched in Placebo (Log2FC=-1.64, FDR=0.019). *Lactobacillus plantarum* nominally enriched in LGG group — consistent with LGG's known Lactobacillus-promoting effects.

---

## 🚀 How to Run
```bash
pip install pandas numpy matplotlib seaborn scipy
python differential_abundance.py
```

---

## 📁 Structure
```
day03-differential-abundance/
├── differential_abundance.py
├── data/
│   ├── otu_table.csv
│   └── metadata.csv
├── outputs/
│   ├── differential_abundance_results.csv
│   ├── enriched_in_LGG.csv
│   ├── enriched_in_Placebo.csv
│   └── differential_abundance_dashboard.png
└── README.md
```

---

## 🔗 Part of #30DaysOfBioinformatics
**Author:** Subhadip Jana | [GitHub](https://github.com/SubhadipJana1409) | [LinkedIn](https://linkedin.com/in/subhadip-jana1409)
