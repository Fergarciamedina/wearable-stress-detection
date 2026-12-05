# Vector Data Cloud Visualization: 2D PCA of 20D Physiological Space

**COEN 6322: AI for Wearable Health Applications, Fall 2026**

---

## 1. Overview & Purpose

In this research project, each 30-second window is mapped to a **20-dimensional physiological vector** capturing 10 Electrodermal Activity (EDA) features (tonic conductance, phasic SCR peaks, linear drift) and 10 Photoplethysmography (BVP/PPG) features (heart rate, HRV RMSSD/SDRR, Welch low/high-frequency power).

To provide visual intuition into:
1. The severe **autonomic overlap** between acute cognitive stress and physical exercise, and
2. The exact spatial mechanism of the **$k$-NN ($k=7$) exemplar retrieval** in Hypothesis 2,

we generated a verified 2-dimensional Principal Component Analysis (PCA) projection directly from the authentic PhysioNet dataset cohort.

---

## 2. Real Dataset Statistics & PCA Decomposition

Computed by [`generate_pca_visualization.py`](generate_pca_visualization.py):

| Metric | Empirical Value |
|---|---|
| **Total Windows Extracted** | **10,414 windows** across 34 subjects |
| **Verified REST Windows (Label 0)** | 2,741 windows (Baseline & Recovery) |
| **Verified STRESS Windows (Label 1)** | 625 windows (Stroop, TMCT, Speech, Mental Arithmetic) |
| **Verified EXERCISE Windows (Label 2)** | 7,048 windows (AEROBIC & ANAEROBIC challenge protocols) |
| **Sampled Points for Visualization** | 1,300 windows (450 REST, 400 STRESS, 450 EXERCISE) |
| **PC1 Explained Variance** | **36.27%** |
| **PC2 Explained Variance** | **20.83%** |
| **Cumulative Explained Variance (PC1 + PC2)** | **57.10%** |

---

## 3. Visual Representation

![2D PCA Vector Space Projection](pca_vector_space.png)

*(A scalable vector version is available in [pca_vector_space.svg](pca_vector_space.svg))*

---

## 4. Interpretation

PC1 and PC2 are scores computed from 20 standardized EDA and PPG features. Each
point represents a labeled 30-second window. Some rest, stress-task and exercise
windows overlap in the projection. The sampled points were selected for
visualization, so their proportions do not represent population prevalence.

The star marks an illustrative exercise query. Its seven nearest neighbors were
selected in the original standardized 20-feature space and then drawn in the PCA
plane. The neighbors include four exercise, two rest and one stress window.
The exercise vote of 4/7 exceeds the 40% threshold. Under H2 that vote would
suppress a stress prediction if the base classifier had raised one. The
[held-out benchmark](../../results/PUBLIC_RESULTS.md) estimates the effect on false alarms
and stress-class performance.
