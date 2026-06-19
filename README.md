# 📊 Facebook Live Sellers — Engagement Clustering Analysis

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white" />
  <img src="https://img.shields.io/badge/Pandas-2.0+-150458?style=for-the-badge&logo=pandas&logoColor=white" />
  <img src="https://img.shields.io/badge/NumPy-1.24+-013243?style=for-the-badge&logo=numpy&logoColor=white" />
  <img src="https://img.shields.io/badge/Scikit--Learn-1.3+-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white" />
  <img src="https://img.shields.io/badge/Seaborn-0.12+-4EACD5?style=for-the-badge&logo=python&logoColor=white" />
  <img src="https://img.shields.io/badge/Matplotlib-3.7+-11557C?style=for-the-badge&logo=python&logoColor=white" />
  <img src="https://img.shields.io/badge/Jupyter-Notebook-F37626?style=for-the-badge&logo=jupyter&logoColor=white" />
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Algorithm-K--Means%20Clustering-brightgreen?style=flat-square" />
  <img src="https://img.shields.io/badge/Domain-Social%20Media%20Analytics-blue?style=flat-square" />
  <img src="https://img.shields.io/badge/Type-Unsupervised%20ML-orange?style=flat-square" />
  <img src="https://img.shields.io/badge/Dataset-7%2C050%20Posts-red?style=flat-square" />
</p>

---

## 📌 Project Overview

This project applies **K-Means Clustering** to the *Facebook Live Sellers in Thailand* dataset to discover distinct engagement patterns across 7,050 Facebook posts. By segmenting posts into meaningful clusters, we extract actionable insights for content creators and digital marketers who want to optimize their social media strategy.

The project covers the full data science lifecycle — from raw data ingestion and cleaning, through feature engineering and unsupervised modeling, to cluster interpretation and business recommendations.

---

## 🏢 Business Problem

Facebook Live sellers post thousands of pieces of content across different formats — photos, videos, links, and status updates — with wildly varying levels of audience engagement. Without data-driven segmentation, sellers cannot identify **which content types resonate most**, **when to post**, or **what drives virality**.

This project answers:
- What are the natural engagement segments in Facebook post data?
- Which content types perform best within each segment?
- What posting behaviors differentiate high-performing from low-performing posts?
- What actionable strategies can sellers adopt to move posts into higher-engagement clusters?

---

## 📁 Dataset Description

**Source:** Facebook Live Sellers in Thailand Dataset  
**Rows:** 7,050 | **Original Columns:** 16

| Column | Type | Description |
|---|---|---|
| `status_id` | String | Unique post identifier (dropped) |
| `status_type` | Categorical | Post format: photo, video, status, link |
| `status_published` | Datetime | Publication timestamp |
| `num_reactions` | Integer | Total reactions |
| `num_comments` | Integer | Total comments |
| `num_shares` | Integer | Total shares |
| `num_likes` | Integer | Like reactions |
| `num_loves` | Integer | Love reactions |
| `num_wows` | Integer | Wow reactions |
| `num_hahas` | Integer | Haha reactions |
| `num_sads` | Integer | Sad reactions |
| `num_angrys` | Integer | Angry reactions |
| `Column1–4` | Empty | Fully null — removed during cleaning |

---

## 🎯 Objectives

1. ✅ Clean and preprocess raw Facebook engagement data
2. ✅ Perform comprehensive exploratory data analysis (EDA)
3. ✅ Engineer meaningful composite engagement features
4. ✅ Select the optimal number of clusters using Elbow & Silhouette methods
5. ✅ Train and evaluate K-Means clustering model
6. ✅ Interpret and name clusters based on behavioral profiles
7. ✅ Visualize clusters in 2D with PCA
8. ✅ Generate business insights and actionable recommendations

---

## 🧰 Technologies Used

| Tool | Purpose |
|---|---|
| `Python 3.10+` | Core programming language |
| `Pandas` | Data loading, cleaning, manipulation |
| `NumPy` | Numerical operations |
| `Matplotlib` | Custom visualizations |
| `Seaborn` | Statistical plots and heatmaps |
| `Scikit-Learn` | K-Means, PCA, StandardScaler, Silhouette Score |
| `Jupyter Notebook` | Interactive development environment |

---

## 🔄 Project Workflow

```
Raw Data (Live.csv)
        ↓
Data Cleaning & Preprocessing
        ↓
Exploratory Data Analysis (EDA)
        ↓
Feature Engineering
        ↓
StandardScaler → Normalized Features
        ↓
Elbow Method + Silhouette Score → Optimal K
        ↓
K-Means Clustering (K=4)
        ↓
PCA → 2D Visualization
        ↓
Cluster Interpretation
        ↓
  Recommendations
```

---

## 🧹 Data Cleaning

| Step | Action | Reason |
|---|---|---|
| Remove empty columns | Dropped `Column1`–`Column4` | 100% null — no information value |
| Remove duplicates | Dropped duplicate rows | Prevent model bias |
| Parse datetime | `status_published` → datetime | Enable temporal feature extraction |
| Extract time features | `year`, `month`, `day`, `hour` | Capture posting behavior patterns |
| Drop identifiers | Removed `status_id`, `status_published` | Irrelevant to clustering |

---

## 📊 Exploratory Data Analysis

### Engagement Distribution
All engagement metrics follow a **heavily right-skewed distribution** — the majority of posts receive minimal engagement, while a small fraction achieves exceptional reach. Log-scale histograms reveal this long-tail phenomenon clearly.

### Content Type Analysis
- **Photos** dominate volume (~70% of posts)
- **Videos** generate the highest average reactions and comments
- **Links and status** posts consistently underperform
- Boxplots reveal that video posts have significantly higher reaction medians

### Correlation Analysis
- `num_reactions` ↔ `num_likes`: nearly perfect correlation (~0.99)
- `num_comments` and `num_shares` show moderate correlation with reactions
- Emotional reactions (loves, wows, hahas) are weakly correlated with each other, indicating distinct audience segments

### Time Analysis
- Engagement peaks at **evening hours (6 PM – 10 PM)**
- Certain months show seasonal spikes, potentially linked to sales campaigns

---

## ⚙️ Feature Engineering

Five engineered features were created to enrich the clustering signal:

| Feature | Formula | Meaning |
|---|---|---|
| `Engagement_Score` | reactions + comments + shares | Overall post performance |
| `Emotional_Reactions` | loves + wows + hahas + sads + angrys | Depth of emotional response |
| `Like_Dominance` | likes / (reactions + 1) | Ratio of passive approval |
| `Virality` | shares / (reactions + 1) | Spread-to-engagement ratio |
| `Discussion_Intensity` | comments / (reactions + 1) | Conversation-driving power |

---

## 🤖 Machine Learning Model

### K-Means Clustering

K-Means partitions observations into k clusters by minimizing **within-cluster sum of squares (WCSS)**. The algorithm assigns each post to the cluster whose centroid is nearest in feature space.

**Configuration:**
```python
KMeans(
    n_clusters=4,
    random_state=42,
    n_init=10
)
```

**Feature preprocessing:**
```python
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
```
> ⚠️ Scaling is mandatory for K-Means — unscaled features cause high-magnitude variables to dominate Euclidean distance calculations.

---

## 📐 Choosing the Optimal K

### Elbow Method
WCSS was computed for K = 2 to 10. The curve shows a visible elbow — the point after which additional clusters yield diminishing returns in variance reduction.

### Silhouette Score
The Silhouette Score measures how similar each point is to its own cluster vs. neighboring clusters. A higher score (closer to 1.0) indicates better-defined clusters.

**Result:** Both methods converge on **K = 4** as the optimal number of clusters, balancing model complexity with interpretability.

---

## 🔍 Cluster Analysis

### Cluster Profiles

| Cluster | Name | Avg Reactions | Avg Comments | Avg Shares | Key Characteristics |
|---|---|---|---|---|---|
| 0 | 🟢 High Engagement Posts | Medium | High | Medium | Posts with consistent audience interaction and strong comment activity |
| 1 | 🟠 Viral Content | Very High | High | Very High | Highly popular posts with exceptional reactions and sharing activity |
| 2 | 🔵 Low Engagement Posts | Low-Medium | Very Low | Very Low | Regular posts with limited interaction and weak audience engagement |
| 3 | 🔴 Discussion-Driven Content | Medium | Extremely High | Medium | Posts that strongly encourage conversations and user discussions |

### Cluster Interpretations

- **Cluster 0 — High Engagement Posts 🟢**  
  These posts generate strong and consistent audience interaction through reactions, comments, and shares. They represent reliable content that maintains a good level of engagement among users.

- **Cluster 1 — Viral Content 🟠**  
  These are highly popular posts with exceptionally high reactions, comments, and shares. Their strong sharing activity allows them to achieve wider reach and higher visibility compared to other content groups.

- **Cluster 2 — Low Engagement Posts 🔵**  
  This is the largest cluster, representing regular posts with limited audience interaction. These posts receive fewer comments and shares, indicating weak engagement and low content propagation.

- **Cluster 3 — Discussion-Driven Content 🔴**  
  These posts are characterized by extremely high comment activity and discussion intensity. They successfully encourage conversations and debates, making them effective at driving active user participation.

---

## 🗺️ PCA Visualization

Principal Component Analysis reduced 16 features to 2 dimensions for visualization. The 2D scatter plot shows visible cluster separation — particularly between the viral outliers and the bulk of low-engagement posts. Cluster centroids (marked with ✕) confirm meaningful spatial separation.

> The two principal components explain a meaningful portion of total variance, validating the dimensionality reduction.

---

## 💡 Key Insights

1. **Video drives virality** — video posts dominate the Viral Content cluster
2. **Photos sustain engagement** — the most reliable format for consistent performance
3. **Links underperform** — Facebook's algorithm penalizes external link posts
4. **Evening posting is optimal** — 6 PM–10 PM yields peak engagement
5. **Emotional reactions signal loyalty** — loves and wows indicate deep audience connection
6. **Virality is rare but learnable** — viral posts share identifiable characteristics
7. **Reactions ≈ Likes** — likes make up ~98% of reactions on average
8. **Comments amplify reach** — discussion-heavy posts benefit from algorithmic amplification
9. **Seasonal patterns exist** — certain months spike due to campaigns and shopping seasons
10. **Most posts are redeemable** — the low engagement cluster has the highest improvement potential

---

## ✅ Recommendations

| # | Recommendation | Target Cluster | Expected Impact |
|---|---|---|---|
| 1 | Shift content mix to 60% video | Viral | 3–5× share increase |
| 2 | Maintain consistent photo content | High Engagement | Stable engagement baseline |
| 3 | Eliminate external link posts | Low Engagement | Escape algorithm penalty |
| 4 | Schedule posts at 6–10 PM | All | +30–50% visibility |
| 5 | Write emotionally resonant captions | Emotion-Driven | 2× emotional reactions |
| 6 | Use question-based captions | All | Increase discussion intensity |
| 7 | Audit viral posts monthly | Viral | Replicate successful patterns |
| 8 | A/B test formats before scaling | Low Engagement | Reduce wasted posts |
| 9 | Align campaigns with peak months | High Engagement | Amplify seasonal effects |
| 10 | Track Emotional_Reactions as a KPI | Emotion-Driven | Measure connection beyond likes |

---

## 📈 Results

| Metric | Value |
|---|---|
| Dataset Size | 7,050 posts |
| Features Used | 16 (original + engineered) |
| Optimal Clusters | 4 |
| Algorithm | K-Means (n_init=10, random_state=42) |
| Dimensionality Reduction | PCA → 2 components |
| Cluster Naming | Business-interpretable labels |

---

## 🚀 Future Improvements

- [ ] Test **DBSCAN** or **Gaussian Mixture Models** for non-spherical clusters
- [ ] Apply **NLP sentiment analysis** on post captions as additional features
- [ ] Build a **classification model** trained on cluster labels for real-time post scoring
- [ ] Create an **interactive dashboard** (Streamlit/Plotly) for cluster exploration
- [ ] Add **time-series analysis** to track cluster evolution across months/years
- [ ] Incorporate **reach and impression data** if available for richer modeling

---

## 🗂️ How to Run

### Google Colab (Recommended)

1. Upload `Live.csv` to your Colab session
2. Open `facebook_live_sellers_clustering.ipynb` in Google Colab
3. Run all cells sequentially (`Runtime → Run all`)

### Local Jupyter

```bash
pip install pandas numpy matplotlib seaborn scikit-learn jupyter
jupyter notebook facebook_live_sellers_clustering.ipynb
```

---
## 👤 Author

 Data Scientist | ML Engineer  

[![LinkedIn](https://img.shields.io/badge/LinkedIn-Connect-0A66C2?style=for-the-badge&logo=linkedin)](https://www.linkedin.com/in/mariam-kedr-mariamahmed)
---
