# SmartCart Customer Clustering System

An unsupervised machine learning project that segments e-commerce customers based on their income, purchasing behaviour, engagement, and loyalty indicators.

The system analyses customer data to identify meaningful groups and translate them into actionable marketing strategies.

## Overview

SmartCart is an e-commerce customer segmentation project designed to help businesses understand how different customers interact with their platform.

Instead of treating every customer the same way, the system uses clustering algorithms to identify groups with similar characteristics. These segments can help businesses plan targeted campaigns, improve customer engagement, and identify high-value customers.

The project follows an end-to-end data analysis and machine learning workflow, from data preprocessing and feature engineering to clustering, visualization, and business interpretation.

## Problem Statement

E-commerce businesses often use the same marketing strategy for all customers, regardless of their purchasing habits, income, or engagement level.

This can lead to ineffective campaigns, missed opportunities to retain valuable customers, and poor customer engagement.

SmartCart addresses this problem by grouping customers according to their behavioural and demographic patterns using unsupervised machine learning.

## Project Objectives

- Identify meaningful customer segments from historical customer data.
- Analyse spending patterns and purchasing frequency.
- Understand customer engagement across web, catalog, and physical store channels.
- Compare different clustering algorithms.
- Interpret the resulting clusters from a business perspective.
- Recommend suitable marketing strategies for each customer segment.

## Dataset

The project uses a customer dataset containing **2,240 customer records and 22 attributes**.

Each record represents a customer and includes information about demographics, spending habits, purchasing channels, website activity, and marketing responses.

| Feature Category | Description |
|---|---|
| Demographics | Age, education, marital status, income, and household composition |
| Spending Behaviour | Spending across different product categories |
| Purchase Frequency | Purchases through web, catalog, store, and discount channels |
| Customer Engagement | Website visits and recency of the last purchase |
| Customer Feedback | Complaints and marketing campaign response |
| Enrollment | Customer registration date |

The dataset includes features such as `Income`, `Recency`, `NumWebPurchases`, `NumStorePurchases`, `MntWines`, and `Response`.

## Tech Stack

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| Pandas | Data manipulation and preprocessing |
| NumPy | Numerical operations |
| Matplotlib | Data visualization |
| Seaborn | Statistical visualization |
| Scikit-learn | Data scaling, PCA, and clustering algorithms |
| Jupyter Notebook | Interactive development and analysis |
| KneeLocator | Estimating the optimal number of clusters |

## Machine Learning Workflow

### 1. Data Exploration

The dataset is explored to understand its structure, feature types, missing values, and customer attributes.

Initial analysis includes:

- Dataset dimensions and data types
- Missing value inspection
- Distribution of numerical features
- Relationships between customer attributes
- Correlation analysis

### 2. Data Preprocessing

The dataset is cleaned and prepared for clustering.

- Missing income values are handled using median imputation.
- Customer age is derived from the birth year.
- Customer tenure is calculated from the enrollment date.
- Total customer spending is calculated across product categories.
- Total household children are derived from the child and teenager counts.
- The customer ID is removed from the clustering features.
- Unnecessary original columns are removed after feature engineering.
- Extreme values in age and income are filtered.

### 3. Feature Engineering

New features are created to better represent customer behaviour.

| Feature | Description |
|---|---|
| `Age` | Customer age derived from the birth year |
| `Customer_Tenure_Days` | Number of days since customer enrollment, using the latest enrollment date as the reference |
| `Total_spending` | Combined spending across all product categories |
| `Total_children` | Total number of children and teenagers in the household |
| `Living_With` | Simplified household living status |
| `Education` | Grouped education categories |

### 4. Feature Encoding

Categorical features such as `Education` and `Living_With` are converted into numerical representations using One-Hot Encoding.

This allows the clustering algorithms to process categorical customer information.

### 5. Feature Scaling

StandardScaler is used to standardize the features.

Scaling is necessary because customer attributes such as income, spending, and purchase frequency have different numerical ranges.

### 6. Dimensionality Reduction

Principal Component Analysis (PCA) is applied to reduce the dimensionality of the processed data.

The PCA representation is used for visualization and clustering in the current notebook.

The project explores both 2D and 3D PCA projections to understand customer distribution.

### 7. Choosing the Number of Clusters

The number of clusters is evaluated using:

- **Elbow Method:** Analyses the Within-Cluster Sum of Squares (WCSS).
- **Silhouette Score:** Evaluates how well customers fit within their assigned clusters.

Based on the notebook's analysis, four clusters are selected for the final segmentation.

### 8. Clustering Algorithms

The project explores multiple clustering approaches.

| Algorithm | Purpose | Result |
|---|---|---|
| K-Means | Partitions customers into a predefined number of clusters | Used as a comparison model |
| Agglomerative Clustering | Groups customers through hierarchical clustering | Selected for final customer segmentation |
| DBSCAN | Explores density-based clustering | Produces more than 30 clusters in the notebook's analysis |

Agglomerative Clustering with Ward linkage and four clusters is selected based on the visual comparison of the resulting customer groups.

### 9. Cluster Analysis

After clustering, the customer groups are analysed using their income, spending, household characteristics, marketing response, and purchasing channels.

The analysis includes:

- Customer distribution across clusters
- Income versus total spending
- Cluster-level feature averages
- Purchasing behaviour and engagement patterns

The goal is to understand what makes each customer segment different.

## Customer Segments

The final model identifies four customer segments.

| Cluster | Segment Name | Key Characteristics |
|---|---|---|
| Cluster 0 | Family Shoppers | Low to moderate income and spending, larger households, and weak marketing response |
| Cluster 1 | High-Income High-Spending Customers | Higher income and spending, with purchases across web, catalog, and store channels |
| Cluster 2 | Digital Browsers | Lower income and spending, larger households, and high website visits |
| Cluster 3 | High-Value Singles | Moderate income with high spending, strong marketing response, and active catalog and store purchasing |

These segment names are descriptive interpretations of the observed cluster characteristics.

## Business Recommendations

The identified customer segments can support more targeted marketing decisions.

| Customer Segment | Recommended Strategy |
|---|---|
| Family Shoppers | Offer family-focused discounts, coupons, and engagement campaigns |
| High-Income High-Spending Customers | Introduce loyalty programs and exclusive offers |
| Digital Browsers | Use promotional campaigns, discounts, and targeted website engagement |
| High-Value Singles | Provide personalized offers, premium services, and customer loyalty benefits |

The recommendations are based on the observed customer patterns. They are intended to guide marketing decisions rather than represent guaranteed business outcomes.

## Visualizations

The notebook includes visual analysis of:

- Feature distributions and relationships
- Correlation heatmaps
- PCA projections
- Elbow curve
- Silhouette score comparison
- Cluster distribution
- Income versus total spending by cluster
- Three-dimensional PCA cluster visualization

These visualizations help explain how the customer segments were identified and how they differ from one another.

## Project Structure

The recommended repository structure is provided below.

## Installation and Setup

### Prerequisites

- Python 3.10 or later
- pip
- Jupyter Notebook

### 1. Clone the Repository

```bash
git clone https://github.com/<your-username>/smartcart-clustering-system.git
cd smartcart-clustering-system
```

### 2. Create a Virtual Environment

```bash
python -m venv venv
```

Activate the environment.

Windows:

```bash
venv\Scripts\activate
```

macOS / Linux:

```bash
source venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Launch Jupyter Notebook

```bash
jupyter notebook
```

Open the notebook inside the `notebooks` directory and execute the cells in sequence.

## How to Use

1. Load the customer dataset.
2. Perform data exploration and preprocessing.
3. Execute the feature engineering steps.
4. Encode and scale the processed features.
5. Apply PCA for dimensionality reduction.
6. Evaluate the optimal number of clusters.
7. Run K-Means and Agglomerative Clustering.
8. Compare the clustering results.
9. Analyse the final customer segments.
10. Review the business recommendations.

## Key Learnings

This project provides practical experience in:

- Exploratory Data Analysis (EDA)
- Data cleaning and feature engineering
- Unsupervised machine learning
- PCA and dimensionality reduction
- K-Means and hierarchical clustering
- Cluster evaluation
- Customer behaviour analysis
- Translating machine learning results into business recommendations

## Future Improvements

- Build an interactive customer segmentation dashboard using Streamlit.
- Add quantitative evaluation to compare clustering algorithms.
- Develop a reusable preprocessing and clustering pipeline.
- Add a customer-level cluster assignment interface.
- Create automated segment reports for marketing teams.
- Evaluate cluster stability on different customer samples.

## Author

**Nruthya Kotamraju**

GitHub: [NruthyaK](https://github.com/NruthyaK)

All Rights Reserved

---

If you find this project useful, feel free to explore the notebook or contribute ideas for improving the customer segmentation workflow.
