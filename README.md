# Biomedical CSV Explorer

Biomedical CSV Explorer is a Streamlit web application for exploratory data analysis of biomedical and clinical tabular datasets. It allows users to upload a CSV file, clean basic data issues, inspect variables, generate plots, perform feature selection, and explore dimensionality reduction using PCA.

The project is designed as a lightweight portfolio tool for biomedical data science, focused on practical CSV-based analysis using Python, pandas, Plotly, Matplotlib, Seaborn, scikit-learn, and Streamlit.

## Main Purpose

The goal of this app is to provide an interactive dashboard for initial exploration of biomedical datasets such as clinical measurements, laboratory results, diagnostic variables, biomechanical data, or other tabular research data.

It helps users answer questions such as:

* What columns and data types are present?
* Are there missing values?
* What are the distributions of numerical variables?
* Are there outliers?
* How are variables correlated?
* Do groups differ in selected variables?
* Which features are most relevant to a selected outcome?
* Can selected features separate groups using PCA?

## Main Features

### CSV Upload and Preview

* Upload CSV files directly from the browser.
* Preview raw data.
* Display basic dataset information.
* Preview cleaned data.

### Basic Data Cleaning

* Clean column names automatically.
* Remove duplicate rows.
* Download the cleaned CSV file.

### Missing Data Analysis

* Table of missing values by column.
* Missingness percentage calculation.
* Missing values bar plot.

### Numeric Variable Exploration

* Interactive histogram for selected numeric columns.
* Optional KDE curve.
* Boxplot marginal view.
* Adjustable number of histogram bins.
* Outlier handling using the IQR rule:

  * Keep outliers.
  * Remove outliers.
  * Highlight outliers with star markers.

### Categorical Variable Exploration

* Bar plot of category counts.
* Support for categorical and object-type columns.

### Correlation Analysis

* Correlation heatmap for numeric variables.
* Adjustable heatmap size.
* Selectable heatmap color palette.

### Scatter Plot

* Create scatter plots between two numeric variables.
* Optional coloring by a third variable.
* Useful for exploring relationships, clusters, and group separation.

### Group Comparison

* Boxplot comparison of a numeric variable across categorical groups.
* Shows individual data points.
* Useful for comparing diagnosis groups, treatment groups, sex, outcome, or other categories.

### Random Forest Feature Selection

* Select a target column.
* Select candidate numeric features.
* Run Random Forest feature importance analysis.
* Supports classification and regression targets.
* Saves recommended variables for PCA.
* Displays feature importance table and plot.

### Principal Component Analysis

* Select numeric variables manually or use Random Forest-recommended features.
* Optional standardization before PCA.
* Visualize PC1 vs PC2.
* Optional coloring by diagnosis, group, outcome, or another metadata column.
* Display explained variance.
* Display PCA loadings.

### Modular Dashboard

The dashboard is incremental. Users can select which sections to display, such as:

* Only heatmap.
* Only scatter plot.
* Random Forest and PCA.
* Group comparison only.
* Full EDA dashboard.

### Plot Customization

Plot settings are available from the sidebar accordion:

* Plotly theme.
* Color palette.
* Plot width.
* Plot height.
* Heatmap palette.
* Heatmap width.
* Heatmap height.

## Requirements

You need:

* Python 3.10 or higher
* pip
* virtual environment recommended
* Streamlit
* pandas
* numpy
* plotly
* matplotlib
* seaborn
* scikit-learn
* scipy

## Installation

Clone the repository:

```bash
git clone git@github.com:VenjaminRodriguezR/Biomedical-CSV-explorer.git
cd Biomedical-CSV-explorer
```

Create a virtual environment:

```bash
python3 -m venv venv
source venv/bin/activate
```

Install dependencies:

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## Run the App

Run the Streamlit app:

```bash
python -m streamlit run app.py
```

Then open the local URL shown in the terminal, usually:

```text
http://localhost:0000
```

## Example Biomedical Datasets

The app can be tested with public biomedical CSV datasets availables in data_samples such as:

* Breast Cancer Wisconsin Diagnostic Dataset
* UCI Heart Disease Dataset
* Pima Indians Diabetes Dataset

## Suggested Workflow

1. Upload a CSV file.
2. Clean column names and remove duplicates.
3. Inspect missing values.
4. Explore numeric distributions.
5. Review categorical variables.
6. Check correlations.
7. Use scatter plots to inspect variable relationships.
8. Compare groups using boxplots.
9. Run Random Forest feature selection.
10. Use selected features for PCA.
11. Download the cleaned CSV.

## Notes

This application is intended for exploratory analysis and educational use. Results should not be interpreted as clinical evidence without proper statistical validation, study design, and domain-specific review.
