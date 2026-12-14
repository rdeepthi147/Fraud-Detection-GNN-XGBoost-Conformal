# Fraud Detection with Graph Features

### Integrating GraphSAGE, XGBoost, Cost-Sensitive Learning and Conformal Prediction

![Python](https://img.shields.io/badge/Python-3.x-blue?logo=python)
![Machine Learning](https://img.shields.io/badge/Machine%20Learning-Fraud%20Detection-orange)
![GNN](https://img.shields.io/badge/Deep%20Learning-GraphSAGE-purple)
![XGBoost](https://img.shields.io/badge/Model-XGBoost-green)

## 1. Project Overview

Financial fraud is difficult to detect because fraudulent accounts often operate within interconnected transaction networks and deliberately imitate legitimate customer behaviour.

This project develops an uncertainty-aware fraud detection pipeline that combines traditional machine learning, graph-based feature engineering, Graph Neural Networks and conformal prediction.

The objective is not only to identify potentially fraudulent accounts but also to estimate the reliability of predictions and distinguish confident fraud cases from uncertain cases requiring human investigation.

## 2. Key Objectives

- Detect fraudulent accounts in payment networks.
- Identify suspicious transaction patterns and fraud rings.
- Extract graph-based behavioural features.
- Compare traditional machine learning and graph-based models.
- Address class imbalance using cost-sensitive learning.
- Improve predictions through model stacking.

## 3. Dataset

The notebook supports two data sources:

**Default: Synthetic Payment Network**

The default implementation generates a synthetic transaction network containing:
- Fraud rings
- Lone fraudsters
- Mule or collector accounts
- Camouflaged transactions
- Missing and inconsistent data

**Optional: Elliptic Bitcoin Dataset**

The notebook also includes an option to load the Elliptic Bitcoin transaction dataset.

Dataset source: https://www.kaggle.com/datasets/ellipticco/elliptic-data-set

Note: The synthetic dataset is the default. Real-world results should only be claimed after running and validating the pipeline on the Elliptic dataset.

## 4. Methodology

### Data Preprocessing
- Duplicate removal
- Missing-value handling
- Invalid transaction filtering
- Feature transformation

### Feature Engineering
Account-level behavioural features are extracted from transaction records, including transaction frequency, amounts, network relationships and shared-device information.

### Graph Feature Extraction
Using NetworkX:
- Degree centrality
- PageRank
- Louvain community detection
- Clustering coefficient
- K-core analysis
- Neighbour-based features

### Machine Learning Models

| Model | Purpose |
|---|---|
| Logistic Regression | Baseline classification |
| XGBoost – Tabular | Traditional feature-based fraud detection |
| XGBoost – Graph | Combines tabular and graph features |
| GraphSAGE | Learns account representations from graph structure |
| Stacked Model | Combines predictions from multiple base models |

### Cost-Sensitive Learning

Fraud detection involves unequal costs for false negatives and false positives.

The implementation uses a 25:1 fraud-class weighting strategy and cost-sensitive threshold selection to account for this imbalance.

### Conformal Prediction

Mondrian (class-conditional) split conformal prediction is used to quantify uncertainty.

The pipeline produces:
- Class-specific p-values
- Prediction sets
- Fraud confidence assessments
- Uncertain-case identification
- Analyst-review recommendations

## 5. Evaluation

The notebook includes:
- ROC and Precision-Recall analysis
- Model comparison
- Calibration analysis
- Cost-sensitive threshold analysis
- Conformal coverage evaluation
- Feature ablation analysis
- GraphSAGE embedding visualization using t-SNE

## 6. Technologies Used

- Python
- Pandas
- NumPy
- NetworkX
- PyTorch
- XGBoost
- Scikit-learn
- Matplotlib
- Seaborn
- Google Colab

## 7. Repository Structure

```text
Fraud-Detection-GNN-XGBoost-Conformal/
│
├── README.md
├── LICENSE
├── .gitignore
└── Fraud_Detection_GNN_XGBoost_Conformal.ipynb
```

## 8. How to Run

1. Clone this repository.

```bash
git clone https://github.com/rdeepthi147/Fraud-Detection-GNN-XGBoost-Conformal.git
```

2. Open the notebook using Google Colab or Jupyter Notebook.

3. Install the required Python libraries.

4. Run the notebook cells sequentially.

5. To use the Elliptic dataset, download the dataset and configure the dataset path as described in the notebook.

## 9. Real-World Applications

- Financial transaction monitoring
- Fraud-ring identification
- Suspicious account detection
- Payment network risk assessment
- Financial crime investigation
- Human-in-the-loop fraud review

## 10. Limitations

- The default dataset is synthetic and does not establish real-world fraud detection performance.
- Elliptic dataset evaluation requires the appropriate dataset files.
- Conformal prediction guarantees rely on exchangeability assumptions.
- The GraphSAGE implementation uses a transductive graph setting.
