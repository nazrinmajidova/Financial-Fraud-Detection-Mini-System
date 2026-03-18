# Financial-Fraud-Detection-Mini-System

## Project Overview
This project demonstrates an end-to-end pipeline for detecting anomalies in financial transactions using Python. The system leverages data preprocessing, feature engineering, and unsupervised machine learning to identify potentially fraudulent activities.

**Technologies:** Python, Pandas, NumPy, Scikit-learn, Matplotlib, Seaborn

---

## Dataset
The project uses a **50,000-row sample** of the [PaySim1](https://www.kaggle.com/datasets/ealaxi/paysim1) synthetic financial transactions dataset.  
- Original dataset: 6,362,620 transactions  
- Features include: transaction type, amount, origin account, destination account, balances, and fraud labels.  
- Highly imbalanced: only ~0.13% of transactions are fraudulent.  
- The 50k sample is used to reduce file size for GitHub while maintaining realistic patterns.  
- Full dataset can be downloaded from Kaggle [here](https://www.kaggle.com/datasets/ealaxi/paysim1).

---

## Project Steps

### 1. Data Loading & Exploratory Data Analysis (EDA)
- Loaded dataset using Pandas and inspected basic statistics.
- Checked for missing values, data types, and transaction distributions.
- Sample insight: fraud is extremely rare, making anomaly detection a suitable approach.

### 2. Data Preprocessing
- Handled missing values (none in this dataset) and removed duplicates.
- One-hot encoded categorical features (`type`) and scaled numerical features.
- Engineered additional features:
  - `balance_diff` = change in origin account balance.
  - `user_freq` = number of transactions per origin account.

### 3. Feature Selection
Selected the most informative features for anomaly detection:

amount, oldbalanceOrg, newbalanceOrig, oldbalanceDest, newbalanceDest,
balance_diff, user_freq, type_CASH_OUT, type_DEBIT, type_PAYMENT, type_TRANSFER


### 4. Model Training
- Trained an **Isolation Forest** model for unsupervised anomaly detection.
- Hyperparameters: 100 estimators, contamination rate 0.5%.

### 5. Anomaly Detection & Evaluation
- Predicted anomalies for all 50k transactions.  
- Optional evaluation using `isFraud` label:
  - True positives: 4  
  - False negatives: 66  
  - False positives: 246  
  - True negatives: 49,684  
- High class imbalance causes low precision/recall for the minority class, which is expected.

### 6. Visualization
- Count plot of normal vs anomalous transactions.  
- Boxplot of transaction amount by anomaly label to highlight unusual patterns.  

### 7. Skills Demonstrated
- Python programming and Pandas for data analysis.
- Feature engineering and preprocessing for machine learning.
- Unsupervised learning (Isolation Forest) for anomaly detection.
- Data visualization with Matplotlib and Seaborn.
- Analytical thinking and interpretation of imbalanced datasets.

---

## Output
- Detected anomalies (~250 transactions in the 50k sample).  
- Confusion matrix and classification report for reference.  
- Visual plots for anomalies and transaction patterns.