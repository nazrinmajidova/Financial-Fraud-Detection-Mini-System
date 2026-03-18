import pandas as pd
from eda import load_data
from preprocessing import clean_and_preprocess
from modeling import train_isolation_forest, predict_anomalies
from visualization import plot_anomaly_counts, plot_amount_vs_anomaly

# Load data
df = load_data("Data_sample.csv")

# Clean, preprocess, feature engineering
df = clean_and_preprocess(df)

# Select features
features = ['amount', 'oldbalanceOrg', 'newbalanceOrig', 'oldbalanceDest', 'newbalanceDest',
            'balance_diff', 'user_freq', 'type_CASH_OUT', 'type_DEBIT', 'type_PAYMENT', 'type_TRANSFER']
X = df[features]

# Train model
model = train_isolation_forest(X)

# Predict anomalies
df['anomaly'] = predict_anomalies(model, X)

# Evaluate if labels exist
if 'isFraud' in df.columns:
    from sklearn.metrics import classification_report, confusion_matrix
    print(confusion_matrix(df['isFraud'], df['anomaly']))
    print(classification_report(df['isFraud'], df['anomaly']))

print("Detected anomalies:", df['anomaly'].sum())

# Visualization
plot_anomaly_counts(df)
plot_amount_vs_anomaly(df)