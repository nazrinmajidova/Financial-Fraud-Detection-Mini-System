import matplotlib.pyplot as plt
import seaborn as sns

def plot_anomaly_counts(df, label='anomaly'):
    sns.countplot(x=label, data=df)
    plt.title("Number of normal vs fraudulent transactions")
    plt.show()

def plot_amount_vs_anomaly(df, label='anomaly', value='amount'):
    plt.figure(figsize=(8,5))
    sns.boxplot(x=label, y=value, data=df)
    plt.title(f"{value} by {label} Label")
    plt.show()