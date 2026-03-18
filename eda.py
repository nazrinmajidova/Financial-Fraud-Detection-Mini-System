import pandas as pd

def load_data(filepath):
    df = pd.read_csv(filepath)
    print("Dataset shape:", df.shape)
    print(df.head())
    print(df.info())
    print("Missing values per column:\n", df.isnull().sum())
    return df