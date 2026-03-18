import pandas as pd

df = pd.read_csv("Data.csv")
sample_df = df.sample(n=50000, random_state=42)
sample_df.to_csv("Data_sample.csv", index=False)
print("Sample CSV created with shape:", sample_df.shape)