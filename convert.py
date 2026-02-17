import pandas as pd

df = pd.read_parquet("research_dataset_2006_2020.parquet")

print("Data Preview:")
print(df.head())

df.to_csv("research_dataset_2006_2020.csv", index=True)

print("-" * 30)
print("SUCCESS: Converted 'research_dataset_2006_2020.csv'.")