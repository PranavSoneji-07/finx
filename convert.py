import pandas as pd

df1 = pd.read_parquet("data_test.parquet")
df2 = pd.read_parquet("data_train.parquet")
df3 = pd.read_parquet("data_val.parquet")

print("Data Preview:")
print(df1.head())

df1.to_csv("data_test.csv", index=True)
print("SUCCESS: Converted 'data_test.csv'.")
df2.to_csv("data_train.csv", index=True)
print("SUCCESS: Converted 'data_.csv'.")
df3.to_csv("data_val.csv", index=True)
print("SUCCESS: Converted 'data_val.csv'.")


print("-" * 30)
