import pandas as pd
import dask.dataframe as dd

# df = dd.read_csv("NewYorkTime_2000_2026.csv")
# df2 = dd.read_csv("nytimes2000_2026.csv")

# # clean dates
# df["date"] = dd.to_datetime(df["date"], errors="coerce").dt.strftime("%Y-%m-%d")
# df2["date"] = dd.to_datetime(df2["date"], errors="coerce").dt.strftime("%Y-%m-%d")

# # drop column
# df = df.drop(columns=["url"])

# # merge safely
# df = df.merge(df2, on="date", how="left")

# # save
# df.to_csv("cleaned_.csv", index=False, single_file=True)

# file1 = pd.read_csv("NewYorkTime_2000_2026.csv")
# file2 = pd.read_csv("nytimes2000_2026.csv")
# file1 = file1.drop(columns= ["url"], axis=1)
# file1["full_text"] = file2["full_text"]

# file1.to_csv("merged.csv", index = False)

file = pd.read_csv("merged.csv")

# file["only_date"] = file["date"].str[:10]

# file["time"] = file["date"].str[10:]

# file = file.drop(columns=["date"])
# file = file.rename(columns={"only_date": "date"})

file = file[["date", "time", "title", "short_desc", "full_text"]]
file.to_csv("merged.csv", index=False)