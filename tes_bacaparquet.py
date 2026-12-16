import pandas as pd

df = pd.read_parquet("dataset_parquet/hotspots.parquet")

print(df.info())
print(df['confidence'].value_counts())