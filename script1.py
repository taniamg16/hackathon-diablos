import pandas as pd

df = pd.read_parquet("stuff_model_df.parquet")
print(df.shape)  # dime cuántas filas y columnas tiene

muestra = df.sample(n=100_000, random_state=42)
muestra.to_parquet("muestra_stuff.parquet", index=False)