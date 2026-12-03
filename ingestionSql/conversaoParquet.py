import pandas as pd

seedPLAN = pd.read_excel('ingestionSql/silver_v1_mock.xlsx')


# 3. Caminho do arquivo Parquet de saída
seedParq = "ingestionSql/chunks.parquet"

# 4. Salvar como Parquet
seedPLAN.to_parquet(seedParq, engine="pyarrow", index=False)

print("Conversão concluída com sucesso!")