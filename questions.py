import pandas as pd

splits = {'full': 'questions/full-00000-of-00001.parquet', 'mini_100': 'questions/mini_100-00000-of-00001.parquet'}
df = pd.read_parquet("hf://datasets/philschmid/easyrag-mini-wikipedia/" + splits["full"])
print(df)