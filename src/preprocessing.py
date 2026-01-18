import pandas as pd

def load_data(path):
    return pd.read_csv(path)

def preprocess(df):
    df.dropna(inplace=True)
    return df
