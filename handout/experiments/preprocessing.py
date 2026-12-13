import pandas as pd
from handout.experiments.env import PATHS, COUNTRIES, CUTOFF_DATE, VAL_DATE

def reindex_data(df):
    df = df.T
    df.index.name = "date"
    df.index = pd.to_datetime(df.index, format="%m/%d/%y")
    return df

def preprocess_data(data_path: str, countries: list = COUNTRIES, cutoff_date: str = CUTOFF_DATE):
    df = pd.read_csv(data_path)
    
    cols = list(df.columns)
    df = df[df["Country/Region"].isin(countries)].copy()
    df = df[[col for col in cols[:cols.index(cutoff_date)+1]]]
    df = df.drop(columns=["Lat", "Long", "Province/State"])
    df = df.groupby("Country/Region").sum(numeric_only=True)
    df = df.diff(axis=1).clip(lower=0) # The data is given as cumulative
    
    return reindex_data(df).dropna()

def preprocess_data_cumul(data_path: str, countries: list = COUNTRIES, cutoff_date: str = CUTOFF_DATE):
    """This version is not differentiated for the epidemiological model."""
    df = pd.read_csv(data_path)
    
    cols = list(df.columns)
    df = df[df["Country/Region"].isin(countries)].copy()
    df = df[[col for col in cols[:cols.index(cutoff_date)+1]]]
    df = df.drop(columns=["Lat", "Long", "Province/State"])
    df = df.groupby("Country/Region").sum(numeric_only=True)
    
    return reindex_data(df)