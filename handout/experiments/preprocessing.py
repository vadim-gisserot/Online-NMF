import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import ruptures as rpt
from statsmodels.tsa.stattools import adfuller, kpss
from statsmodels.graphics.tsaplots import plot_acf
from scipy.signal import periodogram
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

def plot_log_ma5(confirmed, deaths, recovered, cutoff):

    confirmed_log_ma5 = np.log1p(confirmed.clip(lower=0).rolling(5).mean())
    deaths_log_ma5 = np.log1p(deaths.clip(lower=0).rolling(5).mean())
    recovered_log_ma5 = np.log1p(recovered.clip(lower=0).rolling(5).mean())

    fig, axes = plt.subplots(3, 1, figsize=(12, 10), sharex=True)

    confirmed_log_ma5.loc[:cutoff].plot(ax=axes[0])
    axes[0].set_title("Cas confirmés — transformation du papier")

    deaths_log_ma5.loc[:cutoff].plot(ax=axes[1])
    axes[1].set_title("Décès — transformation du papier")

    recovered_log_ma5.loc[:cutoff].plot(ax=axes[2])
    axes[2].set_title("Guérisons — transformation du papier")

    plt.tight_layout()
    plt.show()

def plot_country_series(confirmed, deaths, recovered, country, cutoff):

    confirmed_log_ma5 = np.log1p(confirmed.clip(lower=0).rolling(5).mean())
    deaths_log_ma5 = np.log1p(deaths.clip(lower=0).rolling(5).mean())
    recovered_log_ma5 = np.log1p(recovered.clip(lower=0).rolling(5).mean())

    fig, ax = plt.subplots(figsize=(12, 5))

    confirmed_log_ma5.loc[:cutoff, country].plot(ax=ax, label="Cas confirmés")
    deaths_log_ma5.loc[:cutoff, country].plot(ax=ax, label="Décès")
    recovered_log_ma5.loc[:cutoff, country].plot(ax=ax, label="Guérisons")
    ax.set_title(f"{country} — Transformation du papier")
    ax.legend()
    plt.tight_layout()
    plt.show()

    fig, ax = plt.subplots(figsize=(12, 5))

    confirmed.loc[:cutoff, country].plot(ax=ax, label="Cas confirmés")
    deaths.loc[:cutoff, country].plot(ax=ax, label="Décès")
    recovered.loc[:cutoff, country].plot(ax=ax, label="Guérisons")
    ax.set_title(f"{country} — Séries quotidiennes brutes")
    ax.legend()
    plt.tight_layout()
    plt.show()

def plot_correlation(confirmed, deaths, recovered):

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    for ax, history, title in zip(axes,
                                  [confirmed, deaths, recovered],
                                  ["Cas confirmés", "Décès", "Guérisons"]):
        sns.heatmap(history.corr(), annot=True, vmin=-1, vmax=1,
                    cmap="coolwarm", ax=ax)
        ax.set_title(title)

    plt.tight_layout()
    plt.show()

def correlation_lag(X):

    corr = np.eye(len(X.columns))
    corr = pd.DataFrame(corr, index=X.columns, columns=X.columns)

    fig, ax = plt.subplots(nrows=4, ncols=1, figsize=(10, 10))

    for i in range(4):
        for names in corr.columns:
            for others in corr.columns:
                corr.loc[names, others] = X[names].corr(X[others].shift(i))

        sns.heatmap(corr, annot=True, ax=ax[i], cmap="coolwarm")
        ax[i].set_xticklabels([f"{name}-lag{i}" for name in corr.columns])
        ax[i].set_title(f"lag{i}")

    fig.tight_layout(h_pad=2.0)
    plt.show()

def plot_rolling_stats(confirmed, pays, w=14):

    X = confirmed[pays].sort_index().asfreq("D")
    moyenne = X.rolling(window=w, min_periods=w).mean()
    variance = X.rolling(window=w, min_periods=w).var(ddof=0)

    fig, axes = plt.subplots(len(pays), 2, figsize=(12, 8), sharex=True, squeeze=False)

    for i, country in enumerate(pays):
        moyenne[country].plot(ax=axes[i, 0], title=f"{country} — Moyenne")
        variance[country].plot(ax=axes[i, 1], title=f"{country} — Variance")

    fig.autofmt_xdate()
    fig.tight_layout()
    plt.show()

def stationarity_tests(confirmed, pays):

    X = confirmed[pays]
    X_log = np.log1p(X.clip(lower=0).rolling(5).mean())

    series_a_tester = {"Brute": X,
                       "Log-MA5": X_log}

    resultats = []

    for country in pays:
        for nom, donnees in series_a_tester.items():
            serie = donnees[country].dropna()

            p_adf = adfuller(serie, regression="c", autolag="AIC")[1]
            p_kpss = kpss(serie, regression="c", nlags="auto")[1]

            resultats.append({"Pays": country,
                              "Transformation": nom,
                              "p ADF": p_adf,
                              "p KPSS": p_kpss})

    tableau = pd.DataFrame(resultats).set_index(["Pays", "Transformation"])
    return tableau    

def plot_autocorrelation(confirmed, country, lags=30):

    fig, ax = plt.subplots(figsize=(12, 4))

    x = confirmed[country].dropna()

    plot_acf(x, lags=lags, ax=ax, alpha=0.05)
    ax.set_title(f"Autocorrelation - {country}")
    ax.set_xlabel("Lag (days)")

    plt.tight_layout()
    plt.show()

def plot_periodogram(confirmed, country):

    fig, ax = plt.subplots(figsize=(12, 4))

    x = confirmed[country].dropna()
    f, p = periodogram(x, fs=1)

    ax.plot(f, p)
    peak_freq = f[np.argmax(p)]

    ax.axvline(peak_freq, color="red", linestyle="--",
               label=f"Peak frequency: {peak_freq:.5f} cycles/day\nPeriod: {1/peak_freq:.2f} days")

    ax.legend()
    ax.set_title(f"Periodogram - {country} (raw series)")
    ax.set_xlabel("Frequency (cycles/day)")

    plt.tight_layout()
    plt.show()

def plot_breakpoints(confirmed, country, n_bkps=2):

    confirmed_log = np.log1p(confirmed.clip(lower=0).rolling(5).mean())

    signals = {"Raw series": confirmed[country].dropna(),
               "Log-transformed series": confirmed_log[country].dropna()}

    for name, series in signals.items():
        fig, ax = plt.subplots(figsize=(12, 4))
        signal = series.to_numpy()

        bkps = rpt.Dynp(model="clinear", min_size=7, jump=1).fit(signal).predict(n_bkps=n_bkps)

        ax.plot(series.index, signal)

        for bkp in bkps[:-1]:
            ax.axvline(series.index[bkp], color="red", linestyle="--")

        ax.set_title(f"{country} — {name} (clinear)")
        fig.tight_layout()
        plt.show()