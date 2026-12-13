import copy
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from typing import Callable
from sklearn.metrics import root_mean_squared_error
from statsmodels.tsa.stattools import adfuller, kpss
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.api import VAR
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from statsmodels.stats.diagnostic import acorr_ljungbox
from pathlib import Path
from scipy.integrate import solve_ivp
from scipy.optimize import least_squares
from handout.experiments.preprocessing import preprocess_data_cumul

from handout.experiments.env import COUNTRIES, CUTOFF_DATE, HANDOUT_DIR

# Suppress all notebook warnings
import warnings
warnings.filterwarnings("ignore")

H = 30
K = 7
W = 14

## --- Utils ---

def compute_rmses(
        df: pd.DataFrame, df_val: pd.DataFrame,
        online_method: Callable, iter_method: Callable,
        countries: list[str] = COUNTRIES, cutoff_date: str = CUTOFF_DATE
    ) -> dict[str, dict[str, float]]:

    true_data = df_val[df_val.index > cutoff_date].copy()
    online_pred_data = online_method(df_val)
    iter_pred_data = iter_method(df)
    
    rmses = {
        "online": {},
        "iter": {}
    }

    skipped = set(online_pred_data.attrs.get("stationarity_not_established", []))
    skipped.update(iter_pred_data.attrs.get("stationarity_not_established", []))
    for country in countries:
        if country in skipped:
            print(f"{country}: Stationarity not established; RMSE unavailable.")
            rmses["online"][country] = np.nan
            rmses["iter"][country] = np.nan
            continue
        y_true = true_data[country]
        y_pred_online = online_pred_data[country]
        y_pred_iter = iter_pred_data[country]
        rmse_online = root_mean_squared_error(y_true, y_pred_online)
        rmse_iter = root_mean_squared_error(y_true, y_pred_iter)
        rmses["online"][country] = rmse_online
        rmses["iter"][country] = rmse_iter

    return rmses

def score_predictions(validation, predictions, benchmark_dates, cutoff_date=CUTOFF_DATE):
    """Score cached forecasts without rerunning the forecasting methods."""
    for frame in predictions.values():
        if not frame.index.equals(benchmark_dates):
            raise ValueError("Forecast dates differ from the 30-day benchmark period.")
    return compute_rmses(
        validation.loc[:pd.Timestamp(cutoff_date)], validation.loc[:benchmark_dates[-1]],
        online_method=lambda df: predictions["online"],
        iter_method=lambda df: predictions["iter"],
        countries=list(validation.columns), cutoff_date=cutoff_date,
    )


def make_rmse_table(scores_by_variable, benchmark_index):
    """Input: variable -> mode -> country -> RMSE."""
    return pd.concat(
        {variable: pd.DataFrame(scores) for variable, scores in scores_by_variable.items()},
        names=["variable", "country"],
    ).reindex(index=benchmark_index, columns=["online", "iter"])


def make_joint_rmse_table(scores_by_country, benchmark_index):
    """Input: country -> mode -> variable -> RMSE (joint VAR/SIRD models)."""
    return pd.concat(
        {country: pd.DataFrame(scores) for country, scores in scores_by_country.items()},
        names=["country", "variable"],
    ).swaplevel().reindex(index=benchmark_index, columns=["online", "iter"])


def plot_model(
    true_data: pd.DataFrame,
    pred_data: dict[str, pd.DataFrame],
    rmses: dict[str, dict[str, float]],
    country: str = "Spain",
    variable: str = "New cases",
    model_name: str = "Naive",
    prediction_std: dict[str, pd.DataFrame] | None = None,
):
    """Plot observations and online/iterative predictions for one country."""
    skipped = set(pred_data["online"].attrs.get("stationarity_not_established", []))
    skipped.update(pred_data["iter"].attrs.get("stationarity_not_established", []))
    if country in skipped:
        print(f"{country} - {variable}: Stationarity not established; predictions unavailable.")
        return
    fig, ax = plt.subplots(figsize=(11, 5))
    ax.plot(true_data.index, true_data[country], color="black", label="Observed")

    for mode, label in [("online", "Online"), ("iter", "Iterative")]:
        prediction = pred_data[mode][country]
        line, = ax.plot(
            prediction.index, prediction,
            marker="o", markersize=3, linestyle="--",
            label=f"{label} — RMSE = {rmses[mode][country]:,.2f}",
        )
        if prediction_std is not None:
            std = prediction_std[mode].loc[prediction.index, country]
            ax.fill_between(
                prediction.index, prediction - std, prediction + std,
                color=line.get_color(), alpha=0.15,
                label=f"{label} ±1 SD across runs",
            )

    forecast_start = min(df.index.min() for df in pred_data.values())
    ax.axvline(forecast_start, color="grey", linestyle=":", label="Forecast start")
    ax.set(title=f"{model_name} prediction for {country} - {variable}",
           xlabel="Date", ylabel="Number per day")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.autofmt_xdate(rotation=45)
    fig.tight_layout()
    plt.show()


## --- Naive ---

def predict_naive_one_day(df: pd.DataFrame, date: str | pd.Timestamp) -> pd.DataFrame:
    prediction = {}
    date = pd.Timestamp(date)
    next_date = pd.Timestamp(date) + pd.Timedelta(days=1)
    prediction[next_date] = df.loc[date]
    return pd.DataFrame(prediction).T

def predict_naive_iter(df: pd.DataFrame, h: int = H):
    history = df.copy()
    predictions = []

    for _ in range(h):
        pred = predict_naive_one_day(history, history.index[-1])
        predictions.append(pred)
        history = pd.concat([history, pred])

    return pd.concat(predictions)

def predict_naive_online(df_val: pd.DataFrame, h: int = H):
    last_date = CUTOFF_DATE
    next_dates = [pd.Timestamp(last_date) + pd.Timedelta(days=t) for t in range(h)]
    predictions = []
    
    for date in next_dates:
        pred = predict_naive_one_day(df_val, date)
        predictions.append(pred)
    
    return pd.concat(predictions)


## --- Moving average ---

def predict_ma_one_day(df: pd.DataFrame, date: str | pd.Timestamp, k: int = K) -> pd.DataFrame:
    prediction = {}
    date = pd.Timestamp(date)
    next_date = pd.Timestamp(date) + pd.Timedelta(days=1)
    previous_dates = pd.date_range(end=date - pd.Timedelta(days=1), periods=k, freq="D")
    prediction[next_date] = df.loc[previous_dates].mean(axis=0)
    return pd.DataFrame(prediction).T.round()

def predict_ma_iter(df: pd.DataFrame, h: int = H, k = K):
    history = df.copy()
    predictions = []

    for _ in range(h):
        pred = predict_ma_one_day(history, history.index[-1])
        predictions.append(pred)
        history = pd.concat([history, pred])

    return pd.concat(predictions)

def predict_ma_online(df_val: pd.DataFrame, h: int = H):
    last_date = CUTOFF_DATE
    next_dates = [pd.Timestamp(last_date) + pd.Timedelta(days=t) for t in range(h)]
    predictions = []
    
    for date in next_dates:
        pred = predict_ma_one_day(df_val, date)
        predictions.append(pred)
    
    return pd.concat(predictions)


## --- ARIMA ---

### Model selection

def test_stationarity(series: pd.Series):
    series = series.dropna()
    if series.nunique() < 2:
        raise ValueError("Stationarity tests are undefined for a constant series.")
    p_adf = adfuller(series)[1]
    p_kpss = kpss(series, regression="c", nlags="auto")[1]
    return p_adf, p_kpss

def correlation_lag(X):
    corr=np.eye(len(X.columns))
    corr = pd.DataFrame(corr, index=X.columns, columns=X.columns)
    fig, ax = plt.subplots(nrows=2, ncols=2, figsize=(12, 9))
    ax = ax.ravel()
    for i in range(4):
        for names in corr.columns:
            for others in corr.columns: 
                    corr.loc[names, others]=X[names].corr(X[others].shift(i))
        sns.heatmap(corr, annot=True, ax=ax[i])
        ax[i].set_title(f"lag{i}")
    fig.tight_layout(h_pad=2.0)
    plt.show()

def differentiation_order_and_corr(
    df: pd.DataFrame, country: str, show_plots: bool = True, max_d: int = 2,
):
    # Prepare every differentiation order for display, even if a lower one passes.
    differentiated_series = [df[country].dropna()]
    for _ in range(max_d):
        differentiated_series.append(differentiated_series[-1].diff().dropna())

    results = []
    for d, series in enumerate(differentiated_series):
        p_adf, p_kpss = test_stationarity(series)
        results.append({"d": d, "p_adf": p_adf, "p_kpss": p_kpss})
        if p_adf < 0.05 and p_kpss >= 0.05:
            break
    else:
        d = None
        print(f"{country}: Stationarity not established up to d={max_d}.")

    if show_plots:
        fig, axes = plt.subplots(1, 3, figsize=(15, 3),
                                 sharex=True, squeeze=False)
        for order, values in enumerate(differentiated_series):
            ax = axes.flat[order]
            ax.plot(values.index, values)
            ax.set_title(f"{country} - d={order}")
            ax.grid(alpha=0.3)
        for ax in list(axes.flat)[len(differentiated_series):]:
            ax.set_visible(False)
        fig.autofmt_xdate()
        fig.tight_layout()
        plt.show()
        
    if d is None:
        return pd.DataFrame(results).set_index("d"), None, None

    if show_plots:
        fig, axes = plt.subplots(1, 2, figsize=(12, 4))
        lags = min(20, len(series) // 2 - 1)
        plot_acf(series, lags=lags, ax=axes[0])
        plot_pacf(series, lags=lags, method="ywm", ax=axes[1])
        fig.tight_layout()
        plt.show()

    return pd.DataFrame(results).set_index("d"), series, d

def identification_p_q(series: pd.Series, d: int, p_max: int = 3, q_max: int = 3):
    # Fit the ORIGINAL training series: ARIMA handles differencing internally.
    series = series.asfreq("D")
    best_model, best_score = None, (float("inf"), float("inf"))
    candidates = []
    for p in range(p_max + 1):
        for q in range(q_max + 1):
            fitted = ARIMA(series, order=(p, d, q)).fit()
            converged = fitted.mle_retvals.get("converged", False)
            residuals = fitted.resid.iloc[fitted.loglikelihood_burn:].dropna()
            lag = min(10, len(residuals) - 1)
            diagnostic = acorr_ljungbox(residuals, lags=[lag], model_df=p + q)
            lb_pvalue = diagnostic["lb_pvalue"].iloc[0]
            candidates.append(
                {"p": p,
                 "d": d,
                 "q": q,
                 "aic": fitted.aic,
                 "bic": fitted.bic,
                 "lb_pvalue": lb_pvalue,
                 "converged": converged
                 })
            score = (fitted.bic, fitted.aic)
            if converged and np.isfinite(score).all() and score < best_score:
                best_model, best_score = fitted, score
    if best_model is None:
        raise ValueError("No candidate ARIMA model converged with a finite score.")
    return best_model, pd.DataFrame(candidates).sort_values(["bic", "aic"])

### Predictions

def predict_arima_one_day(df, date, orders):
    date = pd.Timestamp(date)
    next_date = date + pd.Timedelta(days=1)
    history = df.loc[:date].asfreq("D")
    prediction = {
        country: ARIMA(history[country], order=orders[country]).fit().forecast(steps=1).iloc[0]
        if orders[country] is not None else np.nan
        for country in df.columns
    }
    result = pd.DataFrame([prediction], index=[next_date])
    result.attrs["stationarity_not_established"] = [c for c in df.columns if orders[c] is None]
    return result


def predict_arima_iter(df, orders, h=30):
    # Fit once per country; forecast recursively with fixed parameters.
    history = df.asfreq("D")
    forecast_dates = pd.date_range(
        history.index[-1] + pd.Timedelta(days=1), periods=h, freq="D",
    )
    predictions = {
        country: ARIMA(history[country], order=orders[country]).fit().forecast(steps=h).to_numpy()
        if orders[country] is not None else np.full(h, np.nan)
        for country in df.columns
    }
    result = pd.DataFrame(predictions, index=forecast_dates)
    result.attrs["stationarity_not_established"] = [c for c in df.columns if orders[c] is None]
    return result


def predict_arima_online(df_val, orders, h=30, cutoff_date=CUTOFF_DATE):
    # At each origin, fit on observed data up to that date only.
    origins = pd.date_range(start=pd.Timestamp(cutoff_date), periods=h, freq="D")
    predictions = []
    for date in origins:
        predictions.append(predict_arima_one_day(df_val, date, orders))
    result = pd.concat(predictions)
    result.attrs["stationarity_not_established"] = [c for c in df_val.columns if orders[c] is None]
    return result


## --- VAR ---

### Model selection

def stationarize_var(df, max_d=2):
    stationary = pd.DataFrame(index=df.index)
    orders, tests = {}, {}
    for variable in df.columns:
        table, series, d = differentiation_order_and_corr(
            df, variable, show_plots=False, max_d=max_d,
        )
        tests[variable] = table
        orders[variable] = d
        if d is not None:
            stationary[variable] = series
    if any(d is None for d in orders.values()):
        return None, orders, tests
    return stationary.dropna(), orders, tests


def select_var_model(stationary_data, max_lags=5, show_plots=True):
    model = VAR(stationary_data.asfreq("D"))
    # Limit the search to estimable models for the available sample size.
    max_estimable = (len(stationary_data) - stationary_data.shape[1] - 1) // (stationary_data.shape[1] + 1)
    lag_selection = model.select_order(maxlags=min(max_lags, max_estimable), trend="c")
    criteria = pd.DataFrame(lag_selection.ics)
    criteria.index.name = "lag"
    lag = int(lag_selection.selected_orders["bic"])
    fitted = model.fit(lag, trend="c")
    if show_plots:
        ax = criteria[["aic", "bic"]].plot(marker="o", figsize=(8, 4))
        ax.set(title="VAR lag selection", xlabel="Lag order", ylabel="Information criterion")
        ax.grid(alpha=0.3)
        plt.tight_layout()
        plt.show()
    return fitted, criteria


def diagnose_var(fitted):
    # VAR(0) is an intercept-only model and has no autoregressive roots.
    stable = fitted.is_stable() if fitted.k_ar > 0 else True
    print(f"VAR({fitted.k_ar}) - stable: {stable}")
    diagnostic_lags = min(max(10, fitted.k_ar + 1), fitted.nobs - 1)
    if diagnostic_lags > fitted.k_ar:
        print(fitted.test_whiteness(nlags=diagnostic_lags, adjusted=True).summary())
    else:
        print("Insufficient observations for the residual whiteness test.")


### Predictions

def difference_var(df, orders):
    transformed = df.copy()
    for variable, d in orders.items():
        for _ in range(d):
            transformed[variable] = transformed[variable].diff()
    return transformed.dropna()


def invert_transformation(train_data, forecasts, orders):
    result = forecasts.copy()
    for variable, d in orders.items():
        # Integrate from the highest difference down to the original level.
        for level in range(d - 1, -1, -1):
            history = train_data[variable].copy()
            for _ in range(level):
                history = history.diff()
            result[variable] = history.iloc[-1] + result[variable].cumsum()
    return result


def predict_var_iter(df, lag, orders, h=30):
    dates = pd.date_range(df.index[-1] + pd.Timedelta(days=1), periods=h, freq="D")
    if lag is None or any(d is None for d in orders.values()):
        print("Stationarity not established; VAR predictions unavailable.")
        return pd.DataFrame(np.nan, index=dates, columns=df.columns)
    stationary = difference_var(df, orders)
    fitted = VAR(stationary.asfreq("D")).fit(lag, trend="c")
    if lag == 0:
        values = np.tile(fitted.intercept, (h, 1))
    else:
        values = fitted.forecast(stationary.to_numpy()[-lag:], steps=h)
    forecasts = pd.DataFrame(values, index=dates, columns=df.columns)
    return invert_transformation(df, forecasts, orders)


def predict_var_online(df_val, lag, orders, h=30, cutoff_date=CUTOFF_DATE):
    dates = pd.date_range(pd.Timestamp(cutoff_date) + pd.Timedelta(days=1), periods=h, freq="D")
    if lag is None or any(d is None for d in orders.values()):
        print("Stationarity not established; VAR predictions unavailable.")
        return pd.DataFrame(np.nan, index=dates, columns=df_val.columns)
    predictions = []
    for date in dates:
        history = df_val.loc[:date - pd.Timedelta(days=1)]
        predictions.append(predict_var_iter(history, lag, orders, h=1))
    return pd.concat(predictions)


## --- SIRD ---


def sird(t, state, beta, alpha, f, population):
    C, R, D = state
    infected = C - R - D
    return [beta * (1 - C / population) * infected,
            f * alpha * infected, (1 - f) * alpha * infected]


def sird_residuals(theta, observed, population, scale):
    times = (observed.index - observed.index[0]).days.to_numpy(dtype=float)
    solution = solve_ivp(
        sird, (0, times[-1]), observed.iloc[0].to_numpy(dtype=float),
        t_eval=times, args=(*theta, population), rtol=1e-8, atol=1e-6,
    )
    if not solution.success or not np.isfinite(solution.y).all():
        return np.full(observed.size, 1e10)
    return ((solution.y.T - observed.to_numpy()) / scale).ravel()


def fit_sird(df, population, window=W, previous_theta=None):
    observed = df[["C", "R", "D"]].tail(window)
    if len(observed) < 2:
        raise ValueError("At least two cumulative observations are required.")
    scale = np.maximum(observed.max().to_numpy(), 1.0)
    starts = [[0.4, 0.1, 0.95], [0.01, 0.01, 0.95]]
    if previous_theta is not None:
        starts.append(previous_theta)
    fits = [
        least_squares(
            sird_residuals, x0=start, args=(observed, population, scale),
            bounds=([0, 0, 0], [np.inf, np.inf, 1]),
        )
        for start in starts
    ]
    valid_fits = [fit for fit in fits if fit.success and np.isfinite(fit.cost)]
    if not valid_fits:
        raise ValueError("No SIRD fit converged for this window.")
    return min(valid_fits, key=lambda fit: fit.cost)

def predict_sird_one_day(df, date, population, window=14, previous_theta=None):
    date = pd.Timestamp(date)
    history = df.loc[:date, ["C", "R", "D"]]
    fit = fit_sird(history, population, window, previous_theta)
    solution = solve_ivp(
        sird, (0, 1), history.iloc[-1].to_numpy(dtype=float), t_eval=[1],
        args=(*fit.x, population), rtol=1e-8, atol=1e-6,
    )
    if not solution.success or not np.isfinite(solution.y).all():
        raise ValueError("SIRD forecast integration failed.")
    cumulative = pd.DataFrame(
        solution.y.T, index=[date + pd.Timedelta(days=1)], columns=history.columns,
    )
    return cumulative, fit.x.copy()

def predict_sird_iter(df, population, window=W, h=H, initial_theta=None):
    history = df[["C", "R", "D"]].copy()
    predictions, records = [], []
    previous_theta = initial_theta
    for _ in range(h):
        date = history.index[-1]
        cumulative, theta = predict_sird_one_day(history, date, population, window, previous_theta)
        predictions.append(cumulative - history.iloc[-1])
        records.append([date, *theta])
        history = pd.concat([history, cumulative])
        previous_theta = theta
    daily = pd.concat(predictions).rename(columns={"C": "New cases", "R": "New recovered", "D": "New deaths"})
    parameters = pd.DataFrame(records, columns=["date", "beta", "alpha", "f"]).set_index("date")
    return daily, parameters


def predict_sird_online(df_val, population, window=W, h=H,
                        cutoff_date=CUTOFF_DATE, initial_theta=None):
    origins = pd.date_range(pd.Timestamp(cutoff_date), periods=h, freq="D")
    predictions, records = [], []
    previous_theta = initial_theta
    for date in origins:
        cumulative, theta = predict_sird_one_day(df_val, date, population, window, previous_theta)
        # Subtract the last OBSERVED cumulative state, not the previous forecast.
        predictions.append(cumulative - df_val.loc[date, ["C", "R", "D"]])
        records.append([date, *theta])
        previous_theta = theta
    daily = pd.concat(predictions).rename(columns={"C": "New cases", "R": "New recovered", "D": "New deaths"})
    parameters = pd.DataFrame(records, columns=["date", "beta", "alpha", "f"]).set_index("date")
    return daily, parameters

## --- ONMF ---

def make_onmf_model(folder, countries, cutoff_date=CUTOFF_DATE):
    from handout.source_code.time_series_ONMF_COVID19 import time_series_tensor

    folder = Path(folder)
    source = [str(folder / name) for name in [
        "time_series_covid19_confirmed_global.csv",
        "time_series_covid19_deaths_global.csv",
        "time_series_covid19_recovered_global.csv",
    ]]
    for path in source:
        dates = pd.to_datetime(pd.read_csv(path, nrows=0).columns[4:], format="%m/%d/%y")
        if dates[-1] != pd.Timestamp(cutoff_date):
            raise ValueError("Training data must end at the training cutoff.")
    return time_series_tensor(
        path=None, source=source, country_list=list(countries),
        n_components=50, patch_size=6, prediction_length=1,
        num_patches_perbatch=100, iterations=20, sub_iterations=2,
        batch_size=50, subsample=False,
        if_onlynewcases=True, if_moving_avg_data=True, if_log_scale=True,
    )


def train_onmf_run(template, seed, output_root, alpha=1, beta=1):
    """Train independently or reload this run's matching pretraining checkpoint."""
    import hashlib
    import json
    from contextlib import chdir, redirect_stdout

    run_folder = Path(output_root).resolve() / f"seed_{seed}"
    run_folder.mkdir(parents=True, exist_ok=True)
    checkpoint = run_folder / "pretraining.npz"
    config = {
        "seed": int(seed), "alpha": alpha, "beta": beta,
        "countries": list(template.country_list),
        "data_hash": hashlib.sha256(template.data.tobytes()).hexdigest(),
        **{name: getattr(template, name) for name in [
            "n_components", "iterations", "sub_iterations", "batch_size",
            "num_patches_perbatch", "patch_size", "prediction_length", "subsample",
            "if_onlynewcases", "if_moving_avg_data", "if_log_scale",
        ]},
    }
    model = copy.deepcopy(template)
    if checkpoint.exists():
        if json.loads((run_folder / "config.json").read_text()) != config:
            raise ValueError("Checkpoint configuration differs; choose another output folder.")
        with np.load(checkpoint) as saved:
            model.W, model.code = saved["W"].copy(), saved["H"].copy()
            A, B, history = saved["A"].copy(), saved["B"].copy(), int(saved["history"])
        return model, A, B, history, run_folder

    np.random.seed(int(seed))
    model.W = None
    model.code = np.zeros((model.n_components, model.num_patches_perbatch))
    # train_dict saves relative to Time_series_dictionary; restore cwd on exit.
    relative_folder = run_folder.relative_to((HANDOUT_DIR / "Time_series_dictionary").resolve())
    with chdir(HANDOUT_DIR), (run_folder / "training.log").open("w") as log, redirect_stdout(log):
        W, A, B, H = model.train_dict(
            mode=3, alpha=alpha, beta=beta, learn_joint_dict=True,
            foldername=str(relative_folder),
        )
    history = int(model.ntf.history)
    np.savez_compressed(checkpoint, W=W, H=H, A=A, B=B, history=history)
    (run_folder / "config.json").write_text(json.dumps(config, indent=2))
    return model, A, B, history, run_folder


def onmf_forecast_frames(forecast, model, cutoff_date):
    # forecast axes: date, country, variable; values are still in the learned space.
    values = np.expm1(forecast) if model.if_log_scale else forecast
    dates = pd.date_range(pd.Timestamp(cutoff_date) + pd.Timedelta(days=1),
                          periods=len(values), freq="D")
    return {
        variable: pd.DataFrame(values[:, :, j], index=dates, columns=model.country_list)
        for j, variable in enumerate(["New cases", "New deaths", "New recovered"])
    }


def predict_onmf_iter(model, h=30, alpha=0, cutoff_date=CUTOFF_DATE):
    predictor = copy.copy(model)
    predictor.W = model.W.copy()
    history = model.data.copy()
    forecasts = []
    for _ in range(h):
        patch = history[:, -(model.patch_size - 1):, :]
        next_day = predictor.predict_joint_single(patch, a1=alpha)
        forecasts.append(next_day[:, 0, :])
        history = np.concatenate([history, next_day], axis=1)
    return onmf_forecast_frames(np.asarray(forecasts), model, cutoff_date)


def predict_onmf_online(model, validation_data, A, B, h=30,
                        cutoff_date=CUTOFF_DATE, alpha=0, alpha_update=1,
                        beta=1, update_history=40, seed=42):
    from handout.source_code.ontf import Online_NTF

    predictor = copy.copy(model)
    predictor.W = model.W.copy()
    A, B = A.copy(), B.copy()
    history = model.data.copy()
    smoothed = np.expm1(history) if model.if_log_scale else history.copy()
    rng = np.random.default_rng(seed)
    dates = pd.date_range(pd.Timestamp(cutoff_date) + pd.Timedelta(days=1), periods=h, freq="D")
    forecasts = []
    k = model.patch_size

    for date in dates:
        # 1. Predict before reading the day's observation.
        patch = history[:, -(k - 1):, :]
        next_day = predictor.predict_joint_single(patch, a1=alpha)
        forecasts.append(next_day[:, 0, :])

        # 2. Reveal observations and reproduce the authors' causal in-place smoothing.
        today = np.column_stack([
            validation_data[variable].loc[date, model.country_list].to_numpy(dtype=float)
            for variable in ["New cases", "New deaths", "New recovered"]
        ])
        today = np.maximum(today, 0)
        if model.if_moving_avg_data:
            previous = np.rint(smoothed[:, -4:, :]).sum(axis=1)
            today = np.trunc((today + previous) / 5)
        smoothed = np.concatenate([smoothed, today[:, None, :]], axis=1)
        transformed = np.log1p(today) if model.if_log_scale else today
        history = np.concatenate([history, transformed[:, None, :]], axis=1)

        # 3. Update on windows from the history now available, using the authors' solver.
        recent = history[:, -model.num_patches_perbatch:, :]
        starts = rng.integers(0, recent.shape[1] - k + 1, size=model.num_patches_perbatch)
        patches = np.stack([recent[:, s:s + k, :] for s in starts], axis=3)
        learner = Online_NTF(
            patches, model.n_components, iterations=model.sub_iterations,
            batch_size=model.batch_size, mode=3, learn_joint_dict=True,
            ini_dict=predictor.W, ini_A=A, ini_B=B, history=update_history,
            alpha=alpha_update, beta=beta, subsample=model.subsample,
        )
        predictor.W, A, B, _ = learner.train_dict_single()
        update_history = learner.history

    return onmf_forecast_frames(np.asarray(forecasts), model, cutoff_date)
