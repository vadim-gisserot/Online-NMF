import copy
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates


from pathlib import Path
from time import perf_counter
from tqdm.auto import tqdm
from sklearn.metrics import root_mean_squared_error

import handout.Positivity.time_series_ONMF_COVID19_positivity as onmf
from handout.Positivity.ontf_positivity import Online_NTF

# fonction qui entraîne un modèle en prenant comme argument la positivité de W et de H. 
# Cette fonction se base sur les séries temporelles contenues dans A_train donc dans notre cas: 
# des séries qui vont jusqu'au 12 avril 2020
# Comme dans le papier, on apprend 50 atomes dans notre dico cf n_components = 50 et les tailles de nos fenêtres 
#d'apprentissage sont de 6 jours. 

def train_model(positive_dict, positive_code, source, countries, W, H):
    np.random.seed(42)
    foldername = f"test_{positive_dict}_{positive_code}"
    Path("Time_series_dictionary", foldername).mkdir(parents=True, exist_ok=True)
    
    model_ONMF = onmf.time_series_tensor(path=None,
                                         source=source,
                                         country_list=countries,
                                         n_components=W.shape[1],
                                         patch_size=6,
                                         num_patches_perbatch=H.shape[1],
                                         iterations=20,
                                         sub_iterations=2,
                                         batch_size=50,
                                         if_onlynewcases=True,
                                         if_moving_avg_data=True,
                                         if_log_scale=True,
                                         positive_dict=positive_dict, # deux nouveaux paramètres qui nous permettent de contrôler la positivité de H et W
                                         positive_code=positive_code)

    # Même historique prétraité que dans test_onmf, jusqu'au 12 avril 2020.
    model_ONMF.data = model_ONMF.data[:, :81, :].copy()
    W0, At0, Bt0, code0 = model_ONMF.train_dict(mode=3,alpha=3,beta=1,learn_joint_dict=True,
                                                foldername=foldername)
    model_ONMF.W = W0
    model_ONMF.code = code0
    history0 = model_ONMF.ntf.history
    return model_ONMF, W0, At0, Bt0, history0 
#renvoie la matrice d'initialisation qui servira dans l'algorithme 1 du papier, 
# les matrices A et B qui nous permettront de mettre à jour l'apprentissage du dictionnaire

def predict_recursive(model, horizons, alpha_prediction=0):
    history = model.data.copy()
    max_horizon = max(horizons)

    for _ in range(max_horizon):
        patch = history[:, -(model.patch_size - 1):, :]
        next_day = model.predict_joint_single(patch, a1=alpha_prediction)
        history = np.concatenate([history, next_day], axis=1)

    forecast = history[:, -max_horizon:, :]

    if model.if_log_scale:
        forecast = np.expm1(forecast)

    return forecast

def predict_online(model_ONMF, W0, At0, Bt0, history0, online_dates, raw_daily):

    np.random.seed(42)
    rng = np.random.default_rng(42)

    alpha_prediction = 0 #3
    alpha_update = 1 #3
    beta_online = 1

    # Initialisation
    fixed_model = copy.copy(model_ONMF)
    online_model = copy.copy(model_ONMF)
    fixed_model.W = W0.copy()
    online_model.W = W0.copy()
    A = At0.copy()
    B = Bt0.copy()
    update_history = history0
    k = model_ONMF.patch_size
    history_online = model_ONMF.data.copy()
    online_forecasts = {"Fixe": [], "Online": []}
    update_times = []
    #smoothed_history = np.expm1(model_ONMF.data)
    smoothed_history = (np.expm1(history_online) if model_ONMF.if_log_scale else history_online.copy())

    for date in tqdm(online_dates, desc="Online prediction"):
        # 1. Prédiction à un pas
        patch = history_online[:, -(k - 1):, :]
        for name, predictor in [("Fixe", fixed_model),("Online", online_model)]:
            prediction = predictor.predict_joint_single(patch, a1=alpha_prediction)
            prediction = prediction[:, 0, :]
            if model_ONMF.if_log_scale:
                prediction = np.expm1(prediction) #transformation inverse du log(x+1) 
            online_forecasts[name].append(prediction)

        # 2. Révéler les observations du jour
        today = np.column_stack([raw_daily[v].loc[date, model_ONMF.country_list].to_numpy()for v in range(model_ONMF.data.shape[2])])
        #today = np.maximum(today, 0)
        #history_online = np.concatenate([history_online, today[:, None, :]], axis=1)
        today = np.maximum(today, 0)

        if model_ONMF.if_moving_avg_data:
            previous = np.rint(smoothed_history[:, -4:, :]).sum(axis=1)
            today = np.trunc((today + previous) / 5)
        smoothed_history = np.concatenate([smoothed_history, today[:, None, :]], axis=1)
        transformed = np.log1p(today) if model_ONMF.if_log_scale else today
        history_online = np.concatenate([history_online, transformed[:, None, :]], axis=1)

        # 3. Actualiser le dictionnaire online
        start = perf_counter()
        #recent = history_online[:, -model_ONMF.num_patches_perbatch:, :]
        recent = history_online[:, -100:, :]
        starts = rng.integers(0, recent.shape[1] - k + 1,size=model_ONMF.num_patches_perbatch)
        patches = np.stack([recent[:, s:s + k, :] for s in starts], axis=3)

        learner = Online_NTF(patches, model_ONMF.n_components,
                             iterations=model_ONMF.sub_iterations,
                             batch_size=model_ONMF.batch_size,
                             mode=3,
                             learn_joint_dict=True,
                             ini_dict=online_model.W,
                             ini_A=A,
                             ini_B=B,
                             history=update_history,
                             alpha=alpha_update,
                             beta=beta_online,
                             subsample=True,
                             positive_dict=model_ONMF.positive_dict,
                             positive_code=model_ONMF.positive_code)

        online_model.W, A, B, _ = learner.train_dict_single()
        update_history = learner.history
        update_times.append(perf_counter() - start)

    for name in online_forecasts:
        online_forecasts[name] = np.asarray(online_forecasts[name])

    print(f"Mise à jour moyenne : {np.mean(update_times):.3f} s/jour")
    print(f"Temps total : {sum(update_times):.2f} s")

    return online_forecasts

################### PLOTS ###########################

def plot_online(results, raw_daily, online_dates, countries, configs):

    variables = ["Confirmed", "Deaths", "Recovered"]
    strategies = ["Fixe", "Online"]

    for country_id, country in enumerate(countries):
        fig, axes = plt.subplots(2, 3, figsize=(18, 8))
        for i, strategy in enumerate(strategies):
            for j, variable in enumerate(variables):

                axes[i, j].plot(online_dates,raw_daily[j].loc[online_dates, country],
                                label="Actual", color="black", linewidth=2)
                for name in configs:
                    axes[i, j].plot(online_dates,results[name][strategy][:, country_id, j],label=name)
                axes[i, j].set_title(f"{strategy} - {variable}")
                axes[i, j].legend()
                axes[i, j].tick_params(axis="x", rotation=45)

        fig.suptitle(country)
        plt.tight_layout()
        plt.show()

def compute_rmse(results, actual, countries, configs):
    rows = []
    for name in configs:
        for strategy in ["Fixe", "Online"]:
            pred = results[name][strategy]
            rmse = np.sqrt(np.mean((pred - actual)**2, axis=0))
            for i, country in enumerate(countries):
                rows.append({"Model": name,
                             "Strategy": strategy,
                             "Country": country,
                             "Confirmed": rmse[i, 0],
                             "Deaths": rmse[i, 1],
                             "Recovered": rmse[i, 2]})

    df_rmse = pd.DataFrame(rows)
    return df_rmse

def plot_recursive(recursive_results, raw_daily, countries, horizons, country, cutoff):

    country_id = countries.index(country)
    cutoff = pd.Timestamp(cutoff)

    forecast_dates = pd.date_range(cutoff + pd.Timedelta(days=1), periods=max(horizons), freq="D")
    variables = ["Cas confirmés", "Décès", "Guérisons"]

    fig, axes = plt.subplots(len(horizons), 3, figsize=(18, 14), squeeze=False)

    for i, h in enumerate(horizons):
        target_dates = forecast_dates[:h]
        plot_dates = pd.DatetimeIndex([cutoff]).append(target_dates)

        for j, variable in enumerate(variables):
            ax = axes[i, j]
            actual = raw_daily[j][country]
            y_true = actual.loc[target_dates]
            observed_plot = actual.loc[:target_dates[-1]]

            ax.plot(observed_plot.index, observed_plot, color="black", label="Observé brut")

            for name, forecast in recursive_results.items():
                y_pred = forecast[country_id, :h, j]
                rmse = root_mean_squared_error(y_true, y_pred)
                ax.plot(plot_dates, np.r_[actual.loc[cutoff], y_pred],
                        "o-", markersize=3, label=f"{name} — RMSE={rmse:,.2f}")

            ax.axvline(cutoff, color="grey", linestyle="--")
            ax.set_title(f"{variable} — {h} jour(s)")
            ax.set_ylabel("Nombre par jour")
            ax.xaxis.set_major_formatter(mdates.DateFormatter("%d/%m"))
            ax.grid(alpha=0.2)
            ax.legend(fontsize=8)

    fig.suptitle(f"{country} — Prévisions récursives selon les contraintes sur W et H")
    fig.autofmt_xdate()
    fig.tight_layout()
    plt.show()