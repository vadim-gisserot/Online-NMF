import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

# la fonction de premier passage va nous donner le premier instant où une prédiction passe sous un seuil.
def premier_passage_sous(series, threshold):
    positions = np.flatnonzero(series <= threshold)
    if positions.size>0:
        premier_pass = positions.min()+1
    else : premier_pass = np.nan
    return premier_pass

def seuil_relatif(history, true, pred, ratios=[0.75, 0.5, 0.25]): #ici on va tester à partir de quand est ce que la série prévue et la série historique passent sous un certain seuil de X% par rapport aux dernières observations à notre disposition.  
    results = []
    pred = pred.loc[true.index, true.columns]

    for country in true.columns:
        for ratio in ratios:
            threshold = ratio * history[country].iloc[-1]
            tau_true = premier_passage_sous(true[country].values, threshold) #on utilise la fonction de premier passage pour déterminer quand est que les vraies valeurs passent sous les X%
            tau_pred = premier_passage_sous(pred[country].values, threshold) #on fait de même pour la série prédite.
            real = np.isfinite(tau_true)
            predicted = np.isfinite(tau_pred)
            delta= abs(tau_pred - tau_true) if real and predicted else np.nan # pour ne pas avoir de problème si les séries ne passent pas en dessous du seuil de X%. 
            real = np.isfinite(tau_true)
            predicted = np.isfinite(tau_pred)
            results.append({"Country": country,
                            "Ratio": ratio,
                            "Écart prédit v.s. réel": delta})

    df = pd.DataFrame(results)
    return df.groupby("Ratio").agg(MAE=("Écart prédit v.s. réel", "mean"))

################### PLOTS ###########################

def compare_seuils(model, raw_daily, forecast, online_forecasts,
                   forecast_dates, online_dates, cutoff, h=30):

    target_dates = forecast_dates[:h]
    assert target_dates.equals(online_dates[:h]), "Les dates de prévision diffèrent."

    pays = model.country_list
    history = raw_daily[0].loc[:cutoff, pays]
    true = raw_daily[0].loc[target_dates, pays]

    pred_recursive = pd.DataFrame(forecast[:, :h, 0].T,
                                  index=target_dates, columns=pays)

    pred_online = pd.DataFrame(online_forecasts["Online"][:h, :, 0],
                               index=target_dates, columns=pays)

    return pd.concat({
        "Récursif": seuil_relatif(history, true, pred_recursive),
        "Online": seuil_relatif(history, true, pred_online)
    }, names=["Méthode"])

def plot_passage_onmf(history, true, pred_recursive, pred_online, country, ratios):

    last_observed = history[country].iloc[-1]

    fig, ax = plt.subplots(figsize=(12, 4))

    for label, values, color in [("Observé", true[country], "black"),
                                 ("ONMF récursif", pred_recursive[country], "tab:blue"),
                                 ("ONMF online", pred_online[country], "tab:orange")]:
        ax.plot(values.index, values, color=color, label=label)

        for ratio in ratios:
            tau = premier_passage_sous(values.to_numpy(), ratio * last_observed)
            if np.isfinite(tau):
                pos = int(tau) - 1
                ax.scatter(values.index[pos], values.iloc[pos], color=color, zorder=3)

    for ratio in ratios:
        threshold = ratio * last_observed
        ax.axhline(threshold, color="grey", linestyle="--", alpha=0.6)
        ax.annotate(f"{ratio:.0%}", (true.index[-1], threshold),
                    xytext=(5, 0), textcoords="offset points", va="center")

    ax.set_title(f"{country} — Premiers passages sous les seuils")
    ax.set_ylabel("Cas confirmés par jour")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%d/%m"))
    ax.legend()
    ax.grid(alpha=0.2)
    fig.autofmt_xdate()
    fig.tight_layout()
    plt.show()

def plot_passage_baselines(true, models, country, threshold):

    dates = true.index

    fig, axes = plt.subplots(2, 2, figsize=(14, 8), sharex=True)

    for ax, (name, (fixed, online)) in zip(axes.flat, models.items()):
        for label, frame, color in [
            ("Observed", true, "black"),
            ("Iterative", fixed, "tab:blue"),
            ("Online", online, "tab:orange"),
        ]:
            y = frame.loc[dates, country]
            tau = premier_passage_sous(y.to_numpy(), threshold)
            passage = f"day {int(tau)}" if np.isfinite(tau) else "no crossing"

            ax.plot(dates, y, color=color, label=f"{label} — {passage}")

            if np.isfinite(tau):
                ax.axvline(dates[int(tau) - 1], color=color, linestyle=":")

        ax.axhline(threshold, color="grey", linestyle="--",
                   label=f"Threshold = {threshold:g}")
        ax.set_title(name)
        ax.legend()

    for ax in axes.flat[len(models):]:
        ax.set_visible(False)

    fig.suptitle(f"{country} — First passage below the threshold of confirmed cases")
    fig.autofmt_xdate()
    fig.tight_layout()
    plt.show()