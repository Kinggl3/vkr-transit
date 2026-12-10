"""
Разложение прогноза LightGBM по признакам (SHAP; в LightGBM встроен: predict(..., pred_contrib=True)).

Вклад признака измеряется в единицах цели — логарифма отклонения от нормы станции, поэтому exp(вклад) − 1
читается как «на сколько процентов признак сдвигает прогноз относительно нормы».

  python src/explain.py --model lgbm_final_trainval --split test

Результаты: results/shap_<split>_features.csv (средний |вклад| по признакам),
            results/shap_<split>_groups.csv (по группам признаков),
            results/shap_<split>_effects.csv (средний вклад в особых условиях: праздник, осадки, матч, снег).
"""

import argparse

import lightgbm as lgb
import numpy as np
import pandas as pd

from features import CAL_COLS, STATIC_COLS, FeatureBuilder
from forecasting import RESULTS, Data

GROUPS = [
    ("недавняя история станции", lambda c: c in ("r1", "r3", "r24", "r168", "r_same_hour_yday", "r_same_hour_lweek")),
    ("уровень города", lambda c: c.startswith("city_")),
    ("праздники и особые дни", lambda c: c in ("is_holiday", "is_day_before_holiday", "is_day_after_holiday",
                                              "xmas_week", "holiday_shopping_weekend", "is_city_event")),
    ("час, день недели, сезон", lambda c: c in ("hour", "dow", "doy_sin", "doy_cos", "is_dst_double_hour")),
    ("режимы и школьные дни", lambda c: c in ("is_school_day", "regime_student_omny", "cp_active")),
    ("горизонт", lambda c: c == "horizon"),
    ("события у станции", lambda c: c.startswith("ev_")),
    ("прогноз погоды", lambda c: c.startswith("w_")),
    ("закрытия", lambda c: c.startswith("closed_")),
    ("норма и характеристики станции", lambda c: c in ("log_norm", "norm_missing") or c in STATIC_COLS),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="lgbm_final_trainval", help="файл results/models/<model>.txt")
    ap.add_argument("--split", default="test")
    ap.add_argument("--rows", type=int, default=200_000)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    data = Data()
    fb = FeatureBuilder(data)
    booster = lgb.Booster(model_file=str(RESULTS / "models" / f"{a.model}.txt"))
    rng = np.random.default_rng(a.seed)

    origins = data.origins(a.split, 7)
    parts = []
    for i in range(0, len(origins), 40):
        X, _, _, norm_t, _ = fb.build(origins[i:i + 40], with_target=False)
        o = np.repeat(origins[i:i + 40], len(X) // len(origins[i:i + 40]))
        keep = ~np.isnan(norm_t) & data.open[o + X["horizon"].to_numpy().astype(int) - 1,
                                             np.tile(np.arange(len(data.stations)), len(X) // len(data.stations))]
        Xk = X[keep]
        per_chunk = 2 * a.rows * 40 // max(len(origins), 1)              # с запасом, потом общий отбор
        parts.append(Xk.iloc[rng.choice(len(Xk), min(per_chunk, len(Xk)), replace=False)])
    X = pd.concat(parts, ignore_index=True)
    X = X.iloc[rng.choice(len(X), min(a.rows, len(X)), replace=False)].reset_index(drop=True)
    X = X[booster.feature_name()]
    C = booster.predict(X, pred_contrib=True, num_threads=0)[:, :-1]
    print(f"{a.split}: строк {len(X):,}, признаков {X.shape[1]}", flush=True)

    imp = pd.DataFrame({"feature": X.columns, "mean_abs": np.abs(C).mean(0)}).sort_values("mean_abs", ascending=False)
    imp["share"] = imp["mean_abs"] / imp["mean_abs"].sum()
    imp.to_csv(RESULTS / f"shap_{a.split}_features.csv", index=False)

    grp = []
    for name, rule in GROUPS:
        cols = [j for j, c in enumerate(X.columns) if rule(c)]
        if cols:
            grp.append({"group": name, "mean_abs": np.abs(C[:, cols].sum(1)).mean()})
    grp = pd.DataFrame(grp)
    grp["share"] = grp["mean_abs"] / grp["mean_abs"].sum()
    grp.sort_values("mean_abs", ascending=False).to_csv(RESULTS / f"shap_{a.split}_groups.csv", index=False)

    col = {c: j for j, c in enumerate(X.columns)}
    ev = [col[c] for c in X.columns if c.startswith("ev_")]
    wcols = [col[c] for c in X.columns if c.startswith("w_")]
    cases = {
        "праздник: вклад is_holiday": (X["is_holiday"] > 0, [col["is_holiday"]]),
        "осадки ≥ 2 мм/ч: вклад погоды": (X["w_precipitation"] >= 2, wcols),
        "осадки 0,5–2 мм/ч: вклад погоды": ((X["w_precipitation"] >= 0.5) & (X["w_precipitation"] < 2), wcols),
        "снег > 0,5 см/ч: вклад погоды": (X["w_snowfall"] > 0.5, wcols),
        "матч у станции: вклад событий": (X["ev_active"] > 0, ev),
        "без осадков: вклад погоды": (X["w_precipitation"] == 0, wcols),
    }
    eff = []
    for name, (m, cols) in cases.items():
        m = m.to_numpy()
        if m.sum():
            v = C[m][:, cols].sum(1)
            eff.append({"case": name, "rows": int(m.sum()), "mean_log": v.mean(), "effect_pct": 100 * (np.exp(v.mean()) - 1)})
    eff = pd.DataFrame(eff)
    eff.to_csv(RESULTS / f"shap_{a.split}_effects.csv", index=False)
    pd.set_option("display.width", 200)
    print(imp.head(15).round(4).to_string(index=False))
    print("\n" + grp.round(4).to_string(index=False))
    print("\n" + eff.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
