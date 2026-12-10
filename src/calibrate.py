"""
Интервалы прогноза для гибрида по остаткам валидации (split conformal) и их проверка на test и fresh.

У гибрида (линейное смешивание) нет собственных квантилей. Интервал строится из распределения
остатков на валидации в лог-шкале e = log((y + EPS) / (ŷ + EPS)) отдельно для каждой группы горизонтов
и для каждой трети станций по масштабу:  [ (ŷ + EPS)·exp(q_lo) − EPS ;  (ŷ + EPS)·exp(q_hi) − EPS ].
Квантили берутся только по валидации, поэтому на test и fresh это честная проверка покрытия.

  python src/calibrate.py --model hyb_blend --splits test fresh

Результаты: results/calib_<model>.csv (квантили остатков), results/calib_<model>_coverage.csv (покрытие).
"""

import argparse

import numpy as np
import pandas as pd

from baselines import EPS
from forecasting import H, PREDS, RESULTS, Data, load_preds

GROUPS = {"h1": (1, 1), "h2-3": (2, 3), "h4-6": (4, 6), "h7-12": (7, 12), "h13-24": (13, 24)}
LEVELS = (0.8, 0.9)


def scale_terciles(data: Data) -> np.ndarray:
    """0/1/2 — треть станции по среднему потоку за train (малые, средние, крупные)."""
    a, b = data.split_bounds("train")
    m = np.nanmean(np.where(data.open[a:b + 1], data.y[a:b + 1], np.nan), axis=0)
    return np.digitize(m, np.nanquantile(m, [1 / 3, 2 / 3]))


def residuals(data: Data, model: str, split: str):
    p = load_preds(PREDS / f"{model}__{split}.npz", data)
    idx = data.target_index(p["origins"])
    y, ok = data.y[idx], data.open[idx]
    e = np.log((y + EPS) / (np.clip(p["yhat"], 0, None) + EPS))
    return p["yhat"], y, ok, e


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="hyb_blend")
    ap.add_argument("--splits", nargs="+", default=["test", "fresh"])
    a = ap.parse_args()
    data = Data()
    terc = scale_terciles(data)

    _, _, ok, e = residuals(data, a.model, "val")
    rows = []
    for g, (h0, h1) in GROUPS.items():
        for b in range(3):
            v = e[:, h0 - 1:h1, :][:, :, terc == b][ok[:, h0 - 1:h1, :][:, :, terc == b]]
            r = {"group": g, "scale": b, "n": len(v)}
            for lv in LEVELS:
                r[f"lo{int(lv * 100)}"], r[f"hi{int(lv * 100)}"] = np.quantile(v, [(1 - lv) / 2, (1 + lv) / 2])
            rows.append(r)
    q = pd.DataFrame(rows)
    q.to_csv(RESULTS / f"calib_{a.model}.csv", index=False)
    print(q.round(3).to_string(index=False))

    hgroup = np.empty(H, object)
    for g, (h0, h1) in GROUPS.items():
        hgroup[h0 - 1:h1] = g
    out = []
    for split in a.splits:
        yhat, y, ok, _ = residuals(data, a.model, split)
        base = np.clip(yhat, 0, None) + EPS
        for lv in LEVELS:
            k = int(lv * 100)
            flo = np.zeros((H, len(terc)))
            fhi = np.zeros((H, len(terc)))
            for _, r in q.iterrows():
                cell = np.ix_(hgroup == r["group"], terc == r["scale"])
                flo[cell] = np.exp(r[f"lo{k}"])
                fhi[cell] = np.exp(r[f"hi{k}"])
            lo = np.clip(base * flo[None] - EPS, 0, None)
            hi = np.clip(base * fhi[None] - EPS, 0, None)
            inside = (y >= lo) & (y <= hi)
            for g in ["всё"] + list(GROUPS):
                hm = np.ones(H, bool) if g == "всё" else hgroup == g
                m = ok[:, hm, :]
                out.append({"split": split, "level": lv, "group": g,
                            "coverage": inside[:, hm, :][m].mean(),
                            "width_rel": (hi - lo)[:, hm, :][m].sum() / y[:, hm, :][m].sum()})
    cov = pd.DataFrame(out)
    cov.to_csv(RESULTS / f"calib_{a.model}_coverage.csv", index=False)
    print("\nПокрытие интервалов (доля фактов внутри) и ширина (Σ ширины / Σ факта):")
    print(cov.pivot_table(index=["split", "group"], columns="level", values=["coverage", "width_rel"]).round(3).to_string())


if __name__ == "__main__":
    main()
