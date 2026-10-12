"""
Protocolo de evaluación compartido (Días 3-6). Hackathon ISAC 2026, Stuff+.

Todos los modelos se evalúan con estas funciones para que las cifras sean comparables.
Ver reports/eval_protocol.md.

Uso típico:
    from eval_utils import load_eval_frame, predict_by_split, rv_metrics, cls_metrics
    ev = load_eval_frame()
    for split, test in predict_by_split(ev, fit_fn).items():
        print(split, rv_metrics(test))
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed"

CLASSES = ["ball", "called_strike", "whiff", "foul", "hbp", "in_play_out", "single", "xbh", "hr"]
COUNTS = [f"{b}-{s}" for b in range(4) for s in range(3)]
MIN_N_GROUP = 50      # mínimo de pitches por pitcher x tipo
MIN_N_STAB = 200      # mínimo de pitches por pitcher en t y en t+1
N_FOLDS = 5
SPLITS = ["season", "pitcher", "park"]


def load_eval_frame(columns=None):
    """Targets + particiones, solo pitches con run_value (outcome válido)."""
    t = pd.read_parquet(DATA / "stuff_targets.parquet")
    s = pd.read_parquet(DATA / "splits.parquet")
    ev = t.merge(s, on="PitchUID", how="left", validate="1:1")
    ev = ev[ev["run_value"].notna()].reset_index(drop=True)
    for c in ["count", "AutoPitchType", "outcome_class", "altitude_category"]:
        ev[c] = ev[c].astype(str)
    return ev if columns is None else ev[columns]


def split_masks(ev, split):
    """Lista de (train_mask, test_mask). 'pitcher' devuelve 5 pares (uno por fold)."""
    if split == "season":
        return [(ev["season_split"].eq("train"), ev["season_split"].eq("test"))]
    if split == "park":
        return [(ev["park_split"].eq("train"), ev["park_split"].eq("test"))]
    if split == "pitcher":
        # pitcher_fold es Int8 con nulos: los NA se vuelven False (igual que al indexar con pandas)
        f = ev["pitcher_fold"]
        return [((f.notna() & f.ne(k)).fillna(False).astype(bool), f.eq(k).fillna(False).astype(bool))
                for k in range(N_FOLDS)]
    raise ValueError(split)


def predict_by_split(ev, fit_fn, splits=SPLITS):
    """fit_fn(train_df) -> predict(test_df) -> array/DataFrame. Devuelve {split: test_df con 'xrv' o probs}.
    En 'pitcher' las predicciones son fuera de fold y se concatenan (cada pitch aparece una vez)."""
    out = {}
    for sp in splits:
        partes = []
        for tr, te in split_masks(ev, sp):
            pred = fit_fn(ev[tr])(ev[te])
            test = ev[te].copy()
            if isinstance(pred, pd.DataFrame):
                test[list(pred.columns)] = pred.to_numpy()
            else:
                test["xrv"] = np.asarray(pred)
            partes.append(test)
        out[sp] = pd.concat(partes)
    return out


def weighted_corr(x, y, w):
    x, y, w = (np.asarray(a, float) for a in (x, y, w))
    mx, my = np.average(x, weights=w), np.average(y, weights=w)
    cov = np.average((x - mx) * (y - my), weights=w)
    sx = np.sqrt(np.average((x - mx) ** 2, weights=w))
    sy = np.sqrt(np.average((y - my) ** 2, weights=w))
    return float(cov / (sx * sy)) if sx > 0 and sy > 0 else float("nan")


def group_table(test, pred_col="xrv"):
    g = test.dropna(subset=["pitcher_anon_id"]).groupby(["pitcher_anon_id", "AutoPitchType"]).agg(
        n=("run_value", "size"), obs=("run_value", "mean"), var=("run_value", "var"), xrv=(pred_col, "mean"))
    return g[g["n"] >= MIN_N_GROUP]


def rv_metrics(test, pred_col="xrv", rmse_null_group=None):
    """Métricas de run value. rmse_null_group: RMSE pitcher x tipo del baseline nulo en el MISMO split,
    para calcular el % de varianza explicable capturada."""
    e = test["run_value"] - test[pred_col]
    g = group_table(test, pred_col)
    rmse_g = float(np.sqrt(((g["obs"] - g["xrv"]) ** 2).mean()))
    piso = float(np.sqrt((g["var"] / g["n"]).mean()))
    m = {"pitches_test": int(len(test)),
         "rmse_pitch": float(np.sqrt((e ** 2).mean())),
         "grupos_n50": int(len(g)),
         "rmse_pitcher_tipo": rmse_g,
         "corr_ponderada_pitcher_tipo": weighted_corr(g["xrv"], g["obs"], g["n"]),
         "piso_ruido": piso}
    if rmse_null_group is not None:
        den = rmse_null_group ** 2 - piso ** 2
        m["pct_varianza_explicable"] = float((rmse_null_group ** 2 - rmse_g ** 2) / den * 100) if den > 0 else np.nan
    return m


def cls_metrics(test, prob_cols=None):
    """Log loss multiclase y Brier por clase. test debe traer outcome_class y columnas p_<clase>."""
    prob_cols = prob_cols or [f"p_{c}" for c in CLASSES]
    P = np.clip(test[prob_cols].to_numpy(float), 1e-15, 1)
    P = P / P.sum(axis=1, keepdims=True)
    Y = (test["outcome_class"].to_numpy()[:, None] == np.array(CLASSES)[None, :]).astype(float)
    m = {"pitches_test": int(len(test)),
         "log_loss": float(-np.mean(np.log((P * Y).sum(axis=1)))),
         "brier_multiclase": float(np.mean(((P - Y) ** 2).sum(axis=1)))}
    for k, c in enumerate(CLASSES):
        m[f"brier_{c}"] = float(np.mean((P[:, k] - Y[:, k]) ** 2))
    return m


def calibration_table(test, n_bins=10):
    """Curva de calibración por clase: probabilidad media predicha vs frecuencia observada por decil."""
    filas = []
    for c in CLASSES:
        p = test[f"p_{c}"].to_numpy(float)
        y = test["outcome_class"].eq(c).to_numpy(float)
        bins = pd.qcut(p, n_bins, labels=False, duplicates="drop")
        t = pd.DataFrame({"bin": bins, "p": p, "y": y}).groupby("bin").agg(p_media=("p", "mean"),
                                                                           obs=("y", "mean"), n=("y", "size"))
        filas.append(t.assign(clase=c).reset_index())
    return pd.concat(filas, ignore_index=True)


def stability(ev, value_col, target_col="run_value"):
    """¿Predice value_col promedio del pitcher en t su target_col promedio en t+1?
    Pitchers con >= MIN_N_STAB pitches en ambos años. Devuelve corr de Pearson y ponderada (por min n)."""
    g = ev.dropna(subset=["pitcher_anon_id"]).groupby(["pitcher_anon_id", "year"]).agg(
        n=(target_col, "size"), x=(value_col, "mean"), y=(target_col, "mean"))
    g = g[g["n"] >= MIN_N_STAB].reset_index()
    filas = []
    for y0 in sorted(g["year"].unique()):
        a = g[g.year == y0].set_index("pitcher_anon_id")
        b = g[g.year == y0 + 1].set_index("pitcher_anon_id")
        m = a.join(b, lsuffix="_t", rsuffix="_t1", how="inner")
        if len(m):
            filas.append(m.assign(par=f"{y0}->{y0 + 1}"))
    m = pd.concat(filas)
    res = {"pares": int(len(m)),
           "corr": float(np.corrcoef(m["x_t"], m["y_t1"])[0, 1]),
           "corr_ponderada": weighted_corr(m["x_t"], m["y_t1"], np.minimum(m["n_t"], m["n_t1"]))}
    for par, mm in m.groupby("par"):
        res[f"corr_{par}"] = float(np.corrcoef(mm["x_t"], mm["y_t1"])[0, 1])
        res[f"pares_{par}"] = int(len(mm))
    return res
