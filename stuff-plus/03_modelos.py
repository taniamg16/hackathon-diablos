# Entrena las tres capas (Stuff+, Location+, Pitching+) y sus sub-modelos con
# LightGBM. Valida por pitcher, por temporada y por parque, y deja los modelos
# finales en models/ junto con la escala para convertir xRV a puntos "+".
import json
import time
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.model_selection import GroupKFold, GroupShuffleSplit
from sklearn.metrics import roc_auc_score, log_loss
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from config import (OUT, FIGS, MODELS, SEED, STUFF_FEATS, LOC_FEATS, PITCHING_FEATS, CATEGORICAS,
                    LGB_REG, LGB_CLF, MAX_ROUNDS, EARLY_STOP)
from utils import guardar_modelo

t0 = time.time()
df = pd.read_parquet(OUT / "pitches_features.parquet")
id_original = df["pitcher_anon_id"].copy()   # para el mapa pitcher -> fold que usa 04_scores.py
df["pitcher_anon_id"] = df["pitcher_anon_id"].astype("category").cat.codes   # grupos para los folds
FOLDS = MODELS / "folds"
FOLDS.mkdir(exist_ok=True)

CAPAS = {"stuff": STUFF_FEATS, "location": LOC_FEATS, "pitching": PITCHING_FEATS}
# target -> (columna, filas donde aplica, regresion o clasificacion)
TARGETS = {
    "xrv": ("rv", np.ones(len(df), bool), "reg"),
    "whiff": ("whiff", df["swing"].eq(1).values, "clf"),
    "called_strike": ("called_strike", df["swing"].eq(0).values, "clf"),
    "chase": ("chase", df["in_zone"].eq(0).values, "clf"),
    # solo bolas en juego con tipo de batazo conocido y sin toques (6.5k bip no traen hit_type)
    "groundball": ("groundball", (df["bip"].eq(1) & df["hit_type"].notna() & df["hit_type"].ne("Bunt")).values, "clf"),
    "hard_hit": ("hard_hit", (df["bip"].eq(1) & df["ExitSpeed"].notna()).values, "clf"),
    "pa_out": ("pa_out", df["pa_out"].notna().values, "clf"),
}
# Stuff puro no ve la zona, asi que called strike y chase solo tienen sentido con ubicacion.
PLAN = {
    "stuff": ["xrv", "whiff", "groundball", "hard_hit"],
    "location": ["xrv", "called_strike", "chase"],
    "pitching": ["xrv", "whiff", "called_strike", "chase", "groundball", "hard_hit", "pa_out"],
}


def entrenar(d_tr, d_va, feats, col, tipo, rounds=None):
    cats = [c for c in CATEGORICAS if c in feats]
    params = LGB_REG if tipo == "reg" else LGB_CLF
    dtr = lgb.Dataset(d_tr[feats], d_tr[col], categorical_feature=cats, free_raw_data=False)
    if rounds:   # modelo final, ya sabemos cuantos arboles
        return lgb.train(params, dtr, num_boost_round=rounds)
    dva = lgb.Dataset(d_va[feats], d_va[col], reference=dtr, categorical_feature=cats)
    return lgb.train(params, dtr, num_boost_round=MAX_ROUNDS, valid_sets=[dva],
                     callbacks=[lgb.early_stopping(EARLY_STOP, verbose=False)])


def partir_validacion(d):
    # aparta 10% de los pitchers del train para el early stopping
    a, b = next(GroupShuffleSplit(1, test_size=0.1, random_state=SEED).split(d, groups=d["pitcher_anon_id"]))
    return d.iloc[a], d.iloc[b]


def metricas(y, pred, tipo, nulo=None):
    if tipo == "reg":
        rmse = np.sqrt(np.mean((y - pred) ** 2))
        rmse0 = np.sqrt(np.mean((y - nulo) ** 2))
        return {"rmse": rmse, "rmse_nulo": rmse0, "mejora_rmse_pct": 100 * (1 - rmse / rmse0),
                "r2_vs_nulo": 1 - np.sum((y - pred) ** 2) / np.sum((y - nulo) ** 2),
                "sesgo_rv100": 100 * np.mean(y - pred)}
    return {"auc": roc_auc_score(y, pred), "logloss": log_loss(y, pred),
            "tasa_base": y.mean(), "prob_media": pred.mean()}


def nulo_por_conteo(d_tr, d_te):
    # baseline del reto: xRV promedio por conteo, estimado en el train
    return d_te["conteo"].map(d_tr.groupby("conteo")["rv"].mean()).fillna(0).values


resultados, oof_cols, mapa_folds = [], {}, []

# ---- 1. Holdout por pitcher (OOF con 5 folds) -------------------------------
# Los modelos de cada fold se guardan en models/folds/ junto con el fold en que quedo apartado
# cada pitcher: 04_scores.py califica a cada pitcher con el modelo que nunca lo vio, para que
# los rankings y tablas publicados sean fuera de muestra (no el modelo final sobre sus propios datos).
for capa, feats in CAPAS.items():
    for tgt in PLAN[capa]:
        col, mask, tipo = TARGETS[tgt]
        d = df[mask]
        oof, iters = np.full(len(d), np.nan), []
        for k, (tr, te) in enumerate(GroupKFold(5).split(d, groups=d["pitcher_anon_id"])):
            d_tr, d_va = partir_validacion(d.iloc[tr])
            m = entrenar(d_tr, d_va, feats, col, tipo)
            oof[te] = m.predict(d.iloc[te][feats])
            iters.append(m.best_iteration)
            guardar_modelo(m, FOLDS / f"{capa}_{tgt}_f{k}.txt")
            mapa_folds.append(pd.DataFrame({"capa": capa, "target": tgt, "fold": k,
                                            "pitcher_anon_id": id_original.loc[d.index[te]].unique()}))
        nulo = nulo_por_conteo(d, d) if tipo == "reg" else None   # media por conteo es ~0 por construccion
        r = metricas(d[col].values, oof, tipo, nulo)
        r.update(capa=capa, target=tgt, esquema="pitcher_holdout", n=len(d), arboles=int(np.mean(iters)))
        resultados.append(r)
        oof_cols[f"{capa}_{tgt}"] = pd.Series(oof, index=d.index)
        print(f"[{time.time()-t0:5.0f}s] {capa:9s} {tgt:14s} pitcher holdout  " +
              " ".join(f"{k}={v:.4f}" for k, v in r.items() if isinstance(v, float)))

oof_df = df[["PitchUID", "year", "pitcher_anon_id", "alt", "AutoPitchType", "conteo", "rv", "rv_real"]].copy()
for k, s in oof_cols.items():
    oof_df[k] = s
oof_df.to_parquet(OUT / "oof_predicciones.parquet", index=False)
pd.concat(mapa_folds, ignore_index=True).to_parquet(FOLDS / "pitcher_fold.parquet", index=False)

# predicciones de xRV en los holdouts de temporada y parque, para evaluarlas con el
# protocolo comun del equipo (src/eval_utils.py) en 06_evaluacion.py
pred_holdout = []

# ---- 2. Holdout por temporada: 2024-25 entrena, 2026 prueba -----------------
for capa, feats in CAPAS.items():
    for tgt in ["xrv", "whiff"] if capa != "location" else ["xrv"]:
        col, mask, tipo = TARGETS[tgt]
        d = df[mask]
        d_tr, d_va = partir_validacion(d[d["year"] <= 2025])
        d_te = d[d["year"] == 2026]
        m = entrenar(d_tr, d_va, feats, col, tipo)
        nulo = nulo_por_conteo(pd.concat([d_tr, d_va]), d_te) if tipo == "reg" else None
        pred = m.predict(d_te[feats])
        if tgt == "xrv":
            pred_holdout.append(pd.DataFrame({"PitchUID": d_te["PitchUID"].values, "capa": capa,
                                              "esquema": "season", "xrv": pred, "nulo": nulo}))
        r = metricas(d_te[col].values, pred, tipo, nulo)
        r.update(capa=capa, target=tgt, esquema="season_holdout_2026", n=len(d_te), arboles=m.best_iteration)
        resultados.append(r)
        print(f"[{time.time()-t0:5.0f}s] {capa:9s} {tgt:14s} season 2026      " +
              " ".join(f"{k}={v:.4f}" for k, v in r.items() if isinstance(v, float)))

# ---- 3. Holdout por parque -------------------------------------------------
# Entrenamos sin la variable de altitud en dos parques y probamos en el tercero.
# El sesgo en el parque nuevo dice cuanto se equivoca un modelo "de nivel del mar" en CDMX.
for capa in ["stuff", "pitching"]:
    feats = [f for f in CAPAS[capa] if f != "alt"]
    for tgt in ["xrv", "whiff", "hard_hit"]:
        col, mask, tipo = TARGETS[tgt]
        d = df[mask]
        for fuera, nombre in [(2, "park_holdout_extrema"), (0, "park_holdout_mar")]:
            d_tr, d_va = partir_validacion(d[d["alt"] != fuera])
            d_te = d[d["alt"] == fuera]
            m = entrenar(d_tr, d_va, feats, col, tipo)
            pred = m.predict(d_te[feats])
            nulo = nulo_por_conteo(pd.concat([d_tr, d_va]), d_te) if tipo == "reg" else None
            if tgt == "xrv":
                pred_holdout.append(pd.DataFrame({"PitchUID": d_te["PitchUID"].values, "capa": capa,
                                                  "esquema": nombre, "xrv": pred, "nulo": nulo}))
            r = metricas(d_te[col].values, pred, tipo, nulo)
            if tipo == "clf":
                r["sesgo_pp"] = 100 * (d_te[col].mean() - pred.mean())
            r.update(capa=capa, target=tgt, esquema=nombre, n=len(d_te), arboles=m.best_iteration)
            resultados.append(r)
            print(f"[{time.time()-t0:5.0f}s] {capa:9s} {tgt:14s} {nombre:20s} " +
                  " ".join(f"{k}={v:.4f}" for k, v in r.items() if isinstance(v, float)))

pd.concat(pred_holdout, ignore_index=True).to_parquet(OUT / "pred_holdouts.parquet", index=False)
res = pd.DataFrame(resultados)
res = res[["capa", "target", "esquema", "n", "arboles"] + [c for c in res.columns if c not in ("capa", "target", "esquema", "n", "arboles")]]
res.to_csv(OUT / "metricas_validacion.csv", index=False)

# ---- 4. Calibracion por deciles de la prediccion OOF ------------------------
cal = []
for capa in CAPAS:
    s = oof_df[f"{capa}_xrv"]
    dec = pd.qcut(s, 10, labels=False)
    g = oof_df.groupby(dec).agg(pred=(f"{capa}_xrv", "mean"), obs=("rv", "mean"), n=("rv", "size"))
    g["capa"] = capa
    cal.append(g.reset_index(names="decil"))
cal = pd.concat(cal)
cal.to_csv(OUT / "calibracion_deciles.csv", index=False)

fig, axes = plt.subplots(1, 3, figsize=(11, 3.6), sharey=True)
for ax, capa in zip(axes, CAPAS):
    g = cal[cal.capa == capa]
    ax.plot(g["pred"] * 100, g["obs"] * 100, "o-", color="#2b5d8a")
    lim = [g[["pred", "obs"]].min().min() * 100, g[["pred", "obs"]].max().max() * 100]
    ax.plot(lim, lim, "--", c="gray", lw=1)
    ax.set_title(f"{capa}: xRV por decil (holdout pitcher)")
    ax.set_xlabel("xRV predicho (/100 pitches)")
axes[0].set_ylabel("RV observado (/100 pitches)")
fig.tight_layout(); fig.savefig(FIGS / "calibracion_deciles.png"); plt.close(fig)

# calibracion de los clasificadores (reliability por decil)
rel = []
for capa in CAPAS:
    for tgt in PLAN[capa]:
        if tgt == "xrv":
            continue
        col, mask, _ = TARGETS[tgt]
        s = oof_df.loc[mask, f"{capa}_{tgt}"]
        y = df.loc[mask, col]
        g = pd.DataFrame({"p": s, "y": y}).groupby(pd.qcut(s, 10, labels=False, duplicates="drop")).agg(prob=("p", "mean"), obs=("y", "mean"), n=("y", "size"))
        g["capa"], g["target"] = capa, tgt
        rel.append(g.reset_index(names="decil"))
pd.concat(rel).to_csv(OUT / "calibracion_clasificadores.csv", index=False)

# ---- 5. Modelos finales con todos los datos ---------------------------------
arboles = res[res.esquema == "pitcher_holdout"].set_index(["capa", "target"])["arboles"]
escala = {}
for capa, feats in CAPAS.items():
    for tgt in PLAN[capa]:
        col, mask, tipo = TARGETS[tgt]
        d = df[mask]
        m = entrenar(d, None, feats, col, tipo, rounds=int(arboles[(capa, tgt)] * 1.1))
        guardar_modelo(m, MODELS / f"{capa}_{tgt}.txt")
        if tgt == "xrv":
            # media y sd de xRV por temporada y por parque: 100 = promedio de la liga en ese parque
            # y esa temporada, como pide el reto ("ajustado por temporada y estadio"). Asi Stuff+
            # compara pitchers sin premiar ni castigar donde lanzaron; el efecto de la altitud se
            # reporta aparte, en carreras por 100 pitches (04_scores.py).
            p = pd.Series(m.predict(d[feats]), index=d.index)
            ms = lambda s: {"mu": float(s.mean()), "sigma": float(s.std())}
            escala[capa] = {str(y): ms(p[d.year == y]) for y in sorted(d.year.unique())}
            escala[capa]["todas"] = ms(p)
            for a in sorted(d.alt.unique()):
                escala[capa][f"todas|{a}"] = ms(p[d.alt == a])
                for y in sorted(d.year.unique()):
                    escala[capa][f"{y}|{a}"] = ms(p[(d.year == y) & (d.alt == a)])
with open(MODELS / "escala.json", "w") as f:
    json.dump({"escala": escala, "features": CAPAS, "categoricas": CATEGORICAS}, f, indent=2)

print(f"\nlisto en {time.time()-t0:.0f}s. Resumen:")
print(res[res.target == "xrv"][["capa", "esquema", "n", "rmse", "rmse_nulo", "mejora_rmse_pct", "r2_vs_nulo", "sesgo_rv100"]].round(4).to_string(index=False))
