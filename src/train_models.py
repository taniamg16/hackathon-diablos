"""
Día 4 - Entrenamiento y evaluación de Stuff+, Location+ y Pitching+ (CatBoost MultiClass).

Uso (desde la carpeta del proyecto):
    python src/train_models.py            # todo; reutiliza los ajustes ya guardados en models/cache
    python src/train_models.py --force    # re-entrena todo desde cero

Genera:
    models/hparams.json, models/{modelo}_{split}.cbm, models/{modelo}_final.cbm, models/plus_constants.json
    models/cache/*.parquet                predicciones de cada ajuste (para reanudar)
    data/processed/preds_oof.parquet      probabilidades, xRV y escala plus out-of-fold por pitcher
    reports/dia4/*.csv, reports/dia4_log.json
"""
import gc
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, Pool
from scipy.stats import rankdata

sys.path.insert(0, str(Path(__file__).resolve().parent))
import stuff_model as sm  # noqa: E402
from eval_utils import (CLASSES, N_FOLDS, SPLITS, calibration_table, cls_metrics, load_eval_frame,  # noqa: E402
                        rv_metrics, split_masks, stability, weighted_corr)

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed"
MODELS = ROOT / "models"
CACHE = MODELS / "cache"
OUT_REP = ROOT / "reports" / "dia4"
for d_ in (MODELS, CACHE, OUT_REP):
    d_.mkdir(parents=True, exist_ok=True)
FORCE = "--force" in sys.argv
# Si la memoria no alcanza: --sample50 entrena Pitching+ con 50% del train estratificado por outcome_class
SAMPLE50 = "--sample50" in sys.argv
SEED = 2026
THREADS = 4                # limitado para no agotar la memoria (Día 4: el proceso fue detenido por falta de RAM)
RAM_LIMIT = "4gb"
# Pitching+: depth 8 ganó la búsqueda por 0.0004 de log loss (1.18715 vs 1.18758 con depth 6). Se elige el
# modelo más simple con desempeño equivalente; depth 8 además agotó la memoria del equipo.
HP_OVERRIDE = {"pitching": {"depth": 6, "learning_rate": 0.05}}
VAL_FRAC = 0.10            # pitchers del train que se separan para early stopping
SEARCH_ROWS = 150_000      # submuestra para elegir hiperparámetros
GRID = [{"depth": d, "learning_rate": lr} for d in (6, 8) for lr in (0.05, 0.1)]
BASE_PARAMS = dict(loss_function="MultiClass", l2_leaf_reg=3, iterations=3000, od_type="Iter", od_wait=40,
                   use_best_model=True, one_hot_max_size=10, border_count=128, random_seed=SEED,
                   thread_count=THREADS, used_ram_limit=RAM_LIMIT, verbose=0, allow_writing_files=False)
MODEL_KEYS = ["stuff", "location", "pitching"]
LOG = {"tiempos_s": {}}
T0 = time.time()


def log(msg):
    print(f"[{(time.time() - T0) / 60:6.1f} min] {msg}", flush=True)


# ---------------------------------------------------------------------------
# Datos
# ---------------------------------------------------------------------------
for f_, paso in [("stuff_features.parquet", "build_features.py"), ("feature_list.csv", "build_features.py"),
                 ("stuff_targets.parquet", "build_targets.py"), ("splits.parquet", "build_targets.py")]:
    if not (DATA / f_).exists():
        raise SystemExit(f"Falta data/processed/{f_}: corre primero `python src/{paso}` "
                         "(el pipeline empieza con modelo/stuff_model_df.parquet de ISAC).")

_fl = sm.feature_lists()
FEAT_COLS = list(dict.fromkeys(_fl["stuff"] + _fl["location"] + _fl["pitching"]))
feat = pd.read_parquet(DATA / "stuff_features.parquet", columns=["PitchUID"] + FEAT_COLS + ["fb_type"])
tg = pd.read_parquet(DATA / "stuff_targets.parquet", columns=[
    "PitchUID", "year", "pitcher_anon_id", "count", "outcome_class", "run_value", "valid_physics",
    "valid_outcome", "is_gb", "hard_hit"])
sp = pd.read_parquet(DATA / "splits.parquet")
full = feat.merge(tg, on="PitchUID", validate="1:1").merge(sp, on="PitchUID", validate="1:1")
del feat, tg, sp
for c in full.select_dtypes("float64").columns:
    full[c] = full[c].astype("float32")
gc.collect()
full["outcome_class"] = full["outcome_class"].astype(object)
full["count"] = full["count"].astype(str)
elig = (full["valid_physics"] & full["valid_outcome"] & full["outcome_class"].notna()).to_numpy()
LOG["filas"] = {"total": int(len(full)), "entrenamiento_elegibles": int(elig.sum())}
FL = sm.feature_lists()
LOG["n_features"] = {m: len(FL[m]) for m in MODEL_KEYS}
log(f"{len(full):,} pitches; elegibles para entrenar {elig.sum():,}; features {LOG['n_features']}")


def internal_val(idx, frac=VAL_FRAC, seed=SEED):
    """Separa una fracción de pitchers del conjunto de índices idx para validación (early stopping)."""
    pid = full["pitcher_anon_id"].to_numpy()[idx]
    u = pd.unique(pid[pd.notna(pid)])
    rng = np.random.default_rng(seed)
    val_p = set(rng.choice(u, size=max(1, int(len(u) * frac)), replace=False))
    is_val = np.array([p in val_p for p in pid])
    return idx[~is_val], idx[is_val]


def pool(idx, model, with_label=True):
    X = sm.prepare_X(full.iloc[idx], model)
    cats = [c for c in sm.CAT_FEATURES if c in X]
    y = full["outcome_class"].to_numpy()[idx] if with_label else None
    return Pool(X, y, cat_features=cats)


def fit(model, tr_idx, params, iterations=None):
    p = {**BASE_PARAMS, **params}
    if iterations is not None:  # ajuste final: iteraciones fijas, sin validación
        p.update(iterations=iterations, use_best_model=False)
        p.pop("od_type"), p.pop("od_wait")
        m = CatBoostClassifier(**p)
        m.fit(pool(tr_idx, model))
        return m, None, None
    tr, va = internal_val(tr_idx)
    m = CatBoostClassifier(**p)
    m.fit(pool(tr, model), eval_set=pool(va, model))
    return m, va, m.get_best_iteration()


# ---------------------------------------------------------------------------
# Paso 2. Búsqueda mínima de hiperparámetros (submuestra, validación separada por pitcher)
# ---------------------------------------------------------------------------
hp_file = MODELS / "hparams.json"
if hp_file.exists() and not FORCE:
    HP = json.loads(hp_file.read_text())
    log(f"Hiperparámetros cargados: {HP['elegidos']}")
else:
    HP = {"elegidos": {}, "busqueda": []}
    base_idx = np.flatnonzero(elig & full["pitcher_fold"].notna().to_numpy())
    rng = np.random.default_rng(SEED)
    sub = np.sort(rng.choice(base_idx, size=SEARCH_ROWS, replace=False))
    tr, va = internal_val(sub, frac=0.2, seed=SEED + 1)
    for model in MODEL_KEYS:
        ptr, pva = pool(tr, model), pool(va, model)
        mejor = None
        for g in GRID:
            t = time.time()
            m = CatBoostClassifier(**{**BASE_PARAMS, **g})
            m.fit(ptr, eval_set=pva)
            loss = m.get_best_score()["validation"]["MultiClass"]
            fila = {"modelo": model, **g, "val_logloss": round(loss, 5), "best_iter": m.get_best_iteration(),
                    "segundos": round(time.time() - t, 1)}
            HP["busqueda"].append(fila)
            log(f"  búsqueda {fila}")
            if mejor is None or loss < mejor[0]:
                mejor = (loss, g)
        HP["elegidos"][model] = mejor[1]
    hp_file.write_text(json.dumps(HP, indent=1))
    log(f"Hiperparámetros elegidos: {HP['elegidos']}")
HP["ganador_busqueda"] = {m: dict(v) for m, v in HP["elegidos"].items()}
HP["elegidos"].update(HP_OVERRIDE)
HP["override"] = HP_OVERRIDE
log(f"Hiperparámetros usados (con override): {HP['elegidos']}")
LOG["hiperparametros"] = HP


def stratified_half(idx, seed=SEED):
    """50% de idx estratificado por outcome_class (respaldo si falta memoria)."""
    y = full["outcome_class"].to_numpy()[idx]
    rng = np.random.default_rng(seed)
    keep = [rng.choice(idx[y == c], size=int(round((y == c).sum() * 0.5)), replace=False)
            for c in pd.unique(y)]
    return np.sort(np.concatenate(keep))


LOG["pitching_muestra_50"] = SAMPLE50

# ---------------------------------------------------------------------------
# Paso 3. Ajustes por split (pitcher OOF, season, park) con caché
# ---------------------------------------------------------------------------
UNITS = [("season", 0), ("park", 0)] + [("pitcher", k) for k in range(N_FOLDS)]
PCOLS = [f"p_{c}" for c in CLASSES]
info_fits = []


def run_unit(model, split, k):
    tag = f"{model}_{split}" + (f"_f{k}" if split == "pitcher" else "")
    f_pred, f_val = CACHE / f"{tag}_test.parquet", CACHE / f"{tag}_val.parquet"
    if f_pred.exists() and f_val.exists() and not FORCE:
        meta = json.loads((CACHE / f"{tag}.json").read_text())
        return pd.read_parquet(f_pred), pd.read_parquet(f_val), meta
    tr_m, te_m = split_masks(full, split)[k]
    tr_idx = np.flatnonzero(tr_m.to_numpy() & elig)
    te_idx = np.flatnonzero(te_m.to_numpy())
    muestra = model == "pitching" and SAMPLE50
    if muestra:
        tr_idx = stratified_half(tr_idx)
    t = time.time()
    m, va_idx, best = fit(model, tr_idx, HP["elegidos"][model])
    secs = time.time() - t
    m.save_model(str(MODELS / f"{tag}.cbm"))
    pred = pd.DataFrame(sm.predict_proba(m, sm.prepare_X(full.iloc[te_idx], model)), columns=PCOLS)
    pred.insert(0, "PitchUID", full["PitchUID"].to_numpy()[te_idx])
    val = pd.DataFrame(sm.predict_proba(m, sm.prepare_X(full.iloc[va_idx], model)), columns=PCOLS)
    val.insert(0, "PitchUID", full["PitchUID"].to_numpy()[va_idx])
    meta = {"modelo": model, "split": split, "fold": k, "best_iter": int(best), "segundos": round(secs, 1),
            "n_train": int(len(tr_idx) - len(va_idx)), "n_val": int(len(va_idx)), "n_test": int(len(te_idx)),
            "muestra_50": bool(muestra), "threads": THREADS}
    pred.to_parquet(f_pred, index=False)
    val.to_parquet(f_val, index=False)
    (CACHE / f"{tag}.json").write_text(json.dumps(meta))
    del m
    gc.collect()
    return pred, val, meta


preds = {m: {} for m in MODEL_KEYS}   # preds[model][split] -> DataFrame de test (pitcher concatenado)
vals = {m: {} for m in MODEL_KEYS}
for model in MODEL_KEYS:
    for split, k in UNITS:
        p, v, meta = run_unit(model, split, k)
        info_fits.append(meta)
        preds[model].setdefault(split, []).append(p)
        vals[model].setdefault(split, []).append(v)
        log(f"  {model:9s} {split:7s} fold {k}: best_iter {meta['best_iter']}, {meta['segundos'] / 60:.1f} min")
    for split in SPLITS:
        preds[model][split] = pd.concat(preds[model][split], ignore_index=True)
        vals[model][split] = pd.concat(vals[model][split], ignore_index=True)

# Modelo final por tipo de modelo: todos los datos elegibles, iteraciones = mediana de best_iter × 1.1
for model in MODEL_KEYS:
    f_final = MODELS / f"{model}_final.cbm"
    its = int(np.median([f["best_iter"] for f in info_fits if f["modelo"] == model]) * 1.1) + 1
    if not f_final.exists() or FORCE:
        t = time.time()
        idx_final = np.flatnonzero(elig)
        if model == "pitching" and SAMPLE50:
            idx_final = stratified_half(idx_final)
        m, _, _ = fit(model, idx_final, HP["elegidos"][model], iterations=its)
        m.save_model(str(f_final))
        del m
        gc.collect()
        info_fits.append({"modelo": model, "split": "final", "fold": 0, "best_iter": its,
                          "segundos": round(time.time() - t, 1), "n_train": int(elig.sum())})
        log(f"  {model} final: {its} iteraciones, {(time.time() - t) / 60:.1f} min")
    else:
        info_fits.append({"modelo": model, "split": "final", "fold": 0, "best_iter": its, "segundos": None,
                          "n_train": int(elig.sum())})
LOG["ajustes"] = info_fits
pd.DataFrame(info_fits).to_csv(OUT_REP / "ajustes.csv", index=False)

# ---------------------------------------------------------------------------
# Paso 6a. Calibración (OOF por pitcher). Isotónica solo si alguna clase está muy descalibrada.
# ---------------------------------------------------------------------------
ev = load_eval_frame(["PitchUID", "pitcher_anon_id", "AutoPitchType", "year", "count", "outcome_class",
                      "run_value", "season_split", "pitcher_fold", "park_split"])
ECE_UMBRAL = 0.01          # error de calibración esperado (ponderado por deciles) por clase
MAXDEV_UMBRAL = 0.03       # desviación máxima en un decil


def calib_summary(test):
    ct = calibration_table(test)
    ct["dev"] = (ct["p_media"] - ct["obs"]).abs()
    s = ct.groupby("clase").apply(lambda x: pd.Series({
        "ece": float(np.average(x["dev"], weights=x["n"])), "max_dev": float(x["dev"].max())}),
        include_groups=False)
    return ct, s


calib = {}
iso_aplicada = {}
for model in MODEL_KEYS:
    t = ev.merge(preds[model]["pitcher"], on="PitchUID")
    ct, s = calib_summary(t)
    ct.assign(modelo=model).to_csv(OUT_REP / f"calibracion_{model}_pitcher.csv", index=False)
    calib[model] = s.round(4).to_dict("index")
    iso_aplicada[model] = bool(((s["ece"] > ECE_UMBRAL) | (s["max_dev"] > MAXDEV_UMBRAL)).any())
LOG["calibracion"] = calib
LOG["isotonica_necesaria"] = iso_aplicada
log(f"Calibración: isotónica necesaria {iso_aplicada}")
if any(iso_aplicada.values()):
    from scipy.optimize import isotonic_regression

    def isotonic_fit(p, y):
        o = np.argsort(p)
        fitted = isotonic_regression(y[o]).x
        return p[o], fitted

    def isotonic_apply(model_xy, p):
        xs, ys = model_xy
        return np.interp(p, xs, ys)

    for model in [m for m, v in iso_aplicada.items() if v]:
        for split in SPLITS:
            v = vals[model][split].merge(full[["PitchUID", "outcome_class"]], on="PitchUID")
            P = preds[model][split][PCOLS].to_numpy()
            # Un calibrador por clase con la validación interna del mismo split (todos los folds juntos).
            # Decisión: en el split pitcher se usa la validación de los 5 folds (pitchers ajenos al fold de test
            # en 4 de 5 casos); es una aproximación conservadora y simple.
            for j, c in enumerate(CLASSES):
                cal = isotonic_fit(v[f"p_{c}"].to_numpy(), v["outcome_class"].eq(c).to_numpy(float))
                P[:, j] = isotonic_apply(cal, P[:, j])
            P = np.clip(P, 1e-6, None)
            preds[model][split][PCOLS] = P / P.sum(axis=1, keepdims=True)

# ---------------------------------------------------------------------------
# xRV, escala plus y preds_oof
# ---------------------------------------------------------------------------
for model in MODEL_KEYS:
    for split in SPLITS:
        p = preds[model][split]
        cnt = full.set_index("PitchUID").loc[p["PitchUID"], ["Balls", "Strikes"]].reset_index(drop=True)
        p["xrv"] = sm.xrv_from_probs(p[PCOLS].to_numpy(), model, cnt)

const = {}
oof = full[["PitchUID", "year", "pitcher_anon_id", "AutoPitchType", "altitude_category", "valid_physics"]].copy()
for model in MODEL_KEYS:
    p = preds[model]["pitcher"].rename(columns={c: f"{c}_{model}" for c in PCOLS + ["xrv"]})
    oof = oof.merge(p, on="PitchUID", how="left")
    base = oof[oof["valid_physics"] & oof[f"xrv_{model}"].notna()]
    const[model] = {str(y): {"mean": float(g.mean()), "sd": float(g.std())}
                    for y, g in base.groupby("year")[f"xrv_{model}"]}
    const[model]["all"] = {"mean": float(base[f"xrv_{model}"].mean()), "sd": float(base[f"xrv_{model}"].std())}
(MODELS / "plus_constants.json").write_text(json.dumps(const, indent=1))
sm.plus_constants.cache_clear()
for model in MODEL_KEYS:
    oof[f"{model}_plus"] = sm.plus_from_xrv(oof[f"xrv_{model}"], model, oof["year"])
LOG["plus_constants"] = const

# ---------------------------------------------------------------------------
# Paso 6b. Evaluación con eval_utils vs baselines del Día 3
# ---------------------------------------------------------------------------
b_rv = pd.read_csv(ROOT / "reports" / "dia3" / "baselines_run_value.csv")
b_cl = pd.read_csv(ROOT / "reports" / "dia3" / "baselines_clasificacion.csv")
null_g = b_rv[b_rv["baseline"] == "nulo (conteo)"].set_index("split")["rmse_pitcher_tipo"]
filas = []
for model in MODEL_KEYS:
    for split in SPLITS:
        t = ev.merge(preds[model][split], on="PitchUID")
        assert len(t) == int(sum(m_.sum() for _, m_ in split_masks(ev, split))), (model, split)
        filas.append({"modelo": model, "split": split, **cls_metrics(t),
                      **rv_metrics(t, rmse_null_group=float(null_g[split]))})
res = pd.DataFrame(filas)
res.to_csv(OUT_REP / "metricas_modelos.csv", index=False)
LOG["metricas"] = res.round(5).to_dict("records")
log("Métricas:\n" + res[["modelo", "split", "log_loss", "rmse_pitcher_tipo", "corr_ponderada_pitcher_tipo",
                          "pct_varianza_explicable"]].round(5).to_string(index=False))

# Estabilidad: xRV OOF (pitcher) del año t vs RV observado en t+1; también con −plus
stab = {}
evo = ev.merge(oof[["PitchUID"] + [f"xrv_{m}" for m in MODEL_KEYS] + [f"{m}_plus" for m in MODEL_KEYS]],
               on="PitchUID")
for model in MODEL_KEYS:
    evo[f"neg_{model}_plus"] = -evo[f"{model}_plus"]
    stab[model] = {"xrv": stability(evo, f"xrv_{model}"), "menos_plus": stability(evo, f"neg_{model}_plus")}
stab["referencia_RV"] = stability(evo, "run_value")
LOG["estabilidad"] = stab
log("Estabilidad (corr con RV t+1): " + ", ".join(
    f"{m}: {stab[m]['menos_plus']['corr']:.3f}" for m in MODEL_KEYS) + f"; ref RV {stab['referencia_RV']['corr']:.3f}")

# Punto de control
# Decisión (opción A, Día 4): Stuff+ no ve el conteo por diseño, así que su log loss se compara contra el
# baseline SIN conteo (frecuencia global). La comparación original contra "frecuencia por conteo" se reporta igual.
st = res[(res.modelo == "stuff") & (res.split == "pitcher")].iloc[0]
bl = b_cl[b_cl.split == "pitcher"].set_index("baseline")["log_loss"]
supera_ll = st["log_loss"] < bl["frecuencia global"]
supera_stab = stab["stuff"]["menos_plus"]["corr"] > 0.173
LOG["punto_de_control"] = {
    "stuff_logloss": float(st["log_loss"]), "criterio": "baseline sin conteo (frecuencia global)",
    "baseline_sin_conteo": float(bl["frecuencia global"]), "supera_logloss": bool(supera_ll),
    "baseline_por_conteo_original": float(bl["frecuencia por conteo"]),
    "supera_logloss_original": bool(st["log_loss"] < bl["frecuencia por conteo"]),
    "stuff_estabilidad": float(stab["stuff"]["menos_plus"]["corr"]), "supera_estabilidad": bool(supera_stab)}
log(f"Punto de control: {LOG['punto_de_control']}")
if not supera_ll and not supera_stab:
    (ROOT / "reports" / "dia4_log.json").write_text(json.dumps(LOG, ensure_ascii=False, indent=1, default=str))
    raise SystemExit("PUNTO DE CONTROL: Stuff+ no supera al baseline en log loss NI en estabilidad. Detenido.")

oof.to_parquet(DATA / "preds_oof.parquet", index=False)

# ---------------------------------------------------------------------------
# Paso 7. Sanity checks
# ---------------------------------------------------------------------------
v = oof[oof["valid_physics"] & oof["stuff_plus"].notna()]
LOG["plus_por_tipo"] = v.groupby("AutoPitchType", observed=True)[["stuff_plus", "location_plus", "pitching_plus"]] \
    .mean().round(1).to_dict("index")
LOG["plus_por_altitud"] = v.groupby("altitude_category", observed=True)[
    ["stuff_plus", "location_plus", "pitching_plus"]].mean().round(2).to_dict("index")
tab_ta = v.pivot_table(index="AutoPitchType", columns="altitude_category", values="stuff_plus", aggfunc="mean",
                       observed=True).round(1)
tab_ta.to_csv(OUT_REP / "stuff_plus_tipo_x_altitud.csv")
FIS = ["RelSpeed", "InducedVertBreak", "HB_arm", "SpinRate", "Extension", "RelHeight", "VAA_adj",
       "velo_diff_vs_fb", "ivb_diff_vs_fb"]
pt = v.merge(full[["PitchUID"] + FIS], on="PitchUID").groupby(["pitcher_anon_id", "AutoPitchType"]).agg(
    n=("stuff_plus", "size"), stuff_plus=("stuff_plus", "mean"), **{c: (c, "mean") for c in FIS})
pt = pt[pt["n"] >= 100].round(2).sort_values("stuff_plus", ascending=False)
top_bottom = pd.concat([pt.head(10).assign(grupo="top"), pt.tail(10).assign(grupo="bottom")]).reset_index()
top_bottom.to_csv(OUT_REP / "top_bottom_pitcher_tipo.csv", index=False)
top_fs = pt.xs("Four-Seam", level=1).head(5).reset_index()
LOG["top_bottom"] = top_bottom.to_dict("records")
LOG["top5_rectas"] = top_fs.to_dict("records")
LOG["sd_stuff_plus_pitcher_tipo"] = float(pt["stuff_plus"].std())

# Importancia de features (PredictionValuesChange) del modelo final de Stuff+
imp = {}
for model in MODEL_KEYS:
    mf = sm.load_model(model)
    imp[model] = pd.Series(mf.get_feature_importance(type="PredictionValuesChange"),
                           index=mf.feature_names_).sort_values(ascending=False).round(2)
    imp[model].to_csv(OUT_REP / f"importancia_{model}.csv", header=["importancia"])
LOG["importancia"] = {m: s.to_dict() for m, s in imp.items()}

# ---------------------------------------------------------------------------
# Paso 5. Prueba de score_at_altitude: 1,000 rectas de nivel del mar en altitud extrema
# ---------------------------------------------------------------------------
fs = full[(full["AutoPitchType"] == "Four-Seam") & (full["altitude_category"] == "No Altitude")
          & full["valid_physics"]].sample(1000, random_state=SEED)
base_s = sm.score(fs, "stuff")["stuff_plus"]
prueba = {"n": 1000}
for nombre, tr_, cat_ in [("completo", True, True), ("solo_movimiento", True, False), ("solo_categoria", False, True)]:
    s_ = sm.score_at_altitude(fs, "Extreme Altitude", translate=tr_, set_category=cat_)["stuff_plus"]
    dlt = s_ - base_s
    prueba[nombre] = {"cambio_medio": round(float(dlt.mean()), 2), "cambio_mediana": round(float(dlt.median()), 2),
                      "p10": round(float(dlt.quantile(.1)), 2), "p90": round(float(dlt.quantile(.9)), 2)}
s_med = sm.score_at_altitude(fs, "Medium Altitude")["stuff_plus"]
prueba["medium_completo"] = {"cambio_medio": round(float((s_med - base_s).mean()), 2)}
same = sm.score_at_altitude(fs, "No Altitude")["stuff_plus"]
prueba["misma_altitud_sin_cambio_max_abs"] = float((same - base_s).abs().max())
tr_check = sm.translate_movement(fs, "Extreme Altitude")
prueba["ivb_medio_antes_despues"] = [round(float(fs["InducedVertBreak"].mean()), 2),
                                     round(float(tr_check["InducedVertBreak"].mean()), 2)]
prueba["hb_medio_antes_despues"] = [round(float(fs["HB_arm"].mean()), 2), round(float(tr_check["HB_arm"].mean()), 2)]
prueba["stuff_plus_base_medio"] = round(float(base_s.mean()), 2)
LOG["prueba_altitud"] = prueba
log(f"Prueba score_at_altitude: {prueba}")

# ---------------------------------------------------------------------------
# Paso 8 (opcional). Binarios P(rodado) y P(contacto duro) sobre InPlay con features de Stuff+
# ---------------------------------------------------------------------------
def auc(y, p):
    r = rankdata(p)
    n1 = y.sum()
    n0 = len(y) - n1
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


bin_res = {}
for target in ["is_gb", "hard_hit"]:
    mask = (full[target].notna() & full["valid_physics"]).to_numpy()
    oof_b = pd.Series(np.nan, index=full.index)
    for k in range(N_FOLDS):
        tr_m, te_m = split_masks(full, "pitcher")[k]
        tr_idx = np.flatnonzero(tr_m.to_numpy() & mask)
        te_idx = np.flatnonzero(te_m.to_numpy() & full[target].notna().to_numpy())
        f_c = CACHE / f"bin_{target}_f{k}.parquet"
        if f_c.exists() and not FORCE:
            oof_b.iloc[te_idx] = pd.read_parquet(f_c)["p"].to_numpy()
            continue
        tr, va = internal_val(tr_idx)
        Xtr, Xva = sm.prepare_X(full.iloc[tr], "stuff"), sm.prepare_X(full.iloc[va], "stuff")
        cats = [c for c in sm.CAT_FEATURES if c in Xtr]
        m = CatBoostClassifier(**{**BASE_PARAMS, "loss_function": "Logloss", "depth": 6, "learning_rate": 0.05})
        m.fit(Pool(Xtr, full[target].to_numpy()[tr].astype(int), cat_features=cats),
              eval_set=Pool(Xva, full[target].to_numpy()[va].astype(int), cat_features=cats))
        p = m.predict_proba(sm.prepare_X(full.iloc[te_idx], "stuff"))[:, 1]
        oof_b.iloc[te_idx] = p
        pd.DataFrame({"p": p}).to_parquet(f_c, index=False)
    ok = oof_b.notna() & full[target].notna()
    y, p = full.loc[ok, target].to_numpy(int), oof_b[ok].to_numpy()
    base_rate = y.mean()
    ll = -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))
    ll0 = -np.mean(y * np.log(base_rate) + (1 - y) * np.log(1 - base_rate))
    bin_res[target] = {"n": int(ok.sum()), "tasa_base": round(float(base_rate), 4), "log_loss": round(float(ll), 4),
                       "log_loss_tasa_base": round(float(ll0), 4), "auc": round(auc(y, p), 4)}
    col = "p_gb" if target == "is_gb" else "p_hard_hit"
    oof[col] = oof_b.to_numpy()
LOG["binarios"] = bin_res
log(f"Binarios: {bin_res}")
oof.to_parquet(DATA / "preds_oof.parquet", index=False)

LOG["tiempo_total_min"] = round((time.time() - T0) / 60, 1)
(ROOT / "reports" / "dia4_log.json").write_text(json.dumps(LOG, ensure_ascii=False, indent=1, default=str),
                                                encoding="utf-8")
log("Listo: data/processed/preds_oof.parquet, models/, reports/dia4/, reports/dia4_log.json")
