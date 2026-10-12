"""
Día 5 - Variantes de scoring (neutral / extreme), nueva escala plus y pruebas de estabilidad.
No reentrena modelos: usa los modelos por fold de pitcher del Día 4 (models/*_pitcher_f*.cbm), así que
todo es out-of-fold (cada pitch se califica con el modelo que no vio a su pitcher).

Uso (desde la carpeta del proyecto):
    python src/score_variants.py            # reutiliza la caché de predicciones (models/cache/dia5_*)
    python src/score_variants.py --force    # recalifica todo

Requiere haber corrido build_features.py (con la traducción de VAA/HAA) y train_models.py.
Genera:
    data/processed/preds_oof.parquet   + columnas *_neutral, *_extreme, *_delta_alt, *_delta_fisica,
                                       *_delta_entorno; stuff/location/pitching_plus con la nueva escala
    models/plus_constants.json         escala con referencia neutral (la del Día 4 queda en plus_constants_dia4.json)
    models/scoring_constants.json      proporción de bateadores derechos (para integrar el lado)
    reports/dia5/*.csv, *.png; reports/dia5_log.json
"""
import gc
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier

sys.path.insert(0, str(Path(__file__).resolve().parent))
import stuff_model as sm  # noqa: E402
from eval_utils import N_FOLDS, MIN_N_STAB, load_eval_frame, stability  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed"
MODELS = ROOT / "models"
CACHE = MODELS / "cache"
OUT_REP = ROOT / "reports" / "dia5"
OUT_REP.mkdir(parents=True, exist_ok=True)
FORCE = "--force" in sys.argv
SEED = 2026
BATCH = 40_000
B_BOOT = 1000
N_SPLITS = 20
NS = [50, 100, 200, 300]
MIN_SPLIT_HALF = 300
MIN_CURVA = 400
MIN_TOP = 300
REF_RV = 0.173
sm.PREDICT_THREADS = 4
LOG = {}
T0 = time.time()

# Variantes: (altitud del movimiento, altitude_category)
VARIANTES = {"neutral": ("No Altitude", "No Altitude"), "extreme": ("Extreme Altitude", "Extreme Altitude"),
             "fisica": ("Extreme Altitude", "No Altitude"), "entorno": ("No Altitude", "Extreme Altitude")}
MODELOS_VAR = {"stuff": list(VARIANTES), "pitching": list(VARIANTES), "location": ["neutral"]}


def log(msg):
    print(f"[{(time.time() - T0) / 60:5.1f} min] {msg}", flush=True)


for f_, paso in [("stuff_features.parquet", "build_features.py"), ("preds_oof.parquet", "train_models.py"),
                 ("movement_translation.csv", "build_features.py")]:
    if not (DATA / f_).exists():
        raise SystemExit(f"Falta data/processed/{f_}: corre primero `python src/{paso}`.")
if "vaa_cambio" not in pd.read_csv(DATA / "movement_translation.csv").columns:
    raise SystemExit("movement_translation.csv no trae la traducción de VAA: vuelve a correr src/build_features.py")
for k in range(N_FOLDS):
    for m in MODELOS_VAR:
        if not (MODELS / f"{m}_pitcher_f{k}.cbm").exists():
            raise SystemExit(f"Falta models/{m}_pitcher_f{k}.cbm: corre primero `python src/train_models.py`.")

# ---------------------------------------------------------------------------
# Datos
# ---------------------------------------------------------------------------
fl = sm.feature_lists()
FEAT = list(dict.fromkeys(fl["stuff"] + fl["location"] + fl["pitching"]))
full = pd.read_parquet(DATA / "stuff_features.parquet", columns=["PitchUID"] + FEAT + ["fb_type"])
tg = pd.read_parquet(DATA / "stuff_targets.parquet", columns=["PitchUID", "year", "pitcher_anon_id", "run_value",
                                                              "valid_physics"])
sp = pd.read_parquet(DATA / "splits.parquet", columns=["PitchUID", "pitcher_fold"])
full = full.merge(tg, on="PitchUID", validate="1:1").merge(sp, on="PitchUID", validate="1:1")
del tg, sp
for c in full.select_dtypes("float64").columns:
    full[c] = full[c].astype("float32")
gc.collect()
fold = full["pitcher_fold"]
log(f"{len(full):,} pitches; con fold de pitcher {int(fold.notna().sum()):,}")

# Proporción de bateadores derechos: por fold (calculada en su train) y global (para la API)
share = {k: float(full.loc[fold.notna() & fold.ne(k), "BatterSide"].astype(str).eq("Right").mean())
         for k in range(N_FOLDS)}
share_global = float(full["BatterSide"].astype(str).eq("Right").mean())
(MODELS / "scoring_constants.json").write_text(json.dumps(
    {"batter_right_share": share_global, "batter_right_share_por_fold": share}, indent=1))
sm.scoring_constants.cache_clear()
LOG["batter_right_share"] = {"global": share_global, "por_fold": share}

# ---------------------------------------------------------------------------
# Paso 2. Calificación out-of-fold de las variantes (en lotes, con caché)
# ---------------------------------------------------------------------------
xrv = {}
for model, variantes in MODELOS_VAR.items():
    for k in range(N_FOLDS):
        idx = np.flatnonzero(fold.eq(k).fillna(False).to_numpy())
        pend = [v for v in variantes if FORCE or not (CACHE / f"dia5_{model}_f{k}_{v}.parquet").exists()]
        if pend:
            mdl = CatBoostClassifier()
            mdl.load_model(str(MODELS / f"{model}_pitcher_f{k}.cbm"))
            t = time.time()
            for v in pend:
                mov, cat = VARIANTES[v]
                vals = np.empty(len(idx), dtype="float32")
                for s in range(0, len(idx), BATCH):
                    sub = full.iloc[idx[s:s + BATCH]]
                    out = sm.score_conditions(sub, model, mov if model != "location" else None, cat,
                                              model_obj=mdl, share_right=share[k], plus=False)
                    vals[s:s + BATCH] = out["xrv"].to_numpy()
                    del sub, out
                pd.DataFrame({"PitchUID": full["PitchUID"].to_numpy()[idx], "xrv": vals}).to_parquet(
                    CACHE / f"dia5_{model}_f{k}_{v}.parquet", index=False)
            del mdl
            gc.collect()
            log(f"  {model} fold {k}: {len(pend)} variantes, {(time.time() - t) / 60:.1f} min")
        for v in variantes:
            xrv.setdefault((model, v), []).append(pd.read_parquet(CACHE / f"dia5_{model}_f{k}_{v}.parquet"))
for key in list(xrv):
    xrv[key] = pd.concat(xrv[key], ignore_index=True).set_index("PitchUID")["xrv"]
log("Calificación OOF completa")

# ---------------------------------------------------------------------------
# Paso 3. Escala plus con referencia neutral (por temporada, física válida)
# ---------------------------------------------------------------------------
oof = pd.read_parquet(DATA / "preds_oof.parquet")
nuevas_prev = [c for c in oof.columns if c.endswith(("_neutral", "_extreme", "_delta_alt", "_delta_fisica",
                                                     "_delta_entorno", "_interaccion", "_dia4"))]
oof = oof.drop(columns=nuevas_prev)  # idempotente: se recalculan
for (model, v), s in xrv.items():
    oof[f"xrv_{model}_{v}"] = oof["PitchUID"].map(s).astype("float32")
vp = oof["valid_physics"].to_numpy()

if not (MODELS / "plus_constants_dia4.json").exists():
    shutil.copy(MODELS / "plus_constants.json", MODELS / "plus_constants_dia4.json")
const = {}
for model in MODELOS_VAR:
    base = oof.loc[vp & oof[f"xrv_{model}_neutral"].notna()]
    const[model] = {str(y): {"mean": float(g.mean()), "sd": float(g.std())}
                    for y, g in base.groupby("year")[f"xrv_{model}_neutral"]}
    const[model]["all"] = {"mean": float(base[f"xrv_{model}_neutral"].mean()),
                           "sd": float(base[f"xrv_{model}_neutral"].std())}
    const[model]["referencia"] = "xRV neutral (lado integrado, No Altitude), out-of-fold, por temporada"
(MODELS / "plus_constants.json").write_text(json.dumps(const, indent=1))
sm.plus_constants.cache_clear()
LOG["plus_constants"] = const


def plus(model, col):
    return sm.plus_from_xrv(oof[col], model, oof["year"]).astype("float32")


const_d4 = json.loads((MODELS / "plus_constants_dia4.json").read_text())
for model in MODELOS_VAR:
    # Escala del Día 4 (referencia: xRV observado) para trazabilidad; se recalcula siempre desde sus constantes
    k4 = const_d4[model]
    mu = oof["year"].astype(str).map(lambda y: k4.get(y, k4["all"])["mean"]).to_numpy()
    sd = oof["year"].astype(str).map(lambda y: k4.get(y, k4["all"])["sd"]).to_numpy()
    oof[f"{model}_plus_dia4"] = (100 - 10 * (oof[f"xrv_{model}"].to_numpy() - mu) / sd).astype("float32")
    oof[f"{model}_plus"] = plus(model, f"xrv_{model}")          # condiciones observadas, nueva referencia
    for v in MODELOS_VAR[model]:
        oof[f"{model}_plus_{v}"] = plus(model, f"xrv_{model}_{v}")
for model in ["stuff", "pitching"]:
    p = f"{model}_plus"
    oof[f"{p}_delta_alt"] = oof[f"{p}_extreme"] - oof[f"{p}_neutral"]
    oof[f"{p}_delta_fisica"] = oof[f"{p}_fisica"] - oof[f"{p}_neutral"]
    oof[f"{p}_delta_entorno"] = oof[f"{p}_entorno"] - oof[f"{p}_neutral"]
    oof[f"{p}_interaccion"] = oof[f"{p}_delta_alt"] - oof[f"{p}_delta_fisica"] - oof[f"{p}_delta_entorno"]
    # Decisión: las variantes físicas no se reportan para pitches con física inválida
    cols = [c for c in oof.columns if c.startswith(p + "_") and not c.endswith("_dia4")]
    oof.loc[~vp, cols] = np.nan
oof = oof.drop(columns=[f"{m}_plus_{v}" for m in ["stuff", "pitching"] for v in ["fisica", "entorno"]])
oof.to_parquet(DATA / "preds_oof.parquet", index=False)
v_ok = oof[vp & oof["stuff_plus_neutral"].notna()]
LOG["resumen_escala"] = {c: {"media": round(float(v_ok[c].mean()), 2), "sd": round(float(v_ok[c].std()), 2)}
                         for c in ["stuff_plus", "stuff_plus_neutral", "stuff_plus_extreme", "pitching_plus",
                                   "pitching_plus_neutral", "pitching_plus_extreme", "location_plus",
                                   "location_plus_neutral", "stuff_plus_dia4"]}
LOG["plus_por_altitud_observada"] = v_ok.groupby("altitude_category", observed=True)[
    ["stuff_plus", "stuff_plus_neutral", "stuff_plus_extreme", "pitching_plus_neutral"]].mean().round(2) \
    .to_dict("index")
log(f"Escala: {LOG['resumen_escala']}")

# ---------------------------------------------------------------------------
# Paso 1 (prueba). Caída de Stuff+ de una recta de nivel del mar en altitud extrema, con y sin VAA/HAA
# ---------------------------------------------------------------------------
fs = full[(full["AutoPitchType"] == "Four-Seam") & (full["altitude_category"] == "No Altitude")
          & full["valid_physics"]].sample(1000, random_state=SEED)
base_s = sm.score(fs, "stuff")["stuff_plus"]
p_sin = sm.score_at_altitude(fs, "Extreme Altitude", translate_angles=False)["stuff_plus"]
p_con = sm.score_at_altitude(fs, "Extreme Altitude", translate_angles=True)["stuff_plus"]
m_sin = sm.score_at_altitude(fs, "Extreme Altitude", set_category=False, translate_angles=False)["stuff_plus"]
m_con = sm.score_at_altitude(fs, "Extreme Altitude", set_category=False, translate_angles=True)["stuff_plus"]
tr = sm.translate_movement(fs, "Extreme Altitude")
LOG["prueba_vaa"] = {
    "n": 1000, "modelo": "stuff_final, escala nueva",
    "caida_completa_sin_vaa": round(float((p_sin - base_s).mean()), 2),
    "caida_completa_con_vaa": round(float((p_con - base_s).mean()), 2),
    "caida_solo_movimiento_sin_vaa": round(float((m_sin - base_s).mean()), 2),
    "caida_solo_movimiento_con_vaa": round(float((m_con - base_s).mean()), 2),
    "vaa_adj_medio_antes_despues": [round(float(fs["VAA_adj"].mean()), 3), round(float(tr["VAA_adj"].mean()), 3)],
    "haa_adj_medio_antes_despues": [round(float(fs["HAA_adj"].mean()), 3), round(float(tr["HAA_adj"].mean()), 3)]}
log(f"Prueba VAA: {LOG['prueba_vaa']}")

# ---------------------------------------------------------------------------
# Paso 4. Estabilidad (pitcher × temporada, IC 95% por bootstrap sobre pitchers)
# ---------------------------------------------------------------------------
ev = load_eval_frame(["PitchUID", "pitcher_anon_id", "year", "run_value"])
ev = ev.merge(oof[["PitchUID", "valid_physics", "altitude_category", "stuff_plus_neutral", "pitching_plus_neutral",
                   "stuff_plus"]], on="PitchUID")
# RV ajustado por entorno: run value menos el promedio de la liga en su temporada y categoría de altitud.
# Sirve para separar "talento" de "dónde lanza" en la predicción del año siguiente (diagnóstico del Día 5).
ev["rv_adj"] = ev["run_value"] - ev.groupby(["year", "altitude_category"], observed=True)["run_value"].transform("mean")
ev = ev[ev["valid_physics"] & ev["stuff_plus_neutral"].notna() & ev["pitcher_anon_id"].notna()].reset_index(drop=True)
# Signo: plus alto = bueno para el pitcher = RV bajo. Se correlaciona −plus para que "más alto = predice mejor".
ev["neg_stuff_neutral"] = -ev["stuff_plus_neutral"]
ev["neg_pitching_neutral"] = -ev["pitching_plus_neutral"]
ev["neg_stuff_observado"] = -ev["stuff_plus"]
METRICAS = {"Stuff+ neutral": "neg_stuff_neutral", "Pitching+ neutral": "neg_pitching_neutral",
            "RV observado": "run_value"}
def cluster_boot(pitchers, B=B_BOOT, seed=SEED):
    """Matriz B × n de pesos de remuestreo por pitcher (cluster bootstrap)."""
    r = np.random.default_rng(seed)
    u, inv = np.unique(pitchers, return_inverse=True)
    W = np.zeros((B, len(u)))
    d = r.integers(0, len(u), size=(B, len(u)))
    np.add.at(W, (np.repeat(np.arange(B), len(u)), d.ravel()), 1)
    return W[:, inv]


def wcorr_rows(x, y, W):
    """Correlación de Pearson ponderada para cada fila de pesos W (B × n)."""
    sw = W.sum(1, keepdims=True)
    mx, my = (W * x).sum(1, keepdims=True) / sw, (W * y).sum(1, keepdims=True) / sw
    cov = (W * (x - mx) * (y - my)).sum(1)
    return cov / np.sqrt((W * (x - mx) ** 2).sum(1) * (W * (y - my) ** 2).sum(1))


def ic(a):
    return [round(float(np.nanpercentile(a, 2.5)), 3), round(float(np.nanpercentile(a, 97.5)), 3)]


# 4a y 4d: pares t -> t+1 (misma definición que eval_utils.stability)
g = ev.groupby(["pitcher_anon_id", "year"]).agg(
    n=("run_value", "size"), rv=("run_value", "mean"), stuff=("stuff_plus_neutral", "mean"),
    pitching=("pitching_plus_neutral", "mean"), stuff_obs=("stuff_plus", "mean"), rv_adj=("rv_adj", "mean"),
    pct_ext=("altitude_category", lambda s: s.astype(str).eq("Extreme Altitude").mean()))
g = g[g["n"] >= MIN_N_STAB].reset_index()
pares = []
for y0 in sorted(g["year"].unique()):
    a = g[g.year == y0].set_index("pitcher_anon_id")
    b = g[g.year == y0 + 1].set_index("pitcher_anon_id")
    mm = a.join(b, lsuffix="_t", rsuffix="_t1", how="inner")
    if len(mm):
        pares.append(mm.assign(par=f"{y0}->{y0 + 1}").reset_index())
pares = pd.concat(pares, ignore_index=True)
W = cluster_boot(pares["pitcher_anon_id"].to_numpy())
est = {}
for nombre, x, y in [("RV(t) -> RV(t+1) [referencia]", pares["rv_t"], pares["rv_t1"]),
                     ("Stuff+ neutral(t) -> RV(t+1)", -pares["stuff_t"], pares["rv_t1"]),
                     ("Pitching+ neutral(t) -> RV(t+1)", -pares["pitching_t"], pares["rv_t1"]),
                     ("Stuff+ observado Día 4 (t) -> RV(t+1)", -pares["stuff_obs_t"], pares["rv_t1"]),
                     ("RV ajustado(t) -> RV ajustado(t+1) [referencia ajustada]", pares["rv_adj_t"],
                      pares["rv_adj_t1"]),
                     ("Stuff+ neutral(t) -> RV ajustado(t+1)", -pares["stuff_t"], pares["rv_adj_t1"]),
                     ("Pitching+ neutral(t) -> RV ajustado(t+1)", -pares["pitching_t"], pares["rv_adj_t1"]),
                     ("Stuff+ observado Día 4 (t) -> RV ajustado(t+1)", -pares["stuff_obs_t"], pares["rv_adj_t1"]),
                     ("Autocorr. % pitches en altitud extrema t -> t+1", pares["pct_ext_t"], pares["pct_ext_t1"]),
                     ("% pitches en extrema(t+1) -> RV(t+1)", pares["pct_ext_t1"], pares["rv_t1"]),
                     ("Autocorr. Stuff+ neutral t -> t+1", pares["stuff_t"], pares["stuff_t1"]),
                     ("Autocorr. Pitching+ neutral t -> t+1", pares["pitching_t"], pares["pitching_t1"]),
                     ("Autocorr. RV t -> t+1", pares["rv_t"], pares["rv_t1"])]:
    x, y = x.to_numpy(float), y.to_numpy(float)
    r0 = float(np.corrcoef(x, y)[0, 1])
    fila = {"pares": int(len(x)), "r": round(r0, 3), "ic95": ic(wcorr_rows(x, y, W))}
    for par, mm in pares.groupby("par"):
        o = (pares["par"] == par).to_numpy()
        fila[f"r_{par}"] = round(float(np.corrcoef(x[o], y[o])[0, 1]), 3)
    est[nombre] = fila
# Verificación: el punto coincide con eval_utils.stability
chk = stability(ev, "neg_stuff_neutral")["corr"]
assert abs(chk - est["Stuff+ neutral(t) -> RV(t+1)"]["r"]) < 1e-3, chk
LOG["estabilidad_anio_siguiente"] = est
log(f"4a/4d: { {k: (v['r'], v['ic95']) for k, v in est.items()} }")

# 4b: confiabilidad split-half (Spearman-Brown), pitcher-temporadas con >= 300 pitches
grp = ev.groupby(["pitcher_anon_id", "year"]).indices
ps_keys = [k for k, ix in grp.items() if len(ix) >= MIN_SPLIT_HALF]
ps_pid = np.array([k[0] for k in ps_keys])
vals = {m: ev[c].to_numpy(float) for m, c in METRICAS.items()}
half = {m: np.zeros((N_SPLITS, 2, len(ps_keys))) for m in METRICAS}
for s in range(N_SPLITS):
    r_ = np.random.default_rng(SEED + s)
    for j, k in enumerate(ps_keys):
        ix = r_.permutation(grp[k])
        h = len(ix) // 2
        for m in METRICAS:
            half[m][s, 0, j] = vals[m][ix[:h]].mean()
            half[m][s, 1, j] = vals[m][ix[h:2 * h]].mean()
Wh = cluster_boot(ps_pid)
sb = {}
for m in METRICAS:
    rs = np.array([np.corrcoef(half[m][s, 0], half[m][s, 1])[0, 1] for s in range(N_SPLITS)])
    rb = np.mean([wcorr_rows(half[m][s, 0], half[m][s, 1], Wh) for s in range(N_SPLITS)], axis=0)
    sbf = lambda r: 2 * r / (1 + r)  # noqa: E731
    sb[m] = {"pitcher_temporadas": len(ps_keys), "r_mitades": round(float(rs.mean()), 3),
             "spearman_brown": round(float(sbf(rs).mean()), 3), "ic95": ic(sbf(rb))}
LOG["split_half"] = sb
log(f"4b split-half: {sb}")

# 4c: curva con muestra chica, pitcher-temporadas con >= 400 pitches
cv_keys = [k for k, ix in grp.items() if len(ix) >= MIN_CURVA]
cv_pid = np.array([k[0] for k in cv_keys])
pred = {(n, m): np.zeros((N_SPLITS, len(cv_keys))) for n in NS for m in METRICAS}
resto = {n: np.zeros((N_SPLITS, len(cv_keys))) for n in NS}
rv_all = vals["RV observado"]
for s in range(N_SPLITS):
    r_ = np.random.default_rng(SEED + 100 + s)
    for j, k in enumerate(cv_keys):
        ix = r_.permutation(grp[k])
        for n in NS:
            resto[n][s, j] = rv_all[ix[n:]].mean()
            for m in METRICAS:
                pred[(n, m)][s, j] = vals[m][ix[:n]].mean()
Wc = cluster_boot(cv_pid)
curva = []
for n in NS:
    for m in METRICAS:
        rs = np.array([np.corrcoef(pred[(n, m)][s], resto[n][s])[0, 1] for s in range(N_SPLITS)])
        rb = np.mean([wcorr_rows(pred[(n, m)][s], resto[n][s], Wc) for s in range(N_SPLITS)], axis=0)
        curva.append({"N": n, "metrica": m, "r": round(float(rs.mean()), 3), "ic95_lo": ic(rb)[0],
                      "ic95_hi": ic(rb)[1], "sd_entre_semillas": round(float(rs.std()), 3)})
curva = pd.DataFrame(curva)
curva.to_csv(OUT_REP / "curva_muestra_chica.csv", index=False)
LOG["curva_muestra_chica"] = {"pitcher_temporadas": len(cv_keys), "filas": curva.to_dict("records")}
log("4c curva:\n" + curva.pivot(index="N", columns="metrica", values="r").to_string())

# Gráfica (paleta de referencia validada; etiquetas directas + marcadores por el contraste del aqua)
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

COL = {"Stuff+ neutral": "#2a78d6", "Pitching+ neutral": "#eb6834", "RV observado": "#1baf7a"}
MARK = {"Stuff+ neutral": "o", "Pitching+ neutral": "s", "RV observado": "^"}
INK, INK2, MUTED, GRID, AXIS, SURF = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7", "#fcfcfb"
fig, ax = plt.subplots(figsize=(8, 5), dpi=150)
fig.patch.set_facecolor(SURF)
ax.set_facecolor(SURF)
fin = {}
for m in METRICAS:
    c = curva[curva.metrica == m]
    ax.fill_between(c["N"], c["ic95_lo"], c["ic95_hi"], color=COL[m], alpha=0.12, linewidth=0)
    ax.plot(c["N"], c["r"], color=COL[m], linewidth=2, marker=MARK[m], markersize=7, label=m,
            markeredgecolor=SURF, markeredgewidth=1.5)
    fin[m] = float(c["r"].iloc[-1])
# Etiquetas directas al final de cada línea, separadas al menos 0.014 para que no choquen
pos, prev = {}, None
for m in sorted(fin, key=fin.get):
    y = fin[m] if prev is None else max(fin[m], prev + 0.014)
    pos[m], prev = y, y
for m, y in pos.items():
    ax.annotate(f"{m}  {fin[m]:.2f}", xy=(NS[-1], fin[m]), xytext=(NS[-1] + 10, y), textcoords="data",
                va="center", fontsize=9, color=INK)
ax.set_xticks(NS)
ax.set_xlim(35, 420)
ax.set_xlabel("Pitches en la muestra (N)", color=INK2)
ax.set_ylabel("Correlación con el RV del resto de la temporada", color=INK2)
fig.suptitle("¿Qué predice mejor con pocos pitches?", x=0.015, ha="left", color=INK, fontsize=13, y=0.975)
fig.text(0.015, 0.915, f"{len(cv_keys)} pitcher-temporadas con ≥{MIN_CURVA} pitches · promedio de {N_SPLITS} "
         "semillas · banda = IC 95% (bootstrap por pitcher)", ha="left", fontsize=8, color=MUTED)
ax.grid(axis="y", color=GRID, linewidth=0.8)
ax.axhline(0, color=AXIS, linewidth=1)
for s_ in ["top", "right"]:
    ax.spines[s_].set_visible(False)
for s_ in ["left", "bottom"]:
    ax.spines[s_].set_color(AXIS)
ax.tick_params(colors=MUTED)
ax.legend(frameon=False, loc="upper left", fontsize=9, labelcolor=INK)
fig.tight_layout(rect=(0, 0, 1, 0.9))
fig.savefig(OUT_REP / "curva_muestra_chica.png", facecolor=SURF)
plt.close(fig)

# ---------------------------------------------------------------------------
# Paso 5. Efecto altitud por tipo de pitch (IC por bootstrap sobre pitchers)
# ---------------------------------------------------------------------------
pt = oof.loc[vp & oof["stuff_plus_neutral"].notna() & oof["pitcher_anon_id"].notna(),
             ["pitcher_anon_id", "AutoPitchType", "stuff_plus_neutral", "stuff_plus_extreme",
              "stuff_plus_delta_alt", "stuff_plus_delta_fisica", "stuff_plus_delta_entorno",
              "stuff_plus_interaccion"]].copy()
pt["AutoPitchType"] = pt["AutoPitchType"].astype(str)
COMP = ["stuff_plus_neutral", "stuff_plus_extreme", "stuff_plus_delta_alt", "stuff_plus_delta_fisica",
        "stuff_plus_delta_entorno", "stuff_plus_interaccion"]
agg = pt.groupby(["AutoPitchType", "pitcher_anon_id"])[COMP].agg(["sum", "size"])
efecto = []
for tipo in ["Four-Seam", "Sinker", "Cutter", "Slider", "Curveball", "Changeup", "Splitter"]:
    a = agg.loc[tipo]
    n_ = a[(COMP[0], "size")].to_numpy(float)
    Wt = cluster_boot(a.index.to_numpy(), B=B_BOOT, seed=SEED + 7)
    fila = {"AutoPitchType": tipo, "pitches": int(n_.sum()), "pitchers": int(len(a))}
    for c in COMP:
        s_ = a[(c, "sum")].to_numpy(float)
        fila[c] = round(float(s_.sum() / n_.sum()), 2)
        bb = (Wt * s_).sum(1) / (Wt * n_).sum(1)
        fila[c + "_ic"] = ic(bb)
    efecto.append(fila)
efecto = pd.DataFrame(efecto).sort_values("stuff_plus_delta_alt")
# Valor relativo contra la recta del mismo pitcher: delta(tipo) − delta(Four-Seam)
pm = pt.groupby(["pitcher_anon_id", "AutoPitchType"])["stuff_plus_delta_alt"].mean().unstack()
rel = {}
for tipo in efecto["AutoPitchType"]:
    if tipo == "Four-Seam":
        continue
    d = (pm[tipo] - pm["Four-Seam"]).dropna()
    Wr = cluster_boot(d.index.to_numpy(), seed=SEED + 9)
    rel[tipo] = {"pitchers": int(len(d)), "dif_vs_recta": round(float(d.mean()), 2),
                 "ic95": ic((Wr * d.to_numpy()).sum(1) / Wr.sum(1))}
efecto["vs_recta_mismo_pitcher"] = efecto["AutoPitchType"].map(lambda t: rel.get(t, {}).get("dif_vs_recta"))
efecto.to_csv(OUT_REP / "efecto_altitud_por_tipo.csv", index=False)
LOG["efecto_altitud_por_tipo"] = efecto.to_dict("records")
LOG["valor_relativo_vs_recta"] = rel
log("Paso 5:\n" + efecto[["AutoPitchType", "stuff_plus_delta_alt", "stuff_plus_delta_fisica",
                          "stuff_plus_delta_entorno", "vs_recta_mismo_pitcher"]].to_string(index=False))

# ---------------------------------------------------------------------------
# Paso 6. Punto de control
# ---------------------------------------------------------------------------
cv_ = curva.pivot(index="N", columns="metrica", values="r")
gana_curva = {int(n): bool(cv_.loc[n, "Stuff+ neutral"] > cv_.loc[n, "RV observado"]) for n in NS if n <= 200}
e4a = est["Stuff+ neutral(t) -> RV(t+1)"]
pasa_anio = e4a["r"] >= REF_RV or e4a["ic95"][1] >= REF_RV
LOG["punto_de_control"] = {"gana_curva_N_le_200": gana_curva, "curva_ok": all(gana_curva.values()),
                           "anio_siguiente_r": e4a["r"], "anio_siguiente_ic95": e4a["ic95"],
                           "anio_siguiente_ok": bool(pasa_anio),
                           "criterio_anio": "r >= 0.173 o 0.173 dentro del IC 95% (límite superior >= 0.173)"}
pasa = all(gana_curva.values()) and pasa_anio
LOG["punto_de_control"]["pasa"] = bool(pasa)
log(f"Punto de control: {LOG['punto_de_control']}")

# ---------------------------------------------------------------------------
# Top 10 por Stuff+ neutral y Pitching+ neutral (pitchers con >= 300 pitches, todas las temporadas)
# ---------------------------------------------------------------------------
tp = oof.loc[vp & oof["stuff_plus_neutral"].notna() & oof["pitcher_anon_id"].notna()].copy()
tp["en_extrema"] = tp["altitude_category"].astype(str).eq("Extreme Altitude")
tops = tp.groupby("pitcher_anon_id").agg(
    n=("stuff_plus_neutral", "size"), stuff_plus_neutral=("stuff_plus_neutral", "mean"),
    stuff_plus_extreme=("stuff_plus_extreme", "mean"), stuff_delta_alt=("stuff_plus_delta_alt", "mean"),
    pitching_plus_neutral=("pitching_plus_neutral", "mean"), pitching_delta_alt=("pitching_plus_delta_alt", "mean"),
    stuff_plus_observado=("stuff_plus", "mean"), pct_pitches_extrema=("en_extrema", "mean"),
    temporadas=("year", "nunique"))
tops["pct_pitches_extrema"] *= 100
tops["tipo_principal"] = tp.groupby("pitcher_anon_id")["AutoPitchType"].agg(lambda s: s.astype(str).value_counts()
                                                                            .index[0])
tops = tops[tops["n"] >= MIN_TOP].round(2)
top_stuff = tops.sort_values("stuff_plus_neutral", ascending=False).head(10).reset_index()
top_pitching = tops.sort_values("pitching_plus_neutral", ascending=False).head(10).reset_index()
top_stuff.to_csv(OUT_REP / "top10_stuff_neutral.csv", index=False)
top_pitching.to_csv(OUT_REP / "top10_pitching_neutral.csv", index=False)
LOG["top10_stuff_neutral"] = top_stuff.to_dict("records")
LOG["top10_pitching_neutral"] = top_pitching.to_dict("records")
LOG["n_pitchers_ranking"] = int(len(tops))
LOG["corr_ranking_stuff_neutral_vs_observado"] = round(float(tops["stuff_plus_neutral"].corr(
    tops["stuff_plus_observado"], method="spearman")), 3)
LOG["corr_pct_extrema_vs_stuff"] = {
    "observado": round(float(tops["pct_pitches_extrema"].corr(tops["stuff_plus_observado"])), 3),
    "neutral": round(float(tops["pct_pitches_extrema"].corr(tops["stuff_plus_neutral"])), 3)}
LOG["tiempo_min"] = round((time.time() - T0) / 60, 1)
(ROOT / "reports" / "dia5_log.json").write_text(json.dumps(LOG, ensure_ascii=False, indent=1, default=str),
                                                encoding="utf-8")
if not pasa:
    raise SystemExit("PUNTO DE CONTROL Día 5: Stuff+ neutral no cumple. Ver reports/dia5_log.json.")
log("Listo: preds_oof.parquet actualizado, reports/dia5/, reports/dia5_log.json")
