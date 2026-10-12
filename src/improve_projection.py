"""
Día 5b - Tres mejoras para la proyección (sin reentrenar modelos).

1. Prueba de mitades por JUEGO (más potencia que año a año): con la mitad A de los juegos de cada
   pitcher-temporada se predice el RV de la mitad B. 50 repeticiones, IC por bootstrap sobre pitchers.
2. stuff_plus_type_adj: Stuff+ neutral relativo al promedio de la liga de su tipo de pitch (train).
3. Proyección combinada: RV_B ~ Stuff+ + Pitching+ + RV(A), con interacciones con log(n de A).

Uso:  python src/improve_projection.py
Requiere: preds_oof.parquet con las columnas del Día 5 (src/score_variants.py).
Genera:
    data/processed/projection_coefs.json          coeficientes finales y escala plus de la proyección
    data/processed/pitcher_season_metrics.parquet métricas por pitcher-temporada + proyeccion_plus (NO en el repo)
    reports/dia5b/*.csv, *.png; reports/dia5b_log.json
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import lsq_linear

sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval_utils import MIN_N_STAB, N_FOLDS  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed"
OUT_REP = ROOT / "reports" / "dia5b"
OUT_REP.mkdir(parents=True, exist_ok=True)
SEED = 2026
B_BOOT = 1000
REPS = 50
MIN_PS = 200          # pitcher-temporada para la prueba de mitades por juego
MIN_JUEGOS = 4
MIN_CURVA = 400       # pitcher-temporada para la curva N = 50..300 (igual que el Día 5)
NS = [50, 100, 200, 300]
DRAWS = 10            # muestras de N pitches por pitcher-temporada para ajustar/evaluar la proyección
LOG = {}
T0 = time.time()


def log(msg):
    print(f"[{(time.time() - T0) / 60:5.1f} min] {msg}", flush=True)


# ---------------------------------------------------------------------------
# Datos (pitches con física válida, run value y predicción OOF del Día 5)
# ---------------------------------------------------------------------------
oof = pd.read_parquet(DATA / "preds_oof.parquet", columns=[
    "PitchUID", "AutoPitchType", "altitude_category", "valid_physics", "stuff_plus_neutral", "pitching_plus_neutral"])
if oof["stuff_plus_neutral"].isna().all():
    raise SystemExit("preds_oof.parquet no trae las variantes del Día 5: corre primero src/score_variants.py")
tg = pd.read_parquet(DATA / "stuff_targets.parquet", columns=["PitchUID", "game_anon_id", "pitcher_anon_id", "year",
                                                              "run_value"])
sp = pd.read_parquet(DATA / "splits.parquet", columns=["PitchUID", "season_split", "pitcher_fold"])
d = oof.merge(tg, on="PitchUID").merge(sp, on="PitchUID")
d = d[d["valid_physics"] & d["run_value"].notna() & d["stuff_plus_neutral"].notna()
      & d["pitcher_anon_id"].notna()].reset_index(drop=True)
d["AutoPitchType"] = d["AutoPitchType"].astype(str)
d["ext"] = d["altitude_category"].astype(str).eq("Extreme Altitude").astype(float)

# Mejora 2: Stuff+ relativo a su tipo de pitch (promedio de la liga por tipo en el train de temporada)
media_tipo = d[d["season_split"] == "train"].groupby("AutoPitchType")["stuff_plus_neutral"].mean()
d["stuff_type_adj"] = d["stuff_plus_neutral"] - d["AutoPitchType"].map(media_tipo) + 100
LOG["media_liga_por_tipo_train"] = media_tipo.round(2).to_dict()
d["ps"] = d["pitcher_anon_id"].astype(str) + "|" + d["year"].astype(str)
log(f"{len(d):,} pitches con física válida y predicción OOF")

# Métricas: se correlaciona −plus para que "positivo = predice" (plus alto = menos carreras)
d["m_stuff"] = -d["stuff_plus_neutral"]
d["m_pitching"] = -d["pitching_plus_neutral"]
d["m_type_adj"] = -d["stuff_type_adj"]
d["m_rv"] = d["run_value"]
# RV ajustado por entorno: run value − promedio de la liga en su (temporada, categoría de altitud). Es la versión
# que usa la proyección, para que el estadio de casa no vuelva a sesgar el ranking neutral (Día 5b, ajuste 1).
media_entorno = d.groupby(["year", "altitude_category"], observed=True)["run_value"].mean()
d["m_rv_adj"] = d["run_value"] - d.set_index(["year", "altitude_category"]).index.map(media_entorno).to_numpy()
LOG["media_rv_por_entorno"] = {f"{y}|{a}": round(float(v), 5) for (y, a), v in media_entorno.items()}
MET = {"Stuff+ neutral": "m_stuff", "Stuff+ type_adj": "m_type_adj", "Pitching+ neutral": "m_pitching",
       "RV observado": "m_rv", "RV ajustado": "m_rv_adj"}


def cluster_boot(pitchers, B=B_BOOT, seed=SEED):
    """Matriz B × n de pesos de remuestreo por pitcher (cluster bootstrap)."""
    r = np.random.default_rng(seed)
    u, inv = np.unique(pitchers, return_inverse=True)
    W = np.zeros((B, len(u)))
    np.add.at(W, (np.repeat(np.arange(B), len(u)), r.integers(0, len(u), size=(B, len(u))).ravel()), 1)
    return W[:, inv]


def wcorr_rows(x, y, W):
    sw = W.sum(1, keepdims=True)
    mx, my = (W * x).sum(1, keepdims=True) / sw, (W * y).sum(1, keepdims=True) / sw
    cov = (W * (x - mx) * (y - my)).sum(1)
    return cov / np.sqrt((W * (x - mx) ** 2).sum(1) * (W * (y - my) ** 2).sum(1))


def ic(a):
    return [round(float(np.nanpercentile(a, 2.5)), 3), round(float(np.nanpercentile(a, 97.5)), 3)]


def resid(y, x):
    """Residuo de y sobre x (con intercepto): ajuste por entorno."""
    X = np.column_stack([np.ones_like(x), x])
    return y - X @ np.linalg.lstsq(X, y, rcond=None)[0]


# ---------------------------------------------------------------------------
# 1. Prueba de mitades por juego (y 2a: con stuff_type_adj)
# ---------------------------------------------------------------------------
cols = list(MET.values()) + ["ext"]
gj = d.groupby(["ps", "game_anon_id"]).agg(n=("m_rv", "size"), **{c: (c, "sum") for c in cols}).reset_index()
info = gj.groupby("ps").agg(n_ps=("n", "sum"), juegos=("game_anon_id", "size"))
ok_ps = info.index[(info["n_ps"] >= MIN_PS) & (info["juegos"] >= MIN_JUEGOS)]
gj = gj[gj["ps"].isin(ok_ps)].reset_index(drop=True)
ps_list = np.array(sorted(ok_ps))
ps_code = pd.Categorical(gj["ps"], categories=ps_list).codes
ps_pid = np.array([p.split("|")[0] for p in ps_list])
W1 = cluster_boot(ps_pid)
res1 = {m: {"crudo": [], "ajustado": [], "boot_crudo": [], "boot_ajustado": []} for m in MET}
rng = np.random.default_rng(SEED)
for r in range(REPS):
    key = rng.random(len(gj))
    rank = pd.Series(key).groupby(ps_code).rank(method="first").to_numpy()
    n_j = np.bincount(ps_code)[ps_code]
    en_a = rank <= np.floor(n_j / 2)
    sums = {}
    for half, mask in [("A", en_a), ("B", ~en_a)]:
        g_ = gj[mask].groupby(ps_code[mask])[["n"] + cols].sum().reindex(range(len(ps_list)))
        sums[half] = g_
    yB = (sums["B"]["m_rv"] / sums["B"]["n"]).to_numpy()
    extB = (sums["B"]["ext"] / sums["B"]["n"]).to_numpy()
    yB_adj = resid(yB, extB)
    for m, c in MET.items():
        xA = (sums["A"][c] / sums["A"]["n"]).to_numpy()
        res1[m]["crudo"].append(np.corrcoef(xA, yB)[0, 1])
        res1[m]["ajustado"].append(np.corrcoef(xA, yB_adj)[0, 1])
        res1[m]["boot_crudo"].append(wcorr_rows(xA, yB, W1))
        res1[m]["boot_ajustado"].append(wcorr_rows(xA, yB_adj, W1))
prueba1 = []
for m in MET:
    prueba1.append({"metrica": m, "pitcher_temporadas": len(ps_list),
                    "r_crudo": round(float(np.mean(res1[m]["crudo"])), 3),
                    "ic95_crudo": ic(np.mean(res1[m]["boot_crudo"], axis=0)),
                    "r_ajustado_entorno": round(float(np.mean(res1[m]["ajustado"])), 3),
                    "ic95_ajustado": ic(np.mean(res1[m]["boot_ajustado"], axis=0))})
prueba1 = pd.DataFrame(prueba1)
prueba1.to_csv(OUT_REP / "prueba_mitades_por_juego.csv", index=False)
LOG["prueba_mitades_por_juego"] = prueba1.to_dict("records")
log("1. Mitades por juego:\n" + prueba1.to_string(index=False))

# 2b. Año siguiente (misma definición que Día 5: >= 200 pitches en t y t+1)
g = d.groupby(["pitcher_anon_id", "year"]).agg(n=("m_rv", "size"), **{c: (c, "mean") for c in MET.values()})
g = g[g["n"] >= MIN_N_STAB].reset_index()
pares = []
for y0 in sorted(g["year"].unique()):
    a = g[g.year == y0].set_index("pitcher_anon_id")
    b = g[g.year == y0 + 1].set_index("pitcher_anon_id")
    mm = a.join(b, lsuffix="_t", rsuffix="_t1", how="inner")
    if len(mm):
        pares.append(mm.assign(par=f"{y0}->{y0 + 1}").reset_index())
pares = pd.concat(pares, ignore_index=True)
Wp = cluster_boot(pares["pitcher_anon_id"].to_numpy(), seed=SEED + 1)
anio = []
for m, c in MET.items():
    x, y = pares[f"{c}_t"].to_numpy(), pares["m_rv_t1"].to_numpy()
    fila = {"metrica": m, "pares": len(pares), "r": round(float(np.corrcoef(x, y)[0, 1]), 3),
            "ic95": ic(wcorr_rows(x, y, Wp))}
    for par, mm in pares.groupby("par"):
        fila[f"r_{par}"] = round(float(np.corrcoef(mm[f"{c}_t"], mm["m_rv_t1"])[0, 1]), 3)
    anio.append(fila)
anio = pd.DataFrame(anio)
anio.to_csv(OUT_REP / "anio_siguiente.csv", index=False)
LOG["anio_siguiente"] = anio.to_dict("records")
log("2b. Año siguiente:\n" + anio.to_string(index=False))

# ---------------------------------------------------------------------------
# 3. Proyección combinada con pesos que dependen de log(n)
# ---------------------------------------------------------------------------
FEATS = ["m_stuff", "m_pitching", "m_rv_adj"]
NOMBRE = {"m_stuff": "Stuff+ neutral", "m_pitching": "Pitching+ neutral", "m_rv_adj": "RV ajustado"}
filas = []
# (a) Dentro de la temporada: N pitches al azar -> RV del resto (pitcher-temporadas con >= 400 pitches)
idx_ps = d.groupby("ps").indices
vals = {c: d[c].to_numpy(float) for c in FEATS}
meta = d.groupby("ps").agg(pitcher=("pitcher_anon_id", "first"), year=("year", "first"),
                           season_split=("season_split", "first"), fold=("pitcher_fold", "first"))
for j, (k, ix) in enumerate(sorted(idx_ps.items())):
    if len(ix) < MIN_CURVA:
        continue
    for s in range(DRAWS):
        perm = np.random.default_rng([SEED, j, s]).permutation(ix)  # semilla fija (hash() no es reproducible)
        for n in NS:
            a, b = perm[:n], perm[n:]
            filas.append({"ps": k, "draw": s, "N": n, "n_A": n, "tipo": "dentro",
                          **{c: vals[c][a].mean() for c in FEATS}, "y": vals["m_rv_adj"][b].mean()})
# (b) Temporada completa: toda la temporada t -> RV(t+1)
for _, r_ in pares.iterrows():
    filas.append({"ps": f"{r_['pitcher_anon_id']}|{r_['year_t'] if 'year_t' in r_ else ''}", "draw": 0,
                  "N": "temporada", "n_A": r_["n_t"], "tipo": "anio_siguiente",
                  **{c: r_[f"{c}_t"] for c in FEATS}, "y": r_["m_rv_adj_t1"], "par": r_["par"],
                  "pitcher": r_["pitcher_anon_id"]})
P = pd.DataFrame(filas)
P["pitcher"] = P["pitcher"].fillna(P["ps"].str.split("|").str[0])
P = P.join(meta[["year", "season_split", "fold"]], on="ps")
# Split de temporada: dentro -> año del pitcher-temporada; año siguiente -> el par (2024->25 train, 2025->26 test)
P["split_temp"] = np.where(P["tipo"] == "anio_siguiente", np.where(P.get("par") == "2025->2026", "test", "train"),
                           np.where(P["year"] == 2026, "test", "train"))
fold_p = d.groupby("pitcher_anon_id")["pitcher_fold"].first()
P["fold"] = P["pitcher"].map(fold_p)
P["logn"] = np.log(P["n_A"].astype(float))
log(f"3. Filas para la proyección: {len(P):,}")


def design(df, mu, sd):
    """Features estandarizadas (con las medias/SD del train) e interacciones con log(n) centrado."""
    Z = {c: (df[c].to_numpy(float) - mu[c]) / sd[c] for c in FEATS}
    L = df["logn"].to_numpy() - mu["logn"]
    cols_ = [np.ones(len(df)), L] + [Z[c] for c in FEATS] + [Z[c] * L for c in FEATS]
    return np.column_stack(cols_)


def fit(df, nonneg=True):
    """OLS. Con nonneg, el peso efectivo de cada métrica (a + c·L, lineal en L = log n centrado) se restringe a
    >= 0 en todo el rango de n [50, n máx. del train]: como es lineal, basta con que lo sea en ambos extremos.
    Se reparametriza por el peso en cada extremo (u, v >= 0) y se resuelve con mínimos cuadrados acotados."""
    mu = {c: float(df[c].mean()) for c in FEATS + ["logn"]}
    sd = {c: float(df[c].std()) for c in FEATS}
    X = design(df, mu, sd)
    y = df["y"].to_numpy(float)
    if not nonneg:
        return {"mu": mu, "sd": sd, "beta": np.linalg.lstsq(X, y, rcond=None)[0].tolist(), "nonneg": False}
    lmin, lmax = np.log(min(NS)) - mu["logn"], float(df["logn"].max()) - mu["logn"]
    D = lmax - lmin
    L = X[:, 1]
    Z = X[:, 2:5]
    Xr = np.column_stack([X[:, 0], L] + [Z[:, i] * (lmax - L) / D for i in range(3)]
                         + [Z[:, i] * (L - lmin) / D for i in range(3)])
    lb = [-np.inf, -np.inf] + [0.0] * 6
    th = lsq_linear(Xr, y, bounds=(lb, [np.inf] * 8)).x
    u, v = np.maximum(th[2:5], 0), np.maximum(th[5:8], 0)  # quita la tolerancia numérica (~1e-5)
    a, c = (u * lmax - v * lmin) / D, (v - u) / D
    return {"mu": mu, "sd": sd, "beta": [float(th[0]), float(th[1]), *map(float, a), *map(float, c)],
            "nonneg": True, "logn_rango": [float(lmin + mu["logn"]), float(lmax + mu["logn"])]}


def predict(model, df):
    return design(df, model["mu"], model["sd"]) @ np.array(model["beta"])


def pesos(model, n):
    """Peso efectivo de cada métrica (carreras por pitch por 1 SD de la métrica) para una muestra de n."""
    b = np.array(model["beta"])
    L = np.log(n) - model["mu"]["logn"]
    return {NOMBRE[c]: float(b[2 + i] + b[5 + i] * L) for i, c in enumerate(FEATS)}


preds = {}
m_season = fit(P[P["split_temp"] == "train"])
m_season_libre = fit(P[P["split_temp"] == "train"], nonneg=False)
preds["temporada"] = P[P["split_temp"] == "test"].assign(pred=lambda x: predict(m_season, x),
                                                         pred_libre=lambda x: predict(m_season_libre, x))
partes = []
for k in range(N_FOLDS):
    tr, te = P[P["fold"].notna() & (P["fold"] != k)], P[P["fold"] == k]
    partes.append(te.assign(pred=predict(fit(tr), te), pred_libre=predict(fit(tr, nonneg=False), te)))
preds["pitcher"] = pd.concat(partes)


def eval_split(df):
    out = []
    for n in NS + ["temporada"]:
        sub = df[df["N"].astype(str) == str(n)]
        if sub["pitcher"].nunique() < 20:
            continue
        Wb = cluster_boot(sub["pitcher"].to_numpy(), B=500, seed=SEED + 3)
        fila = {"N": str(n), "pitcher_temporadas": int(sub["ps"].nunique())}
        for nombre, c in [("Combinada", "pred"), ("Combinada sin restricción", "pred_libre")] + \
                [(NOMBRE[c], c) for c in FEATS]:
            rs, bs = [], []
            for s, g_ in sub.groupby("draw"):
                o = (sub["draw"] == s).to_numpy()
                rs.append(np.corrcoef(g_[c], g_["y"])[0, 1])
                bs.append(wcorr_rows(sub[c].to_numpy() * 1.0, sub["y"].to_numpy(), Wb * o))
            fila[nombre] = round(float(np.mean(rs)), 3)
            fila[nombre + "_ic"] = ic(np.mean(bs, axis=0))
        fila["mejor_sola"] = max([NOMBRE[c] for c in FEATS], key=lambda k: fila[k])
        fila["gana_combinada"] = bool(fila["Combinada"] >= fila[fila["mejor_sola"]])
        fila["cambio_por_restriccion"] = round(fila["Combinada"] - fila["Combinada sin restricción"], 3)
        out.append(fila)
    return pd.DataFrame(out)


comp = {}
for sp_, df_ in preds.items():
    comp[sp_] = eval_split(df_)
    comp[sp_].to_csv(OUT_REP / f"proyeccion_vs_metricas_{sp_}.csv", index=False)
    log(f"3. Validación {sp_}:\n" + comp[sp_][["N", "pitcher_temporadas", "Combinada", "Combinada sin restricción",
                                              "Stuff+ neutral", "Pitching+ neutral", "RV ajustado",
                                              "gana_combinada"]].to_string(index=False))
LOG["proyeccion"] = {k: v.to_dict("records") for k, v in comp.items()}
gana = all(comp[s]["gana_combinada"].all() for s in comp)
LOG["proyeccion_gana"] = bool(gana)

# Modelo final con todos los datos, pesos efectivos por N
m_final = fit(P)
m_final_libre = fit(P, nonneg=False)
LOG["pesos_efectivos_sin_restriccion"] = [{"N": n, **{k: round(v, 5) for k, v in pesos(m_final_libre, n).items()}}
                                          for n in [50, 100, 200, 300, 500, 1000, 2000]]
N_MAX = int(np.floor(np.exp(m_final["logn_rango"][1])))  # mayor n observado: no se extrapola más allá
NS_PESOS = [50, 100, 200, 300, 500, 1000, N_MAX]
tabla_pesos = pd.DataFrame([{"N": n, **pesos(m_final, n)} for n in NS_PESOS]).round(4)
for c in ["Stuff+ neutral", "Pitching+ neutral", "RV ajustado"]:
    tabla_pesos[f"{c} (%)"] = (tabla_pesos[c].abs() / tabla_pesos[["Stuff+ neutral", "Pitching+ neutral",
                                                                   "RV ajustado"]].abs().sum(axis=1) * 100).round(1)
tabla_pesos.to_csv(OUT_REP / "pesos_efectivos.csv", index=False)
LOG["pesos_efectivos"] = tabla_pesos.to_dict("records")
LOG["coeficientes_finales"] = {"beta": m_final["beta"], "mu": m_final["mu"], "sd": m_final["sd"],
                               "nonneg": True, "logn_rango": m_final["logn_rango"],
                               "orden": ["intercepto", "logn"] + [f"z_{c}" for c in FEATS]
                               + [f"z_{c}*logn" for c in FEATS]}
log("Pesos efectivos:\n" + tabla_pesos.to_string(index=False))

# Gráfica de pesos efectivos
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

COL = {"Stuff+ neutral": "#2a78d6", "Pitching+ neutral": "#eb6834", "RV ajustado": "#1baf7a"}
MARK = {"Stuff+ neutral": "o", "Pitching+ neutral": "s", "RV ajustado": "^"}
INK, INK2, MUTED, GRID, AXIS, SURF = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7", "#fcfcfb"
ngrid = np.exp(np.linspace(np.log(50), np.log(N_MAX), 60))
fig, ax = plt.subplots(figsize=(8, 5), dpi=150)
fig.patch.set_facecolor(SURF)
ax.set_facecolor(SURF)
fin = {}
for m in COL:
    w = [pesos(m_final, n)[m] * 1000 for n in ngrid]
    ax.plot(ngrid, w, color=COL[m], linewidth=2, label=m)
    wn = [pesos(m_final, n)[m] * 1000 for n in NS_PESOS]
    ax.plot(NS_PESOS, wn, linestyle="none", marker=MARK[m], markersize=7, color=COL[m],
            markeredgecolor=SURF, markeredgewidth=1.5)
    fin[m] = w[-1]
pos, prev = {}, None
for m in sorted(fin, key=fin.get):
    y = fin[m] if prev is None else max(fin[m], prev + 0.06 * (max(fin.values()) - min(fin.values()) + 1e-9))
    pos[m], prev = y, y
for m, y in pos.items():
    ax.annotate(f"{m}  {abs(fin[m]) if abs(fin[m]) < 0.005 else fin[m]:.2f}", xy=(N_MAX, fin[m]),
                xytext=(N_MAX * 1.07, y), textcoords="data", va="center",
                fontsize=9, color=INK)
ax.set_xscale("log")
ax.set_xticks(NS_PESOS)
ax.set_xticklabels([str(n) for n in NS_PESOS])
ax.set_xlim(40, N_MAX * 2.6)
ax.axhline(0, color=AXIS, linewidth=1)
ax.set_xlabel("Pitches con los que se calcula cada métrica (N, escala log)", color=INK2)
ax.set_ylabel("Peso efectivo (milésimas de carrera por pitch por 1 DE)", color=INK2)
fig.suptitle("¿Cuánto pesa cada métrica en la proyección según el tamaño de muestra?", x=0.015, ha="left",
             color=INK, fontsize=12, y=0.975)
fig.text(0.015, 0.915, "Pesos ≥ 0 · RV ajustado por entorno · N ≤ 300: resto de la temporada; "
         "temporada completa: año siguiente", ha="left", fontsize=8, color=MUTED)
ax.grid(axis="y", color=GRID, linewidth=0.8)
for s_ in ["top", "right"]:
    ax.spines[s_].set_visible(False)
for s_ in ["left", "bottom"]:
    ax.spines[s_].set_color(AXIS)
ax.tick_params(colors=MUTED)
ax.legend(frameon=False, loc="upper left", fontsize=9, labelcolor=INK)
fig.tight_layout(rect=(0, 0, 1, 0.9))
fig.savefig(OUT_REP / "pesos_efectivos.png", facecolor=SURF)
plt.close(fig)

# ---------------------------------------------------------------------------
# Salida por pitcher-temporada (+ proyeccion_plus si la combinada gana)
# ---------------------------------------------------------------------------
ps_out = d.groupby(["pitcher_anon_id", "year"]).agg(
    n=("run_value", "size"), stuff_plus_neutral=("stuff_plus_neutral", "mean"),
    stuff_type_adj=("stuff_type_adj", "mean"), pitching_plus_neutral=("pitching_plus_neutral", "mean"),
    rv_por_pitch=("run_value", "mean"), rv_adj_por_pitch=("m_rv_adj", "mean"),
    pct_extrema=("ext", "mean")).reset_index()
coefs = {"modelo": "RV_ajustado_siguiente ~ z(Stuff+ neutral) + z(Pitching+ neutral) + z(RV ajustado) "
                   "+ interacciones con log(n); pesos efectivos >= 0",
         "signo": "Stuff+ y Pitching+ entran como −plus; RV ajustado en carreras por pitch",
         "rv_ajustado": "run_value − media de la liga por (temporada, categoría de altitud); ver medias_entorno",
         "medias_entorno": LOG["media_rv_por_entorno"], **LOG["coeficientes_finales"], "gana_validacion": bool(gana)}
# La proyección se calcula siempre; gana_validacion indica si superó a la mejor métrica sola en todos los N.
if True:
    tmp = pd.DataFrame({"m_stuff": -ps_out["stuff_plus_neutral"], "m_pitching": -ps_out["pitching_plus_neutral"],
                        "m_rv_adj": ps_out["rv_adj_por_pitch"],
                        # igual que project(): n acotado al rango observado [50, n máx.]
                        "logn": np.clip(np.log(ps_out["n"].astype(float)), *m_final["logn_rango"])})
    ps_out["proyeccion_rv"] = predict(m_final, tmp)
    ref = ps_out.loc[ps_out["n"] >= MIN_PS, "proyeccion_rv"]
    coefs["plus"] = {"mean": float(ref.mean()), "sd": float(ref.std()),
                     "referencia": f"proyección de pitcher-temporadas con >= {MIN_PS} pitches"}
    ps_out["proyeccion_plus"] = 100 - 10 * (ps_out["proyeccion_rv"] - coefs["plus"]["mean"]) / coefs["plus"]["sd"]
    LOG["proyeccion_plus_resumen"] = ps_out.loc[ps_out["n"] >= MIN_PS, "proyeccion_plus"].describe().round(2).to_dict()
    LOG["top10_proyeccion_2026"] = ps_out[(ps_out["year"] == 2026) & (ps_out["n"] >= MIN_PS)].sort_values(
        "proyeccion_plus", ascending=False).head(10).round(3).to_dict("records")
(DATA / "projection_coefs.json").write_text(json.dumps(coefs, indent=1), encoding="utf-8")
ps_out.to_parquet(DATA / "pitcher_season_metrics.parquet", index=False)
LOG["tiempo_min"] = round((time.time() - T0) / 60, 1)
(ROOT / "reports" / "dia5b_log.json").write_text(json.dumps(LOG, ensure_ascii=False, indent=1, default=str),
                                                 encoding="utf-8")
log(f"Listo. La combinada gana en ambas validaciones: {gana}")
