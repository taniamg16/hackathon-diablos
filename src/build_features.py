"""
Día 3 - Features, traducción de movimiento por altitud, particiones y baselines. Hackathon ISAC 2026, Stuff+.

Uso (desde la carpeta del proyecto):
    python src/build_features.py

Entradas: data/processed/stuff_clean.parquet, stuff_targets.parquet, splits.parquet (Días 1-2)
Genera:
    data/processed/stuff_features.parquet   PitchUID + features de Stuff+, Location+ y Pitching+
    data/processed/feature_list.csv         feature, descripción, modelos
    data/processed/movement_translation.csv factores de traducción de movimiento por altitud
    data/processed/splits.parquet           + park_split
    data/processed/vaa_haa_coefs.csv        coeficientes del ajuste de VAA/HAA por ubicación
    reports/dia3/*.csv                      tablas del reporte
    reports/dia3_log.json                   todos los números del reporte
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval_utils import (CLASSES, COUNTS, SPLITS, load_eval_frame, predict_by_split, rv_metrics,  # noqa: E402
                        cls_metrics, stability)

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed"
OUT_REP = ROOT / "reports" / "dia3"
OUT_REP.mkdir(parents=True, exist_ok=True)
LOG = {}
SEED = 2026
FB_TYPES = ["Four-Seam", "Sinker"]
MIN_FB_ALT = 15
MIN_PAIR = 15
TIPOS = ["Four-Seam", "Sinker", "Cutter", "Slider", "Curveball", "Changeup", "Splitter"]


def log(msg):
    print(msg, flush=True)


for f_, paso in [("stuff_clean.parquet", "clean_data.py"), ("stuff_targets.parquet", "build_targets.py"),
                 ("splits.parquet", "build_targets.py"), ("run_values.csv", "build_targets.py")]:
    if not (DATA / f_).exists():
        raise SystemExit(f"Falta data/processed/{f_}: corre primero `python src/{paso}` "
                         "(el pipeline empieza con modelo/stuff_model_df.parquet de ISAC).")

COLS = ["PitchUID", "year", "pitcher_anon_id", "PitcherThrows", "BatterSide", "altitude_category", "AutoPitchType",
        "RelSpeed", "SpinRate", "SpinAxis_arm", "InducedVertBreak", "HB_arm", "RelHeight", "RelSide_arm",
        "Extension", "VertApprAngle", "HorzApprAngle_arm", "SpeedDrop", "PlateLocHeight", "PlateLocSide",
        "Balls", "Strikes", "valid_physics"]
df = pd.read_parquet(DATA / "stuff_clean.parquet", columns=COLS)
for c in ["PitcherThrows", "BatterSide", "altitude_category", "AutoPitchType"]:
    df[c] = df[c].astype(str)
log(f"Limpio: {len(df):,} pitches")

# ---------------------------------------------------------------------------
# Paso 5 (primero, porque las evaluaciones lo usan). park_split y verificación de folds
# ---------------------------------------------------------------------------
sp = pd.read_parquet(DATA / "splits.parquet")
sp = sp[["PitchUID", "season_split", "pitcher_fold"]].merge(
    df[["PitchUID", "altitude_category", "pitcher_anon_id"]], on="PitchUID", how="left", validate="1:1")
sp["park_split"] = np.where(sp["altitude_category"].eq("Extreme Altitude"), "test", "train")
folds_por_pitcher = sp.dropna(subset=["pitcher_anon_id"]).groupby("pitcher_anon_id")["pitcher_fold"].nunique()
LOG["splits"] = {
    "park_split": sp["park_split"].value_counts().to_dict(),
    "pitchers_en_mas_de_un_fold": int((folds_por_pitcher > 1).sum()),
    "pitchers_con_fold": int(folds_por_pitcher.size),
    "pitches_sin_fold": int(sp["pitcher_fold"].isna().sum()),
    "pitchers_en_train_y_test_park": int(sp.groupby("pitcher_anon_id")["park_split"].nunique().gt(1).sum()),
}
assert LOG["splits"]["pitchers_en_mas_de_un_fold"] == 0, "Un pitcher aparece en más de un fold"
sp[["PitchUID", "season_split", "pitcher_fold", "park_split"]].to_parquet(DATA / "splits.parquet", index=False)
log(f"Paso 5: park_split {LOG['splits']['park_split']}; pitchers en >1 fold: 0")
train_season = df["PitchUID"].map(sp.set_index("PitchUID")["season_split"]).eq("train")

# ---------------------------------------------------------------------------
# Paso 1. Features físicas
# ---------------------------------------------------------------------------
f = df[["PitchUID"]].copy()
for c in ["RelSpeed", "SpinRate", "InducedVertBreak", "HB_arm", "RelHeight", "RelSide_arm", "Extension"]:
    f[c] = df[c]
rad = np.radians(df["SpinAxis_arm"])
f["SpinAxis_sin"] = np.sin(rad)
f["SpinAxis_cos"] = np.cos(rad)
# Eje inferido por el movimiento, en la misma convención que SpinAxis (180 = backspin puro, movimiento hacia arriba)
f["axis_movement"] = (180 + np.degrees(np.arctan2(df["HB_arm"], df["InducedVertBreak"]))) % 360
f["axis_deviation"] = (f["axis_movement"] - df["SpinAxis_arm"] + 180) % 360 - 180
f["TotalBreak"] = np.hypot(df["InducedVertBreak"], df["HB_arm"])
f["arm_angle"] = np.degrees(np.arctan2(df["RelHeight"], df["RelSide_arm"]))

# VAA / HAA ajustados por ubicación: regresión por tipo (solo train de temporada y física válida).
# Decisión: HAA se ajusta con PlateLocSide al lado del brazo (signo invertido para zurdos), igual que HAA_arm.
side_arm = np.where(df["PitcherThrows"].eq("Left"), -df["PlateLocSide"], df["PlateLocSide"])
coefs = []
f["VAA_adj"] = np.nan
f["HAA_adj"] = np.nan
for tipo in TIPOS:
    m = df["AutoPitchType"].eq(tipo)
    fit = m & train_season & df["valid_physics"]
    for out_col, ycol, x in [("VAA_adj", "VertApprAngle", df["PlateLocHeight"].to_numpy()),
                             ("HAA_adj", "HorzApprAngle_arm", side_arm)]:
        xf, yf = x[fit.to_numpy()], df.loc[fit, ycol].to_numpy()
        b, a = np.polyfit(xf, yf, 1)
        x_mean, y_mean = xf.mean(), yf.mean()
        r2 = 1 - np.var(yf - (a + b * xf)) / np.var(yf)
        # Valor del ángulo llevado a la ubicación media del tipo = residuo + media del tipo (mismo orden que el residuo)
        f.loc[m, out_col] = df.loc[m, ycol] - b * (x[m.to_numpy()] - x_mean)
        coefs.append({"AutoPitchType": tipo, "angulo": ycol, "x": "PlateLocHeight" if out_col == "VAA_adj"
                      else "PlateLocSide_arm", "pendiente": b, "intercepto": a, "x_media_train": x_mean,
                      "y_media_train": y_mean, "r2": r2, "n_train": int(fit.sum())})
coefs = pd.DataFrame(coefs).round(5)
coefs.to_csv(DATA / "vaa_haa_coefs.csv", index=False)
LOG["vaa_haa_coefs"] = coefs.to_dict("records")

# ---------------------------------------------------------------------------
# Paso 2. Features de arsenal (pitcher-temporada)
# ---------------------------------------------------------------------------
ps = ["pitcher_anon_id", "year"]
cnt = df.dropna(subset=["pitcher_anon_id"]).groupby(ps + ["AutoPitchType"]).size().unstack(fill_value=0)
for t in TIPOS:
    if t not in cnt:
        cnt[t] = 0
fb_main = pd.Series(np.where(cnt[FB_TYPES].max(axis=1) > 0, cnt[FB_TYPES].idxmax(axis=1),
                             np.where(cnt["Cutter"] > 0, "Cutter", None)), index=cnt.index, name="fb_type")
fb_main = fb_main.where(fb_main.notna())
LOG["recta_principal"] = fb_main.value_counts(dropna=False).rename(lambda x: str(x)).to_dict()
fb_main.rename(index=str).reset_index().to_csv(OUT_REP / "recta_principal_pitcher_temporada.csv", index=False)

d = df.merge(fb_main.reset_index(), on=ps, how="left")
REF = ["RelSpeed", "InducedVertBreak", "HB_arm", "RelHeight", "RelSide_arm"]
fbp = d[d["AutoPitchType"].eq(d["fb_type"]) & d["valid_physics"]]
ref_alt = fbp.groupby(ps + ["altitude_category"])[REF].agg(["mean", "size"])
ref_alt_n = ref_alt[("RelSpeed", "size")].rename("n_alt")
ref_alt = ref_alt.xs("mean", axis=1, level=1)
ref_sea = fbp.groupby(ps)[REF].mean()
ra = d[ps + ["altitude_category"]].join(ref_alt.add_suffix("_ra"), on=ps + ["altitude_category"]) \
    .join(ref_alt_n, on=ps + ["altitude_category"])
rs = d[ps].join(ref_sea.add_suffix("_rs"), on=ps)
usa_alt = ra["n_alt"].fillna(0) >= MIN_FB_ALT
ref = pd.DataFrame({c: np.where(usa_alt, ra[f"{c}_ra"], rs[f"{c}_rs"]) for c in REF}, index=d.index)
LOG["referencia_recta"] = {"pitches_con_ref_misma_altitud": int(usa_alt.sum()),
                           "pitches_con_ref_temporada": int((~usa_alt & ref["RelSpeed"].notna()).sum()),
                           "pitches_sin_ref": int(ref["RelSpeed"].isna().sum())}

f["no_fb"] = np.where(d["pitcher_anon_id"].isna(), np.nan, d["fb_type"].isna().astype(float))
f["velo_diff_vs_fb"] = d["RelSpeed"] - ref["RelSpeed"]
f["ivb_diff_vs_fb"] = d["InducedVertBreak"] - ref["InducedVertBreak"]
f["hb_diff_vs_fb"] = d["HB_arm"] - ref["HB_arm"]
f["release_dist_vs_fb"] = np.hypot(d["RelHeight"] - ref["RelHeight"], d["RelSide_arm"] - ref["RelSide_arm"])
es_fb = d["AutoPitchType"].eq(d["fb_type"])
for c in ["velo_diff_vs_fb", "ivb_diff_vs_fb", "hb_diff_vs_fb", "release_dist_vs_fb"]:
    f.loc[es_fb, c] = 0.0
uso = cnt.div(cnt.sum(axis=1), axis=0).stack().rename("pitch_usage_pct") * 100
f["pitch_usage_pct"] = d.join(uso, on=ps + ["AutoPitchType"])["pitch_usage_pct"].to_numpy()

san = pd.concat([f[["velo_diff_vs_fb", "ivb_diff_vs_fb", "hb_diff_vs_fb", "release_dist_vs_fb",
                    "pitch_usage_pct"]], d[["AutoPitchType", "fb_type"]]], axis=1)
sanity = san.groupby(["fb_type", "AutoPitchType"])[["velo_diff_vs_fb", "ivb_diff_vs_fb", "hb_diff_vs_fb",
                                                    "release_dist_vs_fb", "pitch_usage_pct"]].median().round(2)
sanity["n"] = san.groupby(["fb_type", "AutoPitchType"]).size()
sanity_tipo = san[~san["AutoPitchType"].eq(san["fb_type"])].groupby("AutoPitchType")[
    ["velo_diff_vs_fb", "ivb_diff_vs_fb", "hb_diff_vs_fb", "release_dist_vs_fb", "pitch_usage_pct"]].median().round(2)
sanity.to_csv(OUT_REP / "arsenal_sanity_por_recta.csv")
sanity_tipo.to_csv(OUT_REP / "arsenal_sanity_por_tipo.csv")
LOG["arsenal_sanity_por_tipo"] = sanity_tipo.reset_index().to_dict("records")
log("Paso 2: mediana de diferencias vs recta (pitches que no son la recta principal)\n" + sanity_tipo.to_string())

# Categóricas y ubicación (para Location+ / Pitching+)
for c in ["AutoPitchType", "PitcherThrows", "BatterSide", "altitude_category"]:
    f[c] = df[c].astype("category")
f["PlateLocHeight"] = df["PlateLocHeight"]
f["PlateLocSide"] = df["PlateLocSide"]
f["Balls"] = df["Balls"].astype("int8")
f["Strikes"] = df["Strikes"].astype("int8")

# ---------------------------------------------------------------------------
# Paso 3. Conjuntos de features
# ---------------------------------------------------------------------------
FISICAS = {
    "RelSpeed": "Velocidad al soltar (mph)", "SpinRate": "Giro (rpm)",
    "InducedVertBreak": "Quiebre vertical inducido (in)", "HB_arm": "Quiebre horizontal al lado del brazo (in)",
    "RelHeight": "Altura de soltado (ft)", "RelSide_arm": "Lado de soltado al lado del brazo (ft)",
    "Extension": "Extensión (ft)",
    # Día 4, Paso 0: SpinAxis_sin/cos y axis_deviation salen de los modelos. SpinAxis se infiere del
    # movimiento en este Trackman (Día 3), así que repite IVB/HB. Se conservan en el parquet como diagnóstico.
    "TotalBreak": "Movimiento total sqrt(IVB² + HB²) (in)",
    "arm_angle": "Ángulo de brazo atan2(RelHeight, RelSide_arm) (grados)",
    "VAA_adj": "Ángulo vertical de llegada ajustado por PlateLocHeight (grados, a la altura media del tipo)",
    "HAA_adj": "Ángulo horizontal de llegada (brazo) ajustado por PlateLocSide al brazo (grados)"}
ARSENAL = {
    "velo_diff_vs_fb": "RelSpeed − recta principal (mph; misma altitud si ≥15 rectas)",
    "ivb_diff_vs_fb": "IVB − recta principal (in)", "hb_diff_vs_fb": "HB_arm − recta principal (in)",
    "release_dist_vs_fb": "Distancia del punto de salida vs recta (ft, efecto túnel)",
    "pitch_usage_pct": "% de uso del tipo en el pitcher-temporada",
    "no_fb": "1 si el pitcher-temporada no tiene Four-Seam, Sinker ni Cutter"}
CATEG = {"AutoPitchType": "Tipo de pitch", "PitcherThrows": "Mano del pitcher", "BatterSide": "Lado del bateador",
         "altitude_category": "Categoría de altitud (ajuste)"}
LOCAL = {"PlateLocHeight": "Altura al cruzar el plato (ft)", "PlateLocSide": "Lado al cruzar el plato (ft)",
         "Balls": "Bolas antes del pitch", "Strikes": "Strikes antes del pitch"}
stuff = list(FISICAS) + list(ARSENAL) + list(CATEG)
location = list(LOCAL) + ["BatterSide", "PitcherThrows", "AutoPitchType", "altitude_category"]
pitching = list(dict.fromkeys(stuff + location))
desc = {**FISICAS, **ARSENAL, **CATEG, **LOCAL}
fl = pd.DataFrame([{"feature": c, "descripcion": desc[c],
                    "grupo": ("fisica" if c in FISICAS else "arsenal" if c in ARSENAL else
                              "categorica" if c in CATEG else "ubicacion_conteo"),
                    "tipo": "categorica" if c in CATEG else "numerica",
                    "modelos": "|".join(m for m, s in [("Stuff+", stuff), ("Location+", location),
                                                       ("Pitching+", pitching)] if c in s)}
                   for c in pitching])
fl.to_csv(DATA / "feature_list.csv", index=False, encoding="utf-8-sig")
PROHIBIDAS = ["anon_id", "year", "PitchUID", "run_value", "outcome_class", "PitchCall", "play_result", "ExitSpeed"]
assert not any(p in c for c in pitching for p in PROHIBIDAS)
LOG["n_features"] = {"Stuff+": len(stuff), "Location+": len(location), "Pitching+": len(pitching)}
log(f"Paso 3: features {LOG['n_features']}")

# Columnas extra que no son features: diagnóstico del eje y recta principal (la usa score_at_altitude)
DIAG = ["SpinAxis_sin", "SpinAxis_cos", "axis_deviation", "axis_movement"]
f["fb_type"] = d["fb_type"].astype("category").to_numpy()
f = f[["PitchUID"] + pitching + DIAG + ["fb_type"]]
f.to_parquet(DATA / "stuff_features.parquet", index=False)

# Perfil de features
num = [c for c in pitching if c not in CATEG] + DIAG
perf = f[num].describe(percentiles=[.05, .5, .95]).T[["mean", "std", "5%", "50%", "95%"]]
perf["pct_faltantes"] = f[num].isna().mean() * 100
perf.round(3).to_csv(OUT_REP / "perfil_features.csv")
LOG["perfil_features"] = perf.round(3).reset_index().rename(columns={"index": "feature"}).to_dict("records")
axd = pd.concat([f["axis_deviation"], df["AutoPitchType"]], axis=1).groupby("AutoPitchType")["axis_deviation"] \
    .describe(percentiles=[.1, .5, .9])[["count", "mean", "std", "10%", "50%", "90%"]].round(2)
axd.to_csv(OUT_REP / "axis_deviation_por_tipo.csv")
LOG["axis_deviation_por_tipo"] = axd.reset_index().to_dict("records")

# ---------------------------------------------------------------------------
# Paso 4. Traducción de movimiento por altitud
# ---------------------------------------------------------------------------
rng = np.random.default_rng(SEED)
B = 2000
VARS = ["InducedVertBreak", "HB_arm", "RelSpeed", "SpinRate", "SpeedDrop", "VAA_adj", "HAA_adj"]
# Día 5: VAA_adj y HAA_adj también se traducen (cambio aditivo en grados, mismos pares)
df["VAA_adj"] = f["VAA_adj"].to_numpy()
df["HAA_adj"] = f["HAA_adj"].to_numpy()
v = df[df["valid_physics"] & df["pitcher_anon_id"].notna()]
g = v.groupby(["pitcher_anon_id", "AutoPitchType", "year", "altitude_category"])[VARS].agg(["mean", "size"])
n = g[("RelSpeed", "size")]
g = g.xs("mean", axis=1, level=1).assign(n=n)
g = g[g["n"] >= MIN_PAIR].reset_index()
sea = g[g.altitude_category == "No Altitude"].set_index(["pitcher_anon_id", "AutoPitchType", "year"])


def boot_idx(clusters):
    """Índices de remuestreo por pitcher (cluster bootstrap)."""
    u, inv = np.unique(clusters, return_inverse=True)
    draws = rng.integers(0, len(u), size=(B, len(u)))
    W = np.zeros((B, len(u)))
    np.add.at(W, (np.repeat(np.arange(B), len(u)), draws.ravel()), 1)
    return W[:, inv]  # B x n pesos por par


filas = []
for alt in ["Medium Altitude", "Extreme Altitude"]:
    a = g[g.altitude_category == alt].set_index(["pitcher_anon_id", "AutoPitchType", "year"])
    m = sea.join(a, lsuffix="_sea", rsuffix="_alt", how="inner").reset_index()
    for tipo in TIPOS + ["Todos"]:
        mm = m if tipo == "Todos" else m[m.AutoPitchType == tipo]
        if len(mm) < 10:
            continue
        W = boot_idx(mm["pitcher_anon_id"].to_numpy())
        fila = {"altitude_category": alt, "AutoPitchType": tipo, "pares": int(len(mm)),
                "pitchers": int(mm["pitcher_anon_id"].nunique())}
        for var, corto in [("InducedVertBreak", "ivb"), ("HB_arm", "hb")]:
            x, y = mm[f"{var}_sea"].to_numpy(), mm[f"{var}_alt"].to_numpy()
            b = (x @ y) / (x @ x)                              # proporcional sin intercepto
            c = (y - x).mean()                                 # desplazamiento constante
            bb = (W * x * y).sum(1) / (W * x * x).sum(1)
            cb = (W * (y - x)).sum(1) / W.sum(1)
            rmse_p = np.sqrt(np.mean((y - b * x) ** 2))
            rmse_c = np.sqrt(np.mean((y - x - c) ** 2))
            # Comparación fuera de muestra: validación cruzada dejando fuera un pitcher a la vez
            pid = mm["pitcher_anon_id"].to_numpy()
            ep, ec = np.empty(len(x)), np.empty(len(x))
            for p_ in np.unique(pid):
                o = pid == p_
                bi = (x[~o] @ y[~o]) / (x[~o] @ x[~o])
                ci = (y[~o] - x[~o]).mean()
                ep[o] = y[o] - bi * x[o]
                ec[o] = y[o] - x[o] - ci
            fila.update({
                f"{corto}_sea_media": round(float(x.mean()), 2), f"{corto}_alt_media": round(float(y.mean()), 2),
                f"{corto}_factor": round(float(b), 3),
                f"{corto}_factor_lo": round(float(np.percentile(bb, 2.5)), 3),
                f"{corto}_factor_hi": round(float(np.percentile(bb, 97.5)), 3),
                f"{corto}_shift": round(float(c), 2),
                f"{corto}_shift_lo": round(float(np.percentile(cb, 2.5)), 2),
                f"{corto}_shift_hi": round(float(np.percentile(cb, 97.5)), 2),
                f"{corto}_rmse_prop": round(float(rmse_p), 3), f"{corto}_rmse_shift": round(float(rmse_c), 3),
                f"{corto}_rmse_prop_loo": round(float(np.sqrt(np.mean(ep ** 2))), 3),
                f"{corto}_rmse_shift_loo": round(float(np.sqrt(np.mean(ec ** 2))), 3),
                f"{corto}_mejor": "proporcional" if np.mean(ep ** 2) < np.mean(ec ** 2) else "constante"})
        for var, corto in [("RelSpeed", "velo"), ("SpinRate", "spin"), ("SpeedDrop", "speeddrop"),
                           ("VAA_adj", "vaa"), ("HAA_adj", "haa")]:
            dlt = (mm[f"{var}_alt"] - mm[f"{var}_sea"]).to_numpy()
            db = (W * dlt).sum(1) / W.sum(1)
            dec = 3 if corto in ("vaa", "haa") else 2
            lo, hi = np.percentile(db, 2.5), np.percentile(db, 97.5)
            fila.update({f"{corto}_cambio": round(float(dlt.mean()), dec),
                         f"{corto}_cambio_lo": round(float(lo), dec),
                         f"{corto}_cambio_hi": round(float(hi), dec)})
            if corto in ("vaa", "haa"):
                fila[f"{corto}_significativo"] = bool(lo > 0 or hi < 0)  # IC 95% no incluye 0
        filas.append(fila)
mt = pd.DataFrame(filas)
mt.to_csv(DATA / "movement_translation.csv", index=False)
LOG["movement_translation"] = mt.to_dict("records")
log("Paso 4: traducción (Extreme)\n" + mt[mt.altitude_category == "Extreme Altitude"][
    ["AutoPitchType", "pares", "ivb_factor", "ivb_factor_lo", "ivb_factor_hi", "hb_factor", "hb_factor_lo",
     "hb_factor_hi", "ivb_mejor", "hb_mejor", "velo_cambio", "spin_cambio", "speeddrop_cambio"]].to_string(index=False))

# ---------------------------------------------------------------------------
# Paso 0b/0c. Baselines con el protocolo común + referencia de estabilidad
# ---------------------------------------------------------------------------
ev = load_eval_frame()


def fit_null(tr):
    t = tr.groupby("count")["run_value"].mean()
    mu = tr["run_value"].mean()
    return lambda te: te["count"].map(t).fillna(mu).to_numpy()


def fit_count_type(tr):
    t = tr.groupby(["count", "AutoPitchType"])["run_value"].mean()
    nul = fit_null(tr)
    def pred(te):
        p = pd.Series(pd.MultiIndex.from_frame(te[["count", "AutoPitchType"]]).map(t), index=te.index)
        return p.fillna(pd.Series(nul(te), index=te.index)).to_numpy()
    return pred


def fit_freq(tr, by_count=True):
    # Frecuencia de cada clase por conteo, con suavizado de Laplace (+1) para no dar probabilidad 0
    if by_count:
        ct = pd.crosstab(tr["count"], tr["outcome_class"]).reindex(index=COUNTS, columns=CLASSES, fill_value=0) + 1
    else:
        ct = tr["outcome_class"].value_counts().reindex(CLASSES, fill_value=0).to_frame().T + 1
    P = ct.div(ct.sum(axis=1), axis=0)
    P.columns = [f"p_{c}" for c in CLASSES]
    def pred(te):
        if by_count:
            return P.reindex(te["count"]).reset_index(drop=True)
        return pd.DataFrame(np.repeat(P.to_numpy(), len(te), axis=0), columns=P.columns)
    return pred


rv_rows, cls_rows = [], []
pred_null = predict_by_split(ev, fit_null)
pred_ct = predict_by_split(ev, fit_count_type)
for s_ in SPLITS:
    mn = rv_metrics(pred_null[s_])
    mc = rv_metrics(pred_ct[s_], rmse_null_group=mn["rmse_pitcher_tipo"])
    mn["pct_varianza_explicable"] = 0.0
    rv_rows += [{"baseline": "nulo (conteo)", "split": s_, **mn}, {"baseline": "conteo x tipo", "split": s_, **mc}]
pf = predict_by_split(ev, fit_freq)
pm = predict_by_split(ev, lambda tr: fit_freq(tr, by_count=False))
for s_ in SPLITS:
    cls_rows += [{"baseline": "frecuencia global", "split": s_, **cls_metrics(pm[s_])},
                 {"baseline": "frecuencia por conteo", "split": s_, **cls_metrics(pf[s_])}]
rvb = pd.DataFrame(rv_rows)
clb = pd.DataFrame(cls_rows)
rvb.round(5).to_csv(OUT_REP / "baselines_run_value.csv", index=False)
clb.round(5).to_csv(OUT_REP / "baselines_clasificacion.csv", index=False)
LOG["baselines_rv"] = rvb.round(5).to_dict("records")
LOG["baselines_cls"] = clb.round(5).to_dict("records")
log("Paso 0b: baselines run value\n" + rvb[["baseline", "split", "rmse_pitch", "rmse_pitcher_tipo",
                                             "corr_ponderada_pitcher_tipo", "piso_ruido",
                                             "pct_varianza_explicable"]].round(5).to_string(index=False))
log("Paso 0c: baselines clasificación\n" + clb[["baseline", "split", "log_loss", "brier_multiclase"]]
    .round(4).to_string(index=False))

# Estabilidad: RV(t) -> RV(t+1). Referencia adicional: xRV conteo x tipo (tabla de train de temporada)
ev["xrv_ct"] = fit_count_type(ev[ev["season_split"].eq("train")])(ev)
LOG["estabilidad"] = {"RV(t)->RV(t+1)": stability(ev, "run_value"),
                      "xRV_conteo_x_tipo(t)->RV(t+1)": stability(ev, "xrv_ct")}
log(f"Estabilidad: {LOG['estabilidad']}")

with open(ROOT / "reports" / "dia3_log.json", "w", encoding="utf-8") as fh:
    json.dump(LOG, fh, ensure_ascii=False, indent=1, default=str)
log("Listo: data/processed/{stuff_features.parquet, feature_list.csv, movement_translation.csv, splits.parquet}, "
    "reports/dia3/, reports/dia3_log.json")
