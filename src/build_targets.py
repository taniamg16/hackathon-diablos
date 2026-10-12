"""
Día 2 - Targets (run value por pitch) y baseline nulo. Hackathon ISAC 2026, Stuff+.

Uso (desde la carpeta del proyecto):
    python src/build_targets.py

Entrada:  data/processed/stuff_clean.parquet  (generado por src/clean_data.py)
Genera:
    data/processed/stuff_targets.parquet  PitchUID + llaves + targets
    data/processed/run_values.csv         run value por outcome_class x conteo (+ versión neutral)
    data/processed/splits.parquet         particiones fijas para los modelos (temporada y fold de pitcher)
    reports/dia2/*.csv                    tablas de soporte del reporte
    reports/dia2_log.json                 todos los números del reporte

Convención: run_value positivo = bueno para el bateador.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CLEAN = ROOT / "data" / "processed" / "stuff_clean.parquet"
OUT_DATA = ROOT / "data" / "processed"
OUT_REP = ROOT / "reports" / "dia2"
OUT_REP.mkdir(parents=True, exist_ok=True)
LOG = {}

COUNTS = [f"{b}-{s}" for b in range(4) for s in range(3)]
HALF = ["game_anon_id", "Inning", "Top/Bottom"]
PA_KEY = HALF + ["pitcher_anon_id", "batter_anon_id", "Outs"]
N_FOLDS = 5


def log(msg):
    print(msg, flush=True)


if not CLEAN.exists():
    raise SystemExit(f"Falta {CLEAN.relative_to(ROOT)}: corre primero `python src/clean_data.py` "
                     "(requiere modelo/stuff_model_df.parquet de ISAC).")
df = pd.read_parquet(CLEAN)
for c in ["PitchCall", "play_result", "KorBB", "Top/Bottom", "count", "AutoPitchType", "altitude_category",
          "bb_type"]:
    df[c] = df[c].astype(object).where(df[c].notna())
df["Balls"] = df["Balls"].astype(int)
df["Strikes"] = df["Strikes"].astype(int)
assert (df["count"] == df["Balls"].astype(str) + "-" + df["Strikes"].astype(str)).all()
log(f"Limpio: {len(df):,} pitches")
ok = df["valid_outcome"]

# ---------------------------------------------------------------------------
# Paso 1. Flags limpios desde PitchCall (NaN si PitchCall == Undefined)
# ---------------------------------------------------------------------------
pc = df["PitchCall"]
FOULS = ["FoulBall", "FoulBallFieldable", "FoulBallNotFieldable"]
BALLS = ["BallCalled", "BallinDirt", "BallIntentional", "AutomaticBall"]
flags = {
    "swing": pc.isin(["StrikeSwinging", "InPlay"] + FOULS),
    "whiff": pc.eq("StrikeSwinging"),
    "called_strike": pc.isin(["StrikeCalled", "AutomaticStrike"]),
    "ball": pc.isin(BALLS),
    "hbp": pc.eq("HitByPitch"),
}
for k, v in flags.items():
    df[k] = v.astype("float32").where(ok)

dif = {}
for new, old in [("swing", "is_swing"), ("whiff", "is_whiff"), ("called_strike", "is_called_strike")]:
    a, b = df.loc[ok, new], df.loc[ok, old]
    ct = pd.crosstab(b, a).reindex(index=[0.0, 1.0], columns=[0.0, 1.0], fill_value=0)
    det = df.loc[ok & (a != b)].groupby(["PitchCall", old], observed=True).size()
    dif[new] = {"difieren": int((a != b).sum()), "orig1_nuevo0": int(ct.loc[1.0, 0.0]),
                "orig0_nuevo1": int(ct.loc[0.0, 1.0]),
                "detalle": {f"{k[0]} (orig={int(k[1])})": int(v) for k, v in det.items()}}
LOG["flags_diferencias"] = dif
LOG["flags_undefined_excluidas"] = int((~ok).sum())
log(f"Paso 1: swing difiere en {dif['swing']['difieren']:,}, whiff {dif['whiff']['difieren']:,}, "
    f"called_strike {dif['called_strike']['difieren']:,}")

# ---------------------------------------------------------------------------
# Paso 2. outcome_class y evento terminal del pitch
# ---------------------------------------------------------------------------
inplay = pc.eq("InPlay")
LOG["inplay_play_result"] = df.loc[inplay, "play_result"].value_counts(dropna=False).to_dict()
PR_EVENT = {"Out": "out", "FieldersChoice": "out", "Sacrifice": "out", "Error": "out",
            "Single": "1B", "Double": "2B", "Triple": "3B", "HomeRun": "HR"}
EVENT_CLASS = {"out": "in_play_out", "1B": "single", "2B": "xbh", "3B": "xbh", "HR": "hr"}
ip_event = df["play_result"].map(PR_EVENT).where(inplay)
no_encaja = inplay & ip_event.isna()
LOG["inplay_no_encaja"] = df.loc[no_encaja, "play_result"].value_counts(dropna=False).to_dict()

oc = pd.Series(np.select(
    [flags["ball"], flags["called_strike"], flags["whiff"], pc.isin(FOULS), flags["hbp"], inplay],
    ["ball", "called_strike", "whiff", "foul", "hbp", "ip"], default=""), index=df.index)
oc = oc.mask(oc.eq("ip"), ip_event.map(EVENT_CLASS))
oc = oc.where(ok & oc.ne(""))  # Undefined e InPlay sin resultado reconocible -> vacío
df["outcome_class"] = oc

# Evento terminal (definición del Paso 3: KorBB, HBP o InPlay). KorBB solo cuenta si es
# coherente con el PitchCall (un "Walk" en un HitByPitch es HBP; uno en StrikeCalled se ignora).
k_ok = df["KorBB"].eq("Strikeout") & pc.isin(["StrikeCalled", "StrikeSwinging", "AutomaticStrike"] + FOULS)
bb_ok = df["KorBB"].eq("Walk") & pc.isin(BALLS)
LOG["korbb_incoherente"] = {f"{a} + {b}": int(n) for (a, b), n in df.loc[
    (df["KorBB"].isin(["Strikeout", "Walk"]) & ~(k_ok | bb_ok)), ["PitchCall", "KorBB"]].value_counts().items()}
event = pd.Series(np.select([k_ok, bb_ok, flags["hbp"], inplay], ["K", "BB", "HBP", "ip"], default=""),
                  index=df.index)
event = event.mask(event.eq("ip"), ip_event.fillna("unknown"))
df["is_terminal"] = event.ne("")

# Pitches que, por el conteo, deberían cerrar el PA pero no traen KorBB (bola 4 / strike 3 sin registro)
implied_bb = flags["ball"] & df["Balls"].eq(3) & ~df["is_terminal"]
implied_k = (flags["called_strike"] | flags["whiff"]) & df["Strikes"].eq(2) & ~df["is_terminal"]
LOG["terminal_implicito"] = {"bola4_sin_Walk": int(implied_bb.sum()), "strike3_sin_Strikeout": int(implied_k.sum())}
event = event.mask(implied_bb, "BB").mask(implied_k, "K")
df["pa_event"] = event.where(event.ne(""))
LOG["outcome_class"] = df["outcome_class"].value_counts(dropna=False).to_dict()
log(f"Paso 2: outcome_class -> {LOG['outcome_class']}")

# ---------------------------------------------------------------------------
# Paso 3. Reconstrucción de turnos al bate
# ---------------------------------------------------------------------------
tiene_llave = df[PA_KEY].notna().all(axis=1)
LOG["pitches_sin_llave_pa"] = int((~tiene_llave).sum())
df["pa_id"] = pd.Series(pd.NA, index=df.index, dtype="Int64")
df.loc[tiene_llave, "pa_id"] = df.loc[tiene_llave].groupby(PA_KEY, sort=True, observed=True).ngroup().to_numpy()
# Orden dentro del PA: Balls+Strikes, Strikes y (decisión propia) el pitch terminal al final
df["_bs"] = df["Balls"] + df["Strikes"]
df = df.sort_values(["pa_id", "_bs", "Strikes", "is_terminal"], kind="stable").reset_index(drop=True)
df["pitch_in_pa"] = df.groupby("pa_id").cumcount().add(1).where(df["pa_id"].notna()).astype("Int64")

pa = df[df["pa_id"].notna()].groupby("pa_id").agg(
    n_pitches=("PitchUID", "size"), n_term=("is_terminal", "sum"),
    game=("game_anon_id", "first"), inning=("Inning", "first"), half=("Top/Bottom", "first"),
    outs=("Outs", "first"), last_term=("is_terminal", "last"), has_undef=("valid_outcome", lambda s: (~s).any()),
    first_count=("count", "first"))
n_pa = len(pa)
val = {"PAs": int(n_pa),
       "exactamente_1_evento_pct": round(float((pa.n_term == 1).mean() * 100), 2),
       "sin_evento_pct": round(float((pa.n_term == 0).mean() * 100), 2),
       "mas_de_1_pct": round(float((pa.n_term > 1).mean() * 100), 3),
       "n_sin_evento": int((pa.n_term == 0).sum()), "n_mas_de_1": int((pa.n_term > 1).sum()),
       "terminal_no_es_ultimo_pct": round(float(((pa.n_term == 1) & ~pa.last_term).mean() * 100), 3),
       "no_empieza_en_0-0_pct": round(float((pa.first_count != "0-0").mean() * 100), 2)}
# Continuidad del conteo: el conteo de cada pitch debe ser el conteo-después del anterior
nb = df["Balls"] + df["ball"].fillna(0)
ns = np.where(df["outcome_class"].isin(["called_strike", "whiff"]), df["Strikes"] + 1,
              np.where(df["outcome_class"].eq("foul"), np.minimum(df["Strikes"] + 1, 2), df["Strikes"]))
prev_same = df["pa_id"].eq(df["pa_id"].shift()) & df["pa_id"].notna()
salto = prev_same & ((df["Balls"] != nb.shift()) | (df["Strikes"] != pd.Series(ns).shift()))
pa["salto"] = salto.groupby(df["pa_id"]).any()
val["pa_con_salto_de_conteo_pct"] = round(float(pa["salto"].mean() * 100), 2)
# Causas probables de PAs sin evento
sin = pa[pa.n_term == 0]
val["sin_evento_con_pitch_undefined"] = int(sin.has_undef.sum())
ult = df[df["pa_id"].isin(sin.index)].groupby("pa_id").tail(1)
val["sin_evento_ultimo_pitchcall"] = ult["PitchCall"].value_counts().head(8).to_dict()
# Media entrada en la que el PA sin evento es el último (juego/entrada cortada en los datos)
last_pa_half = df[df["pa_id"].notna()].groupby(HALF, observed=True)["pa_id"].max()
val["sin_evento_es_ultimo_pa_de_media_entrada"] = int(sin.index.isin(last_pa_half.values).sum())
LOG["validacion_pa"] = val
invalid_pct = 100 - val["exactamente_1_evento_pct"]
log(f"Paso 3: {n_pa:,} PAs; válidos {val['exactamente_1_evento_pct']}%, sin evento {val['sin_evento_pct']}%, "
    f">1 {val['mas_de_1_pct']}%")
COLS_EJ = ["pa_id", "pitch_in_pa", "count", "PitchCall", "KorBB", "play_result", "Outs", "OutsOnPlay"]
ejemplos = pd.concat([
    df[df["pa_id"].isin(sin.index[:3])][COLS_EJ].assign(caso="sin_evento"),
    df[df["pa_id"].isin(pa.index[pa.n_term > 1][:3])][COLS_EJ].assign(caso="mas_de_1")])
ejemplos.to_csv(OUT_REP / "pa_ejemplos_raros.csv", index=False)
if invalid_pct > 5:
    json.dump(LOG, open(ROOT / "reports" / "dia2_log.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1,
              default=str)
    raise SystemExit(f"DETENIDO: {invalid_pct:.2f}% de PAs inválidos (>5%). Revisar antes de seguir.")
pa_valido = pa.index[pa.n_term == 1]
df["pa_valid"] = df["pa_id"].isin(pa_valido)

# ---------------------------------------------------------------------------
# Paso 4. Completitud de juegos y linear weights por regresión
# ---------------------------------------------------------------------------
gm = df.groupby("game_anon_id").agg(pitches=("PitchUID", "size"), innings=("Inning", "max"))
hi = df.groupby(HALF, observed=True).agg(
    outs=("OutsOnPlay", "sum"), runs=("RunsScored", "sum"), altitude=("altitude_category", "first"),
    undef=("valid_outcome", lambda s: (~s).any()),
    unknown=("pa_event", lambda s: s.eq("unknown").any()),
    **{e: ("pa_event", lambda s, e=e: s.eq(e).sum()) for e in ["1B", "2B", "3B", "HR", "BB", "HBP", "K", "out"]})
hi["OUT"] = hi["K"] + hi["out"]
comp = {
    "juegos": int(len(gm)),
    "pitches_por_juego": gm["pitches"].describe().round(1).to_dict(),
    "juegos_menos_de_150_pitches": int((gm["pitches"] < 150).sum()),
    "juegos_menos_de_9_entradas": int((gm["innings"] < 9).sum()),
    "juegos_extra_innings": int((gm["innings"] > 9).sum()),
    "medias_entradas": int(len(hi)),
    "outs_por_media_entrada": hi["outs"].value_counts().sort_index().astype(int).to_dict(),
    "pct_media_entrada_3_outs": round(float((hi["outs"] == 3).mean() * 100), 2),
    "carreras_por_juego": round(float(gm.join(df.groupby("game_anon_id")["RunsScored"].sum())["RunsScored"].mean()), 2),
}
LOG["completitud"] = comp
EVENTS = ["1B", "2B", "3B", "HR", "BB", "HBP", "OUT"]
# Medias entradas completas (3 outs) y sin pitches Undefined ni InPlay sin resultado
reg = hi[(hi["outs"] == 3) & ~hi["undef"] & ~hi["unknown"]]
LOG["regresion_medias_entradas"] = int(len(reg))


def linear_weights(h):
    X = h[EVENTS].to_numpy(float)
    y = h["runs"].to_numpy(float)
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)  # sin intercepto: cada carrera se reparte en eventos
    res = y - X @ beta
    sigma2 = res @ res / (len(y) - len(beta))
    se = np.sqrt(np.diag(sigma2 * np.linalg.inv(X.T @ X)))
    r2 = 1 - (res @ res) / ((y - y.mean()) @ (y - y.mean()))
    return pd.Series(beta, EVENTS), pd.Series(se, EVENTS), float(r2)


w_raw, w_se, r2 = linear_weights(reg)
# Re-centrar: el valor promedio por PA (ponderado por la frecuencia de cada evento) = 0
pa_ev = df.loc[df["pa_valid"] & df["is_terminal"], "pa_event"].replace({"K": "OUT", "out": "OUT"})
freq = pa_ev[pa_ev.isin(EVENTS)].value_counts(normalize=True).reindex(EVENTS, fill_value=0)
shift = float((w_raw * freq).sum())
w = w_raw - shift
LOG["pesos"] = {"metodo": "regresion OLS sin intercepto, carreras por media entrada ~ eventos",
                "r2": round(r2, 4), "crudos": w_raw.round(4).to_dict(), "ee": w_se.round(4).to_dict(),
                "recentrado_por": round(shift, 4), "recentrados": w.round(4).to_dict(),
                "frecuencia_eventos_pa": freq.round(4).to_dict()}
alt_w = {}
for alt, h in reg.groupby("altitude"):
    b, s, r = linear_weights(h)
    alt_w[alt] = {"medias_entradas": int(len(h)), "r2": round(r, 4),
                  **{e: round(float(b[e] - shift), 3) for e in EVENTS},
                  **{f"{e}_ee": round(float(s[e]), 3) for e in EVENTS}}
LOG["pesos_por_altitud_info"] = alt_w
tab_w = pd.DataFrame({"crudo": w_raw, "ee": w_se, "recentrado": w, "frecuencia_pa": freq}).round(4)
for alt, v in alt_w.items():
    tab_w[f"{alt} (recentrado con shift liga)"] = [v[e] for e in EVENTS]
tab_w.to_csv(OUT_REP / "linear_weights.csv")
log(f"Paso 4: pesos (recentrados) {w.round(3).to_dict()}  R2={r2:.3f}")

# ---------------------------------------------------------------------------
# Paso 5. V(conteo) y run value por pitch
# ---------------------------------------------------------------------------
EV_W = {"1B": w["1B"], "2B": w["2B"], "3B": w["3B"], "HR": w["HR"], "BB": w["BB"], "HBP": w["HBP"],
        "K": w["OUT"], "out": w["OUT"]}
term = df[df["pa_valid"] & df["is_terminal"]].set_index("pa_id")["pa_event"].map(EV_W)
LOG["pa_validos_con_evento_desconocido"] = int(term.isna().sum())
term = term.dropna()
pc_ = df[df["pa_id"].isin(term.index)][["pa_id", "count"]].drop_duplicates()
pc_["valor"] = pc_["pa_id"].map(term)
V = pc_.groupby("count")["valor"].agg(["mean", "size"]).reindex(COUNTS)
V.columns = ["V", "PAs_que_pasan"]
V.to_csv(OUT_REP / "V_conteo.csv")
Vd = V["V"].to_dict()

cnt_after = (np.minimum(nb, 3).astype(int).astype(str) + "-" + pd.Series(np.minimum(ns, 2), index=df.index)
             .astype(int).astype(str))
v_after = cnt_after.map(Vd)
ev_val = df["pa_event"].map(EV_W)
rv = np.where(df["pa_event"].notna(), ev_val, v_after) - df["count"].map(Vd)
df["run_value"] = pd.Series(rv, index=df.index).where(df["outcome_class"].notna()).astype("float32")
df["count_after"] = cnt_after.where(df["pa_event"].isna())

chk = {"run_value_media": round(float(df["run_value"].mean()), 5),
       "run_value_sd": round(float(df["run_value"].std()), 4),
       "run_value_nulos": int(df["run_value"].isna().sum()),
       "V_max": V["V"].idxmax(), "V_min": V["V"].idxmin(),
       "V_3-0_es_max": bool(V["V"].idxmax() == "3-0"), "V_0-2_es_min": bool(V["V"].idxmin() == "0-2"),
       "foul_2_strikes_rv_max_abs": round(float(df.loc[df["outcome_class"].eq("foul") & df["Strikes"].eq(2)
                                                       & df["pa_event"].isna(), "run_value"].abs().max()), 6)}
tg = df.groupby(["game_anon_id", "Top/Bottom"], observed=True).agg(rv=("run_value", "sum"), runs=("RunsScored", "sum"))
chk["equipo_juego_n"] = int(len(tg))
chk["corr_pearson_rv_vs_carreras"] = round(float(tg["rv"].corr(tg["runs"])), 4)
chk["corr_spearman_rv_vs_carreras"] = round(float(tg["rv"].corr(tg["runs"], method="spearman")), 4)
chk["pendiente_carreras_sobre_rv"] = round(float(np.polyfit(tg["rv"], tg["runs"], 1)[0]), 3)
# Por construcción V(c) es el valor esperado del PA desde c, así que E[run_value | conteo] ~ 0
chk["media_rv_por_conteo"] = df.groupby("count")["run_value"].mean().reindex(COUNTS).round(4).to_dict()
LOG["checks_paso5"] = chk
LOG["V_conteo"] = V.round(4).reset_index().to_dict("records")
log(f"Paso 5: V(conteo) = {V['V'].round(3).to_dict()}")
log(f"        media rv {chk['run_value_media']}, corr equipo-juego {chk['corr_pearson_rv_vs_carreras']}")

# ---------------------------------------------------------------------------
# Paso 6. run_values.csv (clase x conteo) + versión neutral al conteo
# ---------------------------------------------------------------------------
CLASSES = ["ball", "called_strike", "whiff", "foul", "hbp", "in_play_out", "single", "xbh", "hr"]
v = df[df["outcome_class"].notna()]
t = v.groupby(["outcome_class", "count"])["run_value"].agg(["mean", "size"]).reset_index()
t.columns = ["outcome_class", "count", "run_value", "n"]
peso_cnt = df["count"].value_counts(normalize=True).reindex(COUNTS)
t["peso_conteo_liga"] = t["count"].map(peso_cnt)
neu = t.groupby("outcome_class").apply(
    lambda x: pd.Series({"run_value": np.average(x["run_value"], weights=x["peso_conteo_liga"]),
                         "n": x["n"].sum(), "peso_conteo_liga": x["peso_conteo_liga"].sum()}),
    include_groups=False).reset_index()
neu["count"] = "neutral"
rvt = pd.concat([t, neu[t.columns]], ignore_index=True)
rvt["outcome_class"] = pd.Categorical(rvt["outcome_class"], CLASSES)
rvt["count"] = pd.Categorical(rvt["count"], COUNTS + ["neutral"])
rvt = rvt.sort_values(["outcome_class", "count"]).round(5)
rvt.to_csv(OUT_DATA / "run_values.csv", index=False)
LOG["run_value_neutral"] = neu.set_index("outcome_class")["run_value"].reindex(CLASSES).round(4).to_dict()
LOG["run_value_clase_x_conteo"] = t.pivot(index="outcome_class", columns="count", values="run_value") \
    .reindex(index=CLASSES, columns=COUNTS).round(3).to_dict("index")

# ---------------------------------------------------------------------------
# Paso 7. Targets secundarios
# ---------------------------------------------------------------------------
df["is_gb"] = df["bb_type"].eq("GroundBall").astype("float32").where(
    df["PitchCall"].eq("InPlay") & df["bb_type"].notna())
df["hard_hit"] = (df["ExitSpeed"] >= 95).astype("float32").where(df["PitchCall"].eq("InPlay") & df["ExitSpeed"].notna())
fuera_rb = df["in_zone_rb"].eq(0)
fuera_or = df["in_strike_zone"].eq(0)
df["chase"] = df["swing"].where(fuera_rb)
df["chase_orig_zone"] = df["swing"].where(fuera_or)
sec = {"is_gb_media_bip": round(float(df["is_gb"].mean()), 4), "is_gb_n": int(df["is_gb"].notna().sum()),
       "inplay_sin_bb_type": int((df["PitchCall"].eq("InPlay") & df["bb_type"].isna()).sum()),
       "hard_hit_media_bip": round(float(df["hard_hit"].mean()), 4), "hard_hit_n": int(df["hard_hit"].notna().sum()),
       "inplay_sin_exitspeed": int((df["PitchCall"].eq("InPlay") & df["ExitSpeed"].isna()).sum()),
       "chase_in_zone_rb": round(float(df["chase"].mean()), 4), "chase_in_zone_rb_n": int(df["chase"].notna().sum()),
       "chase_in_strike_zone": round(float(df["chase_orig_zone"].mean()), 4),
       "chase_in_strike_zone_n": int(df["chase_orig_zone"].notna().sum()),
       "zone_swing_in_zone_rb": round(float(df.loc[df["in_zone_rb"].eq(1), "swing"].mean()), 4)}
LOG["targets_secundarios"] = sec

KEYS = ["PitchUID", "pa_id", "game_anon_id", "pitcher_anon_id", "year", "altitude_category", "count",
        "AutoPitchType"]
TARGETS = ["outcome_class", "pa_event", "is_terminal", "pitch_in_pa", "pa_valid", "count_after", "run_value",
           "swing", "whiff", "called_strike", "ball", "hbp", "is_gb", "hard_hit", "chase", "chase_orig_zone",
           "valid_outcome", "valid_physics"]
out = df[KEYS + TARGETS].copy()
for c in ["altitude_category", "count", "AutoPitchType", "outcome_class", "pa_event", "count_after"]:
    out[c] = out[c].astype("category")
out.to_parquet(OUT_DATA / "stuff_targets.parquet", index=False)
log(f"Paso 7: data/processed/stuff_targets.parquet ({len(out):,} x {out.shape[1]})")

# ---------------------------------------------------------------------------
# Paso 8. Particiones y baseline nulo (xRV = media de run_value por conteo en train)
# ---------------------------------------------------------------------------
sp = df[["PitchUID", "pitcher_anon_id", "year"]].copy()
sp["season_split"] = np.where(sp["year"] <= 2025, "train", "test")
# GroupKFold (mismo algoritmo que sklearn): grupos de mayor a menor tamaño, cada uno al fold con menos pitches
sizes = sp["pitcher_anon_id"].value_counts()
sizes = sizes.iloc[np.lexsort((sizes.index.to_numpy(), -sizes.to_numpy()))]
carga = np.zeros(N_FOLDS)
fold_of = {}
for pid, n in sizes.items():
    f = int(np.argmin(carga))
    fold_of[pid] = f
    carga[f] += n
sp["pitcher_fold"] = sp["pitcher_anon_id"].map(fold_of).astype("Int8")  # sin pitcher_anon_id -> vacío
sp[["PitchUID", "season_split", "pitcher_fold"]].to_parquet(OUT_DATA / "splits.parquet", index=False)
LOG["splits"] = {"season": sp["season_split"].value_counts().to_dict(),
                 "pitcher_fold_pitches": sp["pitcher_fold"].value_counts(dropna=False).sort_index()
                 .rename(lambda x: str(x)).to_dict(),
                 "pitcher_fold_pitchers": pd.Series(fold_of).value_counts().sort_index().rename(str).to_dict()}

ev = df[["PitchUID", "pitcher_anon_id", "AutoPitchType", "count", "run_value"]].merge(
    sp[["PitchUID", "season_split", "pitcher_fold"]], on="PitchUID")
ev = ev[ev["run_value"].notna()]


def evaluar(train, test):
    tabla = train.groupby("count")["run_value"].mean()
    pred = test["count"].map(tabla).fillna(train["run_value"].mean())
    glob = train["run_value"].mean()
    t = test.assign(xrv=pred.values, glob=glob)
    return t


def metricas(t, nombre):
    e = t["run_value"] - t["xrv"]
    eg = t["run_value"] - t["glob"]
    g = t.dropna(subset=["pitcher_anon_id"]).groupby(["pitcher_anon_id", "AutoPitchType"]).agg(
        n=("run_value", "size"), obs=("run_value", "mean"), var=("run_value", "var"), xrv=("xrv", "mean"),
        glob=("glob", "mean"))
    g = g[g["n"] >= 50]
    # Piso de ruido: RMSE esperado aun con un modelo perfecto, solo por el tamaño de muestra de cada grupo
    return {"split": nombre, "pitches_test": int(len(t)),
            "rmse_pitch": round(float(np.sqrt((e ** 2).mean())), 5),
            "rmse_pitch_media_global": round(float(np.sqrt((eg ** 2).mean())), 5),
            "grupos_pitcher_tipo_n50": int(len(g)),
            "rmse_pitcher_tipo": round(float(np.sqrt(((g["obs"] - g["xrv"]) ** 2).mean())), 5),
            "rmse_pitcher_tipo_media_global": round(float(np.sqrt(((g["obs"] - g["glob"]) ** 2).mean())), 5),
            "sd_obs_pitcher_tipo": round(float(g["obs"].std()), 5),
            "piso_ruido_pitcher_tipo": round(float(np.sqrt((g["var"] / g["n"]).mean())), 5)}


res = [metricas(evaluar(ev[ev.season_split == "train"], ev[ev.season_split == "test"]),
                "temporada (train 2024-25, test 2026)")]
partes = [evaluar(ev[ev.pitcher_fold.notna() & (ev.pitcher_fold != k)], ev[ev.pitcher_fold == k])
          for k in range(N_FOLDS)]
res.append(metricas(pd.concat(partes), "pitcher GroupKFold 5 (predicciones fuera de fold, agregadas)"))
for k, p in enumerate(partes):
    m = metricas(p, f"  fold {k}")
    res.append(m)
base = pd.DataFrame(res)
base.to_csv(OUT_REP / "baseline_nulo.csv", index=False)
LOG["baseline"] = res
log("Paso 8: baseline\n" + base[["split", "rmse_pitch", "rmse_pitch_media_global", "grupos_pitcher_tipo_n50",
                                   "rmse_pitcher_tipo", "rmse_pitcher_tipo_media_global", "piso_ruido_pitcher_tipo"]]
                         .to_string(index=False))

with open(ROOT / "reports" / "dia2_log.json", "w", encoding="utf-8") as f:
    json.dump(LOG, f, ensure_ascii=False, indent=1, default=str)
log("Listo: reports/dia2_log.json, reports/dia2/, data/processed/{stuff_targets.parquet, run_values.csv, splits.parquet}")
