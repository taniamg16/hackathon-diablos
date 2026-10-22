"""Extrae de stuff-plus/outputs todas las cifras que cita el documento tecnico -> cifras.json.
Uso: python extraer_cifras.py <carpeta stuff-plus> <log del pipeline> <salida.json>"""
import io
import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

SP, LOG, SALIDA = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
O = SP / "outputs"
c = {}
r = lambda x, n=2: None if pd.isna(x) else round(float(x), n)

# ---- datos ----
df = pd.read_parquet(O / "pitches_features.parquet", columns=["pitcher_anon_id", "year", "game_anon_id", "alt", "bip", "hit_type"])
c["n_pitches"] = len(df)
c["n_pitchers"] = int(df.pitcher_anon_id.nunique())
c["n_juegos"] = int(df.game_anon_id.nunique())
c["pitches_por_alt"] = {int(k): int(v) for k, v in df.alt.value_counts().sort_index().items()}
c["pitches_por_anio"] = {int(k): int(v) for k, v in df.year.value_counts().sort_index().items()}
raw = pd.read_parquet(SP.parent / "modelo" / "stuff_model_df.parquet", columns=["PitchUID"])
c["n_crudo"] = len(raw)
log = LOG.read_text(encoding="utf-8", errors="replace")
m = re.search(r"modelo de contacto: R2 fuera de muestra = ([\d.]+) \(n=([\d,]+)\)", log)
c["contacto_r2"], c["contacto_n"] = float(m.group(1)), int(m.group(2).replace(",", ""))
m = re.search(r"recta de referencia medida en el mismo parque: ([\d.]+)%", log)
c["fb_mismo_parque_pct"] = float(m.group(1))
m = re.search(r"Densidad relativa a nivel del mar por bucket \(atmosfera estandar\): \{[^}]*'2': ([\d.]+)\}", log)
c["densidad_hh"] = float(m.group(1))

# ---- validacion (por pitch) ----
v = pd.read_csv(O / "metricas_validacion.csv")
xr = v[v.target == "xrv"]
c["validacion_xrv"] = [
    {"capa": a.capa, "esquema": a.esquema, "n": int(a.n), "rmse": r(a.rmse, 4), "rmse_nulo": r(a.rmse_nulo, 4),
     "r2_vs_nulo": r(a.r2_vs_nulo, 4), "sesgo": r(a.sesgo_rv100, 2)} for a in xr.itertuples()]
auc = v[(v.esquema == "pitcher_holdout") & v.auc.notna()]
c["auc"] = {f"{a.capa}_{a.target}": r(a.auc, 3) for a in auc.itertuples()}
park = v[v.esquema.str.startswith("park") & (v.target == "xrv")]
c["sesgo_park"] = {f"{a.capa}|{a.esquema}": r(a.sesgo_rv100, 2) for a in park.itertuples()}

# ---- protocolo del equipo (pitcher x tipo) ----
p = pd.read_csv(O / "evaluacion_protocolo.csv")
c["protocolo"] = [{"capa": a.capa, "esquema": a.esquema, "contra": a.contra, "pct": r(a.pct_varianza_explicable, 1),
                   "corr": r(a.corr_ponderada_pitcher_tipo, 3), "rmse": r(a.rmse_pitcher_tipo, 4),
                   "rmse_nulo": r(a.rmse_nulo_pitcher_tipo, 4), "piso": r(a.piso_ruido, 4), "grupos": int(a.grupos_n50)}
                  for a in p.itertuples()]
e = pd.read_csv(O / "evaluacion_estabilidad.csv")
c["estabilidad"] = [{"pred": a.predictor_en_t, "pares": int(a.pares), "corr": r(a.corr, 3)} for a in e.itertuples()]

# ---- calibracion ----
cal = pd.read_csv(O / "calibracion_deciles.csv")
c["calibracion"] = {cp: {"peor_obs": r(100 * g.loc[g.decil.idxmax(), "obs"]), "mejor_obs": r(100 * g.loc[g.decil.idxmin(), "obs"]),
                         "max_abs_pred_menos_obs": r(100 * (g.pred - g.obs).abs().max(), 3)}
                    for cp, g in cal.groupby("capa")}

# ---- escala ----
pp = pd.read_parquet(O / "stuff_plus_por_pitch.parquet", columns=["stuff_plus", "location_plus", "pitching_plus", "rv", "alt"])
c["escala"] = {"media": r(pp.stuff_plus.mean()), "sd": r(pp.stuff_plus.std()),
               "pct_bajo_120": r(100 * (pp.stuff_plus < 120).mean(), 1), "pct_bajo_110": r(100 * (pp.stuff_plus < 110).mean(), 1),
               "pct_bajo_80": r(100 * (pp.stuff_plus < 80).mean(), 1),
               "media_por_alt": {int(k): r(v) for k, v in pp.groupby("alt").stuff_plus.mean().items()}}
dec = pd.qcut(pp.stuff_plus, 10, labels=False)
g = pp.groupby(dec).rv.mean() * 100
c["deciles_stuff_rv100"] = {"peor": r(g.iloc[0]), "mejor": r(g.iloc[-1])}

# ---- pitchers, ranking contra la version publicada antes (modelo final dentro de muestra) ----
pit = pd.read_csv(O / "stuff_plus_pitchers.csv")
c["n_pitcher_temporadas"] = len(pit)
c["sd_pitcher"] = {k: r(pit[k].std()) for k in ["stuff_plus", "stuff_plus_hh", "location_plus", "pitching_plus"]}
c["rango_pitcher_p3_p97"] = {k: [r(pit[k].quantile(.03), 1), r(pit[k].quantile(.97), 1)] for k in ["stuff_plus_hh", "pitching_plus"]}
c["costo_liga_rv100"] = r((pit.rv100_altitud * pit.pitches).sum() / pit.pitches.sum(), 3)
viejo = pd.read_csv(io.StringIO(subprocess.run(["git", "show", "445012a:stuff-plus/outputs/stuff_plus_pitchers.csv"], cwd=SP,
                                               capture_output=True, text=True, encoding="utf-8").stdout))
mm = pit.merge(viejo, on=["pitcher_anon_id", "year"], suffixes=("", "_ant"))
mm300 = mm[mm.pitches >= 300]
top = lambda d, col, k: set(zip(*[d.nlargest(k, col)[x] for x in ["pitcher_anon_id", "year"]]))
c["ranking_vs_anterior"] = {"pares": len(mm), "corr": r(mm.stuff_plus_hh.corr(mm.stuff_plus_hh_ant), 3),
                            "spearman": r(mm.stuff_plus_hh.corr(mm.stuff_plus_hh_ant, method="spearman"), 3),
                            "top50_comunes_300": len(top(mm300, "stuff_plus_hh", 50) & top(mm300, "stuff_plus_hh_ant", 50)),
                            "sd_ant": r(mm.stuff_plus_hh_ant.std()), "sd_nuevo": r(mm.stuff_plus_hh.std())}

# ---- altitud ----
fac = json.loads((O / "factores_altitud.json").read_text())
c["factores_ext"] = {t: {"ivb": r(v["ivb"]["2"], 3), "hb": r(v["hb"]["2"], 3)} for t, v in fac["ratio"].items()}
d = pd.read_csv(O / "eda_delta_movimiento.csv")
c["pares_movimiento"] = d.to_dict(orient="records")
b = pd.read_csv(O / "eda_bateo_altitud.csv").set_index("alt")
c["bateo"] = {int(k): {kk: r(vv, 4) for kk, vv in row.items()} for k, row in b.iterrows()}
t = pd.read_csv(O / "delta_altitud_tipo.csv", index_col=0)
c["delta_tipo"] = [{"tipo": k, "pitches": int(a.pitches), "entorno": r(a.rv100_entorno), "forma": r(a.rv100_forma),
                    "total": r(a.rv100_total), "vs_liga": r(a.rv100_vs_liga), "puntos": r(a.delta_rel_puntos, 1),
                    "whiff_mar": r(a.whiff_mar, 3), "whiff_hh": r(a.whiff_hh, 3), "hard_mar": r(a.hard_mar, 3),
                    "hard_hh": r(a.hard_hh, 3), "gb_mar": r(a.gb_mar, 3), "gb_hh": r(a.gb_hh, 3)} for k, a in t.iterrows()]
w = t.pitches / t.pitches.sum()
c["delta_liga"] = {"entorno": r((t.rv100_entorno * w).sum(), 3), "forma": r((t.rv100_forma * w).sum(), 3),
                   "total": r((t.rv100_total * w).sum(), 3)}
f = pd.read_csv(O / "delta_altitud_forma.csv")
c["delta_forma"] = [{"tipo": a.tipo, "forma": a.forma, "puntos": r(a.delta_rel_puntos, 1), "total": r(a.rv100_total)}
                    for a in f.itertuples()]
a = pd.read_csv(O / "stuff_plus_arsenales.csv")
c["arsenales"] = [{"arsenal": x.arsenal, "pitchers": int(x.pitchers), "hh": r(x.stuff_plus_hh, 1), "mar": r(x.stuff_plus_mar, 1),
                   "costo": r(x.rv100_altitud), "whiff": r(x.whiff_hh, 3), "gb": r(x.groundball_hh, 3)} for x in a.itertuples()]
s = pd.read_csv(O / "shap_importancia_stuff.csv", index_col=0)
c["shap"] = {k: {"mar": r(v.mar, 3), "extrema": r(v.extrema, 3)} for k, v in s.iterrows()}

# ---- perfil ideal ----
sens = pd.read_csv(O / "sensibilidad_altitud.csv")
c["sensibilidad"] = [{"tipo": x.tipo, "cambio": x.cambio, "mar": r(x.puntos_mar), "hh": r(x.puntos_hh)} for x in sens.itertuples()]
pf = pd.read_csv(O / "perfil_ideal_tipo.csv")
c["perfil"] = pf.round(2).replace({np.nan: None}).to_dict(orient="records")

SALIDA.write_text(json.dumps(c, ensure_ascii=False, indent=1), encoding="utf-8")
print(json.dumps({k: c[k] for k in ["n_pitches", "n_crudo", "n_pitchers", "contacto_r2", "escala", "ranking_vs_anterior",
                                     "delta_liga", "costo_liga_rv100", "sd_pitcher", "calibracion", "deciles_stuff_rv100"]},
                 ensure_ascii=False, indent=1))
