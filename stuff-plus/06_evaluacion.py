# Evalua las tres capas con el protocolo comun del equipo (src/eval_utils.py, ver
# reports/eval_protocol.md): RMSE por pitcher x tipo contra el baseline nulo (xRV promedio por
# conteo), piso de ruido, % de varianza explicable capturada y estabilidad año a año.
# Usa las predicciones fuera de muestra que guarda 03_modelos.py; no entrena nada.
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from config import OUT

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from eval_utils import group_table, rv_metrics, stability  # noqa: E402

CAPAS = ["stuff", "location", "pitching"]
NOMBRE = {"pitcher": "pitcher holdout (5 folds)", "season": "season holdout (2026)",
          "park_holdout_extrema": "park holdout (altitud extrema)", "park_holdout_mar": "park holdout (nivel del mar)"}

base = pd.read_parquet(OUT / "pitches_features.parquet",
                       columns=["PitchUID", "year", "pitcher_anon_id", "AutoPitchType", "conteo", "rv", "rv_real"])
oof = pd.read_parquet(OUT / "oof_predicciones.parquet")
hold = pd.read_parquet(OUT / "pred_holdouts.parquet")

# el split por pitcher: el nulo es el promedio por conteo (en run value por conteo es ~0 por construccion)
partes = []
for capa in CAPAS:
    t = oof[["PitchUID", f"{capa}_xrv"]].rename(columns={f"{capa}_xrv": "xrv"})
    t["capa"], t["esquema"] = capa, "pitcher"
    partes.append(t)
pred = pd.concat(partes + [hold], ignore_index=True).merge(base, on="PitchUID", how="left", validate="m:1")
nulo_conteo = base.groupby("conteo")["rv"].mean()
pred["nulo"] = pred["nulo"].fillna(pred["conteo"].map(nulo_conteo))

filas = []
for (capa, esquema), t in pred.groupby(["capa", "esquema"]):
    for target, etiqueta in [("rv", "xRV (target del modelo)"), ("rv_real", "RV real (resultado observado)")]:
        test = t.assign(run_value=t[target])
        g0 = group_table(test, "nulo")
        rmse0 = float(np.sqrt(((g0["obs"] - g0["xrv"]) ** 2).mean()))
        m = rv_metrics(test, "xrv", rmse_null_group=rmse0)
        m.update(capa=capa, esquema=NOMBRE[esquema], contra=etiqueta, rmse_nulo_pitcher_tipo=rmse0,
                 corr_nulo=group_table(test, "nulo").pipe(lambda g: np.corrcoef(g["xrv"], g["obs"])[0, 1]))
        filas.append(m)
res = pd.DataFrame(filas)
orden = ["capa", "esquema", "contra", "pitches_test", "grupos_n50", "rmse_pitcher_tipo", "rmse_nulo_pitcher_tipo",
         "piso_ruido", "pct_varianza_explicable", "corr_ponderada_pitcher_tipo", "rmse_pitch"]
res = res[orden].sort_values(["contra", "esquema", "capa"])
res.to_csv(OUT / "evaluacion_protocolo.csv", index=False)

# estabilidad: ¿el promedio del pitcher en t predice su run value real en t+1?
o = oof   # ya trae rv y rv_real
est = []
for col, nombre in [("stuff_xrv", "Stuff+"), ("location_xrv", "Location+"), ("pitching_xrv", "Pitching+"),
                    ("rv", "xRV observado (referencia)"), ("rv_real", "RV real observado (referencia)")]:
    s = stability(o.assign(run_value=o["rv_real"]), col, "run_value")
    est.append({"predictor_en_t": nombre, **s})
est = pd.DataFrame(est)
est.to_csv(OUT / "evaluacion_estabilidad.csv", index=False)

with open(OUT / "evaluacion_protocolo.md", "w", encoding="utf-8") as f:
    f.write("# Evaluacion con el protocolo del equipo (src/eval_utils.py)\n\n")
    f.write("Metrica principal: RMSE del promedio por pitcher x tipo (grupos con 50+ pitches en el test) contra el "
            "baseline nulo del reto (xRV promedio por conteo). `pct_varianza_explicable` = 0% es el nulo, 100% es el "
            "piso de ruido (lo mejor posible con ese tamaño de muestra).\n\n")
    for contra in res["contra"].unique():
        f.write(f"## Contra {contra}\n\n" + res[res.contra == contra].drop(columns="contra").round(4).to_markdown(index=False) + "\n\n")
    f.write("## Estabilidad: promedio del pitcher en t contra su RV real en t+1 (200+ pitches en ambos años)\n\n")
    f.write(est.round(3).to_markdown(index=False) + "\n")
print(res.round(4).to_string(index=False))
print("\n", est.round(3).to_string(index=False))
