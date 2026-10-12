"""
Análisis exploratorio inicial - Hackathon Diablos Rojos (Stuff+)

Uso:
    pip install pandas pyarrow numpy scipy
    python eda_stuff.py stuff_model_df.parquet          # dataset completo
    python eda_stuff.py muestra_stuff.parquet           # muestra

Genera:
    eda_resultados.json   (todas las tablas, las usa el reporte)
    y además imprime las tablas principales en consola.
"""
import sys
import json
import numpy as np
import pandas as pd
from scipy import stats

ruta = sys.argv[1] if len(sys.argv) > 1 else "muestra_stuff.parquet"
df = pd.read_parquet(ruta)
R = {"n_pitches": int(len(df))}

# ---------------------------------------------------------------------------
# 1. Limpieza básica
# ---------------------------------------------------------------------------
df["EffectiveVelo"] = pd.to_numeric(df["EffectiveVelo"], errors="coerce")  # viene como texto
df["AutoPitchType"] = df["AutoPitchType"].astype(str)
for c in ["PitcherThrows", "BatterSide"]:
    df.loc[~df[c].isin(["Right", "Left"]), c] = np.nan

# Normalizar al "lado del brazo": para zurdos se invierte el signo horizontal,
# así un mismo tipo de pitch de zurdo y derecho queda en la misma escala.
zurdo = df["PitcherThrows"].eq("Left")
df["HB_arm"] = np.where(zurdo, -df["HorzBreak"], df["HorzBreak"])
df["RelSide_arm"] = np.where(zurdo, -df["RelSide"], df["RelSide"])
df["SpinAxis_arm"] = np.where(zurdo, 360 - df["SpinAxis"], df["SpinAxis"])
df["TotalBreak"] = np.hypot(df["InducedVertBreak"], df["HorzBreak"])

ALT_ORDEN = ["No Altitude", "Medium Altitude", "Extreme Altitude"]
TIPOS = ["Four-Seam", "Sinker", "Cutter", "Slider", "Curveball", "Changeup", "Splitter"]

# Banderas de resultado útiles
df["in_play"] = df["PitchCall"].astype(str).eq("InPlay")
df["is_gb"] = df["hit_type"].eq("GroundBall") & df["in_play"]
df["is_fb"] = df["hit_type"].eq("FlyBall") & df["in_play"]
df["hard_hit"] = (df["ExitSpeed"] >= 95) & df["in_play"]
df["csw"] = df["is_called_strike"].fillna(0) + df["is_whiff"].fillna(0)

# ---------------------------------------------------------------------------
# 2. Calidad de datos
# ---------------------------------------------------------------------------
calidad = []
calidad.append(["Columna de estadio", "No existe. Solo hay altitude_category (3 niveles); no se puede aislar el Harp Helú de otros estadios en la misma categoría."])
calidad.append(["is_hit_by_pitch", f"Siempre 0, pero PitchCall='HitByPitch' aparece {int((df['PitchCall'].astype(str)=='HitByPitch').sum())} veces. Usar PitchCall."])
z = df[df["in_strike_zone"] == 1]
calidad.append(["in_strike_zone", f"Zona estrecha: solo {df['in_strike_zone'].mean():.0%} de pitches marcados en zona (alto {z.PlateLocHeight.min():.2f}–{z.PlateLocHeight.max():.2f} ft, lado ±{z.PlateLocSide.abs().max():.2f} ft). Lo típico es ~45-50%."])
calidad.append(["hit_type", "Se llena también en fouls. Para groundball% filtrar PitchCall == 'InPlay'."])
calidad.append(["EffectiveVelo", "Viene como texto; convertir a número."])
calidad.append(["Coeficientes PitchTrajectory*", "Las etiquetas X/Y/Z no coinciden con el diccionario (Xc0≈55 ft es distancia, Yc0≈altura, Zc0≈lado). Redundantes con x0/z0/vx0... "])
calidad.append(["altitude_category", f"{df['altitude_category'].isna().mean():.1%} de filas sin categoría."])
calidad.append(["PitcherThrows / BatterSide", "Incluyen 'Undefined' y vacíos (<0.5%)."])
calidad.append(["Run value", "No viene en los datos. Hay que construirlo (RunsScored/OutsOnPlay + matriz de 24 estados base-out, o pesos lineales por evento)."])
R["calidad"] = calidad

faltantes = df.isna().mean().sort_values(ascending=False)
R["faltantes"] = {k: round(float(v) * 100, 1) for k, v in faltantes[faltantes > 0].items()}

R["por_anio_altitud"] = (
    pd.crosstab(df["year"], df["altitude_category"])[ALT_ORDEN].reset_index().to_dict("records")
)
R["n_tipos"] = df["AutoPitchType"].value_counts().to_dict()
R["n_pitchers"] = int(df["pitcher_anon_id"].nunique())
R["n_juegos"] = int(df["game_anon_id"].nunique())

# ---------------------------------------------------------------------------
# 3. Perfil de cada tipo de pitch
# ---------------------------------------------------------------------------
base = df[df["AutoPitchType"].isin(TIPOS)]
perfil = (
    base.groupby("AutoPitchType")
    .agg(n=("RelSpeed", "size"), velo=("RelSpeed", "median"), spin=("SpinRate", "median"),
         ivb=("InducedVertBreak", "median"), hb=("HB_arm", "median"),
         ext=("Extension", "median"))
    .reindex(TIPOS).round(1)
)
R["perfil_tipos"] = perfil.reset_index().to_dict("records")
print("\n== Perfil por tipo de pitch (HB normalizado al lado del brazo) ==\n", perfil)

# Nube de movimiento (muestra pequeña para graficar)
nube = base.dropna(subset=["InducedVertBreak", "HB_arm"]).sample(4000, random_state=1)
R["nube"] = nube[["AutoPitchType", "HB_arm", "InducedVertBreak", "RelSpeed"]].round(1).values.tolist()

# ---------------------------------------------------------------------------
# 4. Efecto altitud en el MOVIMIENTO
#    (a) comparación simple    (b) mismo pitcher, mismo pitch, distinta altitud
# ---------------------------------------------------------------------------
vars_mov = ["InducedVertBreak", "HB_arm", "TotalBreak", "SpinRate", "RelSpeed"]
simple = (
    base.groupby(["AutoPitchType", "altitude_category"])[vars_mov].mean()
    .round(2).reset_index()
)
R["mov_simple"] = simple.to_dict("records")

MIN_N = 8
g = (base.dropna(subset=["altitude_category"])
     .groupby(["pitcher_anon_id", "AutoPitchType", "altitude_category"])
     .agg(n=("RelSpeed", "size"), **{v: (v, "mean") for v in vars_mov}))
g = g[g["n"] >= MIN_N].reset_index()

pareado = []
for alt in ["Medium Altitude", "Extreme Altitude"]:
    a = g[g.altitude_category == "No Altitude"].set_index(["pitcher_anon_id", "AutoPitchType"])
    b = g[g.altitude_category == alt].set_index(["pitcher_anon_id", "AutoPitchType"])
    m = a.join(b, lsuffix="_no", rsuffix="_alt", how="inner")
    for tipo in TIPOS + ["Todos"]:
        mm = m if tipo == "Todos" else m.xs(tipo, level=1, drop_level=False)
        if len(mm) < 10:
            continue
        fila = {"altitud": alt, "tipo": tipo, "pares": int(len(mm))}
        for v in vars_mov:
            d = mm[f"{v}_alt"] - mm[f"{v}_no"]
            if v == "HB_arm":
                # para pitches de ruptura al lado del guante (slider/curva/cutter) la HB es negativa;
                # usamos magnitud para que "delta < 0" siempre signifique "menos movimiento"
                d = mm[f"{v}_alt"].abs() - mm[f"{v}_no"].abs()
            if v == "InducedVertBreak":
                d = mm[f"{v}_alt"].abs() - mm[f"{v}_no"].abs()
            se = d.std(ddof=1) / np.sqrt(len(d))
            fila[v] = round(float(d.mean()), 2)
            fila[v + "_lo"] = round(float(d.mean() - 1.96 * se), 2)
            fila[v + "_hi"] = round(float(d.mean() + 1.96 * se), 2)
            fila[v + "_p"] = float(stats.ttest_1samp(d, 0).pvalue)
        pareado.append(fila)
pareado = pd.DataFrame(pareado)
R["mov_pareado"] = pareado.to_dict("records")
print("\n== Mismo pitcher, mismo pitch: (altitud − nivel del mar). |IVB| y |HB| en pulgadas ==")
print(pareado[["altitud", "tipo", "pares", "InducedVertBreak", "InducedVertBreak_lo", "InducedVertBreak_hi",
               "HB_arm", "SpinRate", "RelSpeed"]].to_string(index=False))

# ---------------------------------------------------------------------------
# 5. Efecto altitud en los RESULTADOS
# ---------------------------------------------------------------------------
def tasas(x):
    sw = x["is_swing"] == 1
    fuera = x["in_strike_zone"] == 0
    bip = x["in_play"]
    fb = x["is_fb"]
    return pd.Series({
        "pitches": len(x),
        "whiff_x_swing": x.loc[sw, "is_whiff"].mean(),
        "chase": x.loc[fuera, "is_swing"].mean(),
        "csw": x["csw"].mean(),
        "gb_pct": x.loc[bip, "is_gb"].mean(),
        "ev_prom": x.loc[bip, "ExitSpeed"].mean(),
        "hard_hit": x.loc[bip, "hard_hit"].mean(),
        "dist_fly": x.loc[fb, "Distance"].mean(),
        "hr_x_fly": x.loc[fb, "home_run"].mean(),
        "hr_x_bip": x.loc[bip, "home_run"].mean(),
        "carreras_x_100": x["RunsScored"].mean() * 100,
    })

res_alt = df.dropna(subset=["altitude_category"]).groupby("altitude_category").apply(tasas).reindex(ALT_ORDEN)
R["res_altitud"] = res_alt.round(4).reset_index().to_dict("records")
print("\n== Resultados por altitud ==\n", res_alt.round(3).T)

# HR/fly ball por altitud: prueba de proporciones (extrema vs nivel del mar)
fbx = df[df.is_fb]
ct = pd.crosstab(fbx.altitude_category, fbx.home_run)
chi = stats.chi2_contingency(ct.loc[["No Altitude", "Extreme Altitude"]])
R["hr_fly_p"] = float(chi[1])

# Whiff/swing por tipo y altitud
wt = (base[(base.is_swing == 1)].dropna(subset=["altitude_category"])
      .groupby(["AutoPitchType", "altitude_category"])["is_whiff"].agg(["mean", "size"]).reset_index())
R["whiff_tipo_alt"] = wt.round(4).to_dict("records")

# ---------------------------------------------------------------------------
# 6. Correlaciones
#    (a) redundancia entre features físicas
#    (b) features vs resultados, a nivel pitcher × tipo de pitch (≥40 pitches)
# ---------------------------------------------------------------------------
feats = ["RelSpeed", "EffectiveVelo", "ZoneSpeed", "SpinRate", "SpinAxis_arm", "InducedVertBreak", "VertBreak",
         "HB_arm", "pfxz", "RelHeight", "RelSide_arm", "Extension", "VertApprAngle", "HorzApprAngle",
         "VertRelAngle", "SpeedDrop", "ZoneTime"]
cm = base[base.AutoPitchType == "Four-Seam"][feats].corr(method="spearman").round(2)
R["corr_feats"] = {"cols": feats, "m": cm.values.tolist()}
pares_red = []
for i, a in enumerate(feats):
    for b in feats[i + 1:]:
        r = cm.loc[a, b]
        if abs(r) >= 0.85:
            pares_red.append([a, b, float(r)])
R["redundantes"] = sorted(pares_red, key=lambda x: -abs(x[2]))
print("\n== Pares de features muy correlacionados (Four-Seam, |rho|≥0.85) ==")
for p in R["redundantes"]:
    print(p)

feats_out = ["RelSpeed", "SpinRate", "InducedVertBreak", "HB_arm", "TotalBreak", "Extension",
             "RelHeight", "VertApprAngle", "SpinAxis_arm"]
outs = ["whiff_x_swing", "chase", "csw", "gb_pct", "hard_hit"]


def agg_pt(x):
    t = tasas(x)
    for f in feats_out:
        t[f] = x[f].mean()
    return t


corr_out = {}
for tipo in ["Four-Seam", "Sinker", "Slider", "Curveball", "Changeup"]:
    sub = base[base.AutoPitchType == tipo]
    a = sub.groupby("pitcher_anon_id").filter(lambda x: len(x) >= 40).groupby("pitcher_anon_id").apply(agg_pt)
    m = []
    for f in feats_out:
        fila = []
        for o in outs:
            ok = a[[f, o]].dropna()
            fila.append(round(float(stats.spearmanr(ok[f], ok[o])[0]), 2) if len(ok) > 10 else None)
        m.append(fila)
    corr_out[tipo] = {"n_pitchers": int(len(a)), "m": m}
R["corr_out"] = {"feats": feats_out, "outs": outs, "tipos": corr_out}
print("\n== Correlación (Spearman) feature vs resultado, a nivel pitcher, Four-Seam ==")
print(pd.DataFrame(corr_out["Four-Seam"]["m"], index=feats_out, columns=outs))

# Whiff% de la recta según IVB y velocidad (relación clásica)
fs = base[(base.AutoPitchType == "Four-Seam") & (base.is_swing == 1)].copy()
fs["ivb_bin"] = pd.cut(fs.InducedVertBreak, [-50, 12, 14, 16, 18, 20, 50],
                       labels=["<12", "12-14", "14-16", "16-18", "18-20", "20+"])
fs["velo_bin"] = pd.cut(fs.RelSpeed, [0, 90, 93, 200], labels=["<90", "90-93", "93+"])
wh = fs.groupby(["velo_bin", "ivb_bin"], observed=True)["is_whiff"].agg(["mean", "size"]).reset_index()
R["fs_whiff"] = wh.astype({"velo_bin": str, "ivb_bin": str}).round(4).to_dict("records")

with open("eda_resultados.json", "w") as f:
    json.dump(R, f, ensure_ascii=False, default=lambda o: None if pd.isna(o) else str(o))
print("\nListo: eda_resultados.json")
