# EDA enfocado en la hipotesis central: a 2,240 m la bola se mueve menos y vuela mas.
# Comparamos al mismo pitcher lanzando en distintos parques para no confundir
# el efecto del aire con quien lanza en cada estadio.
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from config import OUT, FIGS, ALT_CODE, ALT_METROS, PITCH_TYPES, PITCH_ABREV
from utils import cargar_datos, quitar_outliers, espejo_zurdos, densidad_relativa

MIN_PITCHES = 25   # minimo por pitcher-temporada-tipo-parque para que el promedio no sea ruido

df = cargar_datos()
df = quitar_outliers(df)
df = espejo_zurdos(df)
df["alt"] = df["altitude_category"].map(ALT_CODE)
print(f"{len(df):,} pitches, {df.pitcher_anon_id.nunique()} pitchers, {df.game_anon_id.nunique()} juegos")
print(df.groupby("alt").size().rename("pitches por bucket de altitud"))

# ---- 1. Medias crudas por tipo y parque ------------------------------------
cols = ["RelSpeed", "SpinRate", "InducedVertBreak", "hb_arm", "SpeedDrop", "VertApprAngle"]
medias = df.groupby(["AutoPitchType", "alt"])[cols].mean().round(2)
medias.to_csv(OUT / "eda_medias_tipo_altitud.csv")
print("\nMedias por tipo y altitud:\n", medias)

# ---- 2. Comparacion pareada dentro del mismo pitcher -----------------------
# Promedio por pitcher-temporada-tipo en cada parque, nos quedamos con los que
# tienen muestra en ambos y comparamos contra nivel del mar (alt=0).
g = (df.groupby(["pitcher_anon_id", "year", "AutoPitchType", "alt"])
       .agg(n=("PitchUID", "size"), ivb=("InducedVertBreak", "mean"), hb=("hb_arm", "mean"),
            spin=("SpinRate", "mean"), velo=("RelSpeed", "mean"), drop=("SpeedDrop", "mean"),
            vaa=("VertApprAngle", "mean"))
       .reset_index())
g = g[g["n"] >= MIN_PITCHES]
w = g.pivot_table(index=["pitcher_anon_id", "year", "AutoPitchType"], columns="alt",
                  values=["ivb", "hb", "spin", "velo", "drop", "vaa"])


def ratio_origen(x, y):
    # pendiente por el origen: y = r * x. Respeta el signo (curvas tienen IVB negativo)
    return float((x * y).sum() / (x * x).sum())


filas, ratios = [], {}
for alt in (1, 2):
    for tipo in PITCH_TYPES + ["_pooled"]:
        sub = w if tipo == "_pooled" else w.xs(tipo, level="AutoPitchType")
        sub = sub.dropna(subset=[("ivb", 0), ("ivb", alt)])
        if len(sub) < 5:
            continue
        fila = {"alt": alt, "tipo": tipo, "pares": len(sub)}
        for v in ["ivb", "hb", "spin", "velo", "drop", "vaa"]:
            d = sub[(v, alt)] - sub[(v, 0)]
            fila[f"delta_{v}"] = round(d.mean(), 3)
            fila[f"ee_{v}"] = round(d.std() / np.sqrt(len(sub)), 3)
        fila["ratio_ivb"] = round(ratio_origen(sub[("ivb", 0)], sub[("ivb", alt)]), 4)
        fila["ratio_hb"] = round(ratio_origen(sub[("hb", 0)], sub[("hb", alt)]), 4)
        filas.append(fila)
        ratios.setdefault(tipo, {"ivb": {"0": 1.0}, "hb": {"0": 1.0}})
        ratios[tipo]["ivb"][str(alt)] = fila["ratio_ivb"]
        ratios[tipo]["hb"][str(alt)] = fila["ratio_hb"]

deltas = pd.DataFrame(filas)
deltas.to_csv(OUT / "eda_delta_movimiento.csv", index=False)
print("\nDelta de movimiento vs nivel del mar (mismo pitcher):")
print(deltas[["alt", "tipo", "pares", "delta_ivb", "delta_hb", "delta_spin", "delta_drop", "ratio_ivb", "ratio_hb"]].to_string(index=False))

# Tipos con pocos pares (splitter, cutter) heredan el factor conjunto.
for tipo in PITCH_TYPES:
    pares = deltas[(deltas.tipo == tipo) & (deltas.alt == 2)]["pares"]
    if tipo not in ratios or pares.empty or pares.iloc[0] < 50:
        ratios[tipo] = ratios["_pooled"]
    for alt in ("1", "2"):
        for v in ("ivb", "hb"):
            ratios[tipo][v].setdefault(alt, ratios["_pooled"][v][alt])

# Referencia fisica: el efecto Magnus escala con la densidad del aire.
fisica = {str(a): round(densidad_relativa(m) / densidad_relativa(ALT_METROS[0]), 4) for a, m in ALT_METROS.items()}
print("\nDensidad relativa a nivel del mar por bucket (atmosfera estandar):", fisica)
with open(OUT / "factores_altitud.json", "w") as f:
    json.dump({"ratio": ratios, "densidad_relativa": fisica, "min_pitches": MIN_PITCHES}, f, indent=2)

# ---- 3. Que pasa con la bola bateada ----------------------------------------
ip = df[df["PitchCall"].eq("InPlay")]
fb = ip[ip["hit_type"].eq("FlyBall")]
bateo = pd.DataFrame({
    "bip": ip.groupby("alt").size(),
    "hit_rate_bip": ip.groupby("alt")["is_hit"].mean().round(4),
    "hr_por_bip": ip.groupby("alt")["home_run"].mean().round(4),
    "hr_por_flyball": fb.groupby("alt")["home_run"].mean().round(4),
    "gb_pct": ip.groupby("alt")["hit_type"].apply(lambda s: s.eq("GroundBall").mean()).round(4),
    "exit_speed": ip.groupby("alt")["ExitSpeed"].mean().round(2),
})
# distancia a EV y angulo fijos: aqui se ve el carry puro
bien = ip[ip["ExitSpeed"].between(95, 105) & ip["Angle"].between(25, 35)]
bateo["dist_ev95_105_la25_35"] = bien.groupby("alt")["Distance"].mean().round(1)
bateo["hr_ev95_105_la25_35"] = bien.groupby("alt")["home_run"].mean().round(3)
# whiff por swing del mismo pitcher en ambos parques
sw = df[df["is_swing"].eq(1)].groupby(["pitcher_anon_id", "year", "alt"]).agg(n=("is_whiff", "size"), whiff=("is_whiff", "mean")).reset_index()
sw = sw[sw.n >= 50].pivot_table(index=["pitcher_anon_id", "year"], columns="alt", values="whiff")
for alt in (1, 2):
    par = sw.dropna(subset=[0, alt])
    bateo.loc[alt, "delta_whiff_swing_vs_mar"] = round((par[alt] - par[0]).mean(), 4)
bateo.to_csv(OUT / "eda_bateo_altitud.csv")
print("\nBola bateada por altitud:\n", bateo.T)

# ---- 4. Figuras -------------------------------------------------------------
plt.rcParams.update({"figure.dpi": 130, "axes.spines.top": False, "axes.spines.right": False})

# a) perdida de movimiento por tipo (solo tipos con muestra decente de pares)
d2 = deltas[(deltas.alt == 2) & (deltas.tipo != "_pooled") & (deltas.pares >= 50)].copy()
d2["ivb_pct"] = (d2["ratio_ivb"] - 1) * 100
d2["hb_pct"] = (d2["ratio_hb"] - 1) * 100
fig, ax = plt.subplots(figsize=(7, 3.8))
x = np.arange(len(d2))
ax.bar(x - 0.2, d2["ivb_pct"], 0.4, label="Induced vertical break", color="#2b5d8a")
ax.bar(x + 0.2, d2["hb_pct"], 0.4, label="Horizontal break", color="#c2553d")
ax.axhline((fisica["2"] - 1) * 100, ls="--", c="gray", lw=1, label="Densidad del aire (fisica)")
ax.set_xticks(x, [PITCH_ABREV[t] for t in d2.tipo])
ax.set_ylabel("% de movimiento vs nivel del mar")
ax.set_title("Mismo pitcher, mismo pitch: cuanto se pierde en altitud extrema")
ax.legend(frameon=False, fontsize=8)
fig.tight_layout(); fig.savefig(FIGS / "eda_perdida_movimiento.png"); plt.close(fig)

# b) carry: distancia vs exit speed en elevados
fly = ip[ip["Angle"].between(20, 40) & ip["Distance"].notna()].copy()
fly["ev_bin"] = (fly["ExitSpeed"] // 2.5) * 2.5
fig, ax = plt.subplots(figsize=(7, 3.8))
for alt, col in zip((0, 1, 2), ("#2b5d8a", "#7a7a7a", "#c2553d")):
    s = fly[fly.alt == alt].groupby("ev_bin")["Distance"].agg(["mean", "size"])
    s = s[(s["size"] >= 30) & (s.index >= 80)]
    ax.plot(s.index, s["mean"], marker="o", ms=3, color=col, label=["Nivel del mar", "Altitud media", "Altitud extrema"][alt])
ax.set_xlabel("Exit speed (mph), angulo 20-40"); ax.set_ylabel("Distancia (ft)")
ax.set_title("La misma bola bateada viaja mas lejos en altitud")
ax.legend(frameon=False)
fig.tight_layout(); fig.savefig(FIGS / "eda_carry_distancia.png"); plt.close(fig)

# c) mapa de movimiento: centroide por tipo, flecha de nivel del mar a extrema
cent = df.groupby(["AutoPitchType", "alt"])[["hb_arm", "InducedVertBreak"]].mean()
fig, ax = plt.subplots(figsize=(6, 6))
for tipo in PITCH_TYPES:
    a, b = cent.loc[(tipo, 0)], cent.loc[(tipo, 2)]
    ax.annotate("", xy=(b.hb_arm, b.InducedVertBreak), xytext=(a.hb_arm, a.InducedVertBreak),
                arrowprops=dict(arrowstyle="->", color="#c2553d", lw=1.5))
    ax.scatter(a.hb_arm, a.InducedVertBreak, color="#2b5d8a", s=40, zorder=3)
    ax.text(a.hb_arm + 0.4, a.InducedVertBreak + 0.4, PITCH_ABREV[tipo], fontsize=9)
ax.axhline(0, c="lightgray", lw=1); ax.axvline(0, c="lightgray", lw=1)
ax.set_xlabel("Horizontal break, lado del brazo (+)"); ax.set_ylabel("Induced vertical break (in)")
ax.set_title("Centroides de movimiento: nivel del mar -> altitud extrema")
ax.set_aspect("equal")
fig.tight_layout(); fig.savefig(FIGS / "eda_mapa_movimiento_centroides.png"); plt.close(fig)
print("\nFiguras en", FIGS)
