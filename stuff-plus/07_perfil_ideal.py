# Perfil fisico ideal para Harp Helu, solo con lanzamientos reales (sin extrapolar).
#
# 1. Perfil del top 10%: para cada tipo de pitch, que caracteristicas tienen los pitcher x tipo
#    (100+ pitches) con mejor Stuff+ proyectado a Harp Helu, contra la mediana del tipo. El
#    movimiento se expresa medido a nivel del mar, que es como llega el reporte de un prospecto.
# 2. Sensibilidad: a cada pitch real se le sube 1 mph, 1 in de IVB, 1 in de HB hacia el brazo,
#    100 rpm o 0.25 ft de extension (medidos a nivel del mar) y se mide cuanto cambia su valor
#    a nivel del mar y en Harp Helu. Responde "que conviene buscar" y "que importa mas en altitud".
#
# Reemplaza la busqueda en rejilla de 04_scores.py, cuyos optimos caian en el borde del rango.
# Necesita los modelos de 03 y las salidas de 04. Salidas en outputs/.
import json
import numpy as np
import pandas as pd

from config import OUT, MODELS, STUFF_FEATS, PITCH_TYPES, PITCH_ABREV
from utils import cargar_factores, mover_a_altitud, features_stuff, cargar_modelo

MIN_PITCHES = 100      # pitcher x tipo con al menos estos pitches
TOP = 0.10             # top 10%
MUESTRA = 20000        # pitches por tipo para la sensibilidad
SEED = 7

df = pd.read_parquet(OUT / "pitches_features.parquet")
sp = pd.read_parquet(OUT / "stuff_plus_por_pitch.parquet", columns=["PitchUID", "stuff_plus_hh"])
df = df.merge(sp, on="PitchUID", how="left", validate="1:1")
factores = cargar_factores()
m = cargar_modelo(MODELS / "stuff_xrv.txt")
esc = {int(a): e["todas"] for a, e in json.load(open(MODELS / "referencia_tipos.json"))["escala_proyectada"].items()}
mar = mover_a_altitud(df, 0, factores)   # todos los pitches con su forma medida a nivel del mar

# ---- 1. Perfil del top 10% por tipo ----------------------------------------
cols = {"velo": "RelSpeed", "ivb": "InducedVertBreak", "hb": "hb_arm", "spin": "SpinRate", "ext": "Extension",
        "alt_release": "RelHeight", "velo_vs_recta": "velo_diff_fb", "ivb_vs_recta": "ivb_diff_fb",
        "hb_vs_recta": "hb_diff_fb"}
g = mar.assign(stuff_plus_hh=df["stuff_plus_hh"]).groupby(["pitcher_anon_id", "year", "AutoPitchType"]).agg(
    pitches=("PitchUID", "size"), stuff_plus_hh=("stuff_plus_hh", "mean"),
    es_primaria=("fb_tipo", lambda s: 0), **{k: (v, "mean") for k, v in cols.items()}).reset_index()
fb_tipo = df.groupby(["pitcher_anon_id", "year"])["fb_tipo"].first()
g["es_primaria"] = (g.set_index(["pitcher_anon_id", "year"]).index.map(fb_tipo) == g["AutoPitchType"]).astype(int)
g = g[g.pitches >= MIN_PITCHES]

filas = []
for tipo in PITCH_TYPES:
    t = g[g.AutoPitchType == tipo]
    if len(t) < 30:
        continue
    corte = t.stuff_plus_hh.quantile(1 - TOP)
    top, resto = t[t.stuff_plus_hh >= corte], t
    # para los diferenciales contra la recta, solo cuando el pitch no es la recta primaria
    sec_top, sec_all = top[top.es_primaria == 0], resto[resto.es_primaria == 0]
    for grupo, d, sec in [("top 10%", top, sec_top), ("mediana del tipo", resto, sec_all)]:
        fila = {"tipo": tipo, "grupo": grupo, "pitcher_tipo": len(d), "stuff_plus_hh": d.stuff_plus_hh.median()}
        for k in ["velo", "ivb", "hb", "spin", "ext", "alt_release"]:
            fila[k] = d[k].median()
        for k in ["velo_vs_recta", "ivb_vs_recta", "hb_vs_recta"]:
            fila[k] = sec[k].median() if len(sec) >= 10 else np.nan
        filas.append(fila)
perfil = pd.DataFrame(filas)
perfil.round(2).to_csv(OUT / "perfil_ideal_tipo.csv", index=False)

# ---- 2. Sensibilidad: cuanto vale cada mejora a nivel del mar y en Harp Helu ----
CAMBIOS = [("velo", "+1 mph", 1.0), ("ivb", "+1 in de subida (IVB)", 1.0), ("hb", "+1 in hacia el brazo (HB)", 1.0),
           ("spin", "+100 rpm", 100.0), ("ext", "+0.25 ft de extension", 0.25)]


def perturbar(d, var, delta):
    # el mismo pitch con una caracteristica distinta, medida a nivel del mar. Si el pitch es la
    # recta primaria del pitcher, su referencia se mueve con el (los diferenciales no cambian).
    d = d.copy()
    es_fb = d["AutoPitchType"].eq(d["fb_tipo"])
    col, fb_col = {"velo": ("RelSpeed", "fb_velo"), "ivb": ("InducedVertBreak", "fb_ivb"), "hb": ("hb_arm", "fb_hb"),
                   "spin": ("SpinRate", None), "ext": ("Extension", None)}[var]
    d[col] = d[col] + delta
    if fb_col:
        d.loc[es_fb, fb_col] = d.loc[es_fb, fb_col] + delta
    return features_stuff(d)


def valor(d, alt):
    # xRV del pitch lanzado en el parque `alt` (reescala el movimiento si alt != 0)
    x = mover_a_altitud(d, alt, factores) if alt != 0 else d.assign(alt=0)
    return m.predict(x[STUFF_FEATS])


sens = []
rng = np.random.default_rng(SEED)
for tipo in PITCH_TYPES:
    base = mar[mar.AutoPitchType == tipo]
    base = base.loc[rng.choice(base.index, size=min(MUESTRA, len(base)), replace=False)]
    v0 = {a: valor(base, a) for a in (0, 2)}
    for var, etiqueta, delta in CAMBIOS:
        p = perturbar(base, var, delta)
        fila = {"tipo": tipo, "cambio": etiqueta, "pitches": len(base)}
        for a, nombre in [(0, "mar"), (2, "hh")]:
            dx = valor(p, a) - v0[a]
            fila[f"rv100_{nombre}"] = 100 * dx.mean()                       # carreras del bateador / 100
            fila[f"puntos_{nombre}"] = -10 * dx.mean() / esc[a]["sigma"]    # puntos Stuff+ (mas = mejor)
        sens.append(fila)
sens = pd.DataFrame(sens)
sens["puntos_hh_menos_mar"] = sens["puntos_hh"] - sens["puntos_mar"]
sens.round(3).to_csv(OUT / "sensibilidad_altitud.csv", index=False)

# ---- 3. Figura: cuanto vale cada mejora en cada parque --------------------------
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from config import FIGS

MAR, HH, TINTA, SUAVE = "#1f66b0", "#c2553d", "#1f1f1f", "#6b6b6b"   # validado con dataviz (CVD ΔE 18.7)
paneles = [("+1 mph", "+1 mph de velocidad"), ("+1 in de subida (IVB)", "+1 in de subida (IVB)"),
           ("+1 in hacia el brazo (HB)", "+1 in hacia el brazo (HB)")]
tipos = [t for t in PITCH_TYPES if t in sens.tipo.unique()]
plt.rcParams.update({"figure.dpi": 150, "font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#bdbdbd", "xtick.color": SUAVE, "ytick.color": TINTA})
fig, axes = plt.subplots(1, 3, figsize=(10, 3.6), sharey=True)
y = np.arange(len(tipos))[::-1]
for ax, (cambio, titulo) in zip(axes, paneles):
    s = sens[sens.cambio == cambio].set_index("tipo").loc[tipos]
    ax.axvline(0, color="#bdbdbd", lw=1)
    for yi, (a, b) in zip(y, zip(s.puntos_mar, s.puntos_hh)):
        ax.plot([a, b], [yi, yi], color="#d0d0d0", lw=2, zorder=1)
    ax.scatter(s.puntos_mar, y, s=46, facecolor="white", edgecolor=MAR, linewidth=2, zorder=3, label="Nivel del mar")
    ax.scatter(s.puntos_hh, y, s=46, color=HH, edgecolor="white", linewidth=1.5, zorder=4, label="Harp Helú")
    ax.set_title(titulo, loc="left", fontsize=10, color=TINTA)
    ax.grid(axis="x", color="#ececec", lw=0.8); ax.set_axisbelow(True)
    ax.set_xlabel("Cambio en Stuff+ (puntos)", color=SUAVE)
axes[0].set_yticks(y, [f"{t} ({PITCH_ABREV[t]})" for t in tipos])
h, l = axes[0].get_legend_handles_labels()
# leyenda abajo y titulo arriba: juntos en la misma linea se encimaban
fig.legend(h, l, frameon=False, loc="lower center", ncol=2, fontsize=8.5)
fig.suptitle("Qué vale cada mejora a nivel del mar y en Harp Helú (mismo pitch real, movimiento medido a nivel del mar)",
             x=0.01, ha="left", fontsize=10.5, color=TINTA)
fig.tight_layout(rect=(0, 0.06, 1, 1)); fig.savefig(FIGS / "sensibilidad_altitud.png"); plt.close(fig)

# ---- 4. Resumen en texto --------------------------------------------------------
with open(OUT / "perfil_ideal.md", "w", encoding="utf-8") as f:
    f.write("# Perfil fisico ideal para Harp Helu\n\n")
    f.write(f"Solo con lanzamientos reales. Pitcher x tipo con {MIN_PITCHES}+ pitches; movimiento medido a nivel del mar "
            "(IVB y HB del lado del brazo; HB negativo = hacia el guante).\n\n## Perfil del top 10% contra la mediana\n\n")
    f.write(perfil.round(1).to_markdown(index=False) + "\n\n")
    f.write("## Cuanto vale cada mejora: nivel del mar contra Harp Helu (puntos Stuff+, mas = mejor)\n\n")
    piv = sens.pivot_table(index="tipo", columns="cambio", values=["puntos_mar", "puntos_hh"]).round(2)
    f.write(piv.reindex(PITCH_TYPES).to_markdown() + "\n")
print(perfil.round(1).to_string(index=False))
print()
print(sens.round(2).to_string(index=False))
