# Aplica los modelos finales: Stuff+, Location+ y Pitching+ por pitch, agregados
# por pitcher y arsenal, efecto altitud por tipo y forma, estabilidad año a año
# y los mapas de movimiento (el perfil ideal esta en 07_perfil_ideal.py). Todo sale a outputs/.
import json
import numpy as np
import pandas as pd
import lightgbm as lgb
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from config import OUT, FIGS, MODELS, STUFF_FEATS, LOC_FEATS, PITCHING_FEATS, PITCH_TYPES, PITCH_ABREV, FASTBALLS, ALT_NOMBRE
from utils import escala_stuff, cargar_factores, mover_a_altitud

df = pd.read_parquet(OUT / "pitches_features.parquet")
factores = cargar_factores()
meta = json.load(open(MODELS / "escala.json"))
ESC = meta["escala"]
CAPAS = {"stuff": STUFF_FEATS, "location": LOC_FEATS, "pitching": PITCHING_FEATS}
boosters = {p.stem: lgb.Booster(model_file=str(p)) for p in MODELS.glob("*_*.txt") if p.stem != "contacto_xlw"}


def puntos(capa, xrv, year, alt):
    # 100 = promedio de la liga en ese parque y esa temporada. `alt` puede ser una serie
    # (el parque donde se lanzo) o un numero (el parque al que se proyecta el pitch).
    alt = np.broadcast_to(np.asarray(alt), np.shape(year))
    mu = np.array([ESC[capa][f"{y}|{a}"]["mu"] for y, a in zip(year, alt)])
    sg = np.array([ESC[capa][f"{y}|{a}"]["sigma"] for y, a in zip(year, alt)])
    return escala_stuff(xrv, mu, sg)


# ---- 1. Scores por pitch ----------------------------------------------------
for capa, feats in CAPAS.items():
    df[f"xrv_{capa}"] = boosters[f"{capa}_xrv"].predict(df[feats])
df["stuff_plus"] = puntos("stuff", df["xrv_stuff"], df["year"], df["alt"])
df["location_plus"] = puntos("location", df["xrv_location"], df["year"], df["alt"])
df["pitching_plus"] = puntos("pitching", df["xrv_pitching"], df["year"], df["alt"])
for tgt in ["whiff", "groundball", "hard_hit"]:
    df[f"p_{tgt}"] = boosters[f"stuff_{tgt}"].predict(df[STUFF_FEATS])
for tgt in ["called_strike", "chase", "pa_out"]:
    df[f"p_{tgt}"] = boosters[f"pitching_{tgt}"].predict(df[PITCHING_FEATS])

# El mismo pitch simulado en Harp Helu y a nivel del mar. Tres variantes para
# separar el efecto del entorno (misma forma) del efecto de la forma (menos break).
# Dos maneras de leer el cambio:
#   - rv100_*: en carreras del bateador por 100 pitches (positivo = el pitch empeora). Es el
#     efecto absoluto de la altitud: cuanto mas cuesta ese pitch en CDMX.
#   - delta_hh_vs_mar: en puntos Stuff+, cada version contra el promedio de su propio parque.
#     Es el efecto relativo: si el pitch pierde mas (negativo) o menos (positivo) que el pitch
#     promedio de la liga al subir a CDMX. Esto es lo que decide que perfiles conviene buscar.
#   Las proyecciones se escalan contra la liga completa proyectada a ese mismo parque: 100 en
#   stuff_plus_hh = el pitch promedio de la liga si todos se lanzaran en Harp Helu. Asi el delta
#   relativo promedia exactamente 0 y la escala proyectada se guarda para el perfil y el dashboard.
mar = mover_a_altitud(df, 0, factores)
hh = mover_a_altitud(df, 2, factores)
mar_en_hh = mar.copy(); mar_en_hh["alt"] = 2
ESC_PROY = {}
for nombre, d, alt_ref in [("mar", mar, 0), ("hh", hh, 2), ("mar_en_hh", mar_en_hh, 2)]:
    x = pd.Series(boosters["stuff_xrv"].predict(d[STUFF_FEATS]), index=df.index)
    df[f"xrv_stuff_{nombre}"] = x
    if nombre != "mar_en_hh":
        e = {str(y): {"mu": float(x[df.year == y].mean()), "sigma": float(x[df.year == y].std())} for y in sorted(df.year.unique())}
        e["todas"] = {"mu": float(x.mean()), "sigma": float(x.std())}
        ESC_PROY[str(alt_ref)] = e
        mu = df["year"].astype(str).map({y: v["mu"] for y, v in e.items()})
        sg = df["year"].astype(str).map({y: v["sigma"] for y, v in e.items()})
        df[f"stuff_plus_{nombre}"] = escala_stuff(x, mu, sg)
    for tgt in ["whiff", "groundball", "hard_hit"]:
        df[f"p_{tgt}_{nombre}"] = boosters[f"stuff_{tgt}"].predict(d[STUFF_FEATS])
df["delta_hh_vs_mar"] = df["stuff_plus_hh"] - df["stuff_plus_mar"]
df["rv100_altitud"] = 100 * (df["xrv_stuff_hh"] - df["xrv_stuff_mar"])
# movimiento del mismo pitch en cada parque (para el mapa de la tarjeta del dashboard)
df["ivb_mar"], df["hb_mar"] = mar["InducedVertBreak"], mar["hb_arm"]
df["ivb_hh"], df["hb_hh"] = hh["InducedVertBreak"], hh["hb_arm"]

ids = ["PitchUID", "year", "pitcher_anon_id", "batter_anon_id", "alt", "AutoPitchType", "conteo"]
scores = ["stuff_plus", "location_plus", "pitching_plus", "stuff_plus_mar", "stuff_plus_hh", "delta_hh_vs_mar",
          "rv100_altitud", "p_whiff", "p_called_strike", "p_chase", "p_groundball", "p_hard_hit", "p_pa_out", "rv"]
df[ids + scores].to_parquet(OUT / "stuff_plus_por_pitch.parquet", index=False)
df[ids + scores].round(3).to_csv(OUT / "stuff_plus_por_pitch.csv.gz", index=False)
print("scores por pitch guardados")
print(df.groupby("alt")[["stuff_plus", "location_plus", "pitching_plus"]].mean().round(2).rename(index=ALT_NOMBRE))

# ---- 2. Agregados por pitcher y por pitch type ------------------------------
# arsenal = tipos que usa al menos 10% del tiempo, ordenados por uso
uso = df.groupby(["pitcher_anon_id", "year", "AutoPitchType"]).size().rename("n").reset_index()
uso["pct"] = uso["n"] / uso.groupby(["pitcher_anon_id", "year"])["n"].transform("sum")
uso = uso[uso.pct >= 0.10].sort_values("pct", ascending=False)
arsenal = uso.groupby(["pitcher_anon_id", "year"])["AutoPitchType"].apply(lambda s: "-".join(PITCH_ABREV[t] for t in s)).rename("arsenal")

pit = df.groupby(["pitcher_anon_id", "year"]).agg(
    pitches=("PitchUID", "size"), mano=("PitcherThrows", "first"), fb_tipo=("fb_tipo", "first"),
    pct_extrema=("alt", lambda s: s.eq(2).mean()),
    stuff_plus=("stuff_plus", "mean"), location_plus=("location_plus", "mean"), pitching_plus=("pitching_plus", "mean"),
    stuff_plus_mar=("stuff_plus_mar", "mean"), stuff_plus_hh=("stuff_plus_hh", "mean"),
    whiff_hh=("p_whiff_hh", "mean"), groundball_hh=("p_groundball_hh", "mean"), hard_hit_hh=("p_hard_hit_hh", "mean"),
    rv100_altitud=("rv100_altitud", "mean"),
    rv100=("rv", lambda s: 100 * s.mean()), velo_fb=("fb_velo", "first")).join(arsenal).reset_index()
pit["delta_hh_vs_mar"] = pit["stuff_plus_hh"] - pit["stuff_plus_mar"]
por_tipo = df.pivot_table(index=["pitcher_anon_id", "year"], columns="AutoPitchType", values="stuff_plus_hh", aggfunc="mean")
por_tipo.columns = [f"hh_{PITCH_ABREV[c]}" for c in por_tipo.columns]
pit = pit.join(por_tipo, on=["pitcher_anon_id", "year"])
pit = pit[pit.pitches >= 100].sort_values("stuff_plus_hh", ascending=False)
# percentil entre pitcher-temporadas: mas facil de leer que la escala por pitch para Location+ y Pitching+
for c in ["stuff_plus_hh", "location_plus", "pitching_plus"]:
    pit[f"pct_{c}"] = (100 * pit[c].rank(pct=True)).round(0)
pit.round(3).to_csv(OUT / "stuff_plus_pitchers.csv", index=False)

pt = df.groupby(["pitcher_anon_id", "year", "AutoPitchType"]).agg(
    pitches=("PitchUID", "size"), velo=("RelSpeed", "mean"), ivb=("InducedVertBreak", "mean"), hb=("hb_arm", "mean"),
    spin=("SpinRate", "mean"), stuff_plus=("stuff_plus", "mean"), stuff_plus_mar=("stuff_plus_mar", "mean"),
    stuff_plus_hh=("stuff_plus_hh", "mean"), whiff_hh=("p_whiff_hh", "mean"), groundball_hh=("p_groundball_hh", "mean"),
    hard_hit_hh=("p_hard_hit_hh", "mean"), rv100_altitud=("rv100_altitud", "mean"),
    ivb_mar=("ivb_mar", "mean"), hb_mar=("hb_mar", "mean"), ivb_hh=("ivb_hh", "mean"), hb_hh=("hb_hh", "mean")).reset_index()
pt["usage"] = pt["pitches"] / pt.groupby(["pitcher_anon_id", "year"])["pitches"].transform("sum")
pt = pt[pt.pitches >= 30]
pt["delta_hh_vs_mar"] = pt["stuff_plus_hh"] - pt["stuff_plus_mar"]
pt.round(3).to_csv(OUT / "stuff_plus_pitcher_tipo.csv", index=False)
print(f"\n{len(pit)} pitcher-temporadas con 100+ pitches. Top 10 proyectados en Harp Helu:")
print(pit.head(10)[["pitcher_anon_id", "year", "arsenal", "pitches", "stuff_plus", "stuff_plus_mar", "stuff_plus_hh", "pitching_plus"]].round(1).to_string(index=False))

# ---- 3. Arsenales -----------------------------------------------------------
ars = pit.groupby("arsenal").agg(pitchers=("pitcher_anon_id", "size"), pitches=("pitches", "sum"),
                                 stuff_plus_hh=("stuff_plus_hh", "mean"), stuff_plus_mar=("stuff_plus_mar", "mean"),
                                 pitching_plus=("pitching_plus", "mean"), whiff_hh=("whiff_hh", "mean"),
                                 groundball_hh=("groundball_hh", "mean"), hard_hit_hh=("hard_hit_hh", "mean"),
                                 rv100_altitud=("rv100_altitud", "mean"))
ars["delta_hh_vs_mar"] = ars["stuff_plus_hh"] - ars["stuff_plus_mar"]
# lo que de verdad se lanzo en altitud extrema, como contraste con lo proyectado
obs = df[df.alt == 2].join(arsenal, on=["pitcher_anon_id", "year"]).groupby("arsenal")["stuff_plus"].mean()
ars["stuff_plus_obs_extrema"] = obs
ars = ars[ars.pitchers >= 8].sort_values("stuff_plus_hh", ascending=False)
ars.round(3).to_csv(OUT / "stuff_plus_arsenales.csv")
print("\nArsenales (8+ pitcher-temporadas):\n", ars.round(2).head(12).to_string())

# ---- 4. Efecto altitud por tipo y por forma ---------------------------------
def tabla_delta(grupo):
    # rv100_*: carreras del bateador por 100 pitches; positivo = el pitch empeora en CDMX.
    g = df.groupby(grupo).agg(
        pitches=("PitchUID", "size"),
        xrv_mar=("xrv_stuff_mar", "mean"), xrv_mar_en_hh=("xrv_stuff_mar_en_hh", "mean"), xrv_hh=("xrv_stuff_hh", "mean"),
        stuff_plus_mar=("stuff_plus_mar", "mean"), stuff_plus_hh=("stuff_plus_hh", "mean"),
        whiff_mar=("p_whiff_mar", "mean"), whiff_hh=("p_whiff_hh", "mean"),
        gb_mar=("p_groundball_mar", "mean"), gb_hh=("p_groundball_hh", "mean"),
        hard_mar=("p_hard_hit_mar", "mean"), hard_hh=("p_hard_hit_hh", "mean"))
    g["rv100_entorno"] = 100 * (g["xrv_mar_en_hh"] - g["xrv_mar"])   # misma forma, aire de CDMX
    g["rv100_forma"] = 100 * (g["xrv_hh"] - g["xrv_mar_en_hh"])      # menos break
    g["rv100_total"] = g["rv100_entorno"] + g["rv100_forma"]
    g["rv100_vs_liga"] = g["rv100_total"] - df["rv100_altitud"].mean()   # cuanto pierde de mas o de menos
    g["delta_rel_puntos"] = g["stuff_plus_hh"] - g["stuff_plus_mar"]      # mismo dato, en puntos Stuff+
    return g.drop(columns=["xrv_mar", "xrv_mar_en_hh", "xrv_hh"])

COLS_DELTA = ["pitches", "stuff_plus_mar", "stuff_plus_hh", "delta_rel_puntos", "rv100_entorno", "rv100_forma",
              "rv100_total", "rv100_vs_liga", "whiff_mar", "whiff_hh", "gb_mar", "gb_hh", "hard_mar", "hard_hh"]
tabla_tipo = tabla_delta("AutoPitchType").loc[PITCH_TYPES]
tabla_tipo.round(3).to_csv(OUT / "delta_altitud_tipo.csv")
print(f"\nEfecto altitud promedio de la liga: {df['rv100_altitud'].mean():+.3f} carreras / 100 pitches")
print("Mismo pitch: nivel del mar vs Harp Helu, por tipo:")
print(tabla_tipo[COLS_DELTA].round(2).to_string())

# formas: terciles de velo, IVB y HB dentro de cada tipo, con el movimiento llevado a nivel del mar
df["ivb_t"] = mar.groupby("AutoPitchType")["InducedVertBreak"].transform(lambda s: pd.qcut(s, 3, labels=["IVB bajo", "IVB medio", "IVB alto"]))
df["hb_t"] = mar.groupby("AutoPitchType")["hb_arm"].transform(lambda s: pd.qcut(s, 3, labels=["HB bajo", "HB medio", "HB alto"]))
df["velo_t"] = df.groupby("AutoPitchType")["RelSpeed"].transform(lambda s: pd.qcut(s, 3, labels=["velo baja", "velo media", "velo alta"]))
forma = pd.concat([tabla_delta(["AutoPitchType", c]).rename_axis(["tipo", "forma"]) for c in ["ivb_t", "hb_t", "velo_t"]])
forma.round(3).to_csv(OUT / "delta_altitud_forma.csv")

# ---- 5. Estabilidad: Stuff+ (fuera de muestra) vs resultados, año a año ------
oof = pd.read_parquet(OUT / "oof_predicciones.parquet")
oof["sp_oof"] = puntos("stuff", oof["stuff_xrv"], oof["year"], oof["alt"])
oof["pp_oof"] = puntos("pitching", oof["pitching_xrv"], oof["year"], oof["alt"])
a = oof.groupby(["pitcher_anon_id", "year"]).agg(n=("rv", "size"), stuff=("sp_oof", "mean"), pitching=("pp_oof", "mean"), rv100=("rv", lambda s: 100 * s.mean()))
a = a[a.n >= 300].reset_index()
filas = []
for y0, y1 in [(2024, 2025), (2025, 2026)]:
    w = a[a.year == y0].merge(a[a.year == y1], on="pitcher_anon_id", suffixes=("_0", "_1"))
    filas.append({"temporadas": f"{y0}->{y1}", "pitchers": len(w),
                  "r_stuff": w.stuff_0.corr(w.stuff_1), "r_pitching": w.pitching_0.corr(w.pitching_1),
                  "r_rv100": w.rv100_0.corr(w.rv100_1),
                  "r_stuff_a_rv100": -w.stuff_0.corr(w.rv100_1), "r_pitching_a_rv100": -w.pitching_0.corr(w.rv100_1),
                  "r_rv100_a_rv100": w.rv100_0.corr(w.rv100_1)})
est = pd.DataFrame(filas)
est.round(3).to_csv(OUT / "estabilidad_anual.csv", index=False)
print("\nEstabilidad año a año (pitchers con 300+ pitches):\n", est.round(3).to_string(index=False))

# ---- 6. SHAP, referencias por tipo y mapas de movimiento ---------------------
# a) contribuciones SHAP del modelo de stuff, en altitud extrema vs nivel del mar
m_stuff = boosters["stuff_xrv"]
imp = {}
for alt, nombre in [(2, "extrema"), (0, "mar")]:
    muestra = df[df.alt == alt].sample(40000, random_state=1)
    contrib = m_stuff.predict(muestra[STUFF_FEATS], pred_contrib=True)[:, :-1]
    imp[nombre] = pd.Series(np.abs(contrib).mean(0) * 100, index=STUFF_FEATS)   # en RV/100
imp = pd.DataFrame(imp).sort_values("extrema", ascending=False)
imp.round(4).to_csv(OUT / "shap_importancia_stuff.csv")
fig, ax = plt.subplots(figsize=(7, 4.5))
y = np.arange(len(imp))
ax.barh(y + 0.2, imp["mar"], 0.4, color="#2b5d8a", label="Nivel del mar")
ax.barh(y - 0.2, imp["extrema"], 0.4, color="#c2553d", label="Altitud extrema")
ax.set_yticks(y, imp.index); ax.invert_yaxis()
ax.set_xlabel("|SHAP| promedio (carreras / 100 pitches)"); ax.legend(frameon=False)
ax.set_title("Que mueve el Stuff+ en cada parque")
fig.tight_layout(); fig.savefig(FIGS / "shap_importancia_stuff.png"); plt.close(fig)

# b) medianas por tipo (RHP) para fijar el resto de features en las simulaciones
num = [f for f in STUFF_FEATS if f not in ("alt", "throws_L")] + ["fb_velo", "fb_ivb", "fb_hb", "fb_rh", "fb_rs"]
med = df[df.throws_L == 0].groupby("AutoPitchType")[num].median()
pct = df.groupby(["AutoPitchType", "alt"])["stuff_plus"].describe(percentiles=[.1, .25, .5, .75, .9])
rango = df[df.throws_L == 0].groupby("AutoPitchType")[["RelSpeed", "InducedVertBreak", "hb_arm"]].quantile([.05, .95]).unstack()
rango.columns = [f"{a}_{'p05' if b == .05 else 'p95'}" for a, b in rango.columns]
med.round(3).to_csv(OUT / "medianas_tipo.csv")
json.dump({"escala_proyectada": ESC_PROY,
           "medianas": med.round(4).to_dict(orient="index"), "rango": rango.round(2).to_dict(orient="index"),
           "percentiles": {f"{t}|{a}": r.round(2).to_dict() for (t, a), r in pct.iterrows()}},
          open(MODELS / "referencia_tipos.json", "w"), indent=1)


def simular(tipo, velo, ivb, hb, alt):
    # arma una fila con la forma pedida y lo demas en la mediana del tipo
    n = len(velo)
    fila = pd.DataFrame({f: np.repeat(med.loc[tipo, f], n) for f in num})
    fila["RelSpeed"], fila["InducedVertBreak"], fila["hb_arm"] = velo, ivb, hb
    if tipo in FASTBALLS:   # la recta se compara consigo misma
        fila["fb_velo"], fila["fb_ivb"], fila["fb_hb"] = velo, ivb, hb
        fila["rel_dist_fb"] = 0.0
    fila["throws_L"], fila["alt"] = 0, alt
    fila["mov_total"] = np.sqrt(fila.InducedVertBreak ** 2 + fila.hb_arm ** 2)
    fila["mov_por_rpm"] = fila.mov_total / fila.SpinRate * 1000
    fila["velo_diff_fb"] = fila.RelSpeed - fila.fb_velo
    fila["ivb_diff_fb"] = fila.InducedVertBreak - fila.fb_ivb
    fila["hb_diff_fb"] = fila.hb_arm - fila.fb_hb
    xrv = m_stuff.predict(fila[STUFF_FEATS])
    e = ESC_PROY[str(alt)]["todas"]   # contra la liga proyectada a ese parque
    return escala_stuff(xrv, e["mu"], e["sigma"])


# c) mapas de movimiento: Stuff+ en la rejilla IVB x HB (rango real p5-p95 del tipo) a la
# velocidad mediana. El perfil ideal ya no sale de aqui (sus optimos caian en el borde de la
# rejilla): ahora lo calcula 07_perfil_ideal.py solo con lanzamientos reales.
for tipo in PITCH_TYPES:
    d = df[(df.AutoPitchType == tipo) & (df.throws_L == 0)]
    q = d[["InducedVertBreak", "hb_arm"]].quantile([.05, .95])
    ivbs = np.linspace(q.InducedVertBreak[.05], q.InducedVertBreak[.95], 13)
    hbs = np.linspace(q.hb_arm[.05], q.hb_arm[.95], 13)
    I, H = np.meshgrid(ivbs, hbs, indexing="ij")
    v0 = np.repeat(med.loc[tipo, "RelSpeed"], I.size)
    mapa_hh = simular(tipo, v0, I.ravel(), H.ravel(), 2).reshape(I.shape)
    mapa_mar = simular(tipo, v0, I.ravel(), H.ravel(), 0).reshape(I.shape)
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 4), sharey=True)
    vmin, vmax = min(mapa_hh.min(), mapa_mar.min()), max(mapa_hh.max(), mapa_mar.max())
    for ax, mapa, titulo in zip(axes, [mapa_mar, mapa_hh], ["Nivel del mar", "Harp Helu"]):
        im = ax.pcolormesh(hbs, ivbs, mapa, cmap="RdYlBu", vmin=vmin, vmax=vmax, shading="nearest")
        ax.set_title(f"{PITCH_ABREV[tipo]} a {med.loc[tipo, 'RelSpeed']:.0f} mph, {titulo}")
        ax.set_xlabel("HB lado del brazo (in)")
    axes[0].set_ylabel("IVB (in)")
    fig.colorbar(im, ax=axes, label="Stuff+", shrink=0.9)
    fig.savefig(FIGS / f"mapa_movimiento_{PITCH_ABREV[tipo]}.png", bbox_inches="tight"); plt.close(fig)

# d) dependencia parcial: Stuff+ vs IVB, HB y velo en los dos parques, FF / SL / CH
fig, axes = plt.subplots(3, 3, figsize=(11, 9))
for i, tipo in enumerate(["Four-Seam", "Slider", "Changeup"]):
    d = df[(df.AutoPitchType == tipo) & (df.throws_L == 0)]
    for j, (var, et) in enumerate([("RelSpeed", "Velocidad (mph)"), ("InducedVertBreak", "IVB (in)"), ("hb_arm", "HB lado del brazo (in)")]):
        xs = np.linspace(d[var].quantile(.05), d[var].quantile(.95), 25)
        base = {"RelSpeed": np.repeat(med.loc[tipo, "RelSpeed"], 25), "InducedVertBreak": np.repeat(med.loc[tipo, "InducedVertBreak"], 25), "hb_arm": np.repeat(med.loc[tipo, "hb_arm"], 25)}
        base[var] = xs
        ax = axes[i, j]
        ax.plot(xs, simular(tipo, base["RelSpeed"], base["InducedVertBreak"], base["hb_arm"], 0), color="#2b5d8a", label="Nivel del mar")
        ax.plot(xs, simular(tipo, base["RelSpeed"], base["InducedVertBreak"], base["hb_arm"], 2), color="#c2553d", label="Harp Helu")
        ax.set_xlabel(et); ax.set_title(PITCH_ABREV[tipo], loc="left", fontsize=10)
        if j == 0:
            ax.set_ylabel("Stuff+")
axes[0, 0].legend(frameon=False, fontsize=8)
fig.suptitle("Misma forma medida en cada parque: como responde el Stuff+")
fig.tight_layout(); fig.savefig(FIGS / "dependencia_parcial.png"); plt.close(fig)

# ---- 7. Resumen en texto para el documento ----------------------------------
with open(OUT / "resumen.md", "w") as f:
    f.write("# Resumen de resultados\n\n")
    f.write(f"Pitches: {len(df):,}. Pitcher-temporadas con 100+ pitches: {len(pit)}.\n\n")
    f.write("## Stuff+ promedio observado por parque\n\n" + df.groupby("alt")[["stuff_plus", "location_plus", "pitching_plus"]].mean().round(2).rename(index=ALT_NOMBRE).to_markdown() + "\n\n")
    f.write("Escala: 100 = promedio de la liga en ese parque y esa temporada. Por construccion, el promedio "
            "observado por parque es ~100; el efecto de la altitud se reporta en carreras por 100 pitches.\n\n")
    f.write(f"## Mismo pitch, nivel del mar vs Harp Helu (por tipo)\n\nEfecto promedio de la liga: "
            f"{df['rv100_altitud'].mean():+.3f} carreras del bateador por 100 pitches. `rv100_*` positivo = el pitch "
            "empeora en CDMX; `rv100_vs_liga` y `delta_rel_puntos` dicen si pierde mas (rv100 > 0, puntos < 0) o "
            "menos que el pitch promedio.\n\n" + tabla_tipo[COLS_DELTA].round(2).to_markdown() + "\n\n")
    f.write("## Arsenales proyectados en Harp Helu\n\n" + ars.round(2).head(15).to_markdown() + "\n\n")
    f.write("## Perfil ideal\n\nVer outputs/perfil_ideal.md (07_perfil_ideal.py).\n\n")
    f.write("## Estabilidad año a año\n\n" + est.round(3).to_markdown(index=False) + "\n")
print("\nlisto. outputs/resumen.md tiene las tablas principales")
