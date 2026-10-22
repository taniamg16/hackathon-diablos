# Califica a los pitchers de la liga: Stuff+, Location+ y Pitching+ por pitch, agregados por
# pitcher y arsenal, y efecto altitud por tipo y forma. Todo lo que describe a pitchers reales
# sale de los modelos de fold de 03_modelos.py: cada pitcher se califica con el modelo que lo
# dejo fuera, asi los rankings son fuera de muestra, igual que la validacion. El modelo final
# (entrenado con todos) se usa solo para simular pitches nuevos: mapas de movimiento, SHAP, el
# dashboard y 07_perfil_ideal.py. El perfil ideal esta en 07; la estabilidad, en 06_evaluacion.py.
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from config import OUT, FIGS, MODELS, STUFF_FEATS, LOC_FEATS, PITCHING_FEATS, PITCH_TYPES, PITCH_ABREV, FASTBALLS, ALT_NOMBRE
from utils import escala_stuff, cargar_factores, mover_a_altitud, cargar_modelo

df = pd.read_parquet(OUT / "pitches_features.parquet")
factores = cargar_factores()
CAPAS = {"stuff": STUFF_FEATS, "location": LOC_FEATS, "pitching": PITCHING_FEATS}
boosters = {p.stem: cargar_modelo(p) for p in MODELS.glob("*_*.txt") if p.stem != "contacto_xlw"}

# modelos de fold y el fold en que quedo apartado cada pitcher, por capa y target
FOLDS = MODELS / "folds"
mapa_folds = pd.read_parquet(FOLDS / "pitcher_fold.parquet")
N_FOLDS = int(mapa_folds["fold"].max()) + 1
_cache_folds = {}


def modelo_fold(capa, tgt, k):
    if (capa, tgt, k) not in _cache_folds:
        _cache_folds[(capa, tgt, k)] = cargar_modelo(FOLDS / f"{capa}_{tgt}_f{k}.txt")
    return _cache_folds[(capa, tgt, k)]


def predecir_oof(capa, tgt, X):
    # X tiene las mismas filas que df (en el mismo orden): el pitch real o su version proyectada
    # a otro parque. Cada fila se predice con el modelo del fold que no vio a su pitcher.
    # Un pitcher que no aparece en la poblacion de ese target (p. ej. sin ningun swing) no entro
    # al entrenamiento de ningun fold, asi que cualquier fold es fuera de muestra para el: usamos el 0.
    m = mapa_folds[(mapa_folds.capa == capa) & (mapa_folds.target == tgt)].set_index("pitcher_anon_id")["fold"]
    fold = df["pitcher_anon_id"].map(m).fillna(0).astype(int).to_numpy()
    feats = CAPAS[capa]
    out = np.full(len(X), np.nan)
    for k in range(N_FOLDS):
        filas = fold == k
        if filas.any():
            out[filas] = modelo_fold(capa, tgt, k).predict(X.loc[filas, feats])
    return out


def escala_de(xrv, year, alt=None):
    # media y SD de xRV por temporada (y por parque si se da `alt`) para convertir a puntos "+"
    llave = year.astype(str) if alt is None else year.astype(str) + "|" + alt.astype(str)
    s = pd.Series(np.asarray(xrv), index=llave.index).groupby(llave.values)
    return {k: {"mu": float(v.mean()), "sigma": float(v.std())} for k, v in s}


def puntos(xrv, year, alt, esc):
    # 100 = promedio de la liga en ese parque y esa temporada
    llave = year.astype(str) + "|" + alt.astype(str)
    mu = llave.map({k: v["mu"] for k, v in esc.items()})
    sg = llave.map({k: v["sigma"] for k, v in esc.items()})
    return escala_stuff(xrv, mu, sg)


# ---- 1. Scores por pitch (fuera de muestra) ----------------------------------
ESC_OOF = {}
for capa, feats in CAPAS.items():
    df[f"xrv_{capa}"] = predecir_oof(capa, "xrv", df)
    # la escala sale de las mismas predicciones fuera de muestra: 100 = promedio del parque y la temporada
    ESC_OOF[capa] = escala_de(df[f"xrv_{capa}"], df["year"], df["alt"])
    df[f"{capa}_plus"] = puntos(df[f"xrv_{capa}"], df["year"], df["alt"], ESC_OOF[capa])

# control: deben ser exactamente las predicciones fuera de muestra que guardo 03_modelos.py
oof_03 = pd.read_parquet(OUT / "oof_predicciones.parquet", columns=["PitchUID", "stuff_xrv", "location_xrv", "pitching_xrv"])
chk = df[["PitchUID", "xrv_stuff", "xrv_location", "xrv_pitching"]].merge(oof_03, on="PitchUID", validate="1:1")
dif = max(float((chk[f"xrv_{c}"] - chk[f"{c}_xrv"]).abs().max()) for c in CAPAS)
assert len(chk) == len(df) and dif < 1e-9, f"las predicciones de fold no coinciden con 03 (dif max {dif})"
print(f"control OK: los scores por pitch reproducen las predicciones fuera de muestra de 03 (dif max {dif:.1e})")

for tgt in ["whiff", "groundball", "hard_hit"]:
    df[f"p_{tgt}"] = predecir_oof("stuff", tgt, df)
for tgt in ["called_strike", "chase", "pa_out"]:
    df[f"p_{tgt}"] = predecir_oof("pitching", tgt, df)

# mismo control para los clasificadores, en las filas de su poblacion (swing, bola en juego, etc.)
oof_clf = pd.read_parquet(OUT / "oof_predicciones.parquet",
                          columns=["PitchUID", "stuff_whiff", "stuff_groundball", "stuff_hard_hit",
                                   "pitching_called_strike", "pitching_chase", "pitching_pa_out"])
chk = df[["PitchUID"] + [f"p_{t}" for t in ["whiff", "groundball", "hard_hit", "called_strike", "chase", "pa_out"]]].merge(
    oof_clf, on="PitchUID", validate="1:1")
for capa, tgt in [("stuff", "whiff"), ("stuff", "groundball"), ("stuff", "hard_hit"),
                  ("pitching", "called_strike"), ("pitching", "chase"), ("pitching", "pa_out")]:
    filas = chk[f"{capa}_{tgt}"].notna()
    dif = float((chk.loc[filas, f"p_{tgt}"] - chk.loc[filas, f"{capa}_{tgt}"]).abs().max())
    assert dif < 1e-9, f"{capa}_{tgt}: las predicciones de fold no coinciden con 03 (dif max {dif})"
print("control OK: los clasificadores tambien reproducen las predicciones fuera de muestra de 03")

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
#   relativo promedia exactamente 0.
#   Hay dos escalas proyectadas: la de las predicciones fuera de muestra (para calificar a los
#   pitchers de la liga, aqui) y la del modelo final (ESC_SIM, para simular pitches nuevos en los
#   mapas, el dashboard y 07_perfil_ideal.py). Cada score se escala contra su propio modelo.
mar = mover_a_altitud(df, 0, factores)
hh = mover_a_altitud(df, 2, factores)
mar_en_hh = mar.copy(); mar_en_hh["alt"] = 2


def escala_proyectada(x):
    e = escala_de(x, df["year"])
    e["todas"] = {"mu": float(np.mean(x)), "sigma": float(np.std(x, ddof=1))}
    return e


ESC_SIM = {}
for nombre, d, alt_ref in [("mar", mar, 0), ("hh", hh, 2), ("mar_en_hh", mar_en_hh, 2)]:
    x = pd.Series(predecir_oof("stuff", "xrv", d), index=df.index)
    df[f"xrv_stuff_{nombre}"] = x
    if nombre != "mar_en_hh":
        e = escala_proyectada(x)
        mu = df["year"].astype(str).map({y: v["mu"] for y, v in e.items()})
        sg = df["year"].astype(str).map({y: v["sigma"] for y, v in e.items()})
        df[f"stuff_plus_{nombre}"] = escala_stuff(x, mu, sg)
        ESC_SIM[str(alt_ref)] = escala_proyectada(boosters["stuff_xrv"].predict(d[STUFF_FEATS]))
    for tgt in ["whiff", "groundball", "hard_hit"]:
        df[f"p_{tgt}_{nombre}"] = predecir_oof("stuff", tgt, d)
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
# empates de uso se rompen con el orden fijo de PITCH_TYPES, para que la etiqueta no dependa de la version de pandas
uso["orden"] = uso["AutoPitchType"].map(PITCH_TYPES.index)
uso = uso[uso.pct >= 0.10].sort_values(["pct", "orden"], ascending=[False, True], kind="stable")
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

# ---- 5. SHAP, referencias por tipo y mapas de movimiento (modelo final) -------
# La estabilidad año a año ya no se calcula aqui: la tabla de referencia es la de 06_evaluacion.py
# (protocolo comun, 200+ pitches en ambos años), para no publicar dos cifras distintas.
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
json.dump({"escala_proyectada": ESC_SIM,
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
    e = ESC_SIM[str(alt)]["todas"]   # contra la liga proyectada a ese parque, con el mismo modelo (final)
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

# ---- 6. Resumen en texto para el documento ----------------------------------
with open(OUT / "resumen.md", "w", encoding="utf-8") as f:
    f.write("# Resumen de resultados\n\n")
    f.write(f"Pitches: {len(df):,}. Pitcher-temporadas con 100+ pitches: {len(pit)}.\n\n")
    f.write("Todos los scores de pitchers reales son fuera de muestra: cada pitcher se califica con el modelo del fold "
            "de validacion que no lo vio (03_modelos.py). El modelo final solo se usa para simular pitches nuevos.\n\n")
    f.write("## Stuff+ promedio observado por parque\n\n" + df.groupby("alt")[["stuff_plus", "location_plus", "pitching_plus"]].mean().round(2).rename(index=ALT_NOMBRE).to_markdown() + "\n\n")
    f.write("Escala: 100 = promedio de la liga en ese parque y esa temporada. Por construccion, el promedio "
            "observado por parque es ~100; el efecto de la altitud se reporta en carreras por 100 pitches.\n\n")
    f.write(f"## Mismo pitch, nivel del mar vs Harp Helu (por tipo)\n\nEfecto promedio de la liga: "
            f"{df['rv100_altitud'].mean():+.3f} carreras del bateador por 100 pitches. `rv100_*` positivo = el pitch "
            "empeora en CDMX; `rv100_vs_liga` y `delta_rel_puntos` dicen si pierde mas (rv100 > 0, puntos < 0) o "
            "menos que el pitch promedio.\n\n" + tabla_tipo[COLS_DELTA].round(2).to_markdown() + "\n\n")
    f.write("## Arsenales proyectados en Harp Helu\n\n" + ars.round(2).head(15).to_markdown() + "\n\n")
    f.write("## Perfil ideal\n\nVer outputs/perfil_ideal.md (07_perfil_ideal.py).\n\n")
    f.write("## Estabilidad año a año\n\nVer outputs/evaluacion_protocolo.md y evaluacion_estabilidad.csv (06_evaluacion.py).\n")
print("\nlisto. outputs/resumen.md tiene las tablas principales")
