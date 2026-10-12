# Simulador para el pitching coach. Correr con: streamlit run 05_dashboard.py
# Necesita los modelos de models/ y los outputs de 01 y 04.
import json
import numpy as np
import pandas as pd
import lightgbm as lgb
import plotly.graph_objects as go
import streamlit as st

from config import OUT, MODELS, STUFF_FEATS, PITCH_TYPES, PITCH_ABREV, ALT_NOMBRE
from utils import escala_stuff, cargar_factores, factor_mov

st.set_page_config(page_title="Stuff+ LMB | Diablos Rojos", layout="wide")


@st.cache_resource
def cargar():
    m = {t: lgb.Booster(model_file=str(MODELS / f"stuff_{t}.txt")) for t in ["xrv", "whiff", "groundball", "hard_hit"]}
    esc = json.load(open(MODELS / "escala.json"))["escala"]["stuff"]["todas"]
    ref = json.load(open(MODELS / "referencia_tipos.json"))
    return m, esc, ref, cargar_factores()


@st.cache_data
def tablas():
    pt = pd.read_csv(OUT / "stuff_plus_pitcher_tipo.csv")
    pit = pd.read_csv(OUT / "stuff_plus_pitchers.csv")
    return pt, pit


modelos, esc, ref, factores = cargar()
med = ref["medianas"]


def armar_fila(p, alt):
    # misma logica que utils.features_stuff pero para un pitch capturado a mano
    L = p["mano"] == "Left"
    hb = -p["hb"] if L else p["hb"]
    rs = -p["rel_side"] if L else p["rel_side"]
    fb_hb = -p["fb_hb"] if L else p["fb_hb"]
    fila = dict(RelSpeed=p["velo"], InducedVertBreak=p["ivb"], hb_arm=hb, SpinRate=p["spin"],
                axis_m=(360 - p["axis"]) % 360 if L else p["axis"], RelHeight=p["rel_height"], rel_side_arm=rs,
                Extension=p["ext"], usage=p["usage"], throws_L=int(L), alt=alt)
    fila["mov_total"] = np.hypot(fila["InducedVertBreak"], fila["hb_arm"])
    fila["mov_por_rpm"] = fila["mov_total"] / fila["SpinRate"] * 1000
    fila["velo_diff_fb"] = p["velo"] - p["fb_velo"]
    fila["ivb_diff_fb"] = p["ivb"] - p["fb_ivb"]
    fila["hb_diff_fb"] = hb - fb_hb
    fila["rel_dist_fb"] = 0.0 if p["es_fb"] else 0.25   # distancia tipica de release a la recta
    return pd.DataFrame([fila])[STUFF_FEATS]


def mover(p, alt_de, alt_a):
    # el spin no cambia con el aire, el movimiento si: reescalamos IVB/HB y la recta de referencia
    q = dict(p)
    q["ivb"] = p["ivb"] * factor_mov(factores, p["tipo"], "ivb", alt_de, alt_a)
    q["hb"] = p["hb"] * factor_mov(factores, p["tipo"], "hb", alt_de, alt_a)
    q["fb_ivb"] = p["fb_ivb"] * factor_mov(factores, p["fb_tipo"], "ivb", alt_de, alt_a)
    q["fb_hb"] = p["fb_hb"] * factor_mov(factores, p["fb_tipo"], "hb", alt_de, alt_a)
    return q


def evaluar(p, alt):
    X = armar_fila(p, alt)
    return {"stuff_plus": float(escala_stuff(modelos["xrv"].predict(X), esc["mu"], esc["sigma"])[0]),
            "whiff": float(modelos["whiff"].predict(X)[0]), "gb": float(modelos["groundball"].predict(X)[0]),
            "hard": float(modelos["hard_hit"].predict(X)[0])}


def percentil(tipo, alt, valor):
    # interpola contra los percentiles observados del tipo en ese parque
    r = ref["percentiles"][f"{tipo}|{alt}"]
    xs = [r["10%"], r["25%"], r["50%"], r["75%"], r["90%"]]
    return float(np.interp(valor, xs, [10, 25, 50, 75, 90], left=3, right=97))


# ---- barra lateral: el pitch ------------------------------------------------
st.sidebar.header("El pitch")
tipo = st.sidebar.selectbox("Tipo", PITCH_TYPES, format_func=lambda t: f"{t} ({PITCH_ABREV[t]})")
mano = st.sidebar.radio("Mano del pitcher", ["Right", "Left"], horizontal=True)
medido = st.sidebar.radio("Donde se midio (Trackman)", [0, 1, 2], format_func=lambda a: ALT_NOMBRE[a])
m = med[tipo]
velo = st.sidebar.slider("Velocidad de salida (mph)", 65.0, 102.0, float(round(m["RelSpeed"], 1)), 0.1)
ivb = st.sidebar.slider("Induced vertical break (in)", -25.0, 25.0, float(round(m["InducedVertBreak"], 1)), 0.1)
hb_t = st.sidebar.slider("Horizontal break (in, signo Trackman)", -25.0, 25.0,
                         float(round(m["hb_arm"] if mano == "Right" else -m["hb_arm"], 1)), 0.1)
spin = st.sidebar.slider("Spin rate (rpm)", 800, 3500, int(m["SpinRate"]), 10)
axis = st.sidebar.slider("Spin axis (grados)", 0, 360, int(m["axis_m"] if mano == "Right" else (360 - m["axis_m"]) % 360), 5)
with st.sidebar.expander("Release y arsenal"):
    rel_height = st.slider("Altura de release (ft)", 3.5, 7.5, float(round(m["RelHeight"], 2)), 0.05)
    rel_side_t = st.slider("Lado de release (ft, signo Trackman)", -5.0, 5.0,
                           float(round(m["rel_side_arm"] if mano == "Right" else -m["rel_side_arm"], 2)), 0.05)
    ext = st.slider("Extension (ft)", 4.0, 8.0, float(round(m["Extension"], 2)), 0.05)
    usage = st.slider("Uso del pitch en el repertorio (%)", 1, 100, int(m["usage"] * 100)) / 100
    st.caption("Recta primaria del pitcher (para los diferenciales)")
    fb_tipo = st.selectbox("Tipo de recta", ["Four-Seam", "Sinker", "Cutter"])
    fb_velo = st.slider("Velocidad de la recta", 70.0, 102.0, float(round(m["fb_velo"], 1)), 0.1)
    fb_ivb = st.slider("IVB de la recta", -10.0, 25.0, float(round(m["fb_ivb"], 1)), 0.1)
    fb_hb_t = st.slider("HB de la recta (signo Trackman)", -25.0, 25.0,
                        float(round(m["fb_hb"] if mano == "Right" else -m["fb_hb"], 1)), 0.1)
    es_fb = st.checkbox("Este pitch es la recta primaria", value=tipo in ("Four-Seam", "Sinker", "Cutter"))
if es_fb:   # la recta se compara consigo misma, sin diferenciales
    fb_tipo, fb_velo, fb_ivb, fb_hb_t = tipo, velo, ivb, hb_t

pitch = dict(tipo=tipo, mano=mano, velo=velo, ivb=ivb, hb=hb_t, spin=spin, axis=axis, rel_height=rel_height,
             rel_side=rel_side_t, ext=ext, usage=usage, fb_tipo=fb_tipo, fb_velo=fb_velo, fb_ivb=fb_ivb,
             fb_hb=fb_hb_t, es_fb=es_fb)

# ---- cuerpo -----------------------------------------------------------------
st.title("Simulador Stuff+ para Harp Helu")
st.caption("Modelo entrenado con tres temporadas de la LMB. 100 = pitch promedio de la liga, 10 puntos por desviacion estandar.")

tab1, tab2, tab3 = st.tabs(["Este pitch", "Perfilar un pitcher", "Mapa de la liga"])

with tab1:
    en_mar, en_hh = mover(pitch, medido, 0), mover(pitch, medido, 2)
    r_mar, r_hh = evaluar(en_mar, 0), evaluar(en_hh, 2)
    c1, c2, c3 = st.columns([1, 1, 1.2])
    for col, r, p, alt, nombre in [(c1, r_mar, en_mar, 0, "Nivel del mar"), (c2, r_hh, en_hh, 2, "Harp Helu")]:
        with col:
            st.subheader(nombre)
            st.metric("Stuff+", f"{r['stuff_plus']:.0f}", help="100 = pitch promedio de la liga, 10 puntos por desviacion estandar")
            st.caption(f"Percentil {percentil(tipo, alt, r['stuff_plus']):.0f} entre {PITCH_ABREV[tipo]} en {nombre.lower()}")
            st.write(f"Movimiento esperado: IVB {p['ivb']:.1f} in, HB {p['hb']:.1f} in")
            st.write(f"P(whiff | swing): {r['whiff']:.1%}")
            st.write(f"P(rolling | contacto): {r['gb']:.1%}")
            st.write(f"P(contacto duro 95+ | contacto): {r['hard']:.1%}")
    with c3:
        d = r_hh["stuff_plus"] - r_mar["stuff_plus"]
        st.subheader("Lectura")
        st.metric("Cambio al subir a CDMX", f"{d:+.1f} pts Stuff+")
        st.write(f"El pitch pierde {100 * (1 - en_hh['ivb'] / en_mar['ivb']) if en_mar['ivb'] else 0:.0f}% de IVB y "
                 f"{100 * (1 - en_hh['hb'] / en_mar['hb']) if en_mar['hb'] else 0:.0f}% de HB por la menor densidad del aire.")
        st.write(f"Contacto duro: {r_mar['hard']:.1%} -> {r_hh['hard']:.1%}. Whiff por swing: {r_mar['whiff']:.1%} -> {r_hh['whiff']:.1%}.")
        st.caption("Los factores de movimiento salen de comparar al mismo pitcher en los dos tipos de parque (ver 01_eda_altitud.py).")

    # mapa de movimiento: Stuff+ en la rejilla IVB x HB a esta velocidad, con el pitch marcado
    st.subheader("Mapa de movimiento a esta velocidad")
    # rejilla dentro del rango real del tipo (p5-p95 con un margen); fuera de ahi el modelo extrapola
    rg = ref["rango"][tipo]
    ivbs = np.linspace(rg["InducedVertBreak_p05"] - 3, rg["InducedVertBreak_p95"] + 3, 24)
    hbs = np.linspace(rg["hb_arm_p05"] - 3, rg["hb_arm_p95"] + 3, 24)
    I, H = np.meshgrid(ivbs, hbs, indexing="ij")
    figs = st.columns(2)
    for col, alt, p, nombre in [(figs[0], 0, en_mar, "Nivel del mar"), (figs[1], 2, en_hh, "Harp Helu")]:
        filas = []
        for i, h in zip(I.ravel(), H.ravel()):
            q = dict(p); q["ivb"], q["hb"] = i, h if mano == "Right" else -h
            if q["es_fb"]:
                q["fb_ivb"], q["fb_hb"] = q["ivb"], q["hb"]
            filas.append(armar_fila(q, alt))
        X = pd.concat(filas, ignore_index=True)
        Z = escala_stuff(modelos["xrv"].predict(X), esc["mu"], esc["sigma"]).reshape(I.shape)
        fig = go.Figure(go.Heatmap(x=hbs, y=ivbs, z=Z, colorscale="RdYlBu", zmin=70, zmax=130, colorbar_title="Stuff+"))
        hb_arm = p["hb"] if mano == "Right" else -p["hb"]
        fig.add_trace(go.Scatter(x=[hb_arm], y=[p["ivb"]], mode="markers", marker=dict(size=14, color="black", symbol="x"), name="este pitch"))
        fig.update_xaxes(range=[hbs[0], hbs[-1]]); fig.update_yaxes(range=[ivbs[0], ivbs[-1]])
        fig.update_layout(title=nombre, xaxis_title="HB lado del brazo (in)", yaxis_title="IVB (in)", height=420, margin=dict(l=10, r=10, t=40, b=10), showlegend=False)
        col.plotly_chart(fig)

with tab2:
    pt, pit = tablas()
    st.write("Arsenal de un pitcher de la liga, con su Stuff+ proyectado en Harp Helu y a nivel del mar. "
             "Para un prospecto externo, sube un csv con sus promedios por tipo de pitch.")
    opciones = pit.sort_values("stuff_plus_hh", ascending=False)
    sel = st.selectbox("Pitcher-temporada", opciones.index,
                       format_func=lambda i: f"{opciones.loc[i, 'pitcher_anon_id']} {opciones.loc[i, 'year']} | {opciones.loc[i, 'arsenal']} | Stuff+ HH {opciones.loc[i, 'stuff_plus_hh']:.0f}")
    fila = opciones.loc[sel]
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Stuff+ observado", f"{fila.stuff_plus:.0f}")
    k2.metric("Stuff+ en Harp Helu", f"{fila.stuff_plus_hh:.0f}", f"{fila.delta_hh_vs_mar:+.1f} vs nivel del mar")
    k3.metric("Location+", f"{fila.location_plus:.1f}", f"percentil {fila.pct_location_plus:.0f}", delta_color="off")
    k4.metric("Pitching+", f"{fila.pitching_plus:.1f}", f"percentil {fila.pct_pitching_plus:.0f}", delta_color="off")
    arsenal = pt[(pt.pitcher_anon_id == fila.pitcher_anon_id) & (pt.year == fila.year)].sort_values("pitches", ascending=False)
    st.dataframe(arsenal[["AutoPitchType", "pitches", "velo", "ivb", "hb", "spin", "stuff_plus_mar", "stuff_plus_hh", "delta_hh_vs_mar", "whiff_hh", "groundball_hh", "hard_hit_hh"]]
                 .round(2).set_index("AutoPitchType"))
    fig = go.Figure()
    fig.add_bar(x=arsenal.AutoPitchType, y=arsenal.stuff_plus_mar, name="Nivel del mar", marker_color="#2b5d8a")
    fig.add_bar(x=arsenal.AutoPitchType, y=arsenal.stuff_plus_hh, name="Harp Helu", marker_color="#c2553d")
    fig.add_hline(y=100, line_dash="dash", line_color="gray", annotation_text="promedio liga")
    fig.update_layout(barmode="group", yaxis_title="Stuff+", yaxis_range=[70, 140], height=350, margin=dict(l=10, r=10, t=20, b=10))
    st.plotly_chart(fig)

    st.markdown("**Prospecto externo**: csv con columnas `AutoPitchType, PitcherThrows, RelSpeed, InducedVertBreak, HorzBreak, SpinRate, SpinAxis, RelHeight, RelSide, Extension, usage` y opcionalmente `alt` (0 mar, 1 media, 2 extrema; default 0).")
    archivo = st.file_uploader("Subir csv", type="csv")
    if archivo is not None:
        ext_df = pd.read_csv(archivo)
        if "alt" not in ext_df:
            ext_df["alt"] = 0
        rectas = ext_df[ext_df.AutoPitchType.isin(["Four-Seam", "Sinker", "Cutter"])]
        fb = rectas.sort_values("usage", ascending=False).iloc[0] if len(rectas) else ext_df.iloc[0]
        filas = []
        for _, r in ext_df.iterrows():
            p = dict(tipo=r.AutoPitchType, mano=r.PitcherThrows, velo=r.RelSpeed, ivb=r.InducedVertBreak, hb=r.HorzBreak,
                     spin=r.SpinRate, axis=r.SpinAxis, rel_height=r.RelHeight, rel_side=r.RelSide, ext=r.Extension,
                     usage=r.usage, fb_tipo=fb.AutoPitchType, fb_velo=fb.RelSpeed, fb_ivb=fb.InducedVertBreak,
                     fb_hb=fb.HorzBreak, es_fb=r.AutoPitchType in ("Four-Seam", "Sinker", "Cutter"))
            a, b = evaluar(mover(p, int(r.alt), 0), 0), evaluar(mover(p, int(r.alt), 2), 2)
            filas.append({"pitch": r.AutoPitchType, "Stuff+ mar": a["stuff_plus"], "Stuff+ Harp Helu": b["stuff_plus"],
                          "delta": b["stuff_plus"] - a["stuff_plus"], "whiff HH": b["whiff"], "rolling HH": b["gb"], "duro HH": b["hard"]})
        res = pd.DataFrame(filas)
        st.dataframe(res.round(2).set_index("pitch"))
        w = ext_df.usage / ext_df.usage.sum()
        st.metric("Stuff+ del arsenal en Harp Helu (ponderado por uso)", f"{(res['Stuff+ Harp Helu'] * w.values).sum():.0f}")

with tab3:
    pt, _ = tablas()
    st.write("Cada punto es un pitcher-temporada (30+ pitches del tipo). Color = Stuff+ proyectado en Harp Helu. "
             "Asi se ve que formas funcionan y cuales no en altitud.")
    t3 = st.selectbox("Tipo de pitch", PITCH_TYPES, key="mapa_tipo")
    d = pt[pt.AutoPitchType == t3]
    fig = go.Figure(go.Scatter(x=d.hb, y=d.ivb, mode="markers",
                               marker=dict(color=d.stuff_plus_hh, colorscale="RdYlBu", cmin=d.stuff_plus_hh.quantile(.05), cmax=d.stuff_plus_hh.quantile(.95), size=7, colorbar_title="Stuff+ HH"),
                               text=[f"{p} {y}<br>{v:.1f} mph, {s:.0f} rpm<br>Stuff+ HH {sp:.0f}" for p, y, v, s, sp in zip(d.pitcher_anon_id, d.year, d.velo, d.spin, d.stuff_plus_hh)],
                               hoverinfo="text"))
    fig.update_layout(xaxis_title="HB lado del brazo (in)", yaxis_title="IVB (in)", height=520, margin=dict(l=10, r=10, t=20, b=10))
    st.plotly_chart(fig)
    mejores = d.sort_values("stuff_plus_hh", ascending=False)
    c1, c2 = st.columns(2)
    c1.markdown("**Mas efectivos en Harp Helu**"); c1.dataframe(mejores.head(10)[["pitcher_anon_id", "year", "velo", "ivb", "hb", "stuff_plus_hh"]].round(1), hide_index=True)
    c2.markdown("**Menos efectivos en Harp Helu**"); c2.dataframe(mejores.tail(10)[["pitcher_anon_id", "year", "velo", "ivb", "hb", "stuff_plus_hh"]].round(1), hide_index=True)
