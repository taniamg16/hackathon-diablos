# Simulador para el pitching coach. Correr con: streamlit run 05_dashboard.py
# Necesita los modelos de models/ y los outputs de 01 y 04.
import json
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import streamlit.components.v1 as components

from config import OUT, MODELS, STUFF_FEATS, PITCH_TYPES, PITCH_ABREV, ALT_NOMBRE
from utils import escala_stuff, cargar_factores, factor_mov, cargar_modelo
from tarjeta import html_tarjeta, lectura_scout, NOMBRE_PITCH

st.set_page_config(page_title="Stuff+ LMB | Diablos Rojos", layout="wide")


@st.cache_resource
def cargar():
    m = {t: cargar_modelo(MODELS / f"stuff_{t}.txt") for t in ["xrv", "whiff", "groundball", "hard_hit"]}
    ref = json.load(open(MODELS / "referencia_tipos.json"))
    # escala por parque: 100 = pitch promedio de la liga proyectado a ese parque (ver 04_scores.py)
    esc = {int(a): e["todas"] for a, e in ref["escala_proyectada"].items()}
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
    # distancia de release a la recta: la capturada si viene, si no 0 (recta) o 0.25 ft (tipica)
    fila["rel_dist_fb"] = p.get("rel_dist", 0.0 if p["es_fb"] else 0.25)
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
    xrv = float(modelos["xrv"].predict(X)[0])
    e = esc[alt]
    return {"stuff_plus": float(escala_stuff(xrv, e["mu"], e["sigma"])), "xrv": xrv,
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
st.caption("Modelo entrenado con tres temporadas de la LMB. 100 = pitch promedio de la liga en ese parque, "
           "10 puntos por desviacion estandar. El costo de la altitud se muestra aparte, en carreras por 100 pitches.")
st.caption("**Harp Helú** = la categoría de altitud extrema del dataset. Los datos no identifican el estadio: esa "
           "categoría agrupa ~5 parques de gran altitud, incluido el Harp Helú (2,240 m). Los Stuff+ de pitchers de la "
           "liga son fuera de muestra (cada pitcher se califica con un modelo que no lo vio).")

tab1, tab2, tab3 = st.tabs(["Simulador de pitch", "Tarjeta del pitcher", "Mapa de la liga"])

with tab1:
    en_mar, en_hh = mover(pitch, medido, 0), mover(pitch, medido, 2)
    r_mar, r_hh = evaluar(en_mar, 0), evaluar(en_hh, 2)
    c1, c2, c3 = st.columns([1, 1, 1.2])
    for col, r, p, alt, nombre in [(c1, r_mar, en_mar, 0, "Nivel del mar"), (c2, r_hh, en_hh, 2, "Harp Helu")]:
        with col:
            st.subheader(nombre)
            st.metric("Stuff+", f"{r['stuff_plus']:.0f}", help="100 = pitch promedio de la liga en este parque, 10 puntos por desviacion estandar")
            st.caption(f"Percentil {percentil(tipo, alt, r['stuff_plus']):.0f} entre {PITCH_ABREV[tipo]} en {nombre.lower()}")
            st.write(f"Movimiento esperado: IVB {p['ivb']:.1f} in, HB {p['hb']:.1f} in")
            st.write(f"P(whiff | swing): {r['whiff']:.1%}")
            st.write(f"P(rolling | contacto): {r['gb']:.1%}")
            st.write(f"P(contacto duro 95+ | contacto): {r['hard']:.1%}")
    with c3:
        d = r_hh["stuff_plus"] - r_mar["stuff_plus"]
        costo = 100 * (r_hh["xrv"] - r_mar["xrv"])
        st.subheader("Lectura")
        st.metric("Costo de subir a CDMX", f"{costo:+.2f} carreras / 100 pitches",
                  help="Carreras extra que permite este pitch en Harp Helu contra nivel del mar. Positivo = empeora.",
                  delta_color="off")
        st.metric("Frente al pitch promedio", f"{d:+.1f} pts Stuff+",
                  help="Negativo: pierde mas que el pitch promedio de la liga al subir a CDMX. Positivo: aguanta mejor.")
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
        e = esc[alt]
        Z = escala_stuff(modelos["xrv"].predict(X), e["mu"], e["sigma"]).reshape(I.shape)
        fig = go.Figure(go.Heatmap(x=hbs, y=ivbs, z=Z, colorscale="RdYlBu", zmin=70, zmax=130, colorbar_title="Stuff+"))
        hb_arm = p["hb"] if mano == "Right" else -p["hb"]
        fig.add_trace(go.Scatter(x=[hb_arm], y=[p["ivb"]], mode="markers", marker=dict(size=14, color="black", symbol="x"), name="este pitch"))
        fig.update_xaxes(range=[hbs[0], hbs[-1]]); fig.update_yaxes(range=[ivbs[0], ivbs[-1]])
        fig.update_layout(title=nombre, xaxis_title="HB lado del brazo (in)", yaxis_title="IVB (in)", height=420, margin=dict(l=10, r=10, t=40, b=10), showlegend=False)
        col.plotly_chart(fig)

with tab2:
    pt, pit = tablas()
    costo_liga = float((pit.rv100_altitud * pit.pitches).sum() / pit.pitches.sum())
    modo = st.radio("¿De quién es la tarjeta?", ["Pitcher de la liga", "Prospecto o agente libre"], horizontal=True)
    mano_txt = {"Right": "Derecho", "Left": "Zurdo"}

    if modo == "Pitcher de la liga":
        min_n = st.number_input("Mínimo de pitches en la temporada (con pocos pitches el Stuff+ es poco confiable)",
                                min_value=100, max_value=3000, value=300, step=50)
        opciones = (pit[pit.pitches >= min_n].sort_values("stuff_plus_hh", ascending=False).reset_index(drop=True))
        sel = st.selectbox("Pitcher-temporada (ordenados por Stuff+ en Harp Helú)", opciones.index,
                           format_func=lambda i: f"{opciones.loc[i, 'pitcher_anon_id']} {opciones.loc[i, 'year']} | "
                                                 f"{opciones.loc[i, 'arsenal']} | Stuff+ CDMX {opciones.loc[i, 'stuff_plus_hh']:.0f} | "
                                                 f"{int(opciones.loc[i, 'pitches']):,} pitches")
        fila = opciones.loc[sel]
        ars = pt[(pt.pitcher_anon_id == fila.pitcher_anon_id) & (pt.year == fila.year)].sort_values("pitches", ascending=False)
        pitches = [dict(abrev=PITCH_ABREV[r.AutoPitchType], velo=r.velo, ivb=r.ivb, hb=r.hb, uso=r.usage,
                        stuff_hh=r.stuff_plus_hh, stuff_mar=r.stuff_plus_mar, whiff=r.whiff_hh, gb=r.groundball_hh,
                        hard=r.hard_hit_hh, ivb_mar=r.ivb_mar, hb_mar=r.hb_mar, ivb_hh=r.ivb_hh, hb_hh=r.hb_hh)
                   for r in ars.itertuples()]
        num = str(fila.pitcher_anon_id).split("_")[-1]
        datos = dict(
            nombre=f"Pitcher {num}", archivo=f"pitcher_{num}_{fila.year}",
            linea=f"{mano_txt.get(fila.mano, fila.mano)} · " + " · ".join(NOMBRE_PITCH[p['abrev']] for p in pitches),
            temporada=f"Temporada {fila.year}",
            detalle=f"{mano_txt.get(fila.mano, fila.mano)} · {int(fila.pitches):,} pitches · {fila.year} · "
                    f"{100 * fila.pct_extrema:.0f}% en altitud extrema",
            stuff_hh=fila.stuff_plus_hh, stuff_mar=fila.stuff_plus_mar, costo=fila.rv100_altitud,
            percentil=fila.pct_stuff_plus_hh, pitches=pitches)
    else:
        c1, c2, c3 = st.columns(3)
        nombre = c1.text_input("Nombre", "Prospecto")
        mano_p = c2.radio("Mano", ["Right", "Left"], format_func=mano_txt.get, horizontal=True, key="mano_p")
        alt_p = c3.selectbox("¿Dónde se midió con Trackman?", [0, 1, 2], format_func=ALT_NOMBRE.get, key="alt_p")
        st.caption("Promedios por tipo de pitch tal como los reporta Trackman (HB y lado de release con su signo). "
                   "Uso en %. Agrega o quita filas según su arsenal.")
        s = 1 if mano_p == "Right" else -1
        ejemplo = []
        for tipo, uso in [("Four-Seam", 50), ("Slider", 30), ("Changeup", 20)]:
            m = med[tipo]
            ejemplo.append({"AutoPitchType": tipo, "RelSpeed": round(m["RelSpeed"], 1),
                            "InducedVertBreak": round(m["InducedVertBreak"], 1), "HorzBreak": round(s * m["hb_arm"], 1),
                            "SpinRate": int(m["SpinRate"]),
                            "SpinAxis": int(m["axis_m"] if s == 1 else (360 - m["axis_m"]) % 360),
                            "RelHeight": round(m["RelHeight"], 2), "RelSide": round(s * m["rel_side_arm"], 2),
                            "Extension": round(m["Extension"], 2), "uso": uso})
        archivo = st.file_uploader("O sube un csv con esas mismas columnas", type="csv")
        base = pd.read_csv(archivo) if archivo is not None else pd.DataFrame(ejemplo)
        tabla = st.data_editor(
            base, num_rows="dynamic", hide_index=True, key=f"arsenal_{mano_p}_{archivo is not None}",
            column_config={"AutoPitchType": st.column_config.SelectboxColumn("Tipo", options=PITCH_TYPES, required=True),
                           "RelSpeed": st.column_config.NumberColumn("Velo (mph)", min_value=60.0, max_value=105.0),
                           "InducedVertBreak": st.column_config.NumberColumn("IVB (in)", min_value=-30.0, max_value=30.0),
                           "HorzBreak": st.column_config.NumberColumn("HB (in)", min_value=-30.0, max_value=30.0),
                           "SpinRate": st.column_config.NumberColumn("Spin (rpm)", min_value=500, max_value=3700),
                           "SpinAxis": st.column_config.NumberColumn("Eje (°)", min_value=0, max_value=360),
                           "RelHeight": st.column_config.NumberColumn("Alt. release (ft)", min_value=3.0, max_value=8.0),
                           "RelSide": st.column_config.NumberColumn("Lado release (ft)", min_value=-5.0, max_value=5.0),
                           "Extension": st.column_config.NumberColumn("Extensión (ft)", min_value=3.0, max_value=8.5),
                           "uso": st.column_config.NumberColumn("Uso (%)", min_value=1, max_value=100)})
        tabla = tabla.dropna()
        tabla = tabla[tabla.AutoPitchType.isin(PITCH_TYPES)]
        if tabla.empty:
            st.warning("Captura al menos un pitch completo para generar la tarjeta.")
            datos = None
        else:
            tabla = tabla.assign(uso=tabla.uso / tabla.uso.sum()).sort_values("uso", ascending=False).reset_index(drop=True)
            rectas = tabla[tabla.AutoPitchType.isin(["Four-Seam", "Sinker", "Cutter"])]
            k_fb = rectas.index[0] if len(rectas) else tabla.index[0]   # recta primaria = la mas usada
            fb = tabla.loc[k_fb]
            brazo = lambda hb: hb if mano_p == "Right" else -hb
            pitches, xrv_mar, xrv_hh = [], [], []
            for k, r in tabla.iterrows():
                p = dict(tipo=r.AutoPitchType, mano=mano_p, velo=r.RelSpeed, ivb=r.InducedVertBreak, hb=r.HorzBreak,
                         spin=r.SpinRate, axis=r.SpinAxis, rel_height=r.RelHeight, rel_side=r.RelSide, ext=r.Extension,
                         usage=r.uso, fb_tipo=fb.AutoPitchType, fb_velo=fb.RelSpeed, fb_ivb=fb.InducedVertBreak,
                         fb_hb=fb.HorzBreak, es_fb=(k == k_fb),
                         rel_dist=float(np.hypot(r.RelHeight - fb.RelHeight, r.RelSide - fb.RelSide)))
                en_mar, en_hh = mover(p, alt_p, 0), mover(p, alt_p, 2)
                a, b = evaluar(en_mar, 0), evaluar(en_hh, 2)
                xrv_mar.append(a["xrv"]); xrv_hh.append(b["xrv"])
                pitches.append(dict(abrev=PITCH_ABREV[r.AutoPitchType], velo=r.RelSpeed, ivb=r.InducedVertBreak,
                                    hb=brazo(r.HorzBreak), uso=r.uso, stuff_hh=b["stuff_plus"], stuff_mar=a["stuff_plus"],
                                    whiff=b["whiff"], gb=b["gb"], hard=b["hard"], ivb_mar=en_mar["ivb"], hb_mar=brazo(en_mar["hb"]),
                                    ivb_hh=en_hh["ivb"], hb_hh=brazo(en_hh["hb"])))
            w = tabla.uso.values
            sp_hh = float(np.dot(w, [p["stuff_hh"] for p in pitches]))
            datos = dict(
                nombre=nombre or "Prospecto", archivo=nombre or "prospecto",
                linea=f"{mano_txt[mano_p]} · " + " · ".join(NOMBRE_PITCH[p['abrev']] for p in pitches),
                temporada="Prospecto · proyección",
                detalle=f"{mano_txt[mano_p]} · medido en {ALT_NOMBRE[alt_p].lower()} · proyectado a Harp Helú",
                stuff_hh=sp_hh, stuff_mar=float(np.dot(w, [p["stuff_mar"] for p in pitches])),
                costo=100 * float(np.dot(w, np.array(xrv_hh) - np.array(xrv_mar))),
                percentil=100 * float((pit.stuff_plus_hh < sp_hh).mean()), pitches=pitches)

    if datos is not None:
        datos["scout"] = lectura_scout(datos["pitches"], datos["costo"], costo_liga)
        izq, der = st.columns([1.15, 1])
        with izq:
            # st.iframe en Streamlit nuevo; components.html en versiones anteriores
            if hasattr(st, "iframe"):
                st.iframe(html_tarjeta(datos), height=770)
            else:
                components.html(html_tarjeta(datos), height=770)
        with der:
            st.subheader("Cómo leer la tarjeta")
            st.markdown(
                "- **Número grande**: Stuff+ del arsenal proyectado a Harp Helú. 100 = pitch promedio de la liga en ese parque.\n"
                "- **Color del marco**: nivel según su percentil entre los pitchers de la liga (dorado = top 3%, plata = top 15%, "
                "rojo = promedio, gris = abajo del promedio).\n"
                "- **Mapa**: cada pitch a nivel del mar (círculo vacío) y en Harp Helú (rojo). La flecha es el quiebre que se pierde "
                "por la menor densidad del aire.\n"
                f"- **Costo en CDMX**: carreras extra por cada 100 pitches al lanzar en Harp Helú. El pitcher promedio pierde "
                f"{costo_liga:+.1f}.\n"
                "- **Reverso** (botón *Voltear*): arsenal, Stuff+ de cada pitch en los dos parques y la lectura de scout.")
            st.caption("Las probabilidades del reverso son para Harp Helú: whiff por swing, rolling y contacto duro (95+ mph) por "
                       "bola en juego.")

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
