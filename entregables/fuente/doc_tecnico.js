// Documento tecnico del modelo Stuff+ (Word). Uso: node doc_tecnico.js <cifras.json> <carpeta figs> <salida.docx>
const fs = require("fs");
const path = require("path");
const { Document, Packer, Paragraph, TextRun, AlignmentType, BorderStyle } = require("docx");
const { estilos, numeracion, P, H1, H2, V, N, PIE, EC, TABLA, FIG, pie, f, ent, runs, ROJO, GRIS } = require("./doc_base");
const { marco, modelado, escala, validacion_diseno, limites } = require("./doc_fijas");

const [, , rutaCifras, FIGS, SALIDA] = process.argv;
const C = JSON.parse(fs.readFileSync(rutaCifras, "utf8"));
const EQUIPO = process.env.EQUIPO || "Evelyn Reséndiz, Nicolás Robles, María Fernanda Huerta y Tania Mendoza González";

// ---- ayudantes de datos ----
const val = (capa, esq) => C.validacion_xrv.find((r) => r.capa === capa && r.esquema === esq);
const prot = (capa, esqTxt, contra) => C.protocolo.find((r) => r.capa === capa && r.esquema.startsWith(esqTxt) && r.contra.startsWith(contra));
const tipo = (t) => C.delta_tipo.find((r) => r.tipo === t);
const forma = (t, fo) => C.delta_forma.find((r) => r.tipo === t && r.forma === fo).puntos;
const sens = (t, cambio) => C.sensibilidad.find((r) => r.tipo === t && r.cambio.startsWith(cambio));
const est = (p) => C.estabilidad.find((r) => r.pred.startsWith(p)).corr;
const ES = { "Four-Seam": "Recta (FF)", Sinker: "Sinker (SI)", Cutter: "Cutter (CT)", Slider: "Slider (SL)",
  Curveball: "Curva (CU)", Changeup: "Cambio (CH)", Splitter: "Splitter (FS)" };
const pct = (x, d = 1) => f(100 * x, d) + "%";

// ---- portada (bloque de titulo) ----
const titulo = [
  new Paragraph({ spacing: { after: 60 }, children: [new TextRun({ text: "Stuff+ para la LMB", bold: true, size: 44, color: ROJO })] }),
  new Paragraph({ spacing: { after: 60 }, children: [new TextRun({ text: "Calidad de pitcheo ajustada por la altitud de CDMX", size: 28, color: "262626" })] }),
  new Paragraph({ spacing: { after: 40 }, children: [new TextRun({ text: "Documento técnico · Hackathon ISAC 2026 – Diablos Rojos", size: 21, color: GRIS })] }),
  new Paragraph({ spacing: { after: 40 }, children: [new TextRun({ text: EQUIPO, size: 21, color: GRIS })] }),
  new Paragraph({ spacing: { after: 200 }, border: { bottom: { style: BorderStyle.SINGLE, size: 8, color: ROJO, space: 6 } },
    children: [new TextRun({ text: "22 de octubre de 2026", size: 21, color: GRIS })] }),
];

const ff = tipo("Four-Seam"), ct = tipo("Cutter"), sl = tipo("Slider"), si = tipo("Sinker"), ch = tipo("Changeup"), cu = tipo("Curveball");
const b0 = C.bateo["0"], b2 = C.bateo["2"];

const resumen = [
  H1("Resumen ejecutivo"),
  P(`Construimos un sistema Stuff+ para la LMB con ${ent(C.n_pitches)} lanzamientos de 2024–2026: tres capas (Stuff+, ` +
    "Location+ y Pitching+) que estiman el valor esperado en carreras de cada pitch, una escala en la que 100 es el " +
    "promedio de la liga en cada parque y temporada, y un simulador para el cuerpo técnico. Los hallazgos principales:"),
  V(`**Subir a CDMX cuesta en promedio ${f(C.delta_liga.total, 2)} carreras del bateador por cada 100 pitches**: ` +
    `${f(C.delta_liga.entorno, 2)} por el entorno (la bola bateada viaja más) y ${f(C.delta_liga.forma, 2)} por la forma ` +
    `(el pitch se mueve menos). En altitud extrema la recta conserva ${pct(C.factores_ext["Four-Seam"].ivb, 0)} de su ` +
    `quiebre vertical y ${pct(C.factores_ext["Four-Seam"].hb, 0)} del horizontal; el spin no cambia.`),
  V(`**La velocidad vale más y el movimiento menos.** Una pulgada extra de *ride* en la recta vale ` +
    `${f(sens("Four-Seam", "+1 in de subida").mar, 1)} puntos a nivel del mar y ${f(sens("Four-Seam", "+1 in de subida").hh, 1)} ` +
    `en Harp Helú; una milla por hora extra en el slider pasa de ${f(sens("Slider", "+1 mph").mar, 1)} a ` +
    `${f(sens("Slider", "+1 mph").hh, 1)} puntos.`),
  V(`**Quién aguanta y quién sufre.** El cutter (${f(ct.puntos, 1, true)} puntos frente al pitch promedio) y el slider ` +
    `(${f(sl.puntos, 1, true)}) pierden menos que el promedio al subir a CDMX; la recta (${f(ff.puntos, 1, true)}), el ` +
    `sinker (${f(si.puntos, 1, true)}) y el cambio (${f(ch.puntos, 1, true)}) pierden más. Dentro de cada tipo decide la ` +
    `forma: la recta con mucho *ride* pierde ${f(-forma("Four-Seam", "IVB alto"), 1)} puntos relativos.`),
  V(`**El modelo generaliza.** Fuera de muestra, Stuff+ captura ${f(prot("stuff", "pitcher", "RV real").pct, 0)}% de la ` +
    `varianza explicable del run value real por pitcher y tipo, y Pitching+ ${f(prot("pitching", "pitcher", "RV real").pct, 0)}%. ` +
    `Ambos predicen el run value del año siguiente (r = ${f(est("Stuff+"), 2)} y ${f(est("Pitching+"), 2)}) mejor que el ` +
    `propio run value observado (r = ${f(est("RV real"), 2)}). Un modelo que no vio la altitud extrema subestima el daño ` +
    `en CDMX por ${f(C.sesgo_park["stuff|park_holdout_extrema"], 2)} carreras por 100 pitches: la “trampa” de importar un ` +
    "modelo de nivel del mar."),
];

// ---- 4. altitud ----
const paresFF = C.pares_movimiento.find((r) => r.alt === 2 && r.tipo === "Four-Seam");
const paresTot = C.pares_movimiento.find((r) => r.alt === 2 && r.tipo === "_pooled");
const altitud = [
  H1("4. Cuantificación del efecto altitud"),
  P("El efecto de la altitud se estima con datos de la LMB por dos mecanismos separados, que luego se combinan para " +
    "proyectar cualquier pitch de un parque a otro."),
  H2("4.1 Forma: cuánto se mueve menos el mismo pitch"),
  P(`Comparamos al **mismo pitcher lanzando el mismo tipo de pitch** en altitud extrema y a nivel del mar, en la misma ` +
    `temporada (${ent(paresTot.pares)} pares con suficientes pitches en ambos parques). Así se controla quién lanza. La ` +
    `recta pierde ${f(-paresFF.delta_ivb, 1)} pulgadas de IVB y ${f(-paresFF.delta_hb, 1)} de HB (${ent(paresFF.pares)} pares), ` +
    `mientras que su spin cambia ${f(paresFF.delta_spin, 1)} rpm (error estándar ${f(paresFF.ee_spin, 1)}): el aire cambia ` +
    `el movimiento, no el giro. Su velocidad de salida tampoco cambia (${f(paresFF.delta_velo, 2, true)} mph), pero pierde ` +
    `${f(-paresFF.delta_drop, 1)} mph menos en el camino al plato por el menor arrastre.`),
  TABLA(["Tipo", "IVB conservado", "HB conservado"],
    ["Four-Seam", "Sinker", "Cutter", "Slider", "Curveball", "Changeup"].map((t) =>
      [ES[t], pct(C.factores_ext[t].ivb, 0), pct(C.factores_ext[t].hb, 0)]), [3, 2, 2]),
  PIE("Tabla 3. Fracción del movimiento a nivel del mar que conserva el mismo pitch en altitud extrema. Cutter y " +
    "splitter usan el factor conjunto por tener pocos pares."),
  P(`La densidad relativa a 2,240 m es ${f(C.densidad_hh, 2)}; la pérdida observada es parecida y algo mayor, en línea ` +
    "con lo que Nathan estima para Coors Field. Para simular un pitch en otro parque reescalamos su IVB y HB (y los de la " +
    "recta de referencia) con estos factores, y recalculamos los diferenciales."),
  H2("4.2 Entorno: cuánto daño hace el contacto"),
  P(`Con la misma calidad de contacto, la bola llega más lejos en altitud. Un elevado de 95–105 mph y 25–35° recorre ` +
    `${f(b0.dist_ev95_105_la25_35, 0)} pies a nivel del mar y ${f(b2.dist_ev95_105_la25_35, 0)} en altitud extrema, y es ` +
    `jonrón ${pct(b0.hr_ev95_105_la25_35, 0)} contra ${pct(b2.hr_ev95_105_la25_35, 0)} de las veces; el jonrón por elevado ` +
    `sube de ${pct(b0.hr_por_flyball)} a ${pct(b2.hr_por_flyball)}. La variable de altitud entra al modelo, así que la ` +
    "misma forma vale distinto según el parque."),
  H2("4.3 Descomposición por tipo de pitch"),
  P("Para cada pitch real calculamos tres versiones: su forma llevada a nivel del mar, esa misma forma lanzada en el " +
    "entorno de CDMX, y la forma reducida por el aire en CDMX. La diferencia entre la primera y la segunda es el efecto " +
    "del entorno; entre la segunda y la tercera, el de la forma."),
  TABLA(["Tipo", "Pitches", "Entorno", "Forma", "Costo total", "vs. promedio", "Puntos Stuff+"],
    ["Four-Seam", "Sinker", "Cutter", "Slider", "Curveball", "Changeup", "Splitter"].map((t) => {
      const r = tipo(t);
      return [ES[t], ent(r.pitches), f(r.entorno, 2, true), f(r.forma, 2, true), f(r.total, 2, true), f(r.vs_liga, 2, true), f(r.puntos, 1, true)];
    }), [2.2, 1.4, 1.2, 1.2, 1.4, 1.4, 1.5], { resaltar: [2, 3] }),
  PIE("Tabla 4. Costo de subir a CDMX, en carreras del bateador por 100 pitches (positivo = el pitch empeora). “vs. " +
    "promedio” y “Puntos Stuff+” comparan contra el pitch promedio de la liga: puntos positivos = pierde menos que el " +
    "promedio. Proyecciones fuera de muestra."),
];

// ---- 5. validacion ----
const filaVal = (capa, nombre) => {
  const a = val(capa, "pitcher_holdout"), s = val(capa, "season_holdout_2026");
  const pr = prot(capa, "pitcher", "RV real"), ps = prot(capa, "season", "RV real");
  return [nombre, f(a.r2_vs_nulo, 4), f(s.r2_vs_nulo, 4), f(pr.pct, 0) + "%", f(pr.corr, 2), f(ps.corr, 2)];
};
const validacion = [
  H1("5. Validación fuera de muestra"),
  ...validacion_diseno(),
  H2("5.1 Precisión contra el baseline nulo"),
  P("El R² por pitch es bajo por construcción: un pitch individual es casi todo ruido (un mismo pitch puede terminar en " +
    "foul o en jonrón). Lo que se puede predecir es el promedio de muchos pitches, así que la métrica principal es la del " +
    "protocolo del equipo: el RMSE del promedio por pitcher y tipo de pitch (grupos con 50+ pitches en la prueba), " +
    "expresado como el porcentaje de la distancia entre el baseline nulo (0%) y el piso de ruido muestral (100%) que " +
    "recorre el modelo, contra el **run value real**, no contra el target suavizado."),
  TABLA(["Capa", "R² por pitch (pitcher)", "R² por pitch (2026)", "% var. explicable (pitcher)", "Corr. pitcher×tipo (pitcher)", "Corr. pitcher×tipo (2026)"],
    [filaVal("stuff", "Stuff+"), filaVal("location", "Location+"), filaVal("pitching", "Pitching+")], [1.5, 1.6, 1.6, 1.5, 1.5, 1.3]),
  PIE("Tabla 5. R² contra el baseline nulo (xRV promedio por conteo) y métricas por pitcher × tipo contra el run value " +
    "real. “Pitcher” = pitcher holdout; “2026” = season holdout. En el season holdout el piso de ruido queda casi " +
    "en el nulo y el porcentaje es inestable, así que se reporta la correlación."),
  P(`Las tres capas superan al nulo en todos los esquemas evaluados. En el park holdout de altitud extrema, Stuff+ captura ` +
    `${f(prot("stuff", "park holdout (altitud extrema)", "RV real").pct, 0)}% y Pitching+ ` +
    `${f(prot("pitching", "park holdout (altitud extrema)", "RV real").pct, 0)}% de la varianza explicable: el modelo ` +
    "generaliza a un entorno que no vio. Pero su nivel se equivoca: un Stuff+ entrenado sin altitud extrema subestima el " +
    `run value en CDMX por ${f(C.sesgo_park["stuff|park_holdout_extrema"], 2)} carreras por 100 pitches ` +
    `(${f(C.sesgo_park["pitching|park_holdout_extrema"], 2)} en Pitching+). Por eso la altitud tiene que ser parte del modelo.`),
  H2("5.2 Calibración, sub-modelos y estabilidad"),
  V(`**Calibración.** Por deciles de la predicción fuera de muestra, el run value observado sigue al predicho con un ` +
    `error máximo de ${f(C.calibracion.stuff.max_abs_pred_menos_obs, 2)} carreras por 100 pitches en Stuff+ ` +
    `(${f(C.calibracion.pitching.max_abs_pred_menos_obs, 2)} en Pitching+). Del peor al mejor decil de Stuff+ hay ` +
    `${f(C.calibracion.stuff.peor_obs - C.calibracion.stuff.mejor_obs, 1)} carreras por 100 pitches de diferencia.`),
  V(`**Sub-modelos (AUC fuera de muestra, Pitching+).** Whiff ${f(C.auc.pitching_whiff, 2)}, strike cantado ` +
    `${f(C.auc.pitching_called_strike, 2)}, chase ${f(C.auc.pitching_chase, 2)}, rolling ${f(C.auc.pitching_groundball, 2)}, ` +
    `contacto duro ${f(C.auc.pitching_hard_hit, 2)}, out en el turno ${f(C.auc.pitching_pa_out, 2)}. Todos están ` +
    "calibrados: la probabilidad media coincide con la tasa observada."),
  V(`**Estabilidad.** Con pitchers de 200+ pitches en dos temporadas seguidas (${C.estabilidad[0].pares} pares), el promedio ` +
    `del año t predice el run value real del año t+1 con r = ${f(est("Pitching+"), 3)} (Pitching+) y ${f(est("Stuff+"), 3)} ` +
    `(Stuff+), contra ${f(est("RV real"), 3)} del propio run value real y ${f(est("xRV"), 3)} del xRV observado. Para ` +
    "proyectar a un pitcher, su Stuff+ y su Pitching+ dicen más que sus resultados."),
  FIG(path.join(FIGS, "calibracion_deciles.png"), 6.3),
  PIE("Figura 1. Calibración por deciles del xRV predicho fuera de muestra (pitcher holdout) contra el observado."),
];

// ---- 6. resultados ----
const top = C.arsenales.slice(0, 4), fondo = C.arsenales.slice(-3);
const filaSens = (t, cambio, etiqueta) => { const s = sens(t, cambio); return [etiqueta, f(s.mar, 1, true), f(s.hh, 1, true)]; };
const cambioIVB = sens("Changeup", "+1 in de subida");
const resultados = [
  H1("6. Resultados y recomendaciones"),
  H2("6.1 Qué perfiles ganan y cuáles pierden Stuff+ relativo en CDMX"),
  P("Además del tipo de pitch, la forma decide. Dividimos cada tipo en terciles de velocidad, IVB y HB (con el " +
    "movimiento llevado a nivel del mar) y medimos cuánto pierde cada uno frente al pitch promedio de la liga:"),
  V(`**Ganan relativo.** Cutters de cualquier forma (${f(forma("Cutter", "velo baja"), 1, true)} a ` +
    `${f(forma("Cutter", "HB bajo"), 1, true)}), sliders duros (${f(forma("Slider", "velo alta"), 1, true)}) y con menos ` +
    `barrido (${f(forma("Slider", "HB alto"), 1, true)}), curvas duras (${f(forma("Curveball", "velo alta"), 1, true)}), rectas ` +
    `con poco *ride* (${f(forma("Four-Seam", "IVB bajo"), 1, true)}) y sinkers con poco *run* (${f(forma("Sinker", "HB bajo"), 1, true)}). ` +
    "Su valor depende menos del movimiento que produce el efecto Magnus, que es lo que se encoge con el aire."),
  V(`**Pierden relativo.** Rectas con mucho *ride* (${f(forma("Four-Seam", "IVB alto"), 1, true)}), sinkers con mucho *run* ` +
    `(${f(forma("Sinker", "HB alto"), 1, true)}), cambios “rectos” con IVB alto (${f(forma("Changeup", "IVB alto"), 1, true)}) y ` +
    `curvas lentas (${f(forma("Curveball", "velo baja"), 1, true)}). Viven del movimiento, y además permiten contacto: en ` +
    `CDMX la probabilidad de contacto duro de la recta sube de ${pct(ff.hard_mar)} a ${pct(ff.hard_hh)} y la del cambio de ` +
    `${pct(ch.hard_mar)} a ${pct(ch.hard_hh)}, y ese contacto se vuelve jonrón con más frecuencia (sección 4.2).`),
  H2("6.2 Arsenales"),
  P(`Proyectados a Harp Helú (arsenales con 8+ pitcher-temporadas), los mejores combinan slider con sinker o recta: ` +
    top.map((a) => `${a.arsenal} (${f(a.hh, 1)})`).join(", ") + ". Los peores llevan cambio: " +
    fondo.map((a) => `${a.arsenal} (${f(a.hh, 1)})`).join(", ") + ". El costo en carreras va de " +
    `${f(Math.min(...C.arsenales.map((a) => a.costo)), 2)} a ${f(Math.max(...C.arsenales.map((a) => a.costo)), 2)} por 100 pitches.`),
  H2("6.3 Perfil físico ideal para Diablos Rojos"),
  P("Para no extrapolar, el perfil se construye solo con lanzamientos reales. A hasta 20,000 pitches de cada tipo se les " +
    "sube una característica a la vez (medida a nivel del mar, como llega el reporte de un prospecto) y se mide cuánto " +
    "cambia su Stuff+ en cada parque:"),
  TABLA(["Mejora (medida a nivel del mar)", "Nivel del mar", "Harp Helú"], [
    filaSens("Four-Seam", "+1 mph", "Recta: +1 mph"),
    filaSens("Four-Seam", "+1 in de subida", "Recta: +1 in de ride (IVB)"),
    filaSens("Sinker", "+1 in hacia el brazo", "Sinker: +1 in de run (HB)"),
    filaSens("Slider", "+1 mph", "Slider: +1 mph"),
    filaSens("Curveball", "+1 mph", "Curva: +1 mph"),
    ["Cambio: +1 in de caída (−IVB)", f(-cambioIVB.mar, 1, true), f(-cambioIVB.hh, 1, true)],
    filaSens("Changeup", "+1 in hacia el brazo", "Cambio: +1 in de fade (HB)"),
    filaSens("Cutter", "+100 rpm", "Cutter: +100 rpm"),
  ], [4.4, 1.8, 1.8]),
  PIE("Tabla 6. Cambio en Stuff+ (puntos) por mejorar una característica, con todo lo demás igual. Efectos menores a " +
    "~0.3 puntos están dentro del ruido."),
  P("**El mensaje central: en Harp Helú la velocidad vale más y el movimiento vale menos.** La velocidad de salida no " +
    "depende de la densidad del aire; el movimiento por spin sí. Por tipo, conviene buscar:"),
  V("**Recta:** velocidad y extensión; no pagar de más por el *ride*, que en CDMX vale menos de un tercio."),
  V("**Sinker:** velocidad. El *run* y el IVB que suman a nivel del mar casi no valen en CDMX; el top 10% hunde más que la mediana."),
  V("**Slider y curva:** velocidad. En el slider su valor se multiplica por cuatro; en la curva es la mejora más valiosa."),
  V("**Cambio:** diferencial con la recta y caída; el *fade* vale poco en CDMX."),
  V("**Cutter:** velocidad y spin."),
  P(`Los pitchers × tipo del top 10% en Stuff+ proyectado a Harp Helú confirman la dirección: sus rectas van a ` +
    `${f(C.perfil.find((r) => r.tipo === "Four-Seam" && r.grupo.startsWith("top")).velo, 1)} mph contra ` +
    `${f(C.perfil.find((r) => r.tipo === "Four-Seam" && r.grupo.startsWith("mediana")).velo, 1)} de la mediana con el mismo IVB, ` +
    `y sus curvas a ${f(C.perfil.find((r) => r.tipo === "Curveball" && r.grupo.startsWith("top")).velo, 1)} contra ` +
    `${f(C.perfil.find((r) => r.tipo === "Curveball" && r.grupo.startsWith("mediana")).velo, 1)}.`),
  FIG(path.join(FIGS, "sensibilidad_altitud.png"), 6.5),
  PIE("Figura 2. Valor de cada mejora a nivel del mar (círculo vacío) y en Harp Helú (círculo lleno), por tipo de pitch."),
  H2("6.4 Las hipótesis del reto, contra los datos"),
  TABLA(["Hipótesis", "Veredicto", "Evidencia"], [
    ["H1. La baja densidad reduce el movimiento", "Se confirma",
      `IVB conservado ${pct(C.factores_ext.Changeup.ivb, 0)}–${pct(C.factores_ext["Four-Seam"].ivb, 0)} según el tipo; spin sin cambio. El efecto en Stuff+ se estima por forma (6.1).`],
    ["H2. Los pitches de diferencial de velocidad ganan valor", "Parcial",
      `La velocidad gana valor en todos los tipos, pero el cambio como tipo pierde ${f(-ch.puntos, 1)} puntos frente al promedio. Solo aguantan los cambios con caída (IVB bajo, ${f(forma("Changeup", "IVB bajo"), 1, true)}).`],
    ["H3. Los groundball pitchers valen más en altitud", "Con matices",
      `El rolling es más frecuente en altitud (${pct(b2.gb_pct)} de las bolas en juego contra ${pct(b0.gb_pct)} a nivel del mar, sin controlar por pitcher), pero los pitches de contacto pagan más por el entorno (${f(si.entorno, 2)} carreras/100 el sinker y ${f(ch.entorno, 2)} el cambio, contra ${f(sl.entorno, 2)} del slider). El swing and miss aguanta mejor. No probamos directamente la correlación rolling–prevención de carreras por parque.`],
    ["H4. El spin rate solo es insuficiente", "Se confirma",
      `Por SHAP, el spin pesa ${f(C.shap.SpinRate.extrema, 2)} contra ${f(C.shap.RelSpeed.extrema, 2)} de la velocidad (carreras/100); el movimiento total pasa de ${f(C.shap.mov_total.mar, 2)} a nivel del mar a ${f(C.shap.mov_total.extrema, 2)} en altitud.`],
  ], [2.6, 1.2, 5.2], { numDesde: 9 }),
  PIE("Tabla 7. Hipótesis H1–H4 del reto."),
  H2("6.5 Recomendaciones operativas"),
  N("**Reclutar por velocidad y diferenciales, no por movimiento bruto.** Un pitcher cuyo valor viene de la recta con " +
    "*ride* o del sinker con mucho *run* pierde más en CDMX que uno de cutter y slider duro."),
  N("**Priorizar el swing and miss sobre el contacto débil.** En altitud el contacto se convierte en daño con más " +
    "frecuencia; los pitches de whiff pierden menos."),
  N("**Medir a nivel del mar y proyectar antes de comparar.** El simulador lleva el reporte Trackman de un prospecto a " +
    "Harp Helú y lo pone en la misma escala que los pitchers de la liga."),
  N("**Leer a los pitchers por percentil.** Al promediar pitches la escala se comprime: entre pitcher-temporadas, el " +
    `Stuff+ en Harp Helú va de ${f(C.rango_pitcher_p3_p97.stuff_plus_hh[0], 0)} a ${f(C.rango_pitcher_p3_p97.stuff_plus_hh[1], 0)} ` +
    "(percentiles 3 a 97)."),
  H2("6.6 Dashboard simulador"),
  P("El dashboard (Streamlit, archivo 05_dashboard.py) tiene tres pestañas:"),
  V("**Simulador de pitch.** El coach captura velocidad, movimiento, spin, release y la recta de referencia, e indica " +
    "dónde se midió. Obtiene lado a lado el Stuff+ del mismo pitch a nivel del mar y en Harp Helú, el costo en carreras, " +
    "las probabilidades de whiff, rolling y contacto duro, y un mapa de movimiento con el pitch marcado."),
  V("**Tarjeta del pitcher.** Para un pitcher de la liga o un prospecto capturado a mano (o por CSV): Stuff+ del arsenal " +
    "en Harp Helú, percentil, costo de la altitud, mapa de cómo pierde movimiento cada pitch y una lectura de scout."),
  V("**Mapa de la liga.** Cada pitcher-temporada en el plano IVB × HB, coloreado por su Stuff+ en Harp Helú: muestra qué " +
    "formas funcionan y cuáles no en altitud."),
  P(`Los Stuff+ de los pitchers de la liga son fuera de muestra (sección 3). Frente a calificarlos con el modelo final ` +
    `sobre sus propios datos, el ranking cambia de forma apreciable (correlación ${f(C.ranking_vs_anterior.corr, 2)}; de los ` +
    `50 mejores con 300+ pitches coinciden ${C.ranking_vs_anterior.top50_comunes_300}), así que la diferencia importa.`),
];

const referencias = [
  H1("Referencias"),
  ...[
    "FanGraphs. *Stuff+, Location+, and Pitching+ Primer*. https://library.fangraphs.com/pitching/stuff-location-and-pitching-primer/",
    "Huang, G., & Hsu, M. (2021). Big data analytics in baseball: A review. *SAGE Open*, 11(4).",
    "Ke, G., et al. (2017). LightGBM: A highly efficient gradient boosting decision tree. *NeurIPS*.",
    "Lundberg, S. M., & Lee, S.-I. (2017). A unified approach to interpreting model predictions. *NeurIPS*.",
    "Nathan, A. M. *The Physics of Baseball* (sitio y artículos). University of Illinois.",
    "SABR. High altitude offense. *Baseball Research Journal*. https://sabr.org/journal/article/high-altitude-offense",
    "Tango, T., Lichtman, M., & Dolphin, A. (2007). *The Book: Playing the Percentages in Baseball*. Potomac Books.",
  ].map((t) => new Paragraph({ children: runs(t, { size: 19 }), spacing: { after: 60 }, indent: { left: 360, hanging: 360 } })),
  P("Código y salidas: carpeta stuff-plus del repositorio del equipo (scripts 01–07; la subcarpeta outputs tiene todas las tablas " +
    "citadas). Los datos de ISAC no se incluyen."),
];

const doc = new Document({
  creator: "Equipo Stuff+ LMB", title: "Stuff+ para la LMB – Documento técnico",
  styles: estilos, numbering: numeracion,
  sections: [{
    properties: { page: { size: { width: 12240, height: 15840 }, margin: { top: 1152, bottom: 1152, left: 1440, right: 1440 } } },
    footers: { default: pie },
    children: [...titulo, ...resumen, ...marco(C), ...modelado(C), ...escala(C), ...altitud, ...validacion, ...resultados,
      ...limites(), ...referencias],
  }],
});
Packer.toBuffer(doc).then((b) => { fs.writeFileSync(SALIDA, b); console.log("escrito", SALIDA); });
