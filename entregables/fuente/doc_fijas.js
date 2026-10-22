// Secciones del documento que no dependen de los resultados finales (o solo de cifras de datos).
const { P, H1, H2, V, N, EC, TABLA, PIE, f, ent } = require("./doc_base");

function marco(C) {
  return [
    H1("1. Marco teórico"),
    H2("1.1 Sabermetría: evaluar el pitch, no el resultado"),
    P("Un lanzamiento se puede juzgar por lo que pasó (hit, out, carrera) o por lo que se esperaba que pasara dadas sus " +
      "características. El resultado observado de un pitch individual está dominado por el azar, la defensa y el bateador; " +
      "las métricas modernas de calidad de pitcheo (Stuff+, Location+ y Pitching+ de FanGraphs) estiman en cambio el " +
      "**valor esperado** del pitch a partir de lo que el pitcher controla. Seguimos ese marco con tres capas: Stuff+ mide la " +
      "calidad física del pitch en el release, Location+ el valor de su ubicación y Pitching+ la combinación de ambos con el " +
      "contexto. Las tres se expresan en la escala “plus” (100 = promedio de la liga; más es mejor), igual que ERA+ u OPS+."),
    H2("1.2 Física del béisbol en altitud"),
    P("El movimiento de un pitch respecto a una trayectoria sin giro viene sobre todo de la fuerza de Magnus, que es " +
      "proporcional a la densidad del aire; el arrastre también lo es. Con la atmósfera estándar, la densidad a 2,240 m (Harp " +
      `Helú) es **${f(C.densidad_hh * 100, 0)}%** de la de nivel del mar, contra ~85% en Coors Field (1,609 m). Alan Nathan ` +
      "estima que en Coors un pitch con 18 pulgadas de quiebre se mueve apenas 14–15, y SABR documenta que los parques de " +
      "gran altitud producen más carreras (*High Altitude Offense*). Dos consecuencias guían el modelo:"),
    V("**Forma.** El mismo pitch, con el mismo spin, se mueve menos en CDMX. El spin rate no cambia con el aire; el " +
      "movimiento que produce sí (hipótesis H1 y H4 del reto: importa la forma, no las rpm)."),
    V("**Entorno.** La bola bateada viaja más lejos y los elevados se convierten en jonrón con más frecuencia, así que el " +
      "contacto cuesta más carreras (hipótesis H3). La velocidad de salida no depende de la densidad (y con menos arrastre " +
      "la bola pierde menos velocidad en el camino), por lo que los pitches que viven de velocidad o diferenciales deberían " +
      "perder menos (H2)."),
    P("La magnitud de ambos efectos en la LMB es una hipótesis que estimamos con los datos (sección 4), no un supuesto."),
    H2("1.3 Datos y entorno LMB"),
    P(`El dataset de ISAC trae **${ent(C.n_crudo)}** lanzamientos medidos con Trackman en las temporadas 2024, 2025 y 2026 ` +
      `(parcial). Tras la limpieza quedan **${ent(C.n_pitches)}** pitches de **${ent(C.n_pitchers)}** pitchers en ` +
      `**${ent(C.n_juegos)}** juegos. Quitamos llamadas *Undefined*, filas sin categoría de altitud o sin mano definida, ` +
      "etiquetas de pitch fuera de los siete tipos principales (el *Sweeper* se trata como slider) y valores físicamente " +
      "imposibles (p. ej. velocidad fuera de 60–105 mph o spin fuera de 500–3,700 rpm)."),
    P("Dos limitaciones del dataset definen el diseño:"),
    V(`**No identifica el estadio**, solo una categoría de altitud: *No Altitude* (${ent(C.pitches_por_alt[0])} pitches), ` +
      `*Medium Altitude* (${ent(C.pitches_por_alt[1])}) y *Extreme Altitude* (${ent(C.pitches_por_alt[2])}). Por el conteo ` +
      "de juegos, *Extreme* agrupa unos cinco parques de gran altitud, incluido el Harp Helú. En todo el documento, " +
      "“Harp Helú” significa esa categoría: es la mejor aproximación posible al entorno de CDMX con estos datos."),
    V("**No trae corredores en base**, así que no se puede construir la matriz de 24 estados base-out; el run value se " +
      "construye con la run expectancy por conteo (sección 2.1)."),
  ];
}

function modelado(C) {
  return [
    H1("2. Decisiones de modelado"),
    H2("2.1 Target: valor esperado de carrera (xRV)"),
    P("Cada pitch recibe un run value en carreras del bateador (positivo = malo para el pitcher). Si el pitch no termina " +
      "el turno, es el cambio en la run expectancy del conteo; si lo termina, es el peso lineal del resultado menos la run " +
      "expectancy del conteo previo:"),
    EC("RV = RE(conteo después) − RE(conteo antes)        ó        RV = LW(resultado) − RE(conteo antes)"),
    P("La run expectancy por conteo se estima con los propios datos. Los pesos lineales (LW) son de la LMB: una regresión " +
      "sin intercepto de las carreras de 31,693 medias entradas sobre los eventos (R² = 0.765), re-centrada para que el turno " +
      "promedio valga 0. El error cuenta como out, porque no es responsabilidad del pitcher."),
    P("Para quitar suerte y defensa, el resultado de cada bola en juego se sustituye por su valor esperado dados la " +
      `velocidad de salida, el ángulo y la categoría de altitud (un modelo de contacto tipo xwOBA; R² fuera de muestra ` +
      `= ${f(C.contacto_r2, 2)} en ${ent(C.contacto_n)} batazos). El resultado es el **xRunValue** que pide el reto: el ` +
      "mismo concepto de valor de carrera, con mucho menos ruido que el run value observado."),
    P("**Por qué un solo target.** El reto describe el Stuff+ final como una combinación ponderada de probabilidades " +
      "(whiff, chase, strike cantado, contacto débil, rolling, contacto duro, out). El xRV ya es esa combinación, con los " +
      "pesos correctos: el valor esperado de un pitch es la suma, sobre sus resultados posibles, de la probabilidad de cada " +
      "resultado por su valor en carreras."),
    EC("E[RV | pitch] = Σₖ P(resultado k | pitch) · valor en carreras(k)"),
    P("Fijar los pesos a mano (p. ej. 30% whiff, 20% rolling) introduciría una decisión arbitraria; el xRV los deriva de " +
      "lo que cada resultado vale en la LMB. Las probabilidades de cada resultado se estiman además con sub-modelos propios " +
      "(sección 2.3) y se reportan junto al Stuff+, porque explican *por qué* un pitch vale lo que vale."),
    H2("2.2 Tres capas, tres listas de variables"),
    P("Cada capa ve solo la información que le corresponde, para que Stuff+ no premie la ubicación ni el contexto:"),
    TABLA(["Capa", "Variables", "No ve"], [
      ["Stuff+", "Velocidad, IVB, HB, spin rate, eje de spin, altura y lado de release, extensión, movimiento total, " +
        "movimiento por rpm; diferenciales contra la recta primaria (velocidad, IVB, HB, distancia de release); uso del " +
        "pitch; mano del pitcher; categoría de altitud", "Zona, conteo, bateador, etiqueta de pitch type, resultado"],
      ["Location+", "Ubicación (vista desde el bateador), zona de 13 cuadrantes, dentro/fuera de zona, conteo, mano del " +
        "bateador y del pitcher, mismo lado, tipo de pitch", "Física del pitch"],
      ["Pitching+", "Todo lo anterior más la secuencia: tipo del pitch anterior en el turno y su diferencial de velocidad",
        "Resultado"],
    ], [1.2, 5.4, 2.2], { numDesde: 9 }),
    PIE("Tabla 1. Variables por capa (stuff-plus/config.py). Ninguna capa ve IDs, la temporada ni el resultado."),
    P("Detalles que importan:"),
    V("**Arsenal como contexto.** Cada pitch se compara con la recta primaria del pitcher (la fastball más usada en la " +
      "temporada). La recta de referencia se mide en la misma categoría de altitud que el pitch, para no comparar un pitch " +
      `de CDMX con una recta medida a nivel del mar (${f(C.fb_mismo_parque_pct, 1)}% de los pitches usa la referencia del ` +
      "mismo parque; el resto, la de la temporada). La distancia entre puntos de release es nuestra medida del efecto túnel."),
    V("**“Shape over label.”** Stuff+ no ve la etiqueta de pitch type: un slider y un cutter con la misma forma valen lo " +
      "mismo. El movimiento por rpm aproxima la eficiencia de spin (H4)."),
    V("**Zurdos espejados.** Para zurdos se invierte el signo del movimiento horizontal, el lado de release y el eje de " +
      "spin, así que “hacia el brazo” significa lo mismo para todos."),
    H2("2.3 Arquitectura y función de pérdida"),
    P("Usamos gradient boosting (LightGBM): captura interacciones no lineales entre velocidad, movimiento y arsenal sin " +
      "imponer una forma funcional, y se interpreta con valores SHAP. El xRV se ajusta con **pérdida cuadrática (L2)**, " +
      "cuyo óptimo es la media condicional, que es justamente el valor esperado que define el Stuff+. Los sub-modelos son " +
      "clasificadores con **log-loss** sobre su población natural:"),
    TABLA(["Sub-modelo", "Población", "Capas"], [
      ["Whiff", "Swings", "Stuff+, Pitching+"],
      ["Strike cantado", "Pitches sin swing", "Location+, Pitching+"],
      ["Chase", "Pitches fuera de zona", "Location+, Pitching+"],
      ["Rolling", "Bolas en juego con tipo de batazo (sin toques)", "Stuff+, Pitching+"],
      ["Contacto duro (95+ mph)", "Bolas en juego con velocidad de salida", "Stuff+, Pitching+"],
      ["Out en el turno", "Todos los pitches", "Pitching+"],
    ], [2.2, 4.4, 2.2], { numDesde: 9 }),
    PIE("Tabla 2. Sub-modelos de probabilidad. Stuff+ no tiene strike cantado ni chase porque no ve la ubicación."),
    P("Parámetros: tasa de aprendizaje 0.03, 31 hojas, mínimo de 1,000 pitches por hoja en regresión (500 en " +
      "clasificación, porque el target es muy ruidoso), muestreo de 80% de filas y variables, regularización L2 = 10. El " +
      "número de árboles lo decide *early stopping* sobre un 10% de pitchers apartados del entrenamiento; el modelo final " +
      "se entrena con todos los datos y 1.1 veces el número promedio de árboles de la validación."),
  ];
}

function escala(C) {
  return [
    H1("3. La escala Stuff+"),
    P("Sea x̂ᵢ el xRV predicho para el pitch i (en carreras del bateador) y μ, σ la media y la desviación estándar de las " +
      "predicciones de toda la liga en la misma temporada t y la misma categoría de altitud p. Entonces:"),
    EC("Stuff+ᵢ = 100 − 10 · (x̂ᵢ − μₜ,ₚ) / σₜ,ₚ"),
    P("El signo se invierte porque un xRV menor es mejor para el pitcher; es la misma escala del reto, 100 + 10·z(score), " +
      "con score = −xRV. Location+ y Pitching+ se definen igual con su propio modelo. Propiedades:"),
    V(`**100 = promedio de la liga en ese parque y esa temporada**, como pide el reto (“ajustado por temporada y estadio”). ` +
      `Por construcción, el Stuff+ promedio es 100 en cada categoría de altitud, así que comparar pitchers no premia ni ` +
      `castiga dónde lanzaron.`),
    V(`**Un punto = una décima de desviación estándar.** En los datos, la media es ${f(C.escala.media, 1)} y la ` +
      `desviación estándar ${f(C.escala.sd, 1)}; un Stuff+ de 120 queda en el percentil ${f(C.escala.pct_bajo_120, 1)} ` +
      `(el reto pide “~97”) y uno de 80 en el ${f(C.escala.pct_bajo_80, 1)}.`),
    V("**Proyección entre parques.** Para comparar el mismo pitch en dos entornos, se proyecta a nivel del mar y a Harp " +
      "Helú (sección 4) y cada versión se escala contra la liga completa proyectada a ese parque. El cambio en puntos dice " +
      "si un pitch pierde más o menos que el pitch promedio al subir a CDMX; el costo absoluto se reporta en carreras por " +
      "100 pitches, que es la unidad que importa para el resultado del juego."),
    V("**Escala por pitch, lectura por pitcher.** Como en FanGraphs, la escala se define por pitch. Al promediar cientos " +
      `de pitches de un pitcher se comprime: la desviación estándar entre pitcher-temporadas es ${f(C.sd_pitcher.stuff_plus_hh, 1)} ` +
      `puntos en Stuff+ proyectado a Harp Helú y ${f(C.sd_pitcher.pitching_plus, 1)} en Pitching+, cuya varianza es sobre todo situacional ` +
      "(conteo y ubicación). Para comparar pitchers reportamos además su percentil en la liga."),
    V("**Calificaciones fuera de muestra.** Cada pitcher de la liga se califica con el modelo del fold de validación que " +
      "no lo vio (sección 5). Así, sus Stuff+ son predicciones genuinas y comparables con las de un prospecto que el modelo " +
      "nunca vio. El modelo final, entrenado con todos los datos, solo se usa para simular pitches nuevos: el dashboard, los " +
      "mapas de movimiento, los valores SHAP y el análisis de sensibilidad del perfil ideal."),
  ];
}

function validacion_diseno() {
  return [
    P("Todas las métricas son fuera de muestra, con tres esquemas:"),
    V("**Pitcher holdout.** Validación cruzada de 5 folds agrupada por pitcher: ningún pitcher aparece a la vez en " +
      "entrenamiento y prueba (en ninguna temporada), y el *early stopping* usa pitchers apartados, nunca el fold de prueba."),
    V("**Season holdout.** Entrena con 2024–2025 y prueba en 2026."),
    V("**Park holdout.** Entrena en dos categorías de altitud **sin la variable de altitud** y prueba en la tercera. Mide " +
      "qué tan bien generaliza el modelo a un entorno que no vio, y cuánto se equivoca un modelo “de nivel del mar” " +
      "aplicado en CDMX."),
    P("El baseline nulo es el que propone el reto: el xRV promedio por conteo (en los holdouts de temporada y parque se " +
      "estima con los datos de entrenamiento; en el de pitcher es prácticamente 0 por construcción del run value)."),
  ];
}

function limites() {
  return [
    H1("7. Alcance y fronteras del modelo"),
    V("**Estadio.** “Harp Helú” es la categoría de altitud extrema (unos cinco parques). Con un identificador de estadio, " +
      "el mismo pipeline separaría el Harp Helú de los demás parques altos."),
    V("**Corredores.** Sin estado de bases, el run value usa run expectancy por conteo, no RE24; no captura situaciones " +
      "como dobles plays o *squeeze*. Tampoco usamos entrada ni outs como variables."),
    V("**Modelo de contacto.** Usa velocidad de salida, ángulo y altitud, no la dirección del batazo. El 7% de las bolas " +
      "en juego sin velocidad o ángulo usa el resultado real. La run expectancy por conteo, el modelo de contacto y los " +
      "factores de altitud se estiman con todos los datos antes de partir en entrenamiento y prueba (práctica estándar; " +
      "el efecto es mínimo)."),
    V("**Factores de movimiento.** Se estiman con pares del mismo pitcher; cutter y splitter tienen pocos pares y usan el " +
      "factor conjunto. El ajuste es proporcional al movimiento y no modela el cambio en el eje efectivo de spin."),
    V("**Zona y chase.** La zona de strike del dataset es más estrecha que la reglamentaria, así que la tasa de chase está " +
      "sobreestimada en nivel (no en orden)."),
    V("**Contacto débil.** No tiene sub-modelo propio; entra al xRV a través del valor esperado del contacto."),
    V("**Uso.** Stuff+ mide calidad esperada del pitch, no efectos causales: no responde “qué hubiera pasado si lanzara " +
      "otro pitch” (eso sería la capa táctica opcional del reto). Los datos se usan solo para la competencia y el output " +
      "no se usa para apuestas."),
  ];
}

module.exports = { marco, modelado, escala, validacion_diseno, limites };
