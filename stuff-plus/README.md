# Stuff+ para la LMB: el mismo pitch en Harp Helú y a nivel del mar

Proyecto para el hackathon Diablos Rojos / ISAC 2026. Construimos un modelo Stuff+ (y sus capas
Location+ y Pitching+) con tres temporadas de datos pitch-by-pitch de la LMB, cuantificamos el efecto
de la altitud de CDMX sobre cada tipo de pitch y dejamos un simulador para el pitching coach.

## Estructura

```
stuff_model_df.parquet        datos (ISAC), no se suben a ningun lado
stuff_plus_data_dictionary.csv
config.py                     rutas, pesos lineales, listas de features, parametros de LightGBM
utils.py                      carga, limpieza, espejo de zurdos, zona, escala Stuff+, ajuste por altitud
01_eda_altitud.py             evidencia empirica del efecto altitud y factores de movimiento
02_features.py                run value por pitch, arsenal, ubicacion, secuencia -> outputs/pitches_features.parquet
03_modelos.py                 entrena y valida las tres capas y los sub-modelos -> models/
04_scores.py                  scores por pitch, pitcher y arsenal, deltas de altitud, perfil ideal -> outputs/
05_dashboard.py               simulador en Streamlit
outputs/                      tablas csv, figuras y resumen.md
models/                       modelos LightGBM (.txt), escala.json, referencia_tipos.json
```

Correr en orden:

```
pip install -r requirements.txt
python 01_eda_altitud.py      # ~10 s
python 02_features.py         # ~20 s
python 03_modelos.py          # ~25 min en 2 nucleos
python 04_scores.py           # ~5 min
streamlit run 05_dashboard.py
```

## Datos

635,002 pitches de 2024, 2025 y 2026 (parcial), 1,134 pitchers, 2,127 juegos, medidos con Trackman.
El dataset no trae el estadio, solo un bucket de altitud: `No Altitude` (291k pitches), `Medium Altitude`
(154k) y `Extreme Altitude` (180k). Tratamos `Extreme Altitude` como el entorno de Harp Helú (2,240 m);
los parques de la LMB arriba de 2,000 m son CDMX y Puebla. Quitamos pitches con llamada `Undefined`, sin
bucket de altitud, con mano indefinida o con valores fisicamente imposibles (ver `utils.quitar_outliers`).
Quedan 625,087.

## Metodo

**Target.** Cada pitch recibe un run value en carreras del bateador: el cambio en run expectancy por
conteo (RE12), y en el pitch que termina el turno, el peso lineal del resultado menos la RE del conteo
previo. Los pesos lineales son los de The Book (Tango, Lichtman y Dolphin, 2007). Para las bolas en juego
sustituimos el resultado observado por su valor esperado dado exit speed, angulo y altitud (un modelo
pequeño tipo xwOBA, R2 = 0.37 fuera de muestra). Eso quita suerte y defensa del target, que es lo que el
reto llama xRunValue. La RE por conteo se estima con los propios datos (`outputs/re_conteo.csv`).

**Tres capas, tres listas de features** (`config.py`):

- Stuff+: velocidad, IVB, HB, spin rate, eje, altura y lado de release, extension, movimiento total,
  movimiento por rpm, diferenciales contra la recta primaria (velo, IVB, HB, distancia de release), uso del
  pitch, mano del pitcher y bucket de altitud. No ve zona, conteo, bateador ni etiqueta de pitch type
  ("shape over label", hipotesis H4).
- Location+: ubicacion (espejada por lado del bateador), zona Statcast, conteo, lados y pitch type. No ve
  fisica.
- Pitching+: todo lo anterior mas el pitch anterior del turno y su diferencial de velocidad.

Para cada capa entrenamos LightGBM sobre el run value y, como sub-modelos, clasificadores de whiff
(dado swing), strike cantado (dado take), chase (dado fuera de zona), rolling y contacto duro de 95+ mph
(dados contacto) y out en el turno. El Stuff+ final es `100 - 10 * z(xRV)`, con media y desviacion estandar
de la prediccion calculadas por temporada sobre todos los pitches de la liga. Los zurdos se espejan
(HB, lado de release y eje) para que "lado del brazo" signifique lo mismo para todos.

**Validacion** (`outputs/metricas_validacion.csv`). Holdout por pitcher (GroupKFold de 5 con early stopping
en pitchers apartados), por temporada (2024-25 entrena, 2026 prueba) y por parque (dos buckets entrenan
sin la variable de altitud, el tercero prueba). El baseline nulo es el xRV promedio por conteo.

| capa | esquema | RMSE | RMSE nulo | R2 vs nulo | sesgo (RV/100) |
|---|---|---|---|---|---|
| Stuff+ | pitcher holdout | 0.1588 | 0.1590 | 0.0034 | -0.03 |
| Location+ | pitcher holdout | 0.1537 | 0.1590 | 0.0665 | 0.00 |
| Pitching+ | pitcher holdout | 0.1532 | 0.1590 | 0.0719 | -0.01 |
| Stuff+ | season 2026 | 0.1594 | 0.1597 | 0.0038 | -0.03 |
| Pitching+ | season 2026 | 0.1538 | 0.1597 | 0.0727 | -0.06 |
| Stuff+ | park holdout, extrema | 0.1667 | 0.1671 | 0.0046 | +0.56 |
| Pitching+ | park holdout, extrema | 0.1620 | 0.1671 | 0.0600 | +0.49 |

El R2 por pitch es bajo por construccion: un pitch individual es casi todo ruido. Lo que importa es que
(a) la calibracion por deciles es casi perfecta en las tres capas (`outputs/calibracion_deciles.csv`,
`figs/calibracion_deciles.png`), con 3.2 carreras por 100 pitches entre el decil peor y el mejor de Stuff+;
(b) el Stuff+ de un pitcher se repite año a año con r = 0.65, contra r = 0.23 a 0.32 del run value observado,
y Pitching+ predice el run value del año siguiente mejor que el run value mismo (`outputs/estabilidad_anual.csv`);
(c) un modelo entrenado sin ver altitud extrema se queda corto por 0.56 carreras por 100 pitches cuando se
aplica ahi: eso es la "trampa" de usar un modelo de nivel del mar en CDMX. AUC fuera de muestra de los
sub-modelos de Pitching+: whiff 0.76, strike cantado 0.97, chase 0.85, rolling 0.65, contacto duro 0.67.

**Altitud.** Dos mecanismos, estimados por separado:

1. Forma. Comparamos al mismo pitcher lanzando el mismo tipo de pitch en los dos tipos de parque
   (1,369 pares pitcher-temporada-tipo con 25+ pitches en cada uno). En altitud extrema el IVB se queda en
   77% y el HB en 71% de su valor a nivel del mar; el spin rate no cambia (`outputs/eda_delta_movimiento.csv`).
   La atmosfera estandar da una densidad relativa de 0.81 a 2,240 m, asi que la perdida observada es un
   poco mayor que la que predice la fisica sola, como estima Nathan para Coors Field (SABR, High Altitude
   Offense). Con esos factores reescalamos IVB y HB al simular un pitch en otro parque
   (`utils.mover_a_altitud`).
2. Entorno. La variable de altitud entra al modelo, asi que la misma forma puede valer distinto por el carry
   y el riesgo de contacto. En los datos, un elevado de 95-105 mph y 25-35 grados viaja 373 ft a nivel del mar
   y 410 ft en altitud extrema, y es jonron 53% vs 66% de las veces (`outputs/eda_bateo_altitud.csv`).

## Resultados

**El aire cuesta mas que una desviacion estandar de stuff.** La misma forma, medida a nivel del mar y
llevada a Harp Helú, pierde en promedio 14 puntos de Stuff+ (`outputs/delta_altitud_tipo.csv`): unos 10
puntos por el entorno (la bola bateada hace mas daño) y entre 1.4 y 5.8 por el movimiento perdido.

| tipo | Stuff+ nivel del mar | efecto entorno | efecto forma | delta total | vs promedio liga |
|---|---|---|---|---|---|
| Cutter | 104.7 | -8.9 | -1.4 | -10.3 | +4.0 |
| Slider | 111.1 | -9.2 | -3.3 | -12.5 | +1.9 |
| Splitter | 107.4 | -11.2 | -1.7 | -12.9 | +1.4 |
| Curveball | 108.0 | -11.0 | -2.8 | -13.7 | +0.6 |
| Four-Seam | 106.3 | -9.3 | -5.8 | -15.1 | -0.8 |
| Changeup | 106.0 | -11.9 | -3.4 | -15.3 | -1.0 |
| Sinker | 103.9 | -11.3 | -4.4 | -15.8 | -1.4 |

**Dentro de cada tipo la forma decide** (`outputs/delta_altitud_forma.csv`, terciles de cada tipo con el
movimiento llevado a nivel del mar). Las rectas con mucho IVB pierden 18.4 puntos y las de poco IVB 11.4;
los sinkers con mas run pierden 20 y los de poco run 12. Los sliders duros (tercil alto de velocidad)
pierden 10.7 y los lentos 13.8; los sliders tipo gyro (IVB alto, poco sweep) pierden 11.4 y los sweepers 14.1.
Las curvas duras pierden 11.5 y las lentas 16.5. Los cambios que se hunden (IVB bajo) pierden 12.5 y los
cambios "rectos" (IVB alto) 18.3, de lo peor del dataset.

**Arsenales** (`outputs/stuff_plus_arsenales.csv`, proyectados a Harp Helú, 8+ pitcher-temporadas). Los
mejores combinan slider como pitch principal con sinker o cutter: SL-SI-FF (96.5), SL-FF (96.2), FF-CT-SL
(95.6), SI-SL (95.4). Los peores son los arsenales de cuatro pitches con cambio: FF-SI-CH-SL (89.4),
SI-SL-FF-CH (90.3). El castigo por pitcher va de 6 a 24 puntos segun el arsenal
(`outputs/stuff_plus_pitchers.csv`, columna `delta_hh_vs_mar`).

**Perfil fisico ideal** (`outputs/perfil_ideal_harp_helu.csv`, rejilla velocidad x IVB x HB dentro del
rango real de cada tipo, resto de features en la mediana). Recta de 96 mph con 20+ in de IVB; sinker de
94-95 con 19-20 in de run; slider de 88-89 mph con 13 in de sweep y sin lift; curva de 83 mph con 16 in de
caida; cambio de 80 mph (diferencial de 10+) con 19 in de fade y sin lift. En altitud el modelo se apoya
mas en la velocidad (|SHAP| 0.21 vs 0.19 carreras por 100 pitches) y mucho menos en el movimiento total
(0.08 vs 0.18), porque el movimiento que depende del Magnus se encoge y la velocidad no
(`outputs/shap_importancia_stuff.csv`, `figs/dependencia_parcial.png`).

## Recomendaciones operativas

- Reclutar por velocidad y por diferenciales, no por movimiento bruto. Un pitcher cuyo valor viene de la
  recta con ride o del sweeper pierde mas en CDMX que uno de cutter y slider duro. Medir siempre con
  Trackman a nivel del mar y proyectar con el simulador antes de comparar.
- Priorizar el swing and miss sobre el contacto debil. El efecto entorno castiga mas a los pitches de
  contacto (sinker, cambio) que a los de whiff (slider, cutter), porque en altitud el contacto se convierte en
  daño con mas frecuencia. Esto matiza la hipotesis H3: el rolling sigue siendo el mejor resultado posible,
  pero el sinker que lo produce pierde sink y run en el aire delgado.
- La hipotesis H2 (el cambio gana valor relativo) no se sostiene en promedio: el cambio pierde tanto como la
  recta. Solo los cambios que se hunden (IVB bajo) y con diferencial grande aguantan.
- Para perfilar un prospecto o agente libre: cargar sus promedios por tipo en la pestaña "Perfilar un pitcher"
  del dashboard; la salida es su Stuff+ en Harp Helú, el delta contra nivel del mar y las probabilidades de
  whiff, rolling y contacto duro por pitch.

## Alcance y limites

- El dataset no identifica el estadio, asi que "Harp Helú" es el bucket de altitud extrema (CDMX y Puebla).
  Tampoco trae corredores, por eso el run value usa RE por conteo y no RE24.
- Los pesos lineales son de MLB (The Book). El entorno de carreras de la LMB es mas alto; cambiaria la
  escala absoluta de xRV, no el orden de los pitches.
- El modelo de contacto usa solo exit speed, angulo y altitud; no usa direccion del batazo.
- Los factores de movimiento por tipo se estiman con pares de pitcher-temporada; cutter y splitter tienen
  pocos pares y heredan el factor conjunto.
- Stuff+ se escala por pitch. Al promediar por pitcher, Location+ y Pitching+ quedan en un rango estrecho
  porque gran parte de su varianza es situacional (conteo); la tabla de pitchers trae percentiles para eso.
- La columna `stuff_plus` observada mezcla parques. Para comparar pitchers entre equipos usar
  `stuff_plus_hh` o `stuff_plus_mar`, que ponen a todos en el mismo parque.

## Referencias

- Tango, T., Lichtman, M. y Dolphin, A. (2007). The Book: Playing the Percentages in Baseball. Potomac Books.
- SABR. High altitude offense. Baseball Research Journal. https://sabr.org/journal/article/high-altitude-offense
- Huang, G. y Hsu, M. (2021). Big data analytics in baseball: A review. SAGE Open, 11(4).
- FanGraphs. Stuff+, Location+ and Pitching+ primer. https://library.fangraphs.com/pitching/stuff-location-and-pitching-primer/
- Ke, G. et al. (2017). LightGBM: A highly efficient gradient boosting decision tree. NeurIPS.
