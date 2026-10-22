# Stuff+ para la LMB: el mismo pitch en Harp Helú y a nivel del mar

Proyecto para el hackathon Diablos Rojos / ISAC 2026. Construimos un modelo Stuff+ (y sus capas
Location+ y Pitching+) con tres temporadas de datos pitch-by-pitch de la LMB, cuantificamos el efecto
de la altitud de CDMX sobre cada tipo de pitch y dejamos un simulador para el pitching coach.

El documento tecnico (9 paginas) esta en `../entregables/Documento_tecnico_StuffPlus_LMB.docx`.

## Estructura

```
config.py                     rutas, pesos lineales de la LMB, listas de features, parametros de LightGBM
utils.py                      carga, limpieza, espejo de zurdos, zona, escala Stuff+, ajuste por altitud,
                              guardar/cargar modelos
01_eda_altitud.py             evidencia empirica del efecto altitud y factores de movimiento
02_features.py                run value por pitch, arsenal, ubicacion, secuencia -> outputs/pitches_features.parquet
03_modelos.py                 entrena y valida las tres capas y los sub-modelos -> models/ y models/folds/
04_scores.py                  scores por pitch, pitcher y arsenal (fuera de muestra), deltas de altitud -> outputs/
05_dashboard.py               simulador en Streamlit
06_evaluacion.py              protocolo de evaluacion del equipo (src/eval_utils.py) y estabilidad
07_perfil_ideal.py            perfil fisico ideal con lanzamientos reales y sensibilidad por parque
tarjeta.py                    tarjeta del pitcher (HTML) que usa el dashboard
outputs/                      tablas csv, figuras, resumen.md, evaluacion_protocolo.md, perfil_ideal.md
models/                       modelos LightGBM; se regeneran con 03 y no se suben
```

Los datos de ISAC (`stuff_model_df.parquet`) se buscan junto a los scripts y, si no estan ahi, en
`../modelo/`. No se suben a ningun lado.

Correr en orden (tiempos en una laptop de 16 nucleos):

```
pip install -r requirements.txt
python 01_eda_altitud.py      # ~10 s
python 02_features.py         # ~20 s
python 03_modelos.py          # ~10-20 min
python 04_scores.py           # ~2 min
python 06_evaluacion.py       # ~10 s
python 07_perfil_ideal.py     # ~15 s
streamlit run 05_dashboard.py
```

Reproducibilidad: entrenar dos veces el mismo modelo en la misma computadora da predicciones identicas
(tambien con distinto numero de nucleos), y los empates de la recta primaria se rompen con un orden fijo
para que el resultado no dependa de la version de pandas. Las versiones exactas estan en `requirements.txt`.
La tarjeta del pitcher necesita internet para descargarse como PNG (html2canvas y fuentes de Google).

## Datos

635,002 pitches de 2024, 2025 y 2026 (parcial), medidos con Trackman. El dataset no trae el estadio,
solo un bucket de altitud: `No Altitude` (291k pitches), `Medium Altitude` (154k) y `Extreme Altitude`
(180k). Por el conteo de juegos (`reports/dia1_limpieza.md`, seccion 4b), `Extreme` agrupa unos cinco
parques de gran altitud, incluido el Harp Helú (2,240 m). Lo usamos como el entorno de Harp Helú sabiendo
que es una aproximacion: en todo el proyecto, "Harp Helú" significa ese bucket. Quitamos pitches con
llamada `Undefined`, sin bucket de altitud, con mano indefinida o con valores fisicamente imposibles (ver
`utils.quitar_outliers`). Quedan 625,087 pitches de 1,036 pitchers en 2,116 juegos.

## Metodo

**Target.** Cada pitch recibe un run value en carreras del bateador: el cambio en run expectancy por
conteo, y en el pitch que termina el turno, el peso lineal del resultado menos la RE del conteo previo.
Los pesos lineales son de la LMB (Dia 2, `reports/dia2/linear_weights.csv`): una regresion sin intercepto
de las carreras de 31,693 medias entradas sobre los eventos, re-centrada; el error cuenta como out. Para
las bolas en juego sustituimos el resultado observado por su valor esperado dado exit speed, angulo y
altitud (un modelo tipo xwOBA, R2 = 0.39 fuera de muestra). Eso quita suerte y defensa del target, que es
lo que el reto llama xRunValue. La RE por conteo se estima con los propios datos (`outputs/re_conteo.csv`).

El xRV ya es la "combinacion ponderada de targets" que pide el reto: el valor esperado de un pitch es la
suma de la probabilidad de cada resultado por su valor en carreras. Los pesos salen de la LMB en vez de
fijarse a mano.

**Tres capas, tres listas de features** (`config.py`):

- Stuff+: velocidad, IVB, HB, spin rate, eje, altura y lado de release, extension, movimiento total,
  movimiento por rpm, diferenciales contra la recta primaria (velo, IVB, HB, distancia de release), uso del
  pitch, mano del pitcher y bucket de altitud. No ve zona, conteo, bateador ni etiqueta de pitch type
  ("shape over label", hipotesis H4).
- Location+: ubicacion (espejada por lado del bateador), zona de 13 cuadrantes, conteo, lados y pitch type.
  No ve fisica.
- Pitching+: todo lo anterior mas el pitch anterior del turno y su diferencial de velocidad.

La recta primaria es la fastball mas usada en la temporada (los empates se rompen en el orden Four-Seam,
Sinker, Cutter) y su referencia se mide en el mismo bucket de altitud que el pitch (95.7% de los pitches).
Los zurdos se espejan (HB, lado de release y eje) para que "lado del brazo" signifique lo mismo para todos.

Para cada capa entrenamos LightGBM sobre el run value (perdida L2) y, como sub-modelos, clasificadores de
whiff (dado swing), strike cantado (dado take), chase (dado fuera de zona), rolling y contacto duro de 95+
mph (dados contacto) y out en el turno.

**Escala.** `Stuff+ = 100 - 10 * (xRV - media) / sd`, con media y sd de las predicciones de la liga en la
misma temporada y el mismo bucket de altitud: 100 = pitch promedio de la liga en ese parque y esa
temporada, como pide el reto. Un Stuff+ de 120 queda en el percentil 97. El efecto de la altitud se
reporta aparte, en carreras por 100 pitches.

**Scores fuera de muestra.** Los Stuff+, Location+ y Pitching+ de los pitchers de la liga (por pitch, por
pitcher, por arsenal y en las tablas de altitud) se calculan con el modelo del fold de validacion que no
vio a ese pitcher (`models/folds/`). `04_scores.py` verifica que reproducen exactamente las predicciones
fuera de muestra de `03_modelos.py`. El modelo final, entrenado con todos los datos, solo se usa para
simular pitches nuevos: el dashboard, los mapas de movimiento, SHAP y `07_perfil_ideal.py`.

**Validacion** (`outputs/metricas_validacion.csv`). Holdout por pitcher (GroupKFold de 5 con early stopping
en pitchers apartados), por temporada (2024-25 entrena, 2026 prueba) y por parque (dos buckets entrenan
sin la variable de altitud, el tercero prueba). El baseline nulo es el xRV promedio por conteo.

| capa | esquema | RMSE | RMSE nulo | R2 vs nulo | sesgo (RV/100) |
|---|---|---|---|---|---|
| Stuff+ | pitcher holdout | 0.1370 | 0.1372 | 0.0033 | -0.02 |
| Location+ | pitcher holdout | 0.1332 | 0.1372 | 0.0575 | 0.00 |
| Pitching+ | pitcher holdout | 0.1328 | 0.1372 | 0.0627 | -0.01 |
| Stuff+ | season 2026 | 0.1380 | 0.1383 | 0.0038 | 0.00 |
| Pitching+ | season 2026 | 0.1338 | 0.1383 | 0.0639 | -0.01 |
| Stuff+ | park holdout, extrema | 0.1444 | 0.1447 | 0.0042 | +0.48 |
| Pitching+ | park holdout, extrema | 0.1409 | 0.1447 | 0.0519 | +0.35 |

El R2 por pitch es bajo por construccion: un pitch individual es casi todo ruido. Lo que importa
(`outputs/evaluacion_protocolo.md`, protocolo del equipo):

- Por pitcher x tipo y contra el run value real, Stuff+ captura 42% de la varianza explicable y Pitching+
  81% (pitcher holdout); en el park holdout de altitud extrema, 54% y 83%.
- La calibracion por deciles es casi perfecta (`figs/calibracion_deciles.png`): error maximo de 0.11
  carreras por 100 pitches en Stuff+, con 2.7 carreras por 100 pitches entre el decil peor y el mejor.
- El promedio de un pitcher en t predice su run value real en t+1 con r = 0.259 (Pitching+) y 0.195
  (Stuff+), contra 0.160 del propio run value real (`outputs/evaluacion_estabilidad.csv`, 332 pares).
- Un modelo entrenado sin ver altitud extrema se queda corto por 0.48 carreras por 100 pitches cuando se
  aplica ahi: esa es la "trampa" de usar un modelo de nivel del mar en CDMX.
- AUC fuera de muestra de los sub-modelos de Pitching+: whiff 0.76, strike cantado 0.97, chase 0.85,
  rolling 0.67, contacto duro 0.67, out en el turno 0.63.

**Altitud.** Dos mecanismos, estimados por separado:

1. Forma. Comparamos al mismo pitcher lanzando el mismo tipo de pitch en los dos tipos de parque
   (1,369 pares pitcher-temporada-tipo con 25+ pitches en cada uno). En altitud extrema la recta conserva
   78% de su IVB y 72% de su HB; el spin rate no cambia (`outputs/eda_delta_movimiento.csv`). La atmosfera
   estandar da una densidad relativa de 0.81 a 2,240 m, asi que la perdida observada es parecida y algo
   mayor que la que predice la densidad sola, en linea con lo que estima Nathan para Coors Field (SABR, High
   Altitude Offense). Con esos factores reescalamos IVB y HB al simular un pitch en otro parque
   (`utils.mover_a_altitud`).
2. Entorno. La variable de altitud entra al modelo, asi que la misma forma puede valer distinto por el carry
   y el riesgo de contacto. En los datos, un elevado de 95-105 mph y 25-35 grados viaja 373 ft a nivel del mar
   y 410 ft en altitud extrema, y es jonron 53% vs 66% de las veces (`outputs/eda_bateo_altitud.csv`).

## Resultados

**Subir a CDMX cuesta 1.17 carreras del bateador por cada 100 pitches** (`outputs/delta_altitud_tipo.csv`):
0.85 por el entorno (la bola bateada hace mas daño) y 0.32 por el movimiento perdido. Los puntos Stuff+
comparan contra el pitch promedio de la liga: positivo = pierde menos que el promedio.

| tipo | entorno | forma | costo total (RV/100) | vs promedio | puntos Stuff+ |
|---|---|---|---|---|---|
| Cutter | +0.72 | +0.10 | +0.82 | -0.35 | +5.4 |
| Slider | +0.74 | +0.23 | +0.97 | -0.20 | +2.7 |
| Splitter | +0.86 | +0.15 | +1.02 | -0.15 | +2.3 |
| Curveball | +0.90 | +0.20 | +1.10 | -0.07 | +0.9 |
| Changeup | +0.96 | +0.28 | +1.24 | +0.07 | -1.0 |
| Sinker | +0.96 | +0.30 | +1.26 | +0.09 | -1.2 |
| Four-Seam | +0.83 | +0.45 | +1.29 | +0.12 | -1.7 |

**Dentro de cada tipo la forma decide** (`outputs/delta_altitud_forma.csv`, terciles de cada tipo con el
movimiento llevado a nivel del mar; puntos frente al pitch promedio). Las rectas con mucho IVB pierden 7.1
puntos y las de poco IVB ganan 3.8; los sinkers con mas run pierden 6.6 y los de poco run ganan 3.9. Los
sliders duros ganan 5.1 y los de poco sweep 4.2. Las curvas duras ganan 4.7 y las lentas pierden 3.0. Los
cambios "rectos" (IVB alto) pierden 4.9 y los que se hunden ganan 1.6. Los cutters ganan con cualquier forma
(+3.7 a +6.9).

**Arsenales** (`outputs/stuff_plus_arsenales.csv`, proyectados a Harp Helú, 8+ pitcher-temporadas). Los
mejores combinan slider con sinker o recta: SL-SI-FF (104.6), SI-SL (104.0), SL-FF (103.8), SL-FF-SI
(103.4). Los peores llevan cambio, casi siempre en arsenales de cuatro pitches: FF-CH-CU (96.9),
SI-FF-SL-CH (96.0), FF-SI-CH-SL (95.5). El costo va de 0.99 a 1.37 carreras por 100 pitches.

**Perfil fisico ideal** (`outputs/perfil_ideal.md`, `07_perfil_ideal.py`). Solo con lanzamientos reales: a
20,000 pitches de cada tipo se les sube una caracteristica a la vez y se mide cuanto cambia su Stuff+ en
cada parque (`figs/sensibilidad_altitud.png`). En Harp Helú la velocidad vale mas y el movimiento menos:

| mejora (medida a nivel del mar) | nivel del mar | Harp Helú |
|---|---|---|
| Recta: +1 mph | +1.1 | +1.4 |
| Recta: +1 in de ride (IVB) | +2.5 | +0.7 |
| Sinker: +1 in de run (HB) | +1.8 | +0.2 |
| Slider: +1 mph | +0.2 | +0.8 |
| Curva: +1 mph | +1.6 | +2.0 |
| Cambio: +1 in de caida (-IVB) | +0.1 | +0.8 |
| Cambio: +1 in de fade (HB) | +0.9 | +0.3 |

Por SHAP, en altitud el modelo se apoya mas en la velocidad (0.20 vs 0.16 carreras por 100 pitches) y
mucho menos en el movimiento total (0.06 vs 0.14), porque el movimiento que depende del Magnus se encoge y
la velocidad no (`outputs/shap_importancia_stuff.csv`).

## Recomendaciones operativas

- Reclutar por velocidad y por diferenciales, no por movimiento bruto. Un pitcher cuyo valor viene de la
  recta con ride o del sinker con mucho run pierde mas en CDMX que uno de cutter y slider duro. Medir siempre
  con Trackman a nivel del mar y proyectar con el simulador antes de comparar.
- Priorizar el swing and miss sobre el contacto debil. El efecto entorno castiga mas a los pitches de
  contacto (sinker y cambio, 0.96 carreras por 100) que a los de whiff (slider 0.74, cutter 0.72), porque en
  altitud el contacto se convierte en daño con mas frecuencia. Esto matiza la hipotesis H3: el rolling es
  mas frecuente en altitud, pero los pitches de contacto pagan mas por el entorno.
- La hipotesis H2 (el cambio gana valor relativo) se sostiene solo en parte: la velocidad gana valor en
  todos los tipos, pero el cambio como tipo pierde 1.0 puntos frente al promedio. Solo aguantan los cambios
  que se hunden (IVB bajo).
- Para perfilar un prospecto o agente libre: capturar sus promedios por tipo en la pestaña "Tarjeta del
  pitcher" del dashboard (modo "Prospecto o agente libre"); la salida es su Stuff+ en Harp Helú, el costo
  contra nivel del mar, su percentil en la liga y las probabilidades de whiff, rolling y contacto duro por pitch.

## Alcance y limites

- El dataset no identifica el estadio, asi que "Harp Helú" es el bucket de altitud extrema (unos cinco
  parques). Tampoco trae corredores, por eso el run value usa RE por conteo y no RE24.
- El modelo de contacto usa solo exit speed, angulo y altitud; no usa direccion del batazo.
- Los factores de movimiento por tipo se estiman con pares de pitcher-temporada; cutter y splitter tienen
  pocos pares y heredan el factor conjunto.
- Stuff+ se escala por pitch. Al promediar por pitcher la escala se comprime (sd de 4.7 puntos en Stuff+
  y de 1.4 en Pitching+, cuya varianza es sobre todo situacional); la tabla de pitchers trae percentiles.
- `stuff_plus` compara contra el promedio del parque donde se lanzo cada pitch. Para comparar a todos en
  el mismo parque usar `stuff_plus_hh` o `stuff_plus_mar`.

## Referencias

- Tango, T., Lichtman, M. y Dolphin, A. (2007). The Book: Playing the Percentages in Baseball. Potomac Books.
- SABR. High altitude offense. Baseball Research Journal. https://sabr.org/journal/article/high-altitude-offense
- Huang, G. y Hsu, M. (2021). Big data analytics in baseball: A review. SAGE Open, 11(4).
- FanGraphs. Stuff+, Location+ and Pitching+ primer. https://library.fangraphs.com/pitching/stuff-location-and-pitching-primer/
- Ke, G. et al. (2017). LightGBM: A highly efficient gradient boosting decision tree. NeurIPS.
