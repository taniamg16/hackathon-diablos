# Cambios: pesos de la LMB, escala por parque y protocolo de evaluación

Rama sugerida: `evelyn/pesos-lmb-escala-parque`. Todo se volvió a correr de cero (`01` → `04`, más el nuevo `06`).
La versión original se corrió en el mismo entorno y reproduce exactamente sus números (Stuff+ RMSE 0.1588, R² vs nulo 0.0034).
Con eso, la comparación de abajo es justa.

## Qué cambió y por qué

| # | Archivo | Cambio | Por qué |
|---|---|---|---|
| 1 | `config.py` | `LW` usa los pesos lineales de la LMB del Día 2 (`reports/dia2/linear_weights.csv`) en lugar de los de MLB (The Book). El error cuenta como out, igual que en esa regresión. | El reto pide un sistema calibrado a la LMB. Además se elimina una limitación que el README ya admitía. |
| 2 | `03_modelos.py` | `escala.json` guarda la media y la SD por temporada **y por parque** (`"2025\|2"`, `"todas\|0"`, etc.). | Las instrucciones definen 100 = "promedio LMB ajustado por temporada **y estadio**". Antes, el promedio observado era 106.5 a nivel del mar y 93.0 en altitud extrema. |
| 3 | `04_scores.py` | `stuff_plus`, `location_plus` y `pitching_plus` usan la escala de su parque y temporada. `stuff_plus_mar` y `stuff_plus_hh` se escalan contra la liga completa proyectada a ese parque, así que el delta relativo promedia 0. Hay columnas nuevas, `rv100_altitud` y `rv100_entorno/forma/total/vs_liga`, con el efecto de la altitud en **carreras del bateador por 100 pitches**. La escala proyectada se guarda en `referencia_tipos.json`. | La versión anterior mezclaba dos cosas en "−14 puntos": el entorno ofensivo del parque, que es casi igual para todos, y la calidad del pitch. Ahora se separan: el costo absoluto va en carreras y el costo relativo (quién pierde más o menos que el promedio) va en puntos. |
| 4 | `02_features.py` | Nueva columna `rv_real`: el mismo run value, pero con el resultado real de la bola en juego. | Sirve para evaluar contra lo que de verdad pasó, no solo contra el target suavizado. |
| 5 | `03_modelos.py` | Guarda `outputs/pred_holdouts.parquet` con el xRV de los holdouts de temporada y parque, y agrega `rv_real` a las predicciones OOF. | Antes solo se guardaban las predicciones del split por pitcher. |
| 6 | `06_evaluacion.py` (nuevo) | Aplica `src/eval_utils.py` sin reimplementar métricas: RMSE pitcher × tipo contra el baseline nulo, piso de ruido, % de varianza explicable y estabilidad. Salidas en `outputs/evaluacion_protocolo.{csv,md}` y `evaluacion_estabilidad.csv`. | Es la métrica principal del protocolo y la que muestra que Stuff+ sí funciona. El R² por pitch (0.003) se ve mal ante cualquier jurado. |
| 7 | `05_dashboard.py` | Usa la escala por parque. La pestaña 1 muestra el "costo de subir a CDMX" en carreras/100 y el cambio "frente al pitch promedio" en puntos. La pestaña 2 agrega `rv100_altitud`. | Coherencia con `04`. Probado con `streamlit.testing`: abre sin errores y responde al cambiar de parque. |
| 8 | `.gitignore` | Agrega `outputs/stuff_plus_por_pitch.csv.gz`, `outputs/*_por_pitch*` y `models/`. | El `.csv.gz` por pitch (28 MB) **no estaba bloqueado**. Un `git add outputs/` lo habría subido (regla 6 del README). |

## Resultados: antes contra después

### 1. La validación casi no cambia: los pesos de la LMB no alteran el modelo

| Capa / esquema | R² vs nulo antes | R² vs nulo después |
|---|---:|---:|
| Stuff+ pitcher holdout | 0.0034 | 0.0033 |
| Pitching+ pitcher holdout | 0.0719 | 0.0626 |
| Stuff+ season 2026 | 0.0038 | 0.0036 |

- El RMSE baja (0.159 → 0.137) solo porque los pesos de la LMB están más comprimidos. **No es una mejora del modelo y no debe reportarse como tal.**
- Los AUC de los clasificadores son idénticos, porque esos targets no dependen de los pesos.
- El ranking de pitchers en Harp Helú correlaciona **0.987** entre la versión anterior y la nueva. De los 50 mejores, coinciden 46.

### 2. Con el protocolo del equipo, Stuff+ sí supera al baseline nulo

Métrica principal: el promedio por pitcher × tipo (grupos con 50+ pitches en el test). 0% equivale al baseline nulo (xRV promedio por conteo) y 100% al piso de ruido.

| Capa | Esquema | Contra xRV: % var. expl. (corr) | Contra RV real: % var. expl. (corr) |
|---|---|---:|---:|
| Stuff+ | pitcher holdout | **45%** (0.41) | **42%** (0.32) |
| Location+ | pitcher holdout | 40% (0.35) | 39% (0.28) |
| Pitching+ | pitcher holdout | **78%** (0.51) | **80%** (0.42) |
| Stuff+ | park holdout, altitud extrema | 56% (0.33) | 50% (0.21) |
| Pitching+ | park holdout, altitud extrema | 83% (0.44) | 77% (0.31) |
| Stuff+ | season 2026 | 58% (0.38) | 98%* (0.30) |

\* En el split de temporada, el piso de ruido queda muy cerca del nulo (0.0202 contra 0.0212), así que el porcentaje es inestable. Pitching+ llega a 158%, por encima del piso. Para temporada conviene reportar la correlación y el RMSE, no el porcentaje.

La versión original, evaluada igual en el split por pitcher contra su propio xRV, daba Stuff+ 44%, Location+ 42% y Pitching+ 80%. Es el mismo nivel.

**Estabilidad** (el promedio del pitcher en t contra su RV **real** en t+1; 200+ pitches en ambos años; 332 pares):

| Predictor en t | Correlación con RV real en t+1 |
|---|---:|
| Pitching+ | **0.256** |
| Stuff+ | **0.194** |
| RV real observado (referencia) | 0.160 |
| xRV observado (referencia) | 0.124 |
| Location+ | 0.075 |

Stuff+ y Pitching+ predicen el año siguiente **mejor que el propio resultado observado**. Es el argumento más fuerte para el criterio de robustez.

Ojo con un matiz: `estabilidad_anual.csv` (de `04`, con 300+ pitches y 145 pares) da 0.078 para Stuff+ en 2024→25. La muestra es pequeña y ruidosa. Para el documento recomiendo usar la tabla del protocolo.

### 3. Altitud: ahora en carreras y en términos relativos

- **Escala**: el Stuff+ observado promedia 100 en cada parque, por construcción.
- **Costo promedio de subir a CDMX**: **+1.19 carreras del bateador por cada 100 pitches**. 0.86 (72%) viene del entorno (la bola bateada hace más daño) y 0.33 (28%) de la forma (menos quiebre).

| Tipo | Costo total (RV/100) | Entorno | Forma | Frente al promedio (puntos Stuff+) |
|---|---:|---:|---:|---:|
| Cutter | 0.87 | 0.78 | 0.08 | **+5.0** |
| Slider | 1.06 | 0.80 | 0.26 | **+2.0** |
| Splitter | 1.11 | 0.93 | 0.18 | +1.3 |
| Curveball | 1.21 | 0.99 | 0.21 | −0.3 |
| Four-Seam | 1.23 | 0.80 | 0.43 | −0.6 |
| Sinker | 1.28 | 0.94 | 0.34 | **−1.4** |
| Changeup | 1.29 | 0.96 | 0.33 | **−1.5** |

- **El orden es el mismo que antes** (cutter y slider aguantan; sinker y cambio sufren). Ahora el mensaje es más defendible: "todos pierden ~1.2 carreras/100; estos pierden más o menos que el promedio".
- **Dentro de cada tipo, la forma decide** (`delta_altitud_forma.csv`):
  - Las que más pierden: recta con IVB alto (−5.3), sinker con mucho run (−7.1), cambio "recto" con IVB alto (−5.6) y curva lenta (−4.5).
  - Las que mejor aguantan: cutter rápido (+6.7), slider rápido (+4.3), slider con poco sweep (+4.4) y recta con poco IVB (+4.4).
- **Arsenales**: los mejores en Harp Helú siguen siendo SL-FF, SL-SI-FF, SI-SL y FF-CT-SL (~104). Los peores siguen siendo los de cuatro pitches con cambio (~96–97).

## Pendientes que encontré y no toqué

1. **El perfil ideal son soluciones de esquina.** En `perfil_ideal_harp_helu.csv`, la velocidad de los 7 tipos cae en el máximo de la búsqueda (p95) y casi todos los IVB/HB también caen en un extremo. Con los pesos nuevos, el cambio "ideal" pasó de 80.6 a 88.4 mph, lo que **contradice la recomendación del README** ("cambio de 80 mph, diferencial de 10+"). La búsqueda es inestable: hay que presentarla como direcciones ("más velocidad, menos IVB en el cambio") y restringirla a formas que existen en los datos.
2. **El README de `stuff-plus` tiene números viejos**: la tabla de −14 puntos, los pesos de MLB y "Extreme = CDMX y Puebla". El reporte del Día 1 estima ~5 estadios en Extreme. Se actualiza al escribir el documento técnico.
3. **El "punto de control" de `src/train_models.py`** compara el log loss de Stuff+ contra un baseline que sí ve el conteo. Esa comparación no aplica a Stuff+ por diseño. Si `src/` se queda solo como referencia, no hace falta tocarlo.
4. **Opcional**: agregar `VAA_adj` y `arm_angle` (del Día 3) a Stuff+.

## Cómo reproducir

```
cd stuff-plus
python 01_eda_altitud.py && python 02_features.py && python 03_modelos.py && python 04_scores.py && python 06_evaluacion.py
streamlit run 05_dashboard.py
```

---

# Segunda ronda (20 oct): correcciones de la verificación y tarjeta del pitcher

## Correcciones (ver `VERIFICACION.md`)

| Archivo | Cambio | Efecto |
|---|---|---|
| `02_features.py` | `swing` se calcula desde `PitchCall` y `chase` = swing fuera de zona. | Se quitan 1,113 falsos swings que venían de `is_swing`. Los AUC de whiff y chase casi no cambian (0.852 → 0.854 en chase de Pitching+). |
| `03_modelos.py` | Rolling se condiciona a bolas en juego con `hit_type` conocido y sin toques. | La tasa base sube a 45.8% (antes 42.3%, por el error). El AUC de rolling sube: Stuff+ 0.613 → 0.622, Pitching+ 0.654 → 0.669. |
| `utils.py` (`recta_por_parque`), `02_features.py` | La recta de referencia se mide en el mismo bucket de altitud que el pitch (15+ rectas; si no alcanzan, se usa la de la temporada). | El 95.7% de los pitches usa la referencia del mismo parque. |
| `04_scores.py` | `stuff_plus_pitcher_tipo.csv` agrega `usage` y el movimiento proyectado (`ivb_mar`, `hb_mar`, `ivb_hh`, `hb_hh`). | Lo necesita el mapa de la tarjeta. |

**Lo que no cambió:**
- El ranking de pitchers en Harp Helú correlaciona 0.986 con la versión anterior.
- La validación se mantiene: Stuff+ captura 43% de la varianza explicable contra el RV real en pitcher holdout, y 55% en park holdout de altitud extrema (antes 50%).
- La estabilidad no cambia: Stuff+ 0.195 y Pitching+ 0.257, contra 0.160 del RV real.

**Lo que se movió en altitud** (efecto relativo, en puntos frente al pitch promedio):
- Cutter +5.4, slider +2.8, splitter +2.0, curva +0.2, cambio −0.8, sinker −1.3, recta −1.6.
- Con la referencia correcta, **la recta es la que más pierde y el cambio pierde menos que antes**. El cutter y el slider siguen siendo los que mejor aguantan.
- El README y las recomendaciones deben usar estas cifras.

## Tarjeta del pitcher (dashboard, pestaña 2)

- **`tarjeta.py` (nuevo)**: arma la tarjeta en HTML.
  - **Frente**: nivel por percentil, Stuff+ en CDMX, mapa de movimiento mar → CDMX, Stuff+ a nivel del mar, costo en carreras/100 y percentil.
  - **Reverso**: arsenal, Stuff+ por pitch en los dos parques y una lectura de scout que se genera sola a partir de los números.
  - **Botones**: voltear la tarjeta y descargarla como PNG.
- **`05_dashboard.py`**: las pestañas ahora se llaman "Simulador de pitch", "Tarjeta del pitcher" y "Mapa de la liga". La tarjeta tiene dos modos:
  - **Pitcher de la liga**: con un filtro de mínimo de pitches (300 por defecto), porque con pocos pitches el Stuff+ es poco confiable.
  - **Prospecto o agente libre**: tabla editable o CSV, mano y parque donde se midió. La distancia de release a la recta se calcula con lo capturado, y solo la recta más usada se trata como primaria.
- Usa `st.iframe` en Streamlit nuevo y `components.html` en versiones anteriores. Probado con `streamlit.testing` en los dos modos, sin errores.
- La descarga PNG usa html2canvas desde cdnjs, así que **requiere internet** en la computadora donde corre el dashboard. Las fuentes (Barlow) vienen de Google Fonts.

---

# Tercera ronda (21 oct): perfil físico ideal con lanzamientos reales

**Problema:** la rejilla de `04_scores.py` daba "óptimos" en el borde del rango (la velocidad de los 7 tipos quedaba en el p95) con combinaciones que casi no existen, y el resultado era inestable: el cambio "ideal" saltó de 80.6 a 88.4 mph solo por cambiar los pesos.

**Nuevo `07_perfil_ideal.py`** (corre después de `04`, ~5 min). Usa solo lanzamientos reales:

1. **Perfil del top 10%** (`outputs/perfil_ideal_tipo.csv`): para cada tipo, la mediana de las características de los pitcher × tipo (100+ pitches) con mejor Stuff+ proyectado a Harp Helú, contra la mediana del tipo. El movimiento va medido a nivel del mar, que es como llega el reporte de un prospecto.
2. **Sensibilidad** (`outputs/sensibilidad_altitud.csv`, `figs/sensibilidad_altitud.png`): a 20,000 pitches reales de cada tipo se les sube 1 mph, 1 in de IVB, 1 in de HB hacia el brazo, 100 rpm o 0.25 ft de extensión, y se mide cuánto cambia su Stuff+ a nivel del mar y en Harp Helú. Si el pitch es la recta primaria, su referencia se mueve con él.

**`04_scores.py`** ya no escribe `perfil_ideal_harp_helu.csv`. Los mapas de movimiento siguen igual. El resumen apunta a `outputs/perfil_ideal.md`.

## Lectura (para el entregable 2)

**El mensaje central: en Harp Helú la velocidad vale más y el movimiento vale menos.**

| Mejora (medida a nivel del mar) | Nivel del mar | Harp Helú |
|---|---:|---:|
| Recta: +1 mph | +1.2 pts | **+1.4** |
| Recta: +1 in de ride (IVB) | +2.4 pts | **+0.8** (vale 3 veces menos) |
| Sinker: +1 in de run (HB) | +1.8 pts | **+0.2** |
| Slider: +1 mph | +0.2 pts | **+0.9** (vale 4 veces más) |
| Curva: +1 mph | +1.6 pts | **+2.0** |
| Cambio: +1 in de caída (−IVB) | +0.1 pts | **+0.9** |
| Cambio: +1 in de fade (HB) | +0.9 pts | **+0.2** |

**Por qué (física):** la velocidad no depende de la densidad del aire. El movimiento por spin (efecto Magnus) sí: en altitud extrema la recta conserva 78% de su IVB y 72% de su HB. Además, en CDMX la bola bateada viaja más (un elevado de 95–105 mph a 25–35° recorre 410 ft contra 373 ft), así que dominar al bateador con velocidad vale más que hacer que la bola se mueva.

**Qué buscar por tipo:**

| Tipo | Qué buscar para Harp Helú | Top 10% contra la mediana (medido a nivel del mar) |
|---|---|---|
| Recta | **Velocidad y extensión.** No pagar de más por el ride: en CDMX vale un tercio. | 94.1 contra 92.0 mph; extensión 6.3 contra 6.0 ft; IVB igual (16.6 contra 16.9) |
| Sinker | **Velocidad y hundimiento** (menos IVB). El run casi no vale en CDMX. | 93.3 contra 91.2 mph; IVB 8.0 contra 10.8 |
| Cutter | **Velocidad y spin** (+1.6 pts por 100 rpm en CDMX). | 91.2 contra 88.9 mph; 2,586 contra 2,405 rpm (solo 7 en el top: muestra chica) |
| Slider | **Velocidad** (su valor se cuadruplica) con sweep hacia el guante. | 84.9 contra 84.0 mph; HB −7.4 contra −4.8; IVB −0.2 contra 3.4 |
| Curva | **Velocidad** (la mejora más valiosa del estudio: +2.0 pts por mph) y caída. | 81.6 contra 77.6 mph; IVB −11.3 contra −9.2 |
| Cambio | **Diferencial con la recta y caída.** El fade vale poco en CDMX. | 83.5 mph (−8.8 contra la recta, frente a −7.0); IVB 5.8 contra 7.5; spin 1,548 contra 1,801 |
| Splitter | Caída (menos IVB) y algo de velocidad. | Muestra insuficiente para un top 10% |

**Notas para el documento:**
- El top 10% describe lanzamientos que **existen**, pero mezcla correlaciones (los que tiran más fuerte también tienen otras cosas en común). La sensibilidad aísla el efecto de una sola característica, con todo lo demás igual. Las dos apuntan en la misma dirección.
- Los efectos de menos de ~0.3 puntos están dentro del ruido; no hay que interpretarlos.
- Esto **reemplaza** la tabla de perfil ideal del README (recta de 96 mph con 20+ in de IVB, cambio de 80 mph, etc.).
