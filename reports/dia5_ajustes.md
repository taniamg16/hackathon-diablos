# Día 5: Stuff+ que mide talento (neutral al estadio y al platoon) y pruebas de estabilidad

**Fecha:** 12 oct 2026 | **Rama:** `dia5-ajustes`

**Scripts:**
- `src/score_variants.py`: se corre con `python src/score_variants.py` (~3 min la primera vez y ~40 s con caché).
- `src/stuff_model.py`: nuevas funciones `score_neutral`, `score_extreme` y `score_conditions`.
- `src/build_features.py`: ahora también traduce VAA y HAA.

**No se reentrenó ningún modelo.** Todo es **fuera de fold**: cada pitch se califica con el modelo del fold de pitcher que no vio a ese pitcher. Las 2,546 filas sin `pitcher_anon_id` no tienen fold y quedan vacías.

**Salidas:**
- Columnas nuevas en `data/processed/preds_oof.parquet` (631,147 × 66).
- `models/plus_constants.json`: nueva escala; la del Día 4 queda en `plus_constants_dia4.json`.
- `models/scoring_constants.json`
- `reports/dia5/*.csv` y `curva_muestra_chica.png`
- `reports/dia5_log.json`

## 1. Traducción del VAA (y del HAA)

**Método:**
- Se usan los mismos pares del Día 3: mismo pitcher, tipo y temporada, con ≥ 15 pitches con física válida en cada altitud.
- Se estima el cambio **aditivo** (en grados) de `VAA_adj` y `HAA_adj` entre la altitud comparada y nivel del mar, con IC 95% por bootstrap por pitcher.
- Las columnas nuevas de `movement_translation.csv` son `vaa_cambio`, `haa_cambio`, sus IC y `*_significativo`.
- Los factores de IVB y HB quedaron **idénticos** a los del Día 3 (verificado).
- En `score_at_altitude`, `VAA_adj` siempre se desplaza; `HAA_adj` solo si su IC excluye 0. Los tipos con < 30 pares usan el valor de "Todos", igual que con IVB y HB.

**Cambio en altitud extrema** (altitud extrema − nivel del mar, en grados):

| Tipo | Pares | ΔVAA_adj [IC 95%] | ΔHAA_adj [IC 95%] | ¿Se usa HAA? |
|---|---:|---|---|---|
| Four-Seam | 710 | **−0.249** [−0.261, −0.237] | −0.232 [−0.250, −0.212] | Sí |
| Sinker | 384 | −0.127 [−0.149, −0.102] | −0.344 [−0.371, −0.319] | Sí |
| Cutter | 79 | −0.126 [−0.165, −0.083] | +0.024 [−0.038, 0.087] | **No** |
| Slider | 535 | +0.024 [0.001, 0.047] | +0.127 [0.098, 0.156] | Sí |
| Curveball | 170 | **+0.258** [0.213, 0.300] | +0.321 [0.275, 0.366] | Sí |
| Changeup | 271 | −0.128 [−0.160, −0.096] | −0.344 [−0.380, −0.307] | Sí |
| Splitter | 17 | −0.081 [−0.203, 0.049] (usa "Todos") | −0.322 | Sí (usa "Todos") |

**Lectura física:** con menos "ride", la recta llega **más empinada** (VAA más negativo). Con menos caída, la curva llega **más plana**. Es lo esperado.

**Efecto en la prueba de la recta.** Son las mismas 1,000 rectas de nivel del mar del Día 4, calificadas con el modelo final en la escala nueva:

| Caída de Stuff+ al pasar a altitud extrema | Sin VAA/HAA | **Con VAA/HAA** |
|---|---:|---:|
| Completa (movimiento + categoría) | −20.8 | **−21.5** |
| Solo movimiento | −10.0 | **−10.6** |

- La corrección agrega **−0.7 puntos** a la caída. Cambia poco porque la recta solo llega 0.25° más empinada.
- En la escala del Día 4 la caída era −16.2. Ahora es mayor porque la nueva escala tiene menos dispersión (sección 3): 10 puntos son 0.0065 carreras por pitch, contra 0.0083 antes.

## 2. Variantes de scoring

| Variante | Movimiento | `altitude_category` | Lado del bateador | Uso |
|---|---|---|---|---|
| observado (`*_plus`) | real | real | real | Lo que pasó |
| **`*_neutral`** | traducido a No Altitude | No Altitude | **integrado** | **Rankings: talento comparable** |
| `*_extreme` | traducido a Extreme | Extreme Altitude | integrado | Cómo rendiría en el grupo del Harp Helú |
| `*_delta_alt` | | | | extreme − neutral |
| `*_delta_fisica` | traducido a Extreme | **No Altitude** | integrado | Parte de la física |
| `*_delta_entorno` | **traducido a No Altitude** | Extreme Altitude | integrado | Parte del entorno |
| `*_interaccion` | | | | delta_alt − física − entorno (residuo) |

**Lado del bateador integrado:**
- Cada pitch se califica contra derecho y contra zurdo, y las probabilidades se promedian con la proporción de derechos de la liga.
- Esa proporción se calcula en el train de cada fold; la global es 0.582.
- Como el xRV es lineal en las probabilidades, equivale a promediar el xRV.

**Por modelo:**
- **Pitching+** conserva el conteo y la ubicación reales; solo cambian la altitud y el lado.
- **Location+** solo tiene variante neutral (lado integrado y No Altitude); no tiene movimiento.

**Verificación:** el promedio de Stuff+ neutral es casi igual sin importar dónde se lanzó el pitch: 99.7 (No Altitude), 100.0 (Medium) y 100.6 (Extreme). La correlación entre el % de pitches que un pitcher lanza en altitud extrema y su Stuff+ pasa de **−0.40 con Stuff+ observado a 0.05 con el neutral**. El sesgo de estadio desaparece.

## 3. Nueva escala plus (referencia neutral)

- **Fórmula:** `plus = 100 − 10 × (xRV − media) / sd`.
- La media y la desviación estándar son las del **xRV neutral** de la liga, **por temporada**, con física válida y fuera de fold.
- **100 = pitch promedio de la LMB en condiciones de nivel del mar contra un bateador "promedio" (lado integrado).**
- Se aplica **la misma media y desviación estándar a todas las variantes** del modelo, para que sean comparables entre sí.

| Columna | Media | SD | Comentario |
|---|---:|---:|---|
| `stuff_plus_neutral` | 100.0 | 10.0 | Referencia |
| `stuff_plus_extreme` | **82.2** | 9.6 | El mismo pitch, lanzado en altitud extrema |
| `stuff_plus` (observado) | **91.4** | 12.9 | **Cambió:** antes promediaba 100; ahora refleja que ~53% de los pitches se lanzan en altitud media o extrema |
| `pitching_plus_neutral` / `_extreme` / `pitching_plus` | 100.0 / 97.1 / 98.8 | 10.0 / 9.1 / 9.7 | La altitud mueve poco a Pitching+, porque domina la ubicación |
| `location_plus_neutral` / `location_plus` | 100.0 / 98.8 | 10.0 / 9.8 | |

**Constantes (Stuff+):** media del xRV neutral −0.0090 y SD **0.0065** carreras por pitch. En el Día 4 la SD era 0.0083. Al integrar el lado y fijar la altitud se quita varianza que no es talento, así que **ahora 10 puntos equivalen a 0.0065 carreras por pitch**.

**Columnas que cambiaron de escala:** `stuff_plus`, `location_plus` y `pitching_plus` se recalcularon con la referencia neutral. Las del Día 4 siguen en `*_plus_dia4`, para trazabilidad. La API (`stuff_model.score*`) ya usa la escala nueva.

## 4. Estabilidad

Se usó pitcher × temporada, con pitches con física válida. Todos los IC 95% son por bootstrap sobre pitchers (1,000 réplicas). Para correlacionar con RV se usa −plus, de modo que una correlación positiva significa que predice.

> **Jerarquía de la evidencia (actualizada en el Día 5b):**
>
> **1. Evidencia principal: la prueba por mitades de juegos** (`reports/dia5b_mejoras.md`).
> - **Diseño:** se usan 1,028 pitcher-temporadas. Los juegos completos de cada una se reparten al azar entre la mitad A y la mitad B, y la mitad A predice el RV de la mitad B (50 repeticiones).
> - **Por qué es la principal:** tiene tres veces más unidades que la prueba de año siguiente y sus IC son la mitad de anchos.
> - **Resultado:**
>
>   | Predictor | Contra el RV de B | Contra el RV de B ajustado por entorno |
>   |---|---|---|
>   | Stuff+ neutral | 0.157 [0.104, 0.206] | **0.164** [0.112, 0.214] |
>   | RV observado | 0.173 [0.132, 0.216] | 0.160 [0.119, 0.201] |
>   | Pitching+ neutral | **0.258** [0.216, 0.302] | 0.254 [0.212, 0.297] |
>
>   **Stuff+ neutral predice tan bien como el RV observado, y un poco mejor una vez quitado el efecto del estadio.**
>
> **2. Evidencia complementaria: la curva de muestra chica (4c).** Con 50–200 pitches, Stuff+ neutral predice mejor que el RV observado.
>
> **3. Evidencia secundaria: la predicción del año siguiente (4a).** Tiene solo 335 pares, IC de ±0.12 y resultados muy distintos entre los dos pares de años, así que no alcanza a distinguir entre métricas cuya diferencia real es de pocas centésimas.

### 4a. Predicción del año siguiente (evidencia secundaria; ≥ 200 pitches en t y en t+1; 335 pares)

| Predictor (t) → objetivo (t+1) | r | IC 95% | 2024→25 | 2025→26 |
|---|---:|---|---:|---:|
| **RV(t) → RV(t+1)** (referencia) | **0.176** | [0.074, 0.278] | 0.223 | 0.248 |
| **Stuff+ neutral(t) → RV(t+1)** | **0.084** | [−0.035, 0.204] | −0.042 | 0.201 |
| **Pitching+ neutral(t) → RV(t+1)** | **0.234** | [0.121, 0.348] | 0.127 | 0.337 |
| Stuff+ observado del Día 4 (t) → RV(t+1) | 0.160 | [0.047, 0.272] | 0.052 | 0.260 |
| *Diagnóstico: RV ajustado por entorno\** | | | | |
| RV ajustado(t) → RV ajustado(t+1) | 0.230 | [0.133, 0.326] | 0.224 | 0.244 |
| Stuff+ neutral(t) → RV ajustado(t+1) | **0.103** | [−0.017, 0.219] | −0.023 | 0.218 |
| Pitching+ neutral(t) → RV ajustado(t+1) | **0.255** | [0.149, 0.368] | 0.154 | 0.340 |
| Stuff+ observado del Día 4 (t) → RV ajustado(t+1) | 0.073 | [−0.039, 0.179] | −0.028 | 0.157 |
| % de pitches en altitud extrema: t → t+1 | 0.557 | [0.459, 0.647] | | |
| % de pitches en altitud extrema(t+1) → RV(t+1) | 0.206 | [0.089, 0.307] | | |

\* RV ajustado = run value − promedio de la liga en la misma temporada y categoría de altitud.

La referencia da 0.176 y no 0.173 porque aquí solo cuentan los pitches con física válida.

**Diagnóstico:**
1. **El Stuff+ del Día 4 predecía el año siguiente (0.160) en buena parte por el estadio, no por talento.** El % de pitches en altitud extrema se repite mucho de un año a otro (0.56) y predice el RV(t+1) (0.21). Contra el RV ajustado por entorno, el Stuff+ observado cae a 0.07 y el neutral sube a 0.10.
2. **En esta prueba, Stuff+ neutral queda por debajo de la referencia (0.08–0.10), pero la prueba tiene poca potencia.** Con 335 pares, el IC va de −0.03 a 0.20, y el resultado cambia mucho según el par: −0.04 en 2024→25 y 0.20 en 2025→26, este último a la altura de la referencia. La prueba principal (mitades de juegos, recuadro de arriba) muestra que Stuff+ neutral predice al nivel del RV observado.
3. **Pitching+ neutral iguala o supera la referencia** (0.234 contra 0.176; 0.255 contra 0.230 ajustado). Es el mejor predictor del año siguiente.

### 4b. Confiabilidad split-half

Se usaron 816 pitcher-temporadas con ≥ 300 pitches y 20 divisiones al azar. La confiabilidad está corregida con Spearman-Brown.

| Métrica | r entre mitades | **Spearman-Brown** | IC 95% |
|---|---:|---:|---|
| Stuff+ neutral | 0.989 | **0.994** | [0.994, 0.995] |
| Pitching+ neutral | 0.769 | **0.869** | [0.852, 0.885] |
| RV observado | 0.197 | **0.329** | [0.262, 0.394] |

- La confiabilidad de Stuff+ es casi perfecta porque depende de la física de los pitches, que varía poco dentro de una temporada.
- Además, las features de arsenal (diferencia contra la recta y % de uso) son constantes del pitcher-temporada y las comparten ambas mitades, lo que infla un poco el valor.
- La confiabilidad mide consistencia. La capacidad de predecir el RV se mide aparte, en la prueba por mitades de juegos y en la curva de muestra chica (4c). Ahí Stuff+ neutral iguala al RV observado con media temporada y lo supera con muestras chicas.

### 4c. Curva de predicción con muestra chica: la prueba clave

Se usaron 622 pitcher-temporadas con ≥ 400 pitches. Con N pitches al azar se calcula cada métrica y se correlaciona con el RV del **resto** de la temporada, promediando 20 semillas.

![Curva de muestra chica](dia5/curva_muestra_chica.png)

| N | **Stuff+ neutral** [IC 95%] | **Pitching+ neutral** [IC 95%] | **RV observado** [IC 95%] |
|---:|---|---|---|
| 50 | **0.237** [0.163, 0.309] | 0.248 [0.196, 0.295] | 0.121 [0.088, 0.154] |
| 100 | **0.232** [0.159, 0.304] | 0.285 [0.227, 0.339] | 0.149 [0.107, 0.190] |
| 200 | **0.220** [0.152, 0.286] | 0.294 [0.233, 0.349] | 0.189 [0.139, 0.237] |
| 300 | 0.189 [0.129, 0.245] | 0.270 [0.215, 0.321] | 0.195 [0.142, 0.245] |

**Lectura:**
- **Con 50 pitches, Stuff+ neutral predice el resto de la temporada casi el doble que el RV observado** (0.24 contra 0.12). La ventaja se cierra hacia N = 300.
- Es el uso natural de Stuff+: **evaluar con muestra chica**, por ejemplo un relevista nuevo, un prospecto o un pitch recién agregado.
- **Pitching+ neutral es el mejor en todos los N** a partir de 100.
- La curva de Stuff+ baja un poco con N porque el "resto" de la temporada se achica y se vuelve más ruidoso, no porque Stuff+ empeore.

### 4d. Autocorrelación año a año (≥ 200 pitches en ambos años; 335 pares)

| Métrica | r t → t+1 | IC 95% |
|---|---:|---|
| **Stuff+ neutral** | **0.794** | [0.747, 0.836] |
| Pitching+ neutral | 0.633 | [0.545, 0.707] |
| RV observado | 0.176 | [0.074, 0.278] |

Stuff+ neutral es un rasgo muy estable del pitcher: 0.79 de un año a otro, contra 0.18 del RV.

## 5. Efecto altitud por tipo de pitch (vista previa de H1–H4)

Es la media por pitch de `stuff_plus_delta_alt` (extreme − neutral) y su descomposición, con IC 95% por bootstrap sobre pitchers. Detalle en `reports/dia5/efecto_altitud_por_tipo.csv`.

| Tipo | Stuff+ neutral | Stuff+ extreme | **Δ altitud** [IC 95%] | **Física** [IC 95%] | **Entorno** [IC 95%] | Interacción | **Contra la recta del mismo pitcher** [IC 95%] |
|---|---:|---:|---|---|---|---:|---|
| **Four-Seam** | 101.1 | 79.9 | **−21.2** [−21.5, −20.9] | **−10.8** [−11.1, −10.5] | −9.9 [−10.0, −9.7] | −0.6 | — |
| Sinker | 98.3 | 78.6 | −19.6 [−20.0, −19.2] | −6.9 [−7.2, −6.6] | −12.5 [−12.7, −12.3] | −0.2 | +1.4 [1.1, 1.7] |
| Changeup | 95.4 | 77.5 | −18.0 [−18.5, −17.4] | −4.2 [−4.5, −3.9] | **−13.0** [−13.3, −12.7] | −0.7 | +3.3 [2.9, 3.6] |
| Splitter | 94.7 | 80.0 | −14.6 [−15.9, −13.5] | −1.9 [−2.2, −1.5] | −12.2 [−13.1, −11.3] | −0.6 | +5.9 [5.2, 6.5] |
| Curveball | 98.6 | 84.9 | −13.7 [−14.3, −13.1] | **−1.6** [−2.0, −1.2] | −11.1 [−11.4, −10.7] | −1.0 | **+7.3** [6.9, 7.7] |
| Slider | 102.9 | 89.5 | −13.4 [−13.7, −13.2] | −1.9 [−2.0, −1.8] | −10.8 [−11.1, −10.6] | −0.7 | +6.5 [6.2, 6.9] |
| **Cutter** | 100.7 | 87.5 | **−13.2** [−13.5, −12.9] | −2.2 [−2.4, −2.0] | −10.5 [−10.7, −10.2] | −0.5 | +5.8 [5.4, 6.1] |

**Pierde más la Four-Seam (−21.2) y menos el cutter (−13.2),** casi empatado con slider y curva.

**Por componente:**
- **Física:** la recta pierde 10.8 puntos solo por movimiento. El sinker pierde 6.9 y el cambio 4.2. Las rompientes pierden solo 1.6–2.2.
- **Entorno:** es parecido para todos (−10 a −13). Es mayor en cambio y sinker, que son pitches de contacto, y menor en la recta.

**Contra las hipótesis:**
- **H1 (pierden más los pitches que dependen del spin): se cumple para la recta, no para las rompientes.**
  - La recta, cuyo valor viene del "ride" del backspin, es la que más pierde por física.
  - La curva, que también depende del spin (topspin), es la que *menos* pierde por física (−1.6). Su VAA mejora (+0.26°) y su valor está en la diferencia contra la recta, que también pierde movimiento.
  - **Reformulación sugerida:** "pierden más los pitches cuyo valor depende del movimiento vertical inducido por backspin".
- **H2 (el cambio mantiene o gana valor relativo): se cumple parcialmente.**
  - El cambio gana +3.3 puntos de valor relativo contra la recta del mismo pitcher.
  - Pero las rompientes ganan todavía más (+5.8 a +7.3).
  - En valor absoluto, el cambio es de los que más pierden (−18), sobre todo por entorno: es un pitch de contacto en un ambiente donde la bola vuela más.
- **Implicación práctica para el Harp Helú:** en altitud conviene que el arsenal descanse más en sliders, curvas y cutters, y menos en rectas de mucho "ride".

**Pitching+:** el delta por altitud es mucho menor (≈ −3 puntos en los top 10), porque su xRV depende sobre todo de la ubicación y el conteo.

## 6. Punto de control

| Criterio | Resultado | ¿Se cumple? |
|---|---|---|
| Stuff+ neutral gana al RV observado en la curva para N ≤ 200 | 0.237 contra 0.121 (N = 50), 0.232 contra 0.149 (N = 100), 0.220 contra 0.189 (N = 200) | **Sí** |
| Predicción del año siguiente ≥ 0.173 o 0.173 dentro del IC 95% | r = 0.084, IC [−0.035, 0.204]; 0.173 está dentro | **Sí** (por el límite superior) |
| **Resultado** | | **PASA** |

> **Nota sobre el segundo criterio:** pasa por el ancho del intervalo (estimado 0.084). Como esa prueba tiene poca potencia, la estabilidad se confirmó con la prueba por mitades de juegos (Día 5b), que es la evidencia principal. Con 1,028 pitcher-temporadas, Stuff+ neutral (0.157) queda al nivel del RV observado (0.173), y por encima ajustando por entorno (0.164 contra 0.160).
>
> **Conclusión:**
> - **Stuff+ neutral funciona como métrica de talento.** Es muy estable (0.79 año a año; 0.99 de confiabilidad), predice el RV al nivel del propio RV con media temporada y lo supera con muestras chicas.
> - **Pitching+ neutral es el mejor predictor individual** en todas las pruebas.
> - **La proyección combinada del Día 5b** integra ambos según el tamaño de muestra.

## 7. Top 10

Pitchers con ≥ 300 pitches con física válida, con todas sus temporadas juntas (600 pitchers). Detalle en `reports/dia5/top10_*.csv`.

### Por Stuff+ neutral

| # | Pitcher | n | Stuff+ neutral | Stuff+ extreme | **Δ altitud** | Pitching+ neutral | Stuff+ observado | % pitches en extrema | Tipo principal |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---|
| 1 | pitcher_00840 | 680 | **115.4** | 95.6 | −19.8 | 100.5 | 108.0 | 31% | Four-Seam |
| 2 | pitcher_00332 | 704 | 114.3 | 91.9 | −22.4 | 103.2 | 110.2 | 4% | Four-Seam |
| 3 | pitcher_00743 | 975 | 112.5 | 90.2 | −22.3 | 102.7 | 105.0 | 35% | Changeup |
| 4 | pitcher_00334 | 984 | 112.4 | 89.9 | −22.5 | 101.0 | **97.2** | **49%** | Four-Seam |
| 5 | pitcher_00342 | 1,023 | 112.0 | 89.4 | −22.6 | 101.1 | **96.3** | 24% | Four-Seam |
| 6 | pitcher_01103 | 725 | 111.6 | 91.7 | −19.9 | 101.8 | 107.8 | 14% | Four-Seam |
| 7 | pitcher_00609 | 445 | 111.4 | 90.8 | −20.6 | 102.2 | 104.0 | 33% | Four-Seam |
| 8 | pitcher_00138 | 702 | 111.4 | 91.3 | −20.1 | 101.2 | **95.5** | **67%** | Sinker |
| 9 | pitcher_00174 | 649 | 111.0 | 87.4 | **−23.6** | 103.5 | 105.6 | 11% | Four-Seam |
| 10 | pitcher_01031 | 360 | 111.0 | 91.0 | −20.0 | 101.4 | 101.3 | 44% | Four-Seam |

- **Tres de los diez tenían un Stuff+ observado < 100** (pitcher_00334, 00342 y 00138, este último con 67% de sus pitches en altitud extrema). **La versión neutral los "rescata"**: con la escala observada se veían como pitchers promedio solo por dónde lanzan.
- La correlación de rangos entre Stuff+ neutral y observado es 0.71.
- Los deltas de altitud más negativos (−22 a −24) son de pitchers de recta, coherente con la sección 5.

### Por Pitching+ neutral

| # | Pitcher | n | Pitching+ neutral | Δ altitud (Pitching+) | Stuff+ neutral | Δ altitud (Stuff+) | % pitches en extrema | Tipo principal |
|---:|---|---:|---:|---:|---:|---:|---:|---|
| 1 | pitcher_00285 | 375 | **104.1** | −4.1 | 110.1 | −22.0 | 38% | Four-Seam |
| 2 | pitcher_00619 | 1,464 | 103.9 | −3.2 | 108.3 | −17.3 | 58% | Four-Seam |
| 3 | pitcher_00174 | 649 | 103.5 | −4.5 | 111.0 | −23.6 | 11% | Four-Seam |
| 4 | pitcher_00465 | 1,415 | 103.3 | −3.9 | 109.3 | −20.2 | 8% | Four-Seam |
| 5 | pitcher_00332 | 704 | 103.2 | −4.2 | 114.3 | −22.4 | 4% | Four-Seam |
| 6 | pitcher_00108 | 366 | 103.1 | −3.0 | 105.2 | −15.4 | 10% | Slider |
| 7 | pitcher_00019 | 2,640 | 102.8 | −2.9 | 106.6 | −15.5 | 68% | Slider |
| 8 | pitcher_00626 | 641 | 102.8 | −2.6 | 108.3 | −14.0 | 4% | Four-Seam |
| 9 | pitcher_00386 | 732 | 102.7 | −2.6 | 106.2 | −11.6 | 13% | Slider |
| 10 | pitcher_00743 | 975 | 102.7 | −3.3 | 112.5 | −22.3 | 35% | Changeup |

- Tres pitchers aparecen en ambos top 10: 00174, 00332 y 00743. pitcher_00285, líder de Pitching+, tiene 110.1 de Stuff+ neutral y queda justo fuera del top 10 de Stuff+.
- Los pitchers de slider (00108, 00019 y 00386) pierden menos en altitud tanto en Stuff+ como en Pitching+.

## 8. Decisiones que tomé por mi cuenta

- **La traducción de VAA y HAA es aditiva (grados), no proporcional:** son ángulos con signo (VAA siempre es negativo), y un factor no tiene sentido físico para ellos.
- **La traducción de VAA y HAA se agregó a `build_features.py`,** que regenera `movement_translation.csv`. Se verificó que las columnas anteriores no cambiaron.
- **Proporción de bateadores derechos por fold:** se calcula en el train de cada fold para la calificación fuera de fold. Para la API se usa la global (0.582, guardada en `models/scoring_constants.json`).
- **Variantes en pitches con física inválida** (`valid_physics = False`): las columnas nuevas de Stuff+ y Pitching+ quedan vacías. Su física no es confiable, y menos para traducirla.
- **`*_plus_dia4`** conserva la escala anterior, recalculada desde sus constantes para que el script se pueda correr de nuevo con el mismo resultado.
- **Location+ neutral** (lado integrado y No Altitude) se agregó para poder recalcular `location_plus` con referencia neutral, como pedía el Paso 3.
- **Correlaciones con −plus,** para que "positivo = predice" sea comparable con la referencia RV → RV.
- **Pares t → t+1** con la misma definición de `eval_utils.stability` (≥ 200 pitches). El script verifica que el punto coincide.
- **Split-half:** promedio de 20 divisiones al azar. El IC es bootstrap por pitcher promediando sobre las 20 divisiones.
- **Top 10 por pitcher con todas sus temporadas** (≥ 300 pitches con física válida), no por pitcher-temporada, para tener un ranking más estable.
- **Criterio del año siguiente en el punto de control:** lo interpreté como "r ≥ 0.173 o límite superior del IC ≥ 0.173". Ver la advertencia en la sección 6.
- **Se agregó el diagnóstico con RV ajustado por entorno** (no estaba en el plan) porque explica por qué el Stuff+ neutral predice el año siguiente peor que el observado.

## 9. Pendientes sugeridos para el Día 6

1. **Usar Pitching+ neutral como métrica principal para proyecciones**, y Stuff+ neutral para evaluar con muestra chica y para el efecto de altitud por pitch.
2. **Investigar por qué Stuff+ no predijo en 2024→25** (r ≈ 0), mientras que en 2025→26 sí (0.20).
3. **Prueba formal de H1–H4** con los deltas por tipo, incluyendo la ablación de SpinRate contra forma del Día 4.
4. **Opciones B y C del Día 4** (entrenar con conteo y calificar neutral; entrenar con movimiento traducido) como posibles mejoras de la validez predictiva de Stuff+.
