# Día 2: target (run value por pitch) y baseline nulo

**Fecha:** 12 oct 2026

**Script:** `src/build_targets.py`. Se corre con `python src/build_targets.py` (usando `.venv`) y tarda ~80 s. La entrada es `data/processed/stuff_clean.parquet`, del Día 1.

**Salidas:**
- `data/processed/stuff_targets.parquet`: 631,147 × 26.
- `data/processed/run_values.csv`
- `data/processed/splits.parquet`
- `reports/dia2/`: con `linear_weights.csv`, `V_conteo.csv`, `baseline_nulo.csv`, `pa_ejemplos_raros.csv` y la salida de consola.
- `reports/dia2_log.json`: todos los números de este reporte.

**Convención:** `run_value > 0` es bueno para el bateador. Para Stuff+, el valor bueno para el pitcher es −run_value.

## 0. Protección de datos

Creé un `.gitignore` en la carpeta del proyecto con `modelo/`, `data/`, `data/**/*.csv`, `.venv/`, `*.parquet`, `*.pkl` y `*.rds`.

`git status` confirma lo siguiente:
- Ningún archivo de datos aparece como rastreado ni por agregar.
- `git check-ignore` confirma que el parquet, el pkl, el rds, el diccionario, `data/processed/*` y `muestra_stuff.parquet` quedan ignorados.
- El repo no rastrea ningún archivo de esta carpeta, y no se hizo ningún commit.

Solo aparecen como "por agregar" el código y `reports/`. **Ojo:** `reports/eda_*/eda_resultados.json` contiene 4,000 pitches individuales (la "nube" del EDA), así que conviene ignorarlo también. Ver la sección 9.

## 1. Flags recalculados desde PitchCall

Los cinco flags (`swing`, `whiff`, `called_strike`, `ball`, `hbp`) se calculan desde `PitchCall`. Quedan vacíos en las 729 filas con `PitchCall = Undefined`.

| Flag | Filas que difieren del original | Detalle |
|---|---:|---|
| `swing` vs `is_swing` | **1,134** | Todas son original = 1 y nuevo = 0: BallCalled 461, StrikeCalled 399, HitByPitch 229, BallinDirt 45 |
| `whiff` vs `is_whiff` | 0 | |
| `called_strike` vs `is_called_strike` | 0 | |

Las ~1,370 inconsistencias del Día 1 incluían 231 filas Undefined; aquí se excluyen. Las 1,134 restantes son exactamente los pitches con `hit_type` lleno fuera de juego. Eso confirma que `is_swing` original venía de la detección de contacto, no de `PitchCall`.

## 2. outcome_class

Distribución de `play_result` en las filas InPlay:

| play_result | Pitches |
|---|---:|
| Out | 66,556 |
| Single | 28,396 |
| Double | 7,763 |
| HomeRun | 4,593 |
| FieldersChoice | 3,630 |
| Sacrifice | 1,919 |
| Error | 1,738 |
| Triple | 699 |
| **NeutralPlay** | **7** |

| outcome_class | Pitches | % |
|---|---:|---:|
| ball | 235,920 | 37.4 |
| foul | 108,215 | 17.1 |
| called_strike | 97,229 | 15.4 |
| in_play_out (Out + FC + Sac + Error) | 73,843 | 11.7 |
| whiff | 71,501 | 11.3 |
| single | 28,396 | 4.5 |
| xbh (2B + 3B) | 8,462 | 1.3 |
| hr | 4,593 | 0.7 |
| hbp | 2,252 | 0.4 |
| vacío | 736 | 0.1 |

Los 736 vacíos son 729 pitches con `valid_outcome = False` y 7 InPlay con `NeutralPlay`.

**Combinaciones que no encajan y cómo se resolvieron:**
- **InPlay + NeutralPlay (7):** el resultado es desconocido. Quedan con `outcome_class` vacío y su PA no entra en V(conteo).
- **HitByPitch + KorBB = Walk (22):** se tratan como HBP, que es lo que dice `PitchCall`.
- **StrikeCalled + KorBB = Walk (1):** el Walk se ignora porque es incoherente con un strike.
- **3 FoulBallNotFieldable + Strikeout:** se aceptan como ponche (por ejemplo, un toque de foul con 2 strikes).
- **Terminales implícitos:** hay 5 bolas cuatro sin `Walk` y 6 terceros strikes sin `Strikeout`. Para el run value se tratan como BB y K, porque el conteo después (4-x o x-3) no existe. No cuentan como evento final en la validación de PAs del paso 3.

## 3. Reconstrucción de turnos al bate (PA)

**Llave:** `game_anon_id` + `Inning` + `Top/Bottom` + `pitcher_anon_id` + `batter_anon_id` + `Outs`.

- Dentro de cada PA se ordena por Balls+Strikes y luego por Strikes. Como desempate final, el pitch terminal va al último.
- 3,553 pitches no tienen llave por falta de `pitcher_anon_id` o `batter_anon_id`, así que no tienen `pa_id`.

| Validación | Resultado |
|---|---:|
| PAs reconstruidos | 165,510 |
| **Exactamente 1 evento final** | **98.36%** |
| Sin evento final | 1.63% (2,692) |
| Más de un evento | 0.012% (20) |
| PAs inválidos | **1.64%**, por debajo del umbral de 5%, así que se continuó |
| Terminal que no queda al último | 0.011% |
| PA que no empieza en 0-0 | 1.80% |
| PA con salto de conteo (falta algún pitch) | 0.89% |

Ejemplos en `reports/dia2/pa_ejemplos_raros.csv`.

**PAs sin evento final:**
- 424 son el último PA de su media entrada y suelen tener `OutsOnPlay = 1` en una bola. Por ejemplo, el PA 118: bola en 0-0 con `OutsOnPlay = 1`. Son entradas cerradas por un out en las bases (robo o pickoff), donde el turno queda inconcluso. Eso es correcto.
- El resto corresponde a pitches faltantes: el último pitch suele ser una bola o un strike intermedio. Puede deberse a pitches eliminados en el Día 1 o sin llave, o a cambios de pitcher a mitad del turno, que parten un PA en dos llaves distintas.
- Solo 12 incluyen un pitch Undefined.

**PAs con más de un evento:** son colisiones de llave. El mismo bateador vuelve a batear contra el mismo pitcher con los mismos outs en una entrada larga. Por ejemplo, el PA 15328 tiene un Walk y luego un Double con 2 outs. En el PA 48662 hay HR y luego Out, también con 2 outs.

Los PAs inválidos no entran en el cálculo de V(conteo). Sus pitches sí reciben `run_value`, porque este solo depende del conteo y del resultado del pitch.

## 4. Pesos de cada evento (linear weights)

### Completitud de los juegos

| Métrica | Valor |
|---|---|
| Juegos | 2,117 |
| Pitches por juego | mediana 298 (p25 271, p75 325) |
| Juegos con < 150 pitches | 11 |
| Juegos con < 9 entradas | 170 (posibles juegos acortados o de 7 entradas) |
| Juegos con extra innings | 149 |
| Medias entradas con exactamente 3 outs (`OutsOnPlay` ya incluye los K) | **86.1%** |
| Medias entradas con 2 outs | 12.9% (sobre todo bajas de la 9ª no jugadas o walk-offs) |
| Carreras por juego | 11.2 |

Los juegos están razonablemente completos, así que **el método es la regresión, no el fallback MLB**.

### Método

- OLS **sin intercepto** de las carreras de cada media entrada (suma de `RunsScored`) sobre el conteo de eventos 1B, 2B, 3B, HR, BB, HBP y OUT, donde OUT = K + out en juego, incluyendo FC, Sac y Error.
- Se usan 31,693 medias entradas completas (3 outs, sin pitches Undefined ni InPlay desconocidos).
- R² = 0.765.
- Después se re-centran restando 0.161, para que el promedio por PA (ponderado por la frecuencia de cada evento) sea 0.

| Evento | Peso crudo (EE) | **Peso re-centrado (liga)** | Frecuencia por PA | MLB estándar (referencia) |
|---|---:|---:|---:|---:|
| 1B | 0.546 (0.004) | **0.385** | 17.3% | 0.46 |
| 2B | 0.833 (0.007) | **0.672** | 4.7% | 0.77 |
| 3B | 1.119 (0.024) | **0.958** | 0.4% | 1.05 |
| HR | 1.427 (0.009) | **1.266** | 2.8% | 1.40 |
| BB | 0.402 (0.005) | **0.241** | 9.6% | 0.31 |
| HBP | 0.451 (0.014) | **0.290** | 1.4% | 0.33 |
| OUT (incluye K) | −0.098 (0.002) | **−0.259** | 63.8% | −0.26 / −0.27 |

**Solo informativo, por altitud.** Son regresiones separadas, re-centradas con el mismo desplazamiento de la liga. El target usa los pesos de toda la liga.

| Evento | No Altitude | Medium | Extreme |
|---|---:|---:|---:|
| 1B | 0.337 | 0.402 | 0.427 |
| 2B | 0.618 | 0.682 | 0.714 |
| 3B | 0.839 | 0.993 | 0.994 |
| HR | 1.268 | 1.275 | 1.238 |
| BB | 0.186 | 0.255 | 0.308 |
| HBP | 0.257 | 0.355 | 0.291 |
| OUT | −0.244 | −0.269 | −0.273 |
| Medias entradas | 15,396 | 7,596 | 8,701 |

En altitud, cada embasado vale más: un sencillo vale 0.43 contra 0.34 a nivel del mar. Es lo esperado en un entorno de más carreras. El HR vale casi lo mismo en las tres categorías.

## 5. V(conteo) y run value por pitch

V(c) es el valor promedio (con pesos re-centrados) del evento final de los PAs válidos que pasaron por el conteo c.

| Conteo | V(c) | PAs que pasan |
|---|---:|---:|
| 0-0 | −0.000 | 159,941 |
| 0-1 | −0.038 | 76,419 |
| **0-2** | **−0.092** (mínimo) | 30,633 |
| 1-0 | 0.032 | 66,398 |
| 1-1 | −0.012 | 62,744 |
| 1-2 | −0.074 | 43,919 |
| 2-0 | 0.079 | 23,597 |
| 2-1 | 0.028 | 34,262 |
| 2-2 | −0.041 | 36,977 |
| **3-0** | **0.157** (máximo) | 8,114 |
| 3-1 | 0.108 | 15,423 |
| 3-2 | 0.037 | 22,905 |

**Cálculo del run value del pitch:** `run_value = V(conteo después) − V(conteo antes)`. Si el pitch cierra el PA, se usa el peso del evento en lugar de V(conteo después).

**Checks:**
- Promedio de `run_value` por pitch: **0.00006**, con SD 0.195. ✔
- V(3-0) es el máximo y V(0-2) el mínimo. ✔
- Los fouls con 2 strikes tienen run value exactamente 0. ✔
- Correlación entre la suma de `run_value` y las carreras reales por equipo-juego (4,234 equipo-juego): **Pearson 0.848**, Spearman 0.833. ✔
  - La pendiente es 1.20: cada unidad de run value equivale a ~1.2 carreras reales.
  - Los pesos quedan algo comprimidos porque ignoran a los corredores, los robos y los errores sin out.
- E[`run_value` | conteo] queda dentro de ±0.003 en los 12 conteos. Esto es una propiedad de la construcción, no un error: V(c) ya es el valor esperado del turno desde c.

## 6. Tablas para los modelos (`run_values.csv`)

`run_values.csv` tiene una fila por `outcome_class` × conteo (9 × 12 = 108) con el run value promedio y su n, para calcular xRV = Σ probabilidad × valor en los Días 4–5. Además tiene 9 filas con `count = "neutral"`, que son el promedio de cada clase ponderado por la frecuencia de cada conteo en la liga.

**Valores neutrales, los que usará Stuff+:**

| outcome_class | Run value neutral |
|---|---:|
| ball | +0.053 |
| called_strike | −0.094 |
| whiff | −0.094 |
| foul | −0.036 |
| hbp | +0.297 |
| in_play_out | −0.253 |
| single | +0.392 |
| xbh | +0.703 |
| hr | +1.273 |

`called_strike` y `whiff` valen lo mismo en cada conteo, porque ambos suman un strike o cierran con K. La diferencia entre ellos para Stuff+ vendrá de la probabilidad de cada uno, no de su valor.

## 7. Targets secundarios (en `stuff_targets.parquet`)

| Target | Definición | Resultado |
|---|---|---|
| `is_gb` | InPlay con `bb_type` = GroundBall. Vacío si es InPlay sin `bb_type` o si no es InPlay | 44.9% de 108,767 BIP (6,534 InPlay sin `bb_type`) |
| `hard_hit` | InPlay con `ExitSpeed` ≥ 95. Vacío si falta `ExitSpeed` o si no es InPlay | 24.4% de 107,554 BIP (7,747 InPlay sin EV) |
| `chase` (principal) | `swing` en pitches con `in_zone_rb` = 0 | **28.6%** de 336,190 pitches |
| `chase_orig_zone` | `swing` en pitches con `in_strike_zone` = 0 | 34.1% de 408,851 pitches |

Con la zona estrecha original, el chase sale inflado por 5.5 puntos, porque cuenta como "fuera" pitches que sí son strike. El swing en zona con `in_zone_rb` es 67.6%.

**Llaves incluidas:** `PitchUID`, `pa_id`, `game_anon_id`, `pitcher_anon_id`, `year`, `altitude_category`, `count` y `AutoPitchType`.

**Otras columnas:** `outcome_class`, `pa_event`, `is_terminal`, `pitch_in_pa`, `pa_valid`, `count_after`, `run_value`, los 5 flags, `is_gb`, `hard_hit`, `chase`, `chase_orig_zone`, `valid_outcome` y `valid_physics`.

## 8. Baseline nulo

`xRV_null` es la media de `run_value` por conteo, calculada solo con entrenamiento.

**Particiones** en `data/processed/splits.parquet` (`PitchUID`, `season_split`, `pitcher_fold`):
- **Temporada:** train 2024–25 (498,046 pitches) y test 2026 (133,101).
- **Pitcher:** GroupKFold de 5 particiones por `pitcher_anon_id`, con el algoritmo de sklearn reimplementado (grupos de mayor a menor, cada uno a la partición más ligera). Es determinista: 125,720 pitches y ~209 pitchers por partición.
- Los 2,546 pitches sin `pitcher_anon_id` tienen `pitcher_fold` vacío.

| Split | RMSE pitch | RMSE pitch (media global) | Grupos pitcher × tipo (n ≥ 50) | **RMSE pitcher × tipo** | (media global) | Piso de ruido |
|---|---:|---:|---:|---:|---:|---:|
| Temporada (test 2026) | **0.1933** | 0.1933 | 885 | **0.02118** | 0.02116 | 0.02022 |
| Pitcher GroupKFold (5 partes, fuera de partición) | **0.1946** | 0.1946 | 2,553 | **0.01898** | 0.01895 | 0.01716 |
| Particiones 0–4 | 0.1928–0.1965 | | 502–522 | 0.0172–0.0204 | | 0.0164–0.0175 |

**Lectura:**
1. **El baseline por conteo es, en la práctica, xRV = 0.** Como E[`run_value` | conteo] ≈ 0 por construcción, empata con la media global. El RMSE por pitch (~0.194) es simplemente la SD del target. Ningún modelo bajará mucho de ahí a nivel pitch, porque el resultado de un pitch es muy ruidoso.
2. **La métrica que importa es la de pitcher × tipo.** El piso de ruido es el RMSE que tendría incluso un modelo perfecto, solo por muestreo (√media(var/n)), y está muy cerca del baseline: 0.0172 contra 0.0190 en GroupKFold. La señal real entre pitcher-pitches es de apenas √(0.0190² − 0.0172²) ≈ **0.008 carreras por pitch** en GroupKFold y ≈ 0.006 por temporada. El modelo del Día 4–5 tiene que capturar parte de esa diferencia, y su techo es bajar de 0.0190 hacia 0.0172.
3. Recomiendo reportar también métricas de estabilidad (correlación año a año de Stuff+, o primera mitad vs segunda mitad), porque el RMSE contra el run value observado va a mejorar poco aunque el modelo sea bueno.

## 9. Decisiones que tomé por mi cuenta

- **Orden dentro del PA:** con el mismo conteo (fouls con 2 strikes), el pitch terminal va al final. Sin eso, el terminal podría quedar antes de un foul.
- **Flags con PitchCall Undefined:** los 5 flags quedan vacíos, en lugar de 0, para no contar esas filas como "no swing".
- **KorBB incoherente con PitchCall:** HBP + Walk se trata como HBP; StrikeCalled + Walk se ignora. Manda `PitchCall`, como pidió el Paso 1.
- **Terminales implícitos:** bola cuatro sin Walk (5) y strike tres sin K (6) se tratan como BB y K en el run value, porque el conteo después no existe. No cuentan como evento final en la validación de PAs.
- **InPlay + NeutralPlay (7):** `outcome_class` y `run_value` quedan vacíos, porque se desconoce el resultado.
- **Regresión sin intercepto y solo con medias entradas completas:** sin intercepto, toda carrera se atribuye a eventos, como en linear weights clásico. Las medias entradas incompletas (walk-offs, datos truncados) sesgarían los pesos.
- **OUT combina ponches y outs en juego:** el Paso 4 pide "outs" como un solo evento, así que K y out en juego valen igual, −0.259. El fallback MLB también los trata casi igual (−0.27 y −0.26).
- **Los PAs sin `pitcher_anon_id` o `batter_anon_id`** no tienen `pa_id`, pero sus pitches sí reciben `run_value` y entran en la regresión, porque la media entrada no necesita esas llaves.
- **Pitches sin `pitcher_anon_id` (2,546):** quedan fuera de GroupKFold (`pitcher_fold` vacío), porque no se pueden agrupar. Sí están en el split de temporada.
- **`is_gb` y `hard_hit` vacíos fuera de InPlay:** así el denominador por defecto son las bolas en juego. Si un modelo por pitch los necesita, basta con `fillna(0)`.
- **Run value sobre todos los datos:** el target se definió con todas las temporadas (pesos y V), porque es la definición del target. Solo el baseline se ajusta únicamente con entrenamiento, como pide el Paso 8.
- **Pendiente para ti:** agregar `reports/**/eda_resultados.json` al `.gitignore`, porque trae 4,000 pitches individuales. No lo hice porque no estaba en la lista del Paso 0.
