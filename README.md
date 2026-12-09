# Diablos Rojos: Stuff+ ajustado por altitud

Proyecto del equipo para el **Hackathon ISAC 2026 de Diablos Rojos del México**. Construimos un modelo **Stuff+**: una calificación de la calidad física de cada pitch, en escala 100 = promedio de la liga. Lo acompañan **Location+** y **Pitching+**. Los tres toman en cuenta el efecto de la altitud: el Estadio Alfredo Harp Helú está a 2,240 m.

Equipo: Evelyn Reséndiz, Nicolás Robles, María Fernanda Huerta y Tania Mendoza González.

> **Repo privado.** Solo los integrantes inscritos del equipo tienen acceso. **Nunca se hace público.**

## Estado

**Entregado el 22 de octubre de 2026.** La versión final del modelo está en **`stuff-plus/`** y el documento técnico en **`entregables/`**. La carpeta `src/` es el pipeline base de los Días 1 a 4; de ahí salen los pesos lineales de la LMB y el protocolo de evaluación que usa `stuff-plus/` (ver [Pipeline base](#pipeline-base-src-días-1-a-4)).

| Entregable del reto | Dónde está |
|---|---|
| 1. Stuff+, Location+ y Pitching+ por pitch, pitcher y arsenal; CDMX contra los demás parques | `stuff-plus/04_scores.py` → `stuff-plus/outputs/stuff_plus_pitchers.csv`, `stuff_plus_pitcher_tipo.csv`, `stuff_plus_arsenales.csv`, `delta_altitud_tipo.csv`, `delta_altitud_forma.csv`. La tabla por pitch no se sube (regla 6); se regenera con el pipeline. |
| 2. Perfil físico ideal para Diablos Rojos | `stuff-plus/07_perfil_ideal.py` → `stuff-plus/outputs/perfil_ideal.md` |
| 3. Recomendaciones operativas | Documento técnico, sección 6, y `stuff-plus/README.md` |
| 4. Dashboard simulador | `stuff-plus/05_dashboard.py` (Streamlit: simulador de pitch, tarjeta del pitcher y mapa de la liga) |
| 5. Documento técnico (9 páginas) | `entregables/Documento_tecnico_StuffPlus_LMB.docx`; se genera con `entregables/fuente/` |

El método, la validación y los resultados están en `stuff-plus/README.md` y en el documento técnico. Los cambios frente a la primera versión y la revisión del pipeline están en `stuff-plus/CAMBIOS.md` y `stuff-plus/VERIFICACION.md`.

## Datos (no están en el repo)

- Cada integrante descarga **`stuff_model_df.parquet`** de la plataforma de ISAC, o lo pide al equipo por un canal privado, y lo pone en la carpeta **`modelo/`**. `stuff-plus/config.py` lo busca primero junto a los scripts y después en `modelo/`.
- Solo se necesita el **`.parquet`**. El `.pkl` y el `.rds` son el mismo dataset en otro formato y el pipeline no los usa. Además, el `.pkl` puede ejecutar código al cargarse.
- El diccionario de columnas (`modelo/stuff_plus_data_dictionary.csv`) sí está en el repo.
- **Los datos son confidenciales y solo pueden usarse para la competencia.** No se suben a GitHub ni a ningún otro servicio, y no se comparten fuera del equipo.
- No se suben los modelos (`models/`, `stuff-plus/models/`), los `.parquet` procesados ni las tablas con filas por pitch: se regeneran con los scripts. Sí se suben las tablas agregadas pequeñas y los reportes.

## Reproducir los entregables

Requiere Python 3.14. Las versiones exactas con las que se verificó todo están en `stuff-plus/requirements.txt`.

```bash
git clone <URL-del-repo-privado> Diablos
cd Diablos
python -m venv .venv
.venv/Scripts/python -m pip install -r stuff-plus/requirements.txt   # en macOS/Linux: .venv/bin/python
```

Copia `stuff_model_df.parquet` a `modelo/` y corre los scripts desde `stuff-plus/`, en este orden:

| # | Comando | Qué hace | Tiempo aprox.* |
|---|---|---|---|
| 1 | `python 01_eda_altitud.py` | Evidencia del efecto altitud y factores de movimiento por tipo | ~10 s |
| 2 | `python 02_features.py` | Run value por pitch, modelo de contacto, arsenal, ubicación y secuencia | ~20 s |
| 3 | `python 03_modelos.py` | Entrena y valida las tres capas y los sub-modelos (pitcher, season y park holdout) | ~10–20 min |
| 4 | `python 04_scores.py` | Scores fuera de muestra por pitch, pitcher y arsenal; efecto altitud por tipo y forma | ~2 min |
| 5 | `python 06_evaluacion.py` | Protocolo de evaluación del equipo (`src/eval_utils.py`) y estabilidad año a año | ~10 s |
| 6 | `python 07_perfil_ideal.py` | Perfil físico ideal y sensibilidad por parque | ~15 s |
| 7 | `streamlit run 05_dashboard.py` | Abre el simulador | |

\* Medido en una laptop con 16 núcleos.

Todas las salidas quedan en `stuff-plus/outputs/`. Para regenerar el documento técnico con esas cifras, sigue `entregables/fuente/LEEME.md` (necesita Node con el paquete `docx` 9.x).

**Reproducibilidad:**
- Las semillas son fijas y los empates de la recta primaria se rompen con un orden fijo, así que el resultado no depende de la versión de pandas.
- Entrenar dos veces en la misma computadora da predicciones idénticas, también con distinto número de núcleos.
- En Windows conviene usar `PYTHONUTF8=1` para que la consola acepte acentos y el signo "−". Los modelos se guardan como texto porque LightGBM en Windows no puede escribir en rutas con acentos o ñ.
- La tarjeta del pitcher necesita internet para descargarse como PNG (html2canvas y fuentes de Google).

## Pipeline base (`src/`, Días 1 a 4)

Es la primera versión del pipeline, con CatBoost. La entrega final no la usa para calificar pitches, pero `stuff-plus/` toma de ella:

- Los **pesos lineales de la LMB** (`reports/dia2/linear_weights.csv`, Día 2), que están en `stuff-plus/config.py`.
- El **protocolo de evaluación** (`src/eval_utils.py`), que importa `stuff-plus/06_evaluacion.py`.
- El **conteo de parques por categoría de altitud** (`reports/dia1_limpieza.md`, sección 4b).

Se corre con `requirements.txt` (el de la raíz, que incluye CatBoost) desde la carpeta del proyecto:

| # | Comando | Qué hace | Tiempo aprox.* |
|---|---|---|---|
| 1 | `python src/clean_data.py` | Limpieza, banderas de calidad y diccionario final (Día 1) | ~15 s |
| 2 | `python src/build_targets.py` | Run value por pitch, `outcome_class` y particiones (Día 2) | ~1.5 min |
| 3 | `python src/build_features.py` | Features, traducción de movimiento por altitud y baselines (Día 3) | ~30 s |
| 4 | `python src/train_models.py` | Entrena y evalúa Stuff+, Location+ y Pitching+ con CatBoost (Día 4) | ~1–1.5 h |

\* Medido en una laptop con 16 núcleos y 16 GB de RAM. `train_models.py` usa 4 hilos, tiene un tope de 4 GB de RAM para CatBoost y guarda cada ajuste en `models/cache/` (con `--force` reentrena todo). Se detiene en un punto de control que compara el log loss de Stuff+ contra un baseline que sí ve el conteo; esa comparación no aplica a Stuff+ por diseño (ver `stuff-plus/CAMBIOS.md`).

## Estructura

```
Diablos/
├── README.md, requirements.txt, .gitignore
├── stuff-plus/                     # VERSIÓN FINAL
│   ├── config.py, utils.py         # rutas, pesos lineales de la LMB, features, parámetros de LightGBM
│   ├── 01_eda_altitud.py … 07_perfil_ideal.py
│   ├── 05_dashboard.py, tarjeta.py # simulador en Streamlit y tarjeta del pitcher
│   ├── README.md, CAMBIOS.md, VERIFICACION.md, requirements.txt
│   ├── outputs/                    # tablas agregadas, figuras y resúmenes (sí en el repo)
│   └── models/                     # modelos LightGBM (NO en el repo; se regeneran con 03)
├── entregables/
│   ├── Documento_tecnico_StuffPlus_LMB.docx
│   └── fuente/                     # scripts que arman el documento con las cifras de outputs/
├── modelo/                         # dataset de ISAC (NO en el repo), excepto el diccionario de columnas
│   └── stuff_plus_data_dictionary.csv
├── src/                            # pipeline base, Días 1 a 4
│   ├── clean_data.py, build_targets.py, build_features.py, train_models.py
│   ├── eval_utils.py               # métricas y particiones oficiales (protocolo de evaluación)
│   └── stuff_model.py              # API de scoring del pipeline base
├── data/processed/                 # *.parquet NO en el repo; *.csv agregados sí
├── reports/                        # reportes diarios, protocolo de evaluación y tablas de soporte
└── eda_stuff.py, script1.py        # análisis exploratorio y muestreo originales (no se modifican)
```

## Reglas de trabajo en equipo

1. **Cada persona trabaja en su propia rama** (por ejemplo, `tania/dia5-ablacion`) y abre un **pull request a `main`**.
2. **Nadie hace push directo a `main`.**
3. **Los scripts del pipeline** (`src/clean_data.py`, `build_targets.py`, `build_features.py`, `train_models.py`) **y `src/eval_utils.py`** solo se cambian por un pull request revisado por al menos otra persona. `eval_utils.py` define cómo se miden todos los modelos: si cambia, cambian todas las comparaciones.
4. **Nunca hacer commit de archivos de datos** (`.parquet`, `.pkl`, `.rds`) ni de tablas con filas por pitch. El `.gitignore` los bloquea; no lo saltes con `git add -f`. Antes de cada commit, revisa `git status`.
5. **El repo no se hace público nunca**, ni siquiera después de la competencia, salvo que ISAC y Diablos lo autoricen por escrito.
6. **Cualquier archivo de más de 5 MB se revisa antes de subirlo.** Antes de cada commit corre `git diff --cached --stat` y revisa los tamaños. Un archivo grande casi siempre es un dato: los CSV, `.gz` o `.parquet` con filas por pitch **nunca** se suben, aunque estén comprimidos o en `outputs/`. Si uno llega a `main`, hay que reescribir el historial y todos tienen que volver a clonar.

> **Nota:** en GitHub, la protección de la rama `main` (que impide técnicamente el push directo) en repos privados requiere un plan GitHub Pro o Team. Con el plan gratuito, la regla 2 depende del acuerdo del equipo.
