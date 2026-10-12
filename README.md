# Diablos Rojos: Stuff+ ajustado por altitud

Proyecto del equipo para el **Hackathon ISAC 2026 de Diablos Rojos del México**. Construimos un modelo **Stuff+**: una calificación de la calidad física de cada pitch, en escala 100 = promedio de la liga. Lo acompañan **Location+** y **Pitching+**. Los tres toman en cuenta el efecto de la altitud: el Estadio Alfredo Harp Helú está a 2,240 m.

> **Repo privado.** Solo los integrantes inscritos del equipo tienen acceso. **Nunca se hace público.**

## Datos (no están en el repo)

- Cada integrante descarga **`stuff_model_df.parquet`** de la plataforma de ISAC, o lo pide al equipo por un canal privado, y lo pone en la carpeta **`modelo/`**.
- Solo se necesita el **`.parquet`**. El `.pkl` y el `.rds` son el mismo dataset en otro formato y el pipeline no los usa. Además, el `.pkl` puede ejecutar código al cargarse.
- El diccionario de columnas (`modelo/stuff_plus_data_dictionary.csv`) sí está en el repo.
- **Los datos son confidenciales y solo pueden usarse para la competencia.** No se suben a GitHub ni a ningún otro servicio, y no se comparten fuera del equipo.
- Los `.parquet` de `data/processed/` y los modelos de `models/` no se suben: se regeneran con los scripts. Sí se suben las tablas agregadas pequeñas (`data/processed/*.csv`) y los reportes.

## Instalación

Requiere Python 3.14. Los comandos son para Windows (Git Bash o PowerShell).

```bash
git clone <URL-del-repo-privado> Diablos
cd Diablos
python -m venv .venv
.venv/Scripts/python -m pip install -r requirements.txt   # en macOS/Linux: .venv/bin/python
```

Después copia `stuff_model_df.parquet` a `modelo/`. Si falta, `clean_data.py` muestra: *"Falta el dataset: descarga stuff_model_df.parquet de ISAC y ponlo en modelo/"*.

## Regenerar todo (en este orden)

Todo se corre desde la carpeta del proyecto con el Python del `.venv`.

| # | Comando | Qué hace | Tiempo aprox.* |
|---|---|---|---|
| 1 | `python src/clean_data.py` | Limpieza, banderas de calidad y diccionario final (Día 1) | ~15 s |
| 2 | `python src/build_targets.py` | Run value por pitch, `outcome_class` y particiones (Día 2) | ~1.5 min |
| 3 | `python src/build_features.py` | Features, traducción de movimiento por altitud y baselines (Día 3) | ~30 s |
| 4 | `python src/train_models.py` | Entrena y evalúa Stuff+, Location+ y Pitching+ con CatBoost (Día 4) | ~1–1.5 h |
| 5 | `python src/score_variants.py` | Variantes neutral/extreme, escala con referencia neutral y pruebas de estabilidad (Día 5) | ~3 min |
| 6 | `python src/improve_projection.py` | Prueba por mitades de juegos, Stuff+ por tipo y proyección combinada (Día 5b) | ~1 min |

\* Medido en una laptop con 16 núcleos y 16 GB de RAM. `train_models.py` usa 4 hilos y tiene un tope de 4 GB de RAM para CatBoost. Guarda cada ajuste en `models/cache/`: si se interrumpe, al volver a correrlo continúa donde se quedó. Con `--force` reentrena todo desde cero.

En Windows conviene usar `PYTHONUTF8=1`, por ejemplo `PYTHONUTF8=1 .venv/Scripts/python src/train_models.py`, para que la consola acepte acentos y el signo "−".

**Reproducibilidad:**
- Las semillas son fijas (`SEED = 2026`).
- Los resultados de CatBoost pueden variar en los últimos decimales según el número de hilos.
- Los ajustes originales de Stuff+ y Location+ usaron 16 hilos; los de Pitching+, 4.

**Estado:** Días 1–5 completos. Para rankings usa `stuff_plus_neutral` y `pitching_plus_neutral` de `data/processed/preds_oof.parquet` (ver `reports/dia5_ajustes.md`).

## Estructura

```
Diablos/
├── README.md, requirements.txt, .gitignore
├── eda_stuff.py, script1.py        # análisis exploratorio y muestreo originales (no se modifican)
├── modelo/                         # dataset de ISAC (NO en el repo), excepto el diccionario de columnas
│   └── stuff_plus_data_dictionary.csv
├── src/
│   ├── clean_data.py               # Día 1
│   ├── build_targets.py            # Día 2
│   ├── build_features.py           # Día 3
│   ├── train_models.py             # Día 4
│   ├── score_variants.py           # Día 5: variantes neutral/extreme y estabilidad
│   ├── improve_projection.py       # Día 5b: proyección combinada (project())
│   ├── eval_utils.py               # métricas y particiones oficiales (protocolo de evaluación)
│   └── stuff_model.py              # API de scoring: score(), score_at_altitude()
├── data/processed/
│   ├── *.parquet                   # datos procesados (NO en el repo; se regeneran)
│   └── *.csv                       # tablas agregadas (sí en el repo)
├── models/                         # modelos CatBoost (NO en el repo; se regeneran)
└── reports/                        # reportes diarios, protocolo de evaluación y tablas de soporte
    ├── dia1_limpieza.md, dia2_targets.md, dia3_features.md, eval_protocol.md
    └── dia1–dia4 / evidencia / perfil / eda_*   # tablas y logs agregados
```

## Reglas de trabajo en equipo

1. **Cada persona trabaja en su propia rama** (por ejemplo, `tania/dia5-ablacion`) y abre un **pull request a `main`**.
2. **Nadie hace push directo a `main`.**
3. **Los scripts del pipeline** (`src/clean_data.py`, `build_targets.py`, `build_features.py`, `train_models.py`) **y `src/eval_utils.py`** solo se cambian por un pull request revisado por al menos otra persona. `eval_utils.py` define cómo se miden todos los modelos: si cambia, cambian todas las comparaciones.
4. **Nunca hacer commit de archivos de datos** (`.parquet`, `.pkl`, `.rds`) ni de tablas con filas por pitch. El `.gitignore` los bloquea; no lo saltes con `git add -f`. Antes de cada commit, revisa `git status`.
5. **El repo no se hace público nunca**, ni siquiera después de la competencia, salvo que ISAC y Diablos lo autoricen por escrito.

> **Nota:** en GitHub, la protección de la rama `main` (que impide técnicamente el push directo) en repos privados requiere un plan GitHub Pro o Team. Con el plan gratuito, la regla 2 depende del acuerdo del equipo.
