# Como regenerar el documento tecnico

El documento se arma con las cifras de `stuff-plus/outputs/`; ningun numero esta escrito a mano.

1. Correr el pipeline completo (ver `stuff-plus/README.md`) y guardar su salida en un log, por ejemplo
   `python 01_eda_altitud.py > ../log.txt` y `python 02_features.py >> ../log.txt` (el log da el R2 del modelo
   de contacto, el % de rectas de referencia del mismo parque y la densidad del aire).
2. Extraer las cifras (con el entorno del pipeline):
   `python entregables/fuente/extraer_cifras.py stuff-plus log.txt cifras.json`
3. Armar el Word (Node con el paquete `docx` 9.x: `npm install docx@9`):
   `node entregables/fuente/doc_tecnico.js cifras.json stuff-plus/outputs/figs entregables/Documento_tecnico_StuffPlus_LMB.docx`

Los nombres del equipo ya vienen por defecto; la variable `EQUIPO` los reemplaza si hace falta.

La comparacion de rankings de `extraer_cifras.py` usa la version anterior publicada (commit 445012a, scores con
el modelo final dentro de muestra).
