# Selección de candidatos y evaluación final

## Elegir los candidatos usando validación

La [regla prefijada en C](README.md#fase-c--confirmación-emparejada) selecciona la receta YOLO a partir de contrastes emparejados. B y C se comparan con A. D, E y F deben superar A y sus controles directos B, C y D, respectivamente. Cada comparación exige una ganancia oficial media ≥1 pp, un cambio medio a siete clases ≥0 y una ganancia oficial en al menos dos de tres semillas. Entre las recetas elegibles se elige el mayor mAP oficial medio, con desempate por mAP medio a siete clases y luego por orden A–F. Si ninguna cumple, se conserva A.

Para cada detector se eligió el `best` de la semilla mediana por mAP oficial, con desempate del orden por mAP a siete clases y semilla. YOLO seleccionó **D** (100 épocas, freeze-80, afín + Mosaic), semilla **2027**, época **97**. Cascade conservó el **control de 100 épocas**, semilla **2027**, época **34**. [Comparación por semilla](results/analysis/seleccion/comparacion_por_semilla.csv) · [Registro congelado de selección](results/analysis/seleccion/seleccion-valid.json)

## Registrar la selección antes de abrir test

El registro fija recetas, semillas, checkpoints y sus SHA-256, recibos de entrenamiento, snapshot del evaluador, huellas del dataset y protocolo. La contabilidad de C ya estaba comprobada al generarlo. El estado `pendiente_sha256_fisico` se refiere a la comprobación de los archivos de pesos en CESGA. El lanzador verificó sus hashes, recetas, épocas y procedencia antes de inferir. El [informe final](final-results.md#procedencia-y-reproducción) enlaza el recibo SLURM y la auditoría de esa ejecución.

Se evaluó una vez cada checkpoint en las mismas 45 imágenes de test, con 47 anotaciones. COCO bbox mAP@0,50:0,95 usó score mínimo de exportación 0,001 y hasta 100 detecciones por imagen. El punto operativo siguió en score ≥0,25 e IoU ≥0,50. El evaluador recibió ocho categorías y calculó el mAP de test sobre las siete con anotaciones, con AP indefinido para Ibuphil 600 mg. [Protocolo COCO y benchmark](../baseline/README.md#g-métricas-y-protocolo-de-inferencia) · [Resultados finales](final-results.md)

## Reproducción del despliegue histórico

### Preparación y comprobación de pesos

Este procedimiento corresponde al despliegue histórico. Requiere acceso autorizado a los checkpoints en las rutas y con los hashes fijados en la selección, y el snapshot de C en `$HOME/pills-exp009-c/runtime`. Para recalcular las métricas desde el archivo publicado use el [procedimiento en CPU](../../docs/reproducibility.md#2-replay-the-final-test-on-cpu).

Desde la raíz del repositorio local, con `CESGA_SSH` definido según la [guía de acceso](../../docs/cesga.md#acceso-y-almacenamiento):

```bash
(
  set -euo pipefail
  evidence=experiments/exp-009-final-optimization/results/evidence
  (cd "$evidence" && sha256sum -c SHA256SUMS)
  scp "$evidence/exp-009-final-test.tar.gz" "${CESGA_SSH:?Define CESGA_SSH}:"
  scp "$evidence/SHA256SUMS" "$CESGA_SSH:exp009-evidence.sha256"
)
```

En CESGA, verificar el paquete y preparar el lanzador en un directorio nuevo. `pesos.sha256` ya contiene las rutas y huellas fijadas:

```bash
(
  set -euo pipefail
  cd "$HOME"
  awk '$2 == "exp-009-final-test.tar.gz"' exp009-evidence.sha256 | sha256sum -c -
  mkdir "$HOME/pills-exp009-final"
  tar -xzf exp-009-final-test.tar.gz -C "$HOME/pills-exp009-final"
  cd "$HOME/pills-exp009-final"
  sha256sum -c archivos.sha256
  sha256sum -c pesos.sha256 | tee "$HOME/exp009-final-pesos-verificados.txt"
)
```

### Lanzamiento reservado para después de aprobar

Use la raíz de trabajo que corresponde a las rutas de `seleccion-valid.json`. En el despliegue original estaba bajo `$STORE/pills-baseline`. El lanzador exige que los checkpoints resueltos coincidan con las rutas del registro. La asignación usa una A100 de 40 GB para ambos detectores, secuencialmente. El benchmark procesa las mismas 16 imágenes decodificadas en orden fijo, con batch 1, FP32, tamaño nominal 640, 20 calentamientos y 100 mediciones por detector.

```bash
(
  set -euo pipefail
  work=$(realpath -e "${STORE:?Define STORE}/pills-baseline")
  launcher="$HOME/pills-exp009-final"
  (cd "$launcher" && sha256sum -c archivos.sha256 && sha256sum -c pesos.sha256)
  cd "${PILLS_HISTORICAL_RUNTIME:-$HOME/pills-exp009-c/runtime}"
  sbatch --export="ALL,PILLS_EVAL_LAUNCHER_DIR=$launcher" "$launcher/evaluate.sh" \
    --selection "$launcher/seleccion-valid.json" \
    --data "$work/data/pills-prepared" --split test --checkpoint best --check-slurm \
    --run yolo "$work/results/exp-009-c/jobs/train-d-s2027/attempt-01/training" \
    --run cascade "$work/results/exp-009-d/jobs/train-e100-f000-s2027/attempt-01/training" \
    --output "$work/results/exp-009-final-test" --benchmark --warmup 20 --iterations 100
)
```

### Recuperación, importación y análisis históricos

Una vez terminada la evaluación en CESGA, el exportador selectivo exige un recibo `COMPLETED|0:0`. Archiva métricas, predicciones, curvas PR y recibos con inventario SHA-256.

```bash
work=$(realpath -e "${STORE:?Define STORE}/pills-baseline")
python3 "$HOME/pills-exp009-final/final_export.py" "$work/results/exp-009-final-test" \
    "$HOME/exp009-final-test-results.tar.gz"
(cd "$HOME" && sha256sum exp009-final-test-results.tar.gz > exp009-final-test-results.tar.gz.sha256)
```

Para recuperar ese export, desde el repositorio local:

```bash
mkdir -p results
scp "${CESGA_SSH:?Define CESGA_SSH}:exp009-final-test-results.tar.gz" \
    "$CESGA_SSH:exp009-final-test-results.tar.gz.sha256" results/
(cd results && sha256sum -c exp009-final-test-results.tar.gz.sha256)
```

#### Importar el archivo de evaluación

Use el [entorno CPU de reproducción](../../docs/reproducibility.md#2-replay-the-final-test-on-cpu), destinos nuevos y la misma sesión de Bash para importar y analizar. Para el export selectivo, la contabilidad ya está incluida:

```bash
accounting=()
.venv/bin/python -m scripts.campaign_analysis.import_results \
    results/exp009-final-test-results.tar.gz results/exp009-final-test-import
```

Para la copia completa del directorio `exp-009-final-test/`, use en su lugar el importador de proyección. Conserva el hash del tar original y genera un inventario local. Añada el recibo independiente de la misma asignación:

```bash
accounting=(--slurm-accounting results/exp009-final-test-sacct.txt)
.venv/bin/python -m scripts.exp009_followup.final_import \
    results/exp009-final-test-results.tar.gz results/exp009-final-test-import
```

Obtenga el recibo con `sacct -X -n -P -j ID_DEL_TRABAJO_FINAL -o JobIDRaw,State,ExitCode`. Si falta, `accounting=(--allow-missing-accounting)` permite el recálculo y la auditoría deja constancia de que la contabilidad independiente no se verificó.

#### Recalcular desde las predicciones importadas

Con las [evidencias de C ya importadas](../../docs/campaigns/exp-009-c.md#importación-y-análisis-local) y la variable `accounting` de la sección anterior:

```bash
exp=experiments/exp-009-final-optimization
MPLBACKEND=Agg .venv/bin/python -m experiments.exp-009-final-optimization.final_analysis \
    results/exp009-final-test-import "$exp/results/analysis/seleccion/seleccion-valid.json" \
    "$exp/results/evidence/exp-009-final-test.tar.gz" results/exp009-c-import/snapshot.json \
    results/exp009-c-import/prepared-manifest.json "${PILLS_DATASET:-data/pills-sxdht}" \
    results/exp009-final-test-analysis "${accounting[@]}"
```

El analizador reconstruye el COCO de test, coteja selección, pesos y asignación y recalcula las métricas y curvas PR desde las predicciones. La [guía de evidencias](results/evidence/README.md) permite repetir el análisis histórico con los archivos versionados.

## Ejecución nueva desde otra cuenta

Prepare los entornos y el almacenamiento según la [guía de CESGA](../../docs/cesga.md#acceso-y-almacenamiento). Use la revisión fijada del dataset, su derivado preparado en `PILLS_WORK/data/pills-prepared` y los pesos de inicialización requeridos en `PILLS_WORK/checkpoints`. El lanzador comprueba las huellas de las entradas. El nuevo snapshot identifica el código desplegado y las mismas recetas experimentales.

### Crear y lanzar una cohorte

Desde el checkout local y el [entorno CPU](../../docs/reproducibility.md#2-replay-the-final-test-on-cpu), prepare un paquete nuevo. Verifique su suma al transferirlo y extráigalo en un directorio nuevo en CESGA.

```bash
.venv/bin/python -m scripts.exp009_followup.portable bundle results/exp009-new-runtime.tar.gz
(cd results && sha256sum exp009-new-runtime.tar.gz > exp009-new-runtime.tar.gz.sha256)
scp results/exp009-new-runtime.tar.gz{,.sha256} "${CESGA_SSH:?Define CESGA_SSH}:"
```

En CESGA, extraiga el paquete verificado y use el intérprete de control desde ese directorio. Conserve el ID impreso en `RUN_ID` para posteriores sesiones.

```bash
(
  set -euo pipefail
  cd "$HOME"
  sha256sum -c exp009-new-runtime.tar.gz.sha256
  mkdir pills-exp009-new
  tar -xzf exp009-new-runtime.tar.gz -C pills-exp009-new
)
cd "$HOME/pills-exp009-new"
```

```bash
source slurm/gpu-env.sh
control=$(python3 scripts/gpu_paths.py driver)
RUN_ID=$("$control" -m scripts.exp009_followup.portable init)
printf '%s\n' "$RUN_ID"

"$control" -m scripts.exp009_followup.portable launch A "$RUN_ID"
"$control" -m scripts.exp009_followup.portable launch 008 "$RUN_ID"
```

Lance B cuando termine A, C cuando terminen A y B y D cuando termine EXP-008. Use `status FASE "$RUN_ID"` antes de continuar. Cada fase comprueba los nombres, IDs, estados y códigos de salida SLURM de sus referencias. El flujo conserva las recetas y genera sus propios trabajos en `PILLS_WORK/results/exp009-new/RUN_ID/`. `launch FASE "$RUN_ID" --retry-failed` reintenta fallos confirmados. Para un envío sin ID confirmado, use `reconcile FASE "$RUN_ID" NODO --job-id ID` tras cotejar su nombre en SLURM. Si se confirma que el envío nunca ocurrió, use `--confirmed-not-submitted`.

```bash
"$control" -m scripts.exp009_followup.portable launch B "$RUN_ID"
"$control" -m scripts.exp009_followup.portable launch C "$RUN_ID"
"$control" -m scripts.exp009_followup.portable launch D "$RUN_ID"
```

### Cerrar la selección con datos de validación

Recupere los cinco archivos producidos por `collect` con sus recibos. Los checkpoints permanecen en la raíz de la cohorte en CESGA.

```bash
# En CESGA, una vez completadas las cinco fases
exports="$PILLS_WORK/results/exp009-new/$RUN_ID/exports"
mkdir -p "$exports"
for phase in A B C 008 D; do
  "$control" -m scripts.exp009_followup.portable collect "$phase" "$RUN_ID" "$exports/${phase,,}.tar.gz"
done
```

Transfiera los tar a un directorio local y use la misma revisión del checkout que preparó el paquete. Use destinos de importación nuevos con nombres `a`, `b`, `c`, `008` y `d`. En el ejemplo, `exports` apunta al directorio local que contiene los cinco tar.

```bash
for phase in a b c 008 d; do
  .venv/bin/python -m scripts.campaign_analysis.import_results \
    "$exports/$phase.tar.gz" "results/exp009-new-imports/$phase"
done
.venv/bin/python -m scripts.exp009_followup.portable select \
  results/exp009-new-imports "${PILLS_DATASET:-data/pills-sxdht}" results/exp009-new-selection
(cd results/exp009-new-selection && sha256sum selection.json > selection.sha256)
```

La selección comprueba los inventarios, el encadenamiento de fases, la equivalencia de recetas, las reevaluaciones COCO de validación y la contabilidad. Aplica la regla emparejada y la semilla mediana de la sección anterior. El registro contiene rutas relativas a la raíz configurada, las huellas de las 21 evaluaciones que intervienen en la selección y las de los pesos y recibos elegidos. Revise el registro y traslade el JSON y su suma al entorno donde están los entrenamientos.

### Evaluar en una asignación nueva

En el despliegue de la cohorte, con `PILLS_WORK` exportada, apunte `selection_dir` al directorio del registro revisado. El nombre `final-first` identifica una salida libre dentro de esa cohorte. El modo nuevo exige sus propios IDs de entrenamiento y evaluación en validación. La opción `--selection` corresponde al contrato histórico.

```bash
(cd "$selection_dir" && sha256sum -c selection.sha256)
sbatch --export=ALL --job-name=exp009-new-test slurm/evaluate.sh \
  --new-selection "$selection_dir/selection.json" --output final-first --split test --check-slurm
```

El lanzador comprueba la huella y la ruta de cada checkpoint, los trabajos registrados, la receta, la partición de test y el snapshot antes de evaluar. Lee las métricas de validación de la propia cohorte, coteja sus huellas y aplica de nuevo la regla de selección. Para cada detector, el intérprete configurado debe coincidir con las versiones numéricas registradas durante el entrenamiento y la validación del candidato. La comparación cubre la versión mayor y menor de Python, PyTorch, torchvision, NumPy, OpenCV, Pillow, pycocotools y su framework de detección. Ejecuta los dos detectores secuencialmente en la misma asignación. Guarda `selection.json`, `launch.json`, `eval.job` y `verified.ok` en la nueva salida. Para recuperar esa salida con su contabilidad, use `"$control" -m scripts.exp009_followup.final_export --new "$PILLS_WORK/results/exp009-new/$RUN_ID/final-first" "$exports/final-first.tar.gz"`. El recibo nuevo se identifica como `new-final-sacct.txt`. Tras recuperar el tar, el verificador local comprueba la selección y la contabilidad, vuelve a puntuar las cajas en CPU y guarda `evaluation.json` en un directorio nuevo. Las latencias se leen de la asignación GPU de esta cohorte. Defina `local_final_archive` con la ruta del tar recuperado.

```bash
.venv/bin/python -m scripts.campaign_analysis.import_results \
  "$local_final_archive" results/exp009-new-final
.venv/bin/python -m scripts.exp009_followup.portable verify-final \
  results/exp009-new-final results/exp009-new-imports/c/prepared-manifest.json \
  "${PILLS_DATASET:-data/pills-sxdht}" results/exp009-new-final-verified
```
