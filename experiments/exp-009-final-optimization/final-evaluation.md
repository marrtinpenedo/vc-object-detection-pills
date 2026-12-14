# Selección de candidatos y evaluación final

## Elegir los candidatos usando validación

La [regla prefijada en C](README.md#fase-c--confirmación-emparejada) selecciona la receta YOLO a partir de contrastes emparejados. B y C se comparan con A. D, E y F deben superar A y sus controles directos B, C y D, respectivamente. Cada comparación exige una ganancia oficial media ≥1 pp, un cambio medio a siete clases ≥0 y una ganancia oficial en al menos dos de tres semillas. Entre las recetas elegibles se elige el mayor mAP oficial medio, con desempate por mAP medio a siete clases y luego por orden A–F. Si ninguna cumple, se conserva A.

Para cada detector se eligió el `best` de la semilla mediana por mAP oficial, con desempate del orden por mAP a siete clases y semilla. YOLO seleccionó **D** (100 épocas, freeze-80, afín + Mosaic), semilla **2027**, época **97**. Cascade conservó el **control de 100 épocas**, semilla **2027**, época **34**. [Comparación por semilla](results/analysis/seleccion/comparacion_por_semilla.csv) · [Registro congelado de selección](results/analysis/seleccion/seleccion-valid.json)

## Registrar la selección antes de abrir test

El registro fija recetas, semillas, checkpoints y sus SHA-256, recibos de entrenamiento, snapshot del evaluador, huellas del dataset y protocolo. La contabilidad de C ya estaba comprobada al generarlo. El estado `pendiente_sha256_fisico` se refiere a la comprobación de los archivos de pesos en CESGA. El lanzador verificó sus hashes, recetas, épocas y procedencia antes de inferir. El [informe final](final-results.md#procedencia-y-reproducción) enlaza el recibo SLURM y la auditoría de esa ejecución.

Se evaluó una vez cada checkpoint en las mismas 45 imágenes de test, con 47 anotaciones. COCO bbox mAP@0,50:0,95 usó score mínimo de exportación 0,001 y hasta 100 detecciones por imagen. El punto operativo siguió en score ≥0,25 e IoU ≥0,50. El evaluador recibió ocho categorías y calculó el mAP de test sobre las siete con anotaciones, con AP indefinido para Ibuphil 600 mg. [Protocolo COCO y benchmark](../baseline/README.md#g-métricas-y-protocolo-de-inferencia) · [Resultados finales](final-results.md)

## Preparación y comprobación de pesos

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

## Lanzamiento reservado para después de aprobar

Usar la raíz de trabajo histórica bajo `$STORE/pills-baseline`. El lanzador exige que los checkpoints resueltos coincidan con las rutas del registro. La asignación usa una A100 de 40 GB para ambos detectores, secuencialmente. El benchmark procesa las mismas 16 imágenes decodificadas en orden fijo, con batch 1, FP32, tamaño nominal 640, 20 calentamientos y 100 mediciones por detector.

```bash
(
  set -euo pipefail
  work=$(realpath -e "${STORE:?Define STORE}/pills-baseline")
  launcher="$HOME/pills-exp009-final"
  (cd "$launcher" && sha256sum -c archivos.sha256 && sha256sum -c pesos.sha256)
  cd "$HOME/pills-exp009-c/runtime"
  sbatch --export="ALL,PILLS_EVAL_LAUNCHER_DIR=$launcher" "$launcher/evaluate.sh" \
    --selection "$launcher/seleccion-valid.json" \
    --data "$work/data/pills-prepared" --split test --checkpoint best --check-slurm \
    --run yolo "$work/results/exp-009-c/jobs/train-d-s2027/attempt-01/training" \
    --run cascade "$work/results/exp-009-d/jobs/train-e100-f000-s2027/attempt-01/training" \
    --output "$work/results/exp-009-final-test" --benchmark --warmup 20 --iterations 100
)
```

## Recuperación, importación y análisis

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

### Importar el archivo de evaluación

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

### Recalcular desde las predicciones importadas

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
