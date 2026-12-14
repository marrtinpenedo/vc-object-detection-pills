# Hallazgos de los baselines en validación

## Resultados en validación

### Comparación global

En las 90 imágenes y 98 instancias de `valid`, Cascade R-CNN obtiene mayor AP y recall. YOLOv10-S procesa 2,7 veces más imágenes por segundo.

| Métrica de la evaluación independiente en `valid` | YOLOv10-S | Cascade R-CNN |
| --- | ---: | ---: |
| mAP@0,50:0,95 | 0,70209365 | 0,80206393 |
| AP50 / AP75 | 0,83319268 / 0,82607634 | 0,88029961 / 0,88029961 |
| Precisión / recall micro | 81,9 % / 69,4 % | 90,3 % / 94,9 % |
| TP / FP / FN | 68 / 15 / 30 | 93 / 10 / 5 |
| Latencia media / p95 | 10,83 / 10,86 ms | 29,39 / 29,76 ms |
| FPS | 92,32 | 34,02 |

La evaluación independiente del checkpoint `best` corresponde al trabajo `11945016` con [`slurm/evaluate.sh`](../../slurm/evaluate.sh), estado `COMPLETED` y código `0:0`. Las tres métricas de AP coincidieron con el trabajo `11944826` a ocho decimales, y también coincidieron los SHA-256 de cada checkpoint, del manifiesto de datos y del COCO de validación. Precisión, recall y recuentos corresponden a score ≥ 0,25 e IoU ≥ 0,50. La latencia se midió en la misma A100 siguiendo el protocolo común. [Métricas YOLO](results/yolo/evaluation/metrics.json) · [Métricas Cascade](results/cascade/evaluation/metrics.json) · [Protocolo](README.md#g-métricas-y-protocolo-de-inferencia)

El 0,8021 de Cascade corresponde a esta ejecución histórica. EXP-002 entrenó su propio control, que obtuvo 0,7887 y sirve de referencia para medir el efecto de la fotometría. [Comparación de procedencia y AP por clase](../exp-002-photometric/findings.md#comparabilidad-con-el-baseline-histórico-de-cascade)

### Comparación por clase

| Clase | Instancias en `valid` | AP YOLO / Cascade | TP YOLO / Cascade |
| --- | ---: | ---: | ---: |
| Cipro 500 | 26 | 0,590 / 0,888 | 14 / 23 |
| Ibuphil 600 mg | 1 | 0,800 / 0,180 | 0 / 0 |
| Ibuphil Cold 400-60 | 10 | 0,733 / 0,911 | 8 / 10 |
| Xyzall 5mg | 10 | 0,397 / 0,816 | 5 / 10 |
| blue | 11 | 0,807 / 0,945 | 8 / 11 |
| pink | 15 | 0,933 / 0,931 | 15 / 15 |
| red | 15 | 0,618 / 0,903 | 10 / 15 |
| white | 10 | 0,739 / 0,843 | 8 / 9 |

A IoU 0,50, el recall máximo de las detecciones exportadas de YOLO es aproximadamente 77 % en `Cipro 500` y 70 % en `Xyzall 5mg`, frente a 96 % y 100 % en Cascade. Las curvas PR usan la cuadrícula de recall de COCO. En `Ibuphil 600 mg`, el AP de YOLO depende de una única caja correcta con score ≈0,015. Como análisis de sensibilidad, el AP medio de las otras siete clases es 0,688 en YOLO y 0,891 en Cascade. [PR de YOLO](results/yolo/evaluation/pr_curves.json) · [PR de Cascade](results/cascade/evaluation/pr_curves.json)

### Clasificación, confianza y localización

El diagnóstico cruza las predicciones exportadas con las anotaciones COCO de `valid`. Para los recuentos a umbral fijo, el emparejamiento es por clase y en orden decreciente de score. Examinar también otras clases y scores permite identificar errores que pueden coexistir sobre la misma instancia. [Predicciones YOLO](results/yolo/evaluation/predictions.json) · [Predicciones Cascade](results/cascade/evaluation/predictions.json)

- **Clasificación.** En seis FN de `Cipro 500`, YOLO predice `Xyzall 5mg` con score ≥ 0,25 e IoU ≥ 0,50. En la imagen 57 asigna la clase equivocada con IoU 0,96 y Cascade acierta con IoU 0,97. Ambos predicen `Ibuphil Cold 400-60` con score ≥ 0,25 sobre el único `Ibuphil 600 mg`. [Imagen 57, YOLO](results/yolo/evaluation/examples/failure-57.jpg) · [Imagen 61, Cascade](results/cascade/evaluation/examples/failure-61.jpg)
- **Confianza y fondo.** En 20 de los 30 FN de YOLO hay una caja exportada de la clase correcta con IoU ≥ 0,50 y score < 0,25. Reducir el corte a 0,10 recupera seis TP y añade ocho FP. En la imagen 86, ambos aciertan `Xyzall 5mg` y predicen `white` sobre lunares del fondo, con tres FP en YOLO y cinco en Cascade. [Imagen 86, YOLO](results/yolo/evaluation/examples/failure-86.jpg) · [Imagen 86, Cascade](results/cascade/evaluation/examples/failure-86.jpg)
- **Localización y escala.** En los 67 objetos acertados por ambos, las medianas de IoU son 0,934 y 0,957 para YOLO y Cascade. En las ocho cajas con área inferior al 1 % de la imagen, YOLO omite seis y Cascade dos. El rango pequeño de COCO, con otro corte, contiene solo dos cajas. En la escena de tres pastillas de la imagen 19, YOLO omite las tres y Cascade detecta dos. [Acierto común, imagen 1](results/yolo/evaluation/examples/correct-1.jpg) · [Imagen 19, YOLO](results/yolo/evaluation/examples/failure-19.jpg) · [Imagen 19, Cascade](results/cascade/evaluation/examples/failure-19.jpg)

### Evolución del entrenamiento

| Detector | Trabajo (30 épocas) | Mejor mAP en el historial | Época (iteración) | Tiempo SLURM | Checkpoints `best` y `last` |
| --- | --- | ---: | --- | --- | --- |
| YOLOv10-S | `11930429` | 0,7030092778429936 | 23 | 5 min 30 s | `weights/best.pt`, `weights/last.pt` |
| Cascade R-CNN | `11931348` | 0,8020639283459134 | 25 (1975) | 12 min 7 s | `best/model_best.pth`, `model_final.pth` |

- **YOLO.** El AP de validación es cero en las épocas 2 y 3. La pérdida de clasificación de validación alcanza 50 317 300 en la época 2 y después se recupera. Entre la mejor época (23) y la 30, el mAP baja de 0,703 a 0,653, mientras `train/cls_loss` pasa de 0,324 a 0,198 y `val/cls_loss` de 1,857 a 2,020. El mejor mAP del historial y el de la evaluación independiente del `best` corresponden a mediciones distintas. [Historial YOLO](results/yolo/training/history.csv) · [Curvas YOLO](results/yolo/training/training.png)
- **Cascade.** El mAP termina en 0,798. La curva se aproxima a una meseta. La pérdida disponible es la de entrenamiento. [Historial Cascade](results/cascade/training/history.csv) · [Curvas Cascade](results/cascade/training/training.png)

### Verificaciones registradas

La inicialización se completó en `11930809` (Cascade) y `11930232` (YOLO). Cascade verificó pausa y reanudación en `11931119` y `11931120`. YOLO completó dos épocas en una sesión (`11930428`). Queda pendiente su prueba de pausa y reanudación. [Protocolo de verificación](README.md#protocolo-de-verificación)

### Limitaciones del dataset

- Solo 23 imágenes tienen varias cajas (19 en `train`, 3 en `valid` y 1 en `test`). El COCO declara nueve IDs y ocho tienen anotaciones. `Ibuphil 600 mg` tiene una sola anotación en validación y ninguna en `test`. Su AP en test es indefinido y el mAP de ese split promedia las siete clases con soporte. [Recuentos y mapeo](README.md#h-dataset-mapeo-e-integridad) · [EDA](../../notebooks/01_eda.ipynb)
- La mediana del área relativa de las cajas se sitúa entre 3 % y 3,5 % por partición. Hay 41 cajas con área inferior al 1 % de la imagen, dos de ellas en `test`. [EDA](../../notebooks/01_eda.ipynb)
- En la imagen 80, una anotación `Cipro 500` mide 1 px². Otras dos cajas, `Cipro 500` e `Ibuphil Cold 400-60`, se solapan con IoU 0,957. Son incidencias para revisar la etiqueta, la caja y su efecto sobre los FN. Se conservan en las métricas oficiales del baseline. [Imagen 80](results/cascade/evaluation/examples/failure-80.jpg)
- Según los nombres de archivo, las clases de color y las de medicamento quedan separadas por fecha en `train` y `valid`. El EDA detectó cero duplicados exactos por bytes o píxeles y seis pares candidatos a similitud perceptual por dHash, tres entre particiones. Los dos pares `train`–`valid` muestran fondos distintos en la inspección visual. [EDA](../../notebooks/01_eda.ipynb)
- Las medianas de luminancia media fueron 136,32, 128,27 y 128,80 en `train`, `valid` y `test`, respectivamente. Entre las 22 imágenes más oscuras de `valid`, YOLO omite 9 de 28 instancias. Entre las 22 más claras, omite 11 de 24. [EDA](../../notebooks/01_eda.ipynb)

## Hipótesis que motivaron las campañas

La divergencia tardía entre entrenamiento y validación de YOLO es compatible con sobreajuste. Una ejecución por modelo no basta para atribuir la inestabilidad inicial al LR ni para estimar la variabilidad. La separación por fechas sugiere un posible efecto de sesión o fondo que el diseño no aísla del tipo de clase.

- La inestabilidad inicial motivó los estudios de [LR](../exp-001-yolo-lr/findings.md) y [warm-up](../exp-006-yolo-warmup/findings.md).
- Las diferencias de iluminación motivaron la [fotometría](../exp-002-photometric/findings.md). La relación entre oscuridad y errores era débil, y se conservaron tono y saturación por su relevancia para las clases de color.
- La [comparación de duración y geometría](../../docs/campaigns/exp-003-005/findings.md) estudió cuánto cambia el rendimiento con más actualizaciones o con transformaciones de pose y escala. Los estudios de transferencia por etapas evaluaron la congelación del backbone en [YOLO](../exp-007-yolo-staged-transfer/findings.md) y [Cascade](../exp-008-cascade-freezing/findings.md).
- Resolución, lote, regularización y optimizador quedaron como hipótesis del baseline. Compararlos requeriría controlar el presupuesto de actualizaciones y separar sus efectos.

## Decisiones

- Mantener ambos baselines como referencia en `valid`, con las ocho clases activas y el evaluador COCO común. Acompañar el mAP oficial con la sensibilidad a la clase de soporte unitario, y el punto operativo ilustrativo de 0,25 con las curvas PR.
- Conservar las anotaciones originales en el baseline. Revisar las incidencias señaladas antes de interpretar los resultados de las cajas pequeñas.
- Usar `valid` para comparar recetas y seleccionar checkpoints. EXP-009 aplicó este criterio antes de la [evaluación reservada en test](../exp-009-final-optimization/final-results.md).
