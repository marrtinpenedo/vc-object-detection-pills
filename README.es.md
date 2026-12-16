# Detección de pastillas

![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white) ![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white) ![YOLOv10](https://img.shields.io/badge/YOLOv10-E34F26?style=for-the-badge&logo=ultralytics&logoColor=white) ![Detectron2](https://img.shields.io/badge/Detectron2-1264A3?style=for-the-badge) ![OpenCV](https://img.shields.io/badge/OpenCV-5C3EE8?style=for-the-badge&logo=opencv&logoColor=white) ![CUDA](https://img.shields.io/badge/CUDA-76B900?style=for-the-badge&logo=nvidia&logoColor=white) ![Slurm](https://img.shields.io/badge/Slurm-0B6A89?style=for-the-badge)

Práctica de Visión por Computador del Grado en Inteligencia Artificial de la USC, curso 2026–2027. El equipo I estudia dos detectores preentrenados en MS COCO, Cascade R-CNN y YOLOv10-S, sobre `pills-sxdht`. El proyecto establece baselines y evalúa mejoras mediante precisión, recall, AP, latencia y análisis de errores.

**Autores:** Martín Rodríguez Penedo y Santiago Pereira Olmeda.  
**Equipo:** I.

## Documentación

- [Datos y análisis exploratorio](experiments/baseline/README.md#descarga-y-exploración-local) y [notebook del EDA](notebooks/01_eda.ipynb).
- [Metodología de los baselines](experiments/baseline/README.md) y [hallazgos en validación](experiments/baseline/findings.md).
- [Índice de experimentos](experiments/README.md) con estado y próximos pasos.
- [Resultados finales de EXP-009](experiments/exp-009-final-optimization/final-results.md) y [reproducción a partir de predicciones](experiments/exp-009-final-optimization/results/evidence/README.md).
- [Cierre de EXP-008](experiments/exp-008-cascade-freezing/findings.md). Ninguna variante de freezing mejoró a su control de Cascade en validación.
- [Guía de CESGA](docs/cesga.md) para preparar el entorno, enviar trabajos y recuperar artefactos. El [lanzador de evaluación](docs/cesga.md#evaluación-conjunta) admite uno o varios checkpoints en una misma GPU.

[English version](README.md)
