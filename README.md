# FAA_P1: Práctica 1 de Fundamentos de Aprendizaje Automático

> Práctica de la asignatura **Fundamentos de Aprendizaje Automático** (UAM, curso 2026-27), hecha en pareja. Es un trabajo académico, no un proyecto de producción.

## Qué contiene
- Implementación propia de **Naive Bayes** (`MyScikitLearn/modelos/naive_bayes.py`) y **k-NN** (`MyScikitLearn/modelos/knn.py`), comparada con las versiones de scikit-learn.
- Utilidades de particionado, preprocesamiento y evaluación en `MyScikitLearn/`.
- Cuaderno de la práctica: `FAAP1_1461_10.ipynb` (y su versión en HTML).
- Datos: `wdbc.csv` (diagnóstico de tumores) y `fuga_telefonia.csv` (bajas de clientes), más una versión procesada.

## Resultados
Se comparan los modelos propios con scikit-learn mediante validación cruzada. En el cuaderno se explica el análisis, incluido el efecto de estandarizar los datos en la regresión logística.

## Cómo ejecutarlo
```
pip install -r requirements.txt
jupyter notebook FAAP1_1461_10.ipynb
```
