# Sistema PLN de Opiniones Universitarias

Proyecto local para clasificar opiniones universitarias mediante un modelo mBERT multitarea. La aplicacion recibe una opinion escrita por el usuario y devuelve:

- el sentimiento de la opinion: `POSITIVO` o `NEGATIVO`;
- la categoria principal: `CURSO`, `DOCENCIA` o `UNIVERSIDAD`.

El sistema esta compuesto por una API desarrollada en Flask, una interfaz web en HTML, CSS y JavaScript, y un modelo entrenado guardado localmente.

## Estructura

```text
app.py
requirements.txt
frontend/
  index.html
  app.js
  styles.css
modelo_mbert_sentimiento_categoria/
  config.json
  label_maps.json
  model.safetensors
  tokenizer.json
scripts/
  create_edurabsa_multitask_csv.py
  train_evaluate_mbert_multitask.py
data/
  processed/
    edurabsa_sentimiento_categoria.csv
```

## Instalacion

Crear y activar un entorno virtual:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Instalar las dependencias:

```powershell
pip install -r requirements.txt
```

## Ejecucion

Iniciar la aplicacion:

```powershell
python app.py
```

Luego abrir en el navegador:

```text
http://127.0.0.1:5000
```

## Funcionamiento

La interfaz permite ingresar una opinion universitaria. Al presionar el boton de analisis, el texto se envia al endpoint `/predict`, donde se tokeniza y se procesa con el modelo mBERT entrenado.

La respuesta incluye:

- sentimiento predicho;
- confianza del sentimiento;
- categoria predicha;
- confianza de la categoria;
- probabilidades por clase.

## Dataset

El archivo usado para el entrenamiento fue generado a partir de EduRABSA mediante el script:

```text
scripts/create_edurabsa_multitask_csv.py
```

El dataset procesado contiene 5007 registros utiles:

- 3405 opiniones positivas;
- 1602 opiniones negativas;
- 2662 opiniones de docencia;
- 1919 opiniones de curso;
- 426 opiniones de universidad.

Los registros neutrales fueron excluidos porque el modelo trabaja con clasificacion binaria de sentimiento.

## Entrenamiento y evaluacion reproducible

El proyecto incluye una ruta reproducible para entrenar y evaluar el modelo mBERT multitarea desde el CSV procesado:

```powershell
python scripts/train_evaluate_mbert_multitask.py --save-model
```

El script realiza:

- carga del dataset `data/processed/edurabsa_sentimiento_categoria.csv`;
- division estratificada 80/20 usando una semilla fija;
- tokenizacion con `bert-base-multilingual-cased` y longitud maxima de 128 tokens;
- entrenamiento multitarea para sentimiento y categoria;
- evaluacion con accuracy, precision, recall, F1-score, reportes de clasificacion y matrices de confusion;
- guardado de metricas, predicciones, indices de particion y artefactos en `outputs/training/`.

Para evaluar el modelo local ya entrenado sin volver a entrenar:

```powershell
python scripts/train_evaluate_mbert_multitask.py --eval-only
```

Para reutilizar exactamente una particion generada previamente:

```powershell
python scripts/train_evaluate_mbert_multitask.py --eval-only --split-file outputs/training/eval_local_model/split.json
```

## Resultados

Evaluación sobre 1 002 opiniones de prueba (partición estratificada 80/20, semilla 42):

| Tarea | Accuracy | F1 macro |
| --- | --- | --- |
| Sentimiento (positivo / negativo) | 97.1 % | 96.7 % |
| Categoría (curso / docencia / universidad) | 98.2 % | 98.5 % |

Las métricas completas están en `outputs/training/evaluacion/metrics.json`.

## Pesos del modelo

El archivo `modelo_mbert_sentimiento_categoria/model.safetensors` (≈700 MB) no se incluye en el repositorio por el límite de tamaño de GitHub. Para generarlo, ejecuta:

```powershell
python scripts/train_evaluate_mbert_multitask.py --save-model
```

## Dataset

El modelo se entrenó con el corpus **EduRABSA** (licencia CC BY 4.0). El CSV procesado `data/processed/edurabsa_sentimiento_categoria.csv` se incluye; el dataset original se coloca en `data/EduRABSA_Dataset/` para regenerarlo con `scripts/create_edurabsa_multitask_csv.py`.

## Alcance

El modelo esta preparado para clasificar solo las etiquetas usadas durante el entrenamiento:

- sentimiento: positivo o negativo;
- categoria: curso, docencia o universidad.

La longitud maxima usada por el modelo es de 128 tokens. Si la opinion ingresada supera ese limite, la aplicacion informa que el texto fue truncado antes de realizar la prediccion.

Este proyecto esta orientado a una ejecucion local y academica.
