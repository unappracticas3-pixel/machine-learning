# Actividad 05 - Clustering jerárquico, PCA y NMF

Este proyecto presenta tres aplicaciones de Machine Learning utilizando datasets reales de scikit-learn. El objetivo principal es demostrar el uso práctico de técnicas de agrupación, reducción de dimensionalidad y factorización matricial para resolver problemas de análisis de texto, reconocimiento facial y recomendación de contenido.

## Descripción general

El proyecto incluye:

1. Clustering jerárquico sobre el dataset 20 Newsgroups.
2. Reconocimiento de rostros mediante PCA y Eigenfaces sobre el dataset Olivetti Faces.
3. Recomendación de artículos similares usando NMF y similitud de coseno.

## Estructura del proyecto

- actividad05.py: script principal con la implementación de los tres casos.
- requirements.txt: dependencias necesarias para ejecutar el proyecto.
- README.md: documentación general del proyecto.
- eigenfaces_sample.png: imagen generada como ejemplo visual del proceso PCA.
- informe_actividad05.html: informe en formato HTML con la explicación técnica del trabajo.

## Requisitos

Para ejecutar el proyecto se recomienda usar Python 3.10 o superior.

Instala las dependencias con:

```bash
pip install -r requirements.txt
```

## Ejecución

Desde la carpeta del proyecto, ejecuta:

```bash
python actividad05.py
```

Al ejecutar el script se generarán los resultados de los tres experimentos y se crearán los archivos correspondientes.

## Métodos incluidos

### 1. Clustering jerárquico
Se utiliza el dataset 20 Newsgroups para agrupar documentos textuales. El proceso incluye:
- Conversión de texto a vectores numéricos con TF-IDF.
- Reducción de dimensionalidad con TruncatedSVD.
- Evaluación de distintos criterios de linkage: ward, average y complete.

### 2. PCA para reconocimiento facial
Se utiliza el dataset Olivetti Faces para construir un sistema de reconocimiento facial sin redes neuronales. El proceso incluye:
- Reducción de dimensionalidad con PCA.
- Extracción de Eigenfaces.
- Clasificación con KNN.

### 3. NMF para recomendación de artículos
Se utiliza nuevamente el dataset 20 Newsgroups para recomendar artículos similares. El proceso incluye:
- Representación de documentos con TF-IDF.
- Factorización con NMF.
- Comparación mediante similitud de coseno.

## Resultados esperados

Al ejecutar el proyecto, se espera obtener:
- Comparación entre criterios de clustering jerárquico.
- Precisión del reconocimiento facial con PCA.
- Recomendación de artículos similares al documento seleccionado.

## Notas

Este proyecto fue desarrollado con fines académicos y de aprendizaje práctico en Machine Learning.

## Enlaces relevantes

- Informe: informe_actividad05.html
- Script principal: actividad05.py
