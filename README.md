# PROYECTO FINAL MACHINE LEARNING
## Irene Iglesias Aramburu 
Se trata de un proyecto de Machine Learning que se ha aplicado a un dataset de rendimiento acádemico de estudiantes. El objetivo principal de este proyecto se trata de analizar que factores influyen en el éxito o abandono académico, y también en la nota media, se ha abordado el problema de 3 formas distintas: clasificación regresión y aprendizaje no supervisado. 

## Dataset 
El dataset contiene 4424 observaciones y 37 variables que recogen información demográfica, académica y socioeconómica de estudiantes universitarios. 

> rendimiento_estudiantes.csv - Dataset original

> rendimiento_estudiantes_limpio.csv - Dataset tras el preprocesado (permutado y con valores imputados)

## Estructura del proyecto 
- preprocesado_eda.ipynb: Exploración inicial y limpieza del dataset 
-clasificacion.ipynb: Modelos de clasificación
-regresion.ipynb: Modelos de regresión
-aprendizaje_no_supervisado.ipynb: PCA y Clustering 
-linearregression.py: Implementación propia de regresión lineal
-cross_validation.py: Implementación propia de validación cruzada 

## Contenido de los notebooks

### preprocesado_eda.ipynb 
Análisis exploratorio del dataset: distribución de variables, detección de valores atípicos, correlaciones y visualizaciones de variables. Incluye el preprocesado de variables faltantes y la permutación del dataset. 

### clasificacion.ipynb 
En este notebook se realiza la clasificación multiclase de la situación académica del estudiante (Graduado/Abandono/Matriculado). Se comparan tres modelos. 
-k-Nearest Neighbors 
-Regresión logística 
-Random Forest

### regresion.ipynb 
Predicción de la nota media del segundo semestre se comparan cuatro modelos: 
-Dummy Regressor (línea base)
-Regresión lineal (usando modelo propio)
-Regresión con regularización Ridge 
-Random Forest 

### aprendizaje_no_supervisado.ipynb 
Reducción de la dimensionalidad con PCA y clustering con K-Means (k=3), identificando tres perfiles de estudiante: estándar, mayor con convalidaciones, y estudiante en riesgo de abandono. 

## Ejecución: 
# Librerías necesarias 
-numpy
-pandas
-matplotlib
-seaborn
-scikit-learn
-scipy

# Orden de ejecución de los notebooks 
1. preprocesado_eda.ipynb: genera el csv rendimiento_estudiantes_limpio.ipynb 
2. clasificacion.ipynb 
3. regresion.ipynb 
4. aprendizaje_no_supervisado.ipynb

Los notebooks de clasificación, regresión y aprendizaje no supervisado, leen directamente del csv limpio, por lo que es importante ejecutar el preprocesado primero. 

## Conclusión
El rendimiento del primer trimestre es el predictor más importante en todos los modelos. Con solo variables del primer trimestre es posible identificar estudiantes en riesgo antes de que el abandono se produzca. 