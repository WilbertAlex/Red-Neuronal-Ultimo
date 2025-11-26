
# Aplicación de Clasificación de Imágenes
Este proyecto presenta un modelo de aprendizaje profundo para la clasificación de imágenes, diseñado para distinguir entre imágenes de flores y vehículos. El objetivo principal es construir y entrenar un clasificador preciso utilizando herramientas y técnicas modernas de aprendizaje automático.

# Resumen del Proyecto
El núcleo de este proyecto es una red neuronal convolucional (CNN) construida con la biblioteca Keras, una API de alto nivel para TensorFlow. Este modelo está entrenado para reconocer patrones visuales y características específicas de flores y vehículos, lo que le permite clasificar imágenes nuevas e inéditas en una de estas dos categorías.

# Conjunto de Datos y Preprocesamiento
El conjunto de datos de imágenes, que contiene una colección de diversas flores y vehículos, se obtuvo de Roboflow. Para garantizar la consistencia y preparar las imágenes para el modelo, se aplicó una técnica de redimensionamiento automático. Este paso estandariza las dimensiones de todas las imágenes, lo cual es un paso de preprocesamiento crucial para entrenar una CNN de forma eficaz.

# Entorno de Entrenamiento
Para aprovechar los potentes recursos computacionales, el entrenamiento y la experimentación del modelo se realizaron en plataformas en la nube. Específicamente, se utilizaron notebooks de Google Colab y Kaggle, lo que proporciona acceso a GPU gratuitas que aceleran significativamente el proceso de entrenamiento. 🚀

# Carpetas Incluidas
- Conjunto de Datos: Incluye todas las imágenes de los conjuntos de datos de flores y vehículos para el entrenamiento.
- Bibliotecas: Incluye todas las bibliotecas y definiciones necesarias para la aplicación UI Streamlit.
- Modelo: Incluye todos los modelos entrenados con Colab y Kaggle.
- Imágenes de Prueba: Incluye todas las imágenes para probar la clasificación.
- Resultado del Entrenamiento: Incluye imágenes del proceso de entrenamiento y validación.
- Imágenes de UI: Incluye todas las imágenes utilizadas para la aplicación UI Streamlit.

# Guía de Entrenamiento
Todos los pasos se muestran en Colab_training.py

## Ejecutar UI para la clasificación
- Ejecutar UI:
```bash
streamlit run Main.py
```
- Para detener la ejecución, use Ctrl + C