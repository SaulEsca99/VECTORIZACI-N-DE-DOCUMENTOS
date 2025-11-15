# 📊 PRÁCTICA 2: VECTORIZACIÓN DE DOCUMENTOS
## Tecnologías de Lenguaje Natural

**Autor:** Escamilla Lazcano Saúl
**Grupo:** 5BV1
**Carrera:** Ingeniería En Inteligencia Artificial

[![Python](https://img.shields.io/badge/Python-3.x-blue.svg)](https://www.python.org/)
[![spaCy](https://img.shields.io/badge/Librería-spaCy-blue.svg)](https://spacy.io/)
[![NLTK](https://img.shields.io/badge/Librería-NLTK-green.svg)](https://www.nltk.org/)
[![Matplotlib](https://img.shields.io/badge/Librería-WordCloud%20%7C%20Matplotlib-orange.svg)](https://matplotlib.org/)

## 🚀 Descripción General del Proyecto

Este proyecto es un **pipeline completo de Procesamiento de Lenguaje Natural (PLN)** desarrollado en un Jupyter Notebook. El objetivo es procesar un corpus de texto crudo sobre "Líneas de Carrera en Automovilismo" (*Racing Lines*) y transformarlo en representaciones numéricas (vectores) listas para el análisis o *Machine Learning*.

El proyecto demuestra dos competencias clave:
1.  **Normalización de Texto:** Se implementan y comparan 7 técnicas diferentes de limpieza y procesamiento de texto, justificando la elección de la más adecuada.
2.  **Vectorización de Documentos:** Se implementan 4 métodos fundamentales para convertir el texto normalizado en vectores numéricos, incluyendo **TF-IDF**.

---

## 📂 1. Corpus de Datos

El proyecto utiliza un corpus de **10 documentos** en inglés, cada uno con más de 15 tokens, todos centrados en el tema "Racing Lines".

## 🔡 2. Normalización de Texto (Incisos a-g)

El primer paso es la **normalización**, que es el proceso de limpiar y estandarizar el texto. Se implementaron 7 técnicas distintas para analizar sus diferencias:

| Inciso | Proceso | Descripción |
| :--- | :--- | :--- |
| **a** | **Preprocesamiento Base** | Minúsculas, eliminación de *stopwords*, puntuación y espacios. |
| **b** | **Lematización Simple** | Base (a) + Lematización (con `spaCy`). |
| **c** | **Stemming Simple** | Base (a) + *Stemming* (con `NLTK SnowballStemmer`). |
| **d** | Lematización + Stemming | Base (a) → Lema → Stem. |
| **e** | Stemming + Lematización | Base (a) → Stem → Lema. |
| **f** | POS-Tagging + Lematización | Base (a) + Etiquetado POS + Lema (con `spaCy`). |
| **g** | POS-Tagging + Stemming | Base (a) + Etiquetado POS + Stem (con `NLTK`). |

### 🔬 Justificación de la Normalización (Punto 2)

Después de analizar los resultados de las 7 técnicas, se seleccionó el **inciso (b) Lematización Simple** como el mejor método para este corpus.

**Justificación:**
* **Conserva el Significado:** A diferencia del *stemming* (que recorta palabras agresivamente, ej. `competitive` → `competit`), la lematización reduce las palabras a su forma base de diccionario (lema), preservando su significado semántico (ej. `finding` → `find`).
* **Evita la Redundancia:** Los procesos combinados ('d' y 'e') demostraron ser redundantes, ya que el *stemming* anula el beneficio de la lematización.
* **Contexto (spaCy):** El lematizador de `spaCy` es contextual (basado en POS), por lo que el inciso 'f' era innecesario.

El corpus normalizado con lematización (inciso 'b') se utiliza para todos los pasos siguientes.

---

## ☁️ 3. Nube de Palabras (Punto 3)

Para visualizar la temática principal del corpus normalizado, se generó una nube de palabras. Esta visualización confirma la efectividad de la limpieza, mostrando que los términos más frecuentes son semánticamente relevantes para el tema.

**Top 10 Términos del Corpus Lematizado:**
1.  `racing` (13)
2.  `line` (12)
3.  `car` (9)
4.  `track` (8)
5.  `race` (6)
6.  `lap` (5)
7.  `game` (4)
8.  `bezi` (4)
9.  `curve` (4)
10. `find` (3)


---

## 🔢 4. Vectorización de Documentos (Punto 4)

Este es el núcleo de la práctica: convertir los 10 documentos de texto en vectores numéricos usando un **vocabulario global de 144 términos**. Se implementaron 4 técnicas:

### a) One-Hot Encoding (Presencia de Término)
El método más simple. Crea un vector binario (de 0s y 1s) del tamaño del vocabulario.
* **1** = la palabra del vocabulario **está presente** en el documento.
* **0** = la palabra **no está presente**.
* *Desventaja:* Pierde toda la información de frecuencia (una palabra que aparece 10 veces vale lo mismo que una que aparece 1 vez).

### b) Conteo de Términos (Bolsa de Palabras / Bag of Words)
Una mejora sobre One-Hot. En lugar de 0s y 1s, el vector almacena el **conteo de frecuencia** de cada palabra del vocabulario en el documento.
* *Ejemplo:* Si `car` aparece 2 veces en `doc_02`, el valor en esa posición del vector será `2`.
* *Ventaja:* Captura la importancia local de un término.

### c) Probabilidad del Término (P(t))
Esta técnica crea un **único vector global** para todo el corpus, no un vector por documento. Representa la distribución de probabilidad de los términos.
* **Fórmula:** $ P(t) = \frac{\text{Frecuencia de } t \text{ en todo el corpus}}{\text{Total de términos en el corpus}} $
* *Uso:* Describe la composición del corpus en su conjunto, en lugar de diferenciar documentos.

### d) TF-IDF (Term Frequency–Inverse Document Frequency)
La técnica más robusta. Genera un vector de puntajes para cada documento, midiendo la **importancia real** de un término. Un término es importante si es frecuente en *un* documento (TF alto) pero raro en *todos los demás* (IDF alto).


* **TF (Frecuencia de Término):** Mide la importancia local. (Qué tan seguido aparece la palabra `X` en el documento `A`).
* **IDF (Frecuencia Inversa de Documento):** Mide la rareza global. (En cuántos documentos de todo el corpus aparece la palabra `X`).

**Ejemplo de Análisis:**
En el `doc_02`, el término `car` aparece 2 veces (TF alto). Sin embargo, `car` también aparece en 6 de los 10 documentos del corpus, dándole un IDF bajo. Por lo tanto, no aparece en el "Top 5" de TF-IDF para ese documento. En cambio, `optimal`, que solo aparece en 2 documentos, obtiene el puntaje más alto, identificándolo correctamente como el término más *característico* del `doc_02`.

---

## 🚀 Cómo Ejecutar

Este proyecto es un Jupyter Notebook (`.ipynb`) y requiere un entorno compatible.

### Requisitos
* Python 3.x
* Jupyter (Lab o Notebook)
* Las bibliotecas listadas en `requirements.txt`
* El modelo de lenguaje `en_core_web_sm` de `spaCy`.

### Pasos de Instalación

1.  **Clonar el repositorio:**
    ```bash
    git clone [URL-DE-TU-REPOSITORIO]
    cd [NOMBRE-DEL-REPOSITORIO]
    ```

2.  **Instalar dependencias:**
    (Se recomienda crear un entorno virtual: `python -m venv venv` y `source venv/bin/activate`)
    ```bash
    pip install -r requirements.txt
    ```

3.  **Descargar el modelo de `spaCy`:**
    ```bash
    python -m spacy download en_core_web_sm
    ```

4.  **Iniciar Jupyter Lab:**
    ```bash
    jupyter lab
    ```

5.  Abrir el archivo `.ipynb` y ejecutar las celdas.

---

## 📄 Contenido para `requirements.txt`
(Crea un archivo `requirements.txt` y pega esto)
```
spacy
nltk
pandas
matplotlib
wordcloud
```