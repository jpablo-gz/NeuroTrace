# NeuroTrace

NeuroTrace es un proyecto en C++ para reconocer dígitos escritos a mano con una red neuronal creada desde cero. La meta es que el usuario dibuje un número del 0 al 9 y vea la predicción.

## Estado actual

El proyecto ya tiene una red neuronal densa básica:

- `Vector<T>` para guardar listas de números.
- `Matrix<T>` para guardar matrices y multiplicarlas por vectores.
- `DenseLayer` para calcular una capa con pesos, sesgos y funciones de activación.
- `NeuralNetwork` para conectar capas y propagar entradas por la red.
- Cachés de entrenamiento con las entradas, las preactivaciones y las salidas de cada capa.
- `softmax` para convertir logits en probabilidades y entropía cruzada estable para medir la pérdida.
- Retropropagación para calcular gradientes en todas las capas.
- Actualización de pesos y sesgos mediante descenso del gradiente.
- `ModelStorage` para guardar y reconstruir la arquitectura, los pesos y los sesgos desde un archivo binario.
- Un ejemplo en `main.cpp` que entrena la red con un solo dato.

El ciclo básico de entrenamiento es: propagación hacia delante, cálculo de la pérdida y del gradiente de salida, retropropagación y actualización de parámetros. La última capa del ejemplo usa activación `LINEAR` para producir logits.

El ejemplo actual sirve para practicar el ciclo con un dato. Todavía falta cargar un conjunto de imágenes de dígitos y entrenar con muchos ejemplos. El guardado y la carga están implementados en `ModelStorage`, pero aún no están conectados al flujo de `main.cpp`.

## Guardar y cargar modelos

Después del entrenamiento, guarda la red con `ModelStorage::save`. La carpeta `models` se crea automáticamente si no existe:

```cpp
#include "ModelStorage.hpp"

ModelStorage::save(network, "models/neurotrace_model.bin");
```

Para predecir en una ejecución posterior, carga la red guardada y úsala para obtener los logits y sus probabilidades:

```cpp
NeuralNetwork loaded_network =
    ModelStorage::load("models/neurotrace_model.bin");

Vector<double> logits = loaded_network.forward_propagation(input);
Vector<double> probabilities = softmax(logits);
```

El archivo binario guarda la arquitectura, las dimensiones, las funciones de activación, los pesos y los sesgos. Incluye una marca y una versión de formato para detectar archivos incompatibles o dañados. Las imágenes y etiquetas de entrenamiento no se guardan en este archivo.

## Próximos pasos

1. Conectar el guardado al final del entrenamiento y la carga al inicio de la predicción.
2. Preparar y cargar imágenes etiquetadas de MNIST. Cada imagen de 28 × 28 píxeles se convertirá en 784 valores de gris normalizados entre 0 y 1.
3. Entrenar con muchos ejemplos y medir la precisión con imágenes de prueba que no se usaron durante el entrenamiento.
4. Crear la interfaz para dibujar un dígito y mostrar las probabilidades para los diez números.
5. Comparar el tiempo de entrenamiento secuencial y con varios hilos, y documentar los resultados.

La versión final usará diez salidas, una por cada dígito del 0 al 9. El tamaño de la capa oculta se determinará durante las pruebas.

## Compilar

Se requiere CMake y SFML 3 Graphics. Desde la carpeta del proyecto:

```sh
cmake -S . -B build
cmake --build build
```
