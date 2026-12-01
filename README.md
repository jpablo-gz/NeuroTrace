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
- Un ejemplo en `main.cpp` que entrena la red con un solo dato.

El ciclo básico de entrenamiento es: propagación hacia delante, cálculo de la pérdida y del gradiente de salida, retropropagación y actualización de parámetros. La última capa del ejemplo usa activación `LINEAR` para producir logits.

El ejemplo actual sirve para practicar el ciclo con un dato. Todavía falta cargar un conjunto de imágenes de dígitos, entrenar con muchos ejemplos y crear la interfaz para dibujar y probar predicciones.

## Próximos pasos

1. Preparar y cargar datos de imágenes de dígitos para entrenar con muchos ejemplos.
2. Evaluar las predicciones y ajustar la configuración de la red.
3. Crear la interfaz para dibujar un dígito y mostrar la predicción.

Cada imagen de 28 × 28 píxeles se representará como un vector de 784 valores. Los niveles de gris se normalizarán entre 0 y 1.

## Compilar

Se requiere CMake y SFML 3 Graphics. Desde la carpeta del proyecto:

```sh
cmake -S . -B build
cmake --build build
```
