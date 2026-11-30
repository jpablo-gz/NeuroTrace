# NeuroTrace

NeuroTrace es un proyecto en C++ para reconocer dígitos escritos a mano con una red neuronal creada desde cero. La meta es que el usuario dibuje un número del 0 al 9 y vea la predicción.

## Estado actual

El proyecto tiene estas bases:

- `Vector<T>` para guardar listas de números.
- `Matrix<T>` para guardar matrices y multiplicarlas por vectores.
- `DenseLayer` para calcular una capa neuronal con pesos, sesgos y activación.
- `NeuralNetwork` para conectar capas densas y propagar entradas por la red.
- Cachés de entrenamiento por capa con los valores de entrada, preactivación y salida.
- Softmax y entropía cruzada para convertir puntuaciones en probabilidades y medir la pérdida.
- Cálculo de `delta` y gradientes de pesos y sesgos para una capa densa.
- CMake configurado para C++17 y SFML 3.

La red todavía no propaga gradientes por las capas ocultas ni actualiza sus pesos. Aún falta completar el entrenamiento, leer datos de dígitos y crear la interfaz para dibujar.

## Próximos pasos

1. Propagar los gradientes por las capas ocultas.
2. Actualizar pesos y sesgos con descenso del gradiente.
3. Entrenar con imágenes de dígitos y luego conectar la interfaz gráfica.

Para reconocer los dígitos, cada imagen de 28 × 28 píxeles se convertirá en un vector de 784 valores. Los valores de gris se normalizarán entre 0 y 1.

## Compilar

Se requiere CMake y SFML 3 Graphics. Desde la carpeta del proyecto:

```sh
cmake -S . -B build
cmake --build build
```
