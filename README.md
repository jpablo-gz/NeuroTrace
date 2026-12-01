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
- `MnistDataset` para leer imágenes y etiquetas desde archivos IDX de MNIST.
- `main.cpp` entrena una red con 784 entradas, dos capas ocultas de 64 neuronas y diez salidas; también puede evaluar el modelo guardado con el conjunto de prueba.

El ciclo básico de entrenamiento es: propagación hacia delante, cálculo de la pérdida y del gradiente de salida, retropropagación y actualización de parámetros. La última capa del ejemplo usa activación `LINEAR` para producir logits.

La lectura de MNIST está conectada al entrenamiento y la evaluación. El modo `predict` carga el modelo guardado y mide su precisión en las imágenes de prueba. El modo `train` ejecuta dos épocas y guarda el modelo.

## Leer MNIST

Los archivos IDX descomprimidos están separados en `data/mnist/train/` y `data/mnist/test/`. `MnistDataset` recibe la ruta del archivo de imágenes y la del archivo de etiquetas:

```cpp
MnistDataset train_dataset;
train_dataset.load(
    "data/mnist/train/train-images-idx3-ubyte",
    "data/mnist/train/train-labels-idx1-ubyte"
);

MnistDataset test_dataset;
test_dataset.load(
    "data/mnist/test/t10k-images-idx3-ubyte",
    "data/mnist/test/t10k-labels-idx1-ubyte"
);

Vector<double> image = train_dataset.get_image(0);
std::size_t label = train_dataset.get_label(0);
```

`get_image` devuelve los 784 píxeles aplanados por filas y normalizados entre 0 y 1. `get_label` devuelve el dígito correcto entre 0 y 9. El lector espera IDX sin compresión `.gz`.

## Guardar y cargar modelos

Desde la raíz del proyecto, ejecuta `train` para empezar con pesos nuevos:

```sh
./build/NeuroTrace train
```

Para continuar el entrenamiento desde el modelo existente, ejecuta `resume`:

```sh
./build/NeuroTrace resume
```

`resume` carga `models/neurotrace_model.bin`, entrena dos épocas adicionales y guarda los parámetros actualizados en el mismo archivo. Si el archivo no existe o es inválido, el programa muestra el error sin iniciar una red nueva.

`ModelStorage` guarda la arquitectura, las dimensiones, las funciones de activación, los pesos y los sesgos. La carpeta de modelos se crea automáticamente. Para evaluar con el conjunto de prueba:

```sh
./build/NeuroTrace predict
```

Si no se indica un modo, el programa ejecuta `predict`. La evaluación muestra algunas predicciones, la precisión y la pérdida media. Las imágenes y etiquetas no se guardan dentro del modelo; los archivos binarios generados en `models/` se ignoran en Git.

## Próximos pasos

1. Mejorar y comparar configuraciones usando la precisión del conjunto de prueba.
2. Conectar la predicción con el lienzo y mostrar las probabilidades para los diez números.
3. Comparar el tiempo de entrenamiento secuencial y con varios hilos, y documentar los resultados.

La versión final usará diez salidas, una por cada dígito del 0 al 9. El tamaño de la capa oculta se determinará durante las pruebas.

## Compilar

Se requiere CMake y SFML 3 Graphics. Desde la carpeta del proyecto:

```sh
cmake -S . -B build
cmake --build build
```
