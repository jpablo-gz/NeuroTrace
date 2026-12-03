![Banner de NeuroTrace](assets/neurotrace_banner.png)

# NeuroTrace

NeuroTrace es un programa en C++ que reconoce dígitos escritos a mano del 0 al 9. La red neuronal, el entrenamiento, la evaluación y el lienzo están implementados en el proyecto.

## Red neuronal

La red es una perceptrón multicapa con capas densas. Recibe 784 píxeles de una imagen MNIST de 28x28 a forma de escalas de grises, entrega diez salidas, las cuales representan las puntuaciones de los dígitos del 0 al 9. `softmax` las convierte en probabilidades. El entrenamiento usa entropía cruzada, retropropagación y descenso del gradiente para actualizar pesos y sesgos.

## Requisitos

- C++17
- CMake 3.16 o posterior
- SFML 3 con el componente Graphics

Compila desde la carpeta del proyecto:

```sh
cmake -S . -B build
cmake --build build
```

## Modos del programa

Ejecuta los comandos desde la carpeta del proyecto:

| Comando | Función |
| --- | --- |
| `./build/NeuroTrace train` | Crea una red nueva, la entrena durante una época con MNIST y guarda el modelo. Sobrescribe el modelo guardado. |
| `./build/NeuroTrace resume` | Carga el modelo guardado, entrena una época adicional con MNIST y guarda los cambios. |
| `./build/NeuroTrace predict` | Evalúa el modelo guardado con el conjunto de prueba e informa precisión y pérdida media. |
| `./build/NeuroTrace benchmark` | Mide el tiempo de predicción sobre el conjunto de prueba. |
| `./build/NeuroTrace gui` | Abre el lienzo para dibujar un dígito y ver su predicción y las probabilidades de las diez clases. |
| `./build/NeuroTrace gui_train` | Abre el lienzo para entrenar el modelo con dibujos propios y sus etiquetas. |

Si no se indica un modo, el programa ejecuta `predict`.

Para ejecutar el benchmark desde la carpeta del proyecto:

```sh
cmake --build build
./build/NeuroTrace benchmark
```

Se requiere un modelo guardado y los archivos de prueba de MNIST. El resultado también se agrega a `results/benchmark.csv`.

## Datos de MNIST

El programa utiliza el dataset MNIST para entrenamiento y prueba:

```text
data/mnist/train/train-images-idx3-ubyte
data/mnist/train/train-labels-idx1-ubyte
data/mnist/test/t10k-images-idx3-ubyte
data/mnist/test/t10k-labels-idx1-ubyte
```

`MnistDataset` lee las imágenes y sus etiquetas. Cada imagen se aplana por filas y se convierte en un vector de 784 valores entre 0 y 1.

## Lienzo

<img src="assets/neurotrace_gui_predict.png" width="450" alt="Interfaz de predicción">

Los modos `gui` y `gui_train` cargan el modelo guardado. Dentro de la interfaz del programa, se dibuja con el botón izquierdo del mouse. En `gui`.

El dibujo interno mide 112x112 píxeles. `ImagePreprocessor` promedia cada bloque de 4x4, invierte el contraste para que el trazo oscuro se convierta en valores altos y produce la entrada de 28x28 que espera la red. 

En `gui`, la interfaz muestra la última predicción y la probabilidad de cada clase. **Limpiar** borra el dibujo y reinicia las probabilidades.

En `gui_train`, selecciona la etiqueta correcta del 0 al 9 y pulsa **Entrenar ejemplo**. Cada pulsación actualiza los parámetros con un solo dibujo y guarda el modelo. Para agregar otro ejemplo, limpia el lienzo, dibuja de nuevo, selecciona su etiqueta y entrena.

<img src="assets/neurotrace_gui_train.png" width="450" alt="Interfaz de entrenamiento">

## Modelos

El modelo se guarda en `models/neurotrace_model.bin`. El archivo contiene la arquitectura, las funciones de activación, los pesos y los sesgos. `ModelStorage` crea la carpeta `models/` al guardar si todavía no existe. 

`train` empieza desde una red nueva. `resume`, `gui`, `gui_train` y `predict` requieren un modelo guardado previamente. Si el modelo no existe o no se puede leer, el programa muestra un error.

---

Ojala el modelo no se salga de control...

<br>

![Terminator](assets/terminator.gif)
