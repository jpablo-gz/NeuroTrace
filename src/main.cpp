#include "MnistDataset.hpp"

#include <exception>
#include <iostream>

int main() {
    try {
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

        // Mostramos información básica para comprobar la carga de ambos conjuntos.
        std::cout << "Imagenes de entrenamiento: " << train_dataset.size() << '\n';
        std::cout << "Imagenes de prueba: " << test_dataset.size() << '\n';
        std::cout << "Dimensiones: " << train_dataset.rows() << 'x' << train_dataset.columns() << '\n';

        const Vector<double> first_image = train_dataset.get_image(0);
        std::cout << "Valores normalizados de la primera imagen: " << first_image.size() << '\n';
        std::cout << "Etiqueta de la primera imagen: " << train_dataset.get_label(0) << '\n';
        
    } catch (const std::exception& error) {
        std::cerr << "Error al leer MNIST: " << error.what() << '\n';
        return 1;
    }

    return 0;
}
