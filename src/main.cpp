#include "MnistDataset.hpp"
#include "ModelStorage.hpp"

#include <cstddef>
#include <exception>
#include <iostream>
#include <string>

namespace {

constexpr const char* MODEL_PATH = "models/neurotrace_model.bin";

// Crea una red nueva con la arquitectura usada por el proyecto.
NeuralNetwork create_network() {
    // Se conserva la arquitectura usada actualmente por el proyecto.
    NeuralNetwork network(28 * 28);
    network.add_layer(64, ActivationType::RELU);
    network.add_layer(64, ActivationType::SIGMOID);
    network.add_layer(10, ActivationType::LINEAR);

    return network;
}

// Entrena desde cero o continúa desde el modelo guardado.
void train_model(bool resume) {
    // Al reanudar, conservamos la arquitectura y los parámetros guardados.
    NeuralNetwork network = resume
        ? ModelStorage::load(MODEL_PATH)
        : create_network();

    std::cout << (resume
        ? "Continuando desde el modelo guardado.\n"
        : "Entrenando un modelo nuevo.\n");

    MnistDataset train_dataset;
    train_dataset.load(
        "data/mnist/train/train-images-idx3-ubyte",
        "data/mnist/train/train-labels-idx1-ubyte"
    );

    const double learning_rate = 0.05;
    const std::size_t epochs = 1;
    const std::size_t progress_interval = 10000;

    for (std::size_t epoch = 0; epoch < epochs; ++epoch) {
        double total_loss = 0.0;

        for (std::size_t i = 0; i < train_dataset.size(); ++i) {
            const Vector<double> image = train_dataset.get_image(i);
            const std::size_t label = train_dataset.get_label(i);

            // Cada llamada procesa una imagen y actualiza los parámetros una vez.
            total_loss += network.train_epoch(image, label, learning_rate);

            if ((i + 1) % progress_interval == 0) {
                std::cout << "Epoca " << epoch + 1
                          << ", ejemplos " << i + 1 << '/' << train_dataset.size()
                          << ", perdida media: "
                          << total_loss / static_cast<double>(i + 1) << '\n';
            }
        }

        std::cout << "Perdida media de la epoca " << epoch + 1 << ": "
                  << total_loss / static_cast<double>(train_dataset.size())
                  << '\n';
    }

    ModelStorage::save(network, MODEL_PATH);
    std::cout << "Modelo guardado en " << MODEL_PATH << '\n';
}

// Carga el modelo y mide su precisión usando el conjunto de prueba.
void evaluate_model() {
    NeuralNetwork network = ModelStorage::load(MODEL_PATH);

    MnistDataset test_dataset;
    test_dataset.load(
        "data/mnist/test/t10k-images-idx3-ubyte",
        "data/mnist/test/t10k-labels-idx1-ubyte"
    );

    std::size_t correct_predictions = 0;
    double total_loss = 0.0;

    for (std::size_t i = 0; i < test_dataset.size(); ++i) {
        const Vector<double> image = test_dataset.get_image(i);
        const std::size_t correct_label = test_dataset.get_label(i);

        // Calculamos logits, probabilidades y la clase predicha.
        const Vector<double> logits = network.forward_propagation(image);
        const Vector<double> probabilities = softmax(logits);
        const double loss = cross_entropy(logits, correct_label);

        std::size_t predicted_label = 0;
        for (std::size_t j = 1; j < probabilities.size(); ++j) {
            if (probabilities[j] > probabilities[predicted_label]) {
                predicted_label = j;
            }
        }

        total_loss += loss;

        if (predicted_label == correct_label) {
            ++correct_predictions;
        }

        if ((i + 1) % 1000 == 0) {
            std::cout << "Evaluadas " << i + 1 << '/' << test_dataset.size()
                      << " imagenes.\n";
        }

        // Mostramos algunas predicciones para inspección manual.
        if (i < 10) {
            std::cout << "Imagen " << i
                      << ": etiqueta " << correct_label
                      << ", prediccion " << predicted_label << '\n';
        }
    }

    const double accuracy =
        100.0 * static_cast<double>(correct_predictions) /
        static_cast<double>(test_dataset.size());
    const double average_loss =
        total_loss / static_cast<double>(test_dataset.size());

    std::cout << "Precision en prueba: " << accuracy << "%\n";
    std::cout << "Perdida media en prueba: " << average_loss << '\n';
}

} // namespace

int main(int argc, char* argv[]) {
    // Si no se especifica un modo, se evalúa el modelo guardado.
    const std::string mode = (argc > 1) ? argv[1] : "predict";

    try {
        if (mode == "train") {
            train_model(false);
        } else if (mode == "resume") {
            train_model(true);
        } else if (mode == "predict") {
            evaluate_model();
        } else {
            std::cerr << "Uso: NeuroTrace [train|resume|predict]\n";
            return 1;
        }
    } catch (const std::exception& error) {
        std::cerr << "Error: " << error.what() << '\n';
        return 1;
    }

    return 0;
}
