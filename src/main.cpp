#include "MnistDataset.hpp"
#include "ModelStorage.hpp"
#include "DrawingWindow.hpp"

#include <chrono>
#include <cstddef>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>

namespace {

constexpr const char* MODEL_PATH = "models/neurotrace_model.bin";

// Crea una red nueva con la arquitectura usada por el proyecto.
NeuralNetwork create_network() {
    // Se conserva la arquitectura usada actualmente por el proyecto.

    // Creacion de modelo -----------------------------------------------------------------------------------------------
    NeuralNetwork network(784);
    network.add_layer(128, ActivationType::RELU);
    network.add_layer(64, ActivationType::RELU);
    network.add_layer(10, ActivationType::LINEAR);
    // ------------------------------------------------------------------------------------------------------------------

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

    // Variables de entrenamiento ---------------------------------------------------------------------------------------
    const double learning_rate = 0.05;
    const std::size_t epochs = 1;
    const std::size_t progress_interval = 5000;
    // ------------------------------------------------------------------------------------------------------------------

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
                          << ", perdida media: " << total_loss / static_cast<double>(i + 1) << '\n';
            }
        }

        std::cout << "Perdida media de la epoca " << epoch + 1 << ": " << total_loss / static_cast<double>(train_dataset.size()) << '\n';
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
            std::cout << "Evaluadas " << i + 1 << '/' << test_dataset.size() << " imagenes.\n";
        }

        // Mostramos algunas predicciones para inspección manual.
        if (i < 10) {
            std::cout << "Imagen " << i << ": etiqueta " << correct_label << ", prediccion " << predicted_label << '\n';
        }
    }

    const double accuracy = 100.0 * static_cast<double>(correct_predictions) / static_cast<double>(test_dataset.size());
    const double average_loss = total_loss / static_cast<double>(test_dataset.size());

    std::cout << "Precision en prueba: " << accuracy << "%\n";
    std::cout << "Perdida media en prueba: " << average_loss << '\n';
}

// Mide el tiempo de predicción sobre el conjunto de prueba.
void benchmark_model() {
    NeuralNetwork network = ModelStorage::load(MODEL_PATH);

    MnistDataset test_dataset;
    test_dataset.load(
        "data/mnist/test/t10k-images-idx3-ubyte",
        "data/mnist/test/t10k-labels-idx1-ubyte"
    );

    if (test_dataset.size() == 0) {
        throw std::runtime_error("(benchmark_model) El conjunto de prueba está vacío.");
    }

    std::size_t correct_predictions = 0;
    const auto start = std::chrono::steady_clock::now();

    // Recorremos todas las imágenes y medimos el tiempo de clasificación.
    for (std::size_t i = 0; i < test_dataset.size(); ++i) {
        const Vector<double> image = test_dataset.get_image(i);
        const std::size_t correct_label = test_dataset.get_label(i);
        const Vector<double> logits = network.forward_propagation(image);
        const Vector<double> probabilities = softmax(logits);

        std::size_t predicted_label = 0;
        for (std::size_t j = 1; j < probabilities.size(); ++j) {
            if (probabilities[j] > probabilities[predicted_label]) {
                predicted_label = j;
            }
        }

        if (predicted_label == correct_label) {
            ++correct_predictions;
        }
    }

    const auto end = std::chrono::steady_clock::now();
    const double elapsed_ms = std::chrono::duration<double, std::milli>(end - start).count();
    const double accuracy = 100.0 * static_cast<double>(correct_predictions) / static_cast<double>(test_dataset.size());
    const double images_per_second = static_cast<double>(test_dataset.size()) / (elapsed_ms / 1000.0);

    std::cout << "Imágenes evaluadas: " << test_dataset.size() << '\n'
              << "Precisión: " << accuracy << "%\n"
              << "Tiempo de predicción: " << elapsed_ms << " ms\n"
              << "Imágenes por segundo: " << images_per_second << '\n';

    // Guardamos la medición para conservar los resultados del benchmark.
    std::filesystem::create_directories("results");
    const std::string results_path = "results/benchmark.csv";
    const bool write_header = !std::filesystem::exists(results_path)
        || std::filesystem::file_size(results_path) == 0;
    std::ofstream results_file(results_path, std::ios::app);

    if (!results_file) {
        throw std::runtime_error("(benchmark_model) No se pudo abrir results/benchmark.csv.");
    }

    if (write_header) {
        results_file << "examples,accuracy_percent,elapsed_ms,images_per_second\n";
    }

    results_file << test_dataset.size() << ',' << std::setprecision(10) << accuracy << ',' << elapsed_ms << ',' << images_per_second << '\n';

    std::cout << "Resultado guardado en " << results_path << '\n';
}

// Abre el lienzo para predecir o entrenar con dibujos propios.
void run_drawing_window(bool training_mode) {
    NeuralNetwork network = ModelStorage::load(MODEL_PATH);
    if (training_mode) {
        TrainingWindow drawing_window(network, MODEL_PATH);
        drawing_window.run();
    } else {
        PredictionWindow drawing_window(network, MODEL_PATH);
        drawing_window.run();
    }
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
        } else if (mode == "benchmark") {
            benchmark_model();
        } else if (mode == "gui") {
            run_drawing_window(false);
        } else if (mode == "gui_train") {
            run_drawing_window(true);
        } else {
            std::cerr << "Uso: NeuroTrace [train|resume|predict|benchmark|gui|gui_train]\n";
            return 1;
        }
    } catch (const std::exception& error) {
        std::cerr << "Error: " << error.what() << '\n';
        return 1;
    }

    return 0;
}
