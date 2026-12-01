#ifndef DRAWINGWINDOW_HPP
#define DRAWINGWINDOW_HPP

#include "GrayImage.hpp"
#include "NeuralNetwork.hpp"
#include <SFML/Graphics.hpp>
#include <cstddef>
#include <string>

class DrawingWindow {
private:
    NeuralNetwork& network_;
    std::string model_path_;
    GrayImage image_;
    sf::RenderWindow window_;
    sf::Font font_;
    bool training_mode_;
    bool drawing_;
    std::size_t predicted_digit_;
    Vector<double> probabilities_;
    bool has_prediction_;
    std::size_t selected_label_;
    bool label_selected_;
    std::size_t trained_examples_;
    double last_loss_;
    bool has_training_result_;
    std::string training_status_;
    int previous_x_;
    int previous_y_;

    // Atiende eventos de ventana, teclado y mouse.
    void handle_events();

    // Dibuja el lienzo y los controles del modo actual.
    void draw();

    // Dibuja texto con la fuente normal cargada para la ventana.
    void draw_text(const std::string& text, float x, float y, unsigned int size, sf::Color color);

    // Dibuja texto centrado en una posición horizontal.
    void draw_centered_text(
        const std::string& text,
        float center_x,
        float y,
        unsigned int size,
        sf::Color color
    );

    // Pinta una línea continua sobre los pixeles de la imagen.
    void draw_line(int x0, int y0, int x1, int y1, std::uint8_t value);

    // Dibuja sobre el lienzo según la posición del mouse.
    void paint_at(int window_x, int window_y);

    // Ejecuta la red con la imagen dibujada y guarda sus probabilidades.
    void predict();

    // Entrena la red con el dibujo y el label seleccionado.
    void train_example();

public:
    // Abre una ventana para predecir o entrenar usando una red ya cargada.
    DrawingWindow(NeuralNetwork& network, bool training_mode, const std::string& model_path);

    // Ejecuta el ciclo de eventos y dibujo hasta cerrar la ventana.
    void run();
};

#endif // DRAWINGWINDOW_HPP
