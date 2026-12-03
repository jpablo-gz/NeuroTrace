#ifndef DRAWINGWINDOW_HPP
#define DRAWINGWINDOW_HPP

#include "GrayImage.hpp"
#include "NeuralNetwork.hpp"
#include <SFML/Graphics.hpp>
#include <cstddef>
#include <string>

// Interfaz pura común a las ventanas gráficas.
class DrawingWindow {
public:
    // Permite cerrar correctamente una ventana al usarla mediante una referencia base.
    virtual ~DrawingWindow() = default;

    // Inicia el ciclo de eventos y dibujo de una ventana concreta.
    virtual void run() = 0;
};

// Base con la implementación compartida del lienzo y los eventos.
class DrawingWindowBase : public DrawingWindow {
protected:
    
    NeuralNetwork& network_; // La red vive fuera de la ventana; aquí solo se conserva una referencia para usarla.
    std::string model_path_; // Ruta usada para guardar el modelo después de entrenar ejemplos propios.
    GrayImage image_; // Imagen de trabajo del lienzo, antes de convertirla al formato 28x28.
    // Ventana y fuente compartidas por los dos modos.
    sf::RenderWindow window_;
    sf::Font font_;
    // Estado usado para continuar el trazo entre eventos del mouse.
    bool drawing_;
    int previous_x_;
    int previous_y_;

    // Ejecuta la acción del botón inferior derecho en cada modo.
    virtual void handle_primary_action() = 0;

    // Dibuja el panel que cambia entre predicción y entrenamiento.
    virtual void draw_mode_panel() = 0;

    // Limpia los datos específicos del modo cuando se borra el lienzo.
    virtual void clear_mode_state() = 0;

    // Atiende clics que solo existen en un modo; devuelve true si el clic se usó.
    virtual bool handle_mode_click(int x, int y) = 0;

    // Dibuja texto en una coordenada específica de la ventana.
    void draw_text(const std::string& text, float x, float y, unsigned int size, sf::Color color);

    // Dibuja texto centrado respecto a una coordenada horizontal.
    void draw_centered_text(
        const std::string& text,
        float center_x,
        float y,
        unsigned int size,
        sf::Color color
    );

    // Dibuja una línea de pixeles en la imagen interna.
    void draw_line(int x0, int y0, int x1, int y1, std::uint8_t value);

    // Convierte la posición de la ventana a la posición del lienzo y pinta ahí.
    void paint_at(int window_x, int window_y);

    // Prepara los recursos que comparten las ventanas derivadas.
    DrawingWindowBase(NeuralNetwork& network, const std::string& model_path, const std::string& title);

private:
    // Lee eventos de ventana y delega los específicos a la clase derivada.
    void handle_events();

    // Dibuja la base común y luego solicita a la derivada su panel.
    void draw();

public:
    // Ejecuta el ciclo de eventos y dibujo hasta cerrar la ventana.
    void run() override;
};

class PredictionWindow : public DrawingWindowBase {
private:
    // Resultados que se muestran en el panel de predicción.
    std::size_t predicted_digit_;
    Vector<double> probabilities_;
    bool has_prediction_;

    // Implementaciones del comportamiento específico de predicción.
    void handle_primary_action() override;
    void draw_mode_panel() override;
    void clear_mode_state() override;
    bool handle_mode_click(int x, int y) override;
    void predict();

public:
    // Crea la ventana de predicción asociada al modelo cargado.
    PredictionWindow(NeuralNetwork& network, const std::string& model_path);
};

class TrainingWindow : public DrawingWindowBase {
private:
    // Datos propios del entrenamiento interactivo desde el lienzo.
    std::size_t selected_label_;
    bool label_selected_;
    std::size_t trained_examples_;
    double last_loss_;
    bool has_training_result_;
    std::string training_status_;

    void handle_primary_action() override;
    void draw_mode_panel() override;
    void clear_mode_state() override;
    bool handle_mode_click(int x, int y) override;
    void train_example();

public:
    // Crea la ventana de entrenamiento asociada al modelo cargado.
    TrainingWindow(NeuralNetwork& network, const std::string& model_path);
};

#endif // DRAWINGWINDOW_HPP
