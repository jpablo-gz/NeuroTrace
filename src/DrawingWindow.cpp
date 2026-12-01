#include "DrawingWindow.hpp"
#include "ImagePreprocessor.hpp"
#include "ModelStorage.hpp"
#include <array>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <optional>
#include <sstream>

namespace {

constexpr unsigned int WINDOW_WIDTH = 740;
constexpr unsigned int WINDOW_HEIGHT = 600;
constexpr int CANVAS_X = 32;
constexpr int CANVAS_Y = 44;
constexpr int CANVAS_SCALE = 4;
constexpr int IMAGE_SIZE = 112;
constexpr int CANVAS_SIZE = IMAGE_SIZE * CANVAS_SCALE;
constexpr double LEARNING_RATE = 0.05;
constexpr int LABEL_GRID_X = 500;
constexpr int LABEL_GRID_Y = 100;
constexpr int LABEL_BUTTON_WIDTH = 96;
constexpr int LABEL_BUTTON_HEIGHT = 44;
constexpr int LABEL_COLUMN_GAP = 16;
constexpr int LABEL_ROW_GAP = 8;

const sf::Color BACKGROUND_COLOR(48, 54, 61);        // Fondo: gris pizarra
const sf::Color PAPER_COLOR(255, 255, 220);          // Lienzo: amarillo pálido
const sf::Color INK_COLOR(0, 0, 0);                  // Pincel: negro
const sf::Color CLEAR_BUTTON_COLOR(190, 20, 60);     // Limpiar: carmesí
const sf::Color PREDICT_BUTTON_COLOR(46, 139, 87);   // Predecir: verde clásico
const sf::Color BAR_COLOR(255, 130, 0);              // Barra destacada: naranja
const sf::Color BAR_BACKGROUND(70, 77, 86);          // Fondo de barras: gris azulado
const sf::Color TEXT_COLOR(255, 255, 255);           // Texto: blanco

} // namespace

DrawingWindow::DrawingWindow(
    NeuralNetwork& network,
    bool training_mode,
    const std::string& model_path
):
    network_(network),
    model_path_(model_path),
    image_(IMAGE_SIZE, IMAGE_SIZE),
    window_(
        sf::VideoMode({WINDOW_WIDTH, WINDOW_HEIGHT}),
        training_mode ? "NeuroTrace - entrenamiento" : "NeuroTrace - prediccion",
        sf::Style::Titlebar | sf::Style::Close
    ),
    training_mode_(training_mode),
    drawing_(false),
    predicted_digit_(0),
    probabilities_(10, 0.0),
    has_prediction_(false),
    selected_label_(0),
    label_selected_(false),
    trained_examples_(0),
    last_loss_(0.0),
    has_training_result_(false),
    training_status_("Dibuja un ejemplo y elige el label."),
    previous_x_(-1),
    previous_y_(-1) {
    // Busca una fuente normal instalada en los sistemas más comunes.
    const std::array<const char*, 5> font_paths = {
        "/System/Library/Fonts/SFNS.ttf",
        "/System/Library/Fonts/Supplemental/Arial.ttf",
        "C:/Windows/Fonts/arial.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation2/LiberationSans-Regular.ttf"
    };

    bool font_loaded = false;
    for (const char* path : font_paths) {
        if (font_.openFromFile(path)) {
            font_loaded = true;
            break;
        }
    }

    if (!font_loaded) {
        throw InvalidInputError(
            "(DrawingWindow::DrawingWindow) No se encontró una fuente normal compatible."
        );
    }

    window_.setFramerateLimit(60);
}

void DrawingWindow::run() {
    while (window_.isOpen()) {
        handle_events();
        if (window_.isOpen()) {
            draw();
        }
    }
}

void DrawingWindow::handle_events() {
    while (const std::optional event = window_.pollEvent()) {
        if (event->is<sf::Event::Closed>()) {
            window_.close();
        } else if (const auto* button_event = event->getIf<sf::Event::MouseButtonPressed>()) {
            if (button_event->button != sf::Mouse::Button::Left) {
                continue;
            }

            const int x = button_event->position.x;
            const int y = button_event->position.y;

            if (x >= 32 && x < 244 && y >= 512 && y < 568) {
                image_.clear();
                probabilities_ = Vector<double>(10, 0.0);
                predicted_digit_ = 0;
                has_prediction_ = false;
                if (training_mode_) {
                    selected_label_ = 0;
                    label_selected_ = false;
                    training_status_ = "Dibuja otro ejemplo y elige el label.";
                }
            } else if (x >= 268 && x < 480 && y >= 512 && y < 568) {
                if (training_mode_) {
                    train_example();
                } else {
                    predict();
                }
            } else if (training_mode_) {
                bool label_clicked = false;

                // Presenta diez botones numerados para escoger la etiqueta correcta.
                for (std::size_t label = 0; label < 10; ++label) {
                    const int column = static_cast<int>(label % 2);
                    const int row = static_cast<int>(label / 2);
                    const int button_x = LABEL_GRID_X +
                        column * (LABEL_BUTTON_WIDTH + LABEL_COLUMN_GAP);
                    const int button_y = LABEL_GRID_Y +
                        row * (LABEL_BUTTON_HEIGHT + LABEL_ROW_GAP);

                    if (x >= button_x && x < button_x + LABEL_BUTTON_WIDTH &&
                        y >= button_y && y < button_y + LABEL_BUTTON_HEIGHT) {
                        selected_label_ = label;
                        label_selected_ = true;
                        training_status_ = "Label seleccionado.";
                        label_clicked = true;
                        break;
                    }
                }

                if (!label_clicked && x >= CANVAS_X && x < CANVAS_X + CANVAS_SIZE &&
                           y >= CANVAS_Y && y < CANVAS_Y + CANVAS_SIZE) {
                    drawing_ = true;
                    previous_x_ = -1;
                    previous_y_ = -1;
                    paint_at(x, y);
                }
            } else if (x >= CANVAS_X && x < CANVAS_X + CANVAS_SIZE &&
                       y >= CANVAS_Y && y < CANVAS_Y + CANVAS_SIZE) {
                drawing_ = true;
                previous_x_ = -1;
                previous_y_ = -1;
                paint_at(x, y);
            }
        } else if (event->is<sf::Event::MouseButtonReleased>()) {
            drawing_ = false;
            previous_x_ = -1;
            previous_y_ = -1;
        } else if (const auto* move_event = event->getIf<sf::Event::MouseMoved>()) {
            if (drawing_) {
                paint_at(move_event->position.x, move_event->position.y);
            }
        }
    }
}

void DrawingWindow::draw() {
    window_.clear(BACKGROUND_COLOR);

    // El lienzo se dibuja sin cuadrícula; cada pixel interno ocupa cuatro pixeles de pantalla.
    sf::RectangleShape canvas(sf::Vector2f(
        static_cast<float>(CANVAS_SIZE), static_cast<float>(CANVAS_SIZE)
    ));
    canvas.setPosition(sf::Vector2f(static_cast<float>(CANVAS_X), static_cast<float>(CANVAS_Y)));
    canvas.setFillColor(PAPER_COLOR);
    canvas.setOutlineColor(sf::Color(221, 211, 190));
    canvas.setOutlineThickness(2.0f);
    window_.draw(canvas);

    for (std::size_t y = 0; y < image_.height(); ++y) {
        for (std::size_t x = 0; x < image_.width(); ++x) {
            const std::uint8_t gray = image_.pixel(x, y);
            if (gray == 255) {
                continue;
            }

            sf::RectangleShape pixel(sf::Vector2f(
                static_cast<float>(CANVAS_SCALE), static_cast<float>(CANVAS_SCALE)
            ));
            pixel.setPosition(sf::Vector2f(
                static_cast<float>(CANVAS_X + static_cast<int>(x) * CANVAS_SCALE),
                static_cast<float>(CANVAS_Y + static_cast<int>(y) * CANVAS_SCALE)
            ));
            pixel.setFillColor(INK_COLOR);
            window_.draw(pixel);
        }
    }

    // El botón para limpiar siempre queda debajo del lienzo.
    sf::RectangleShape clear_button(sf::Vector2f(212.0f, 56.0f));
    clear_button.setPosition(sf::Vector2f(32.0f, 512.0f));
    clear_button.setFillColor(CLEAR_BUTTON_COLOR);
    window_.draw(clear_button);
    draw_centered_text("Limpiar", 138.0f, 528.0f, 20, TEXT_COLOR);

    if (training_mode_) {
        draw_centered_text(training_status_, WINDOW_WIDTH / 2.0f, 8.0f, 16, TEXT_COLOR);
        draw_text("Elige el label", 500.0f, 60.0f, 20, TEXT_COLOR);

        // Resalta la clase seleccionada antes de entrenar el ejemplo.
        for (std::size_t label = 0; label < 10; ++label) {
            const int column = static_cast<int>(label % 2);
            const int row = static_cast<int>(label / 2);
            const float button_x = static_cast<float>(LABEL_GRID_X +
                column * (LABEL_BUTTON_WIDTH + LABEL_COLUMN_GAP));
            const float button_y = static_cast<float>(LABEL_GRID_Y +
                row * (LABEL_BUTTON_HEIGHT + LABEL_ROW_GAP));

            sf::RectangleShape label_button(sf::Vector2f(
                static_cast<float>(LABEL_BUTTON_WIDTH),
                static_cast<float>(LABEL_BUTTON_HEIGHT)
            ));
            label_button.setPosition(sf::Vector2f(button_x, button_y));
            label_button.setFillColor(
                label_selected_ && selected_label_ == label
                    ? PREDICT_BUTTON_COLOR
                    : BAR_BACKGROUND
            );
            window_.draw(label_button);
            draw_centered_text(
                std::to_string(label),
                button_x + LABEL_BUTTON_WIDTH / 2.0f,
                button_y + 9.0f,
                20,
                TEXT_COLOR
            );
        }

        draw_text("N_entrenamiento: " + std::to_string(trained_examples_),
            500.0f, 390.0f, 17, TEXT_COLOR);

        std::ostringstream loss_text;
        if (has_training_result_) {
            loss_text << std::fixed << std::setprecision(4) << last_loss_;
        } else {
            loss_text << "--";
        }
        draw_text("Perdida: " + loss_text.str(), 500.0f, 422.0f, 17, TEXT_COLOR);

        sf::RectangleShape train_button(sf::Vector2f(212.0f, 56.0f));
        train_button.setPosition(sf::Vector2f(268.0f, 512.0f));
        train_button.setFillColor(PREDICT_BUTTON_COLOR);
        window_.draw(train_button);
        draw_centered_text("Entrenar", 374.0f, 528.0f, 20, TEXT_COLOR);
    } else {
        sf::RectangleShape predict_button(sf::Vector2f(212.0f, 56.0f));
        predict_button.setPosition(sf::Vector2f(268.0f, 512.0f));
        predict_button.setFillColor(PREDICT_BUTTON_COLOR);
        window_.draw(predict_button);
        draw_centered_text("Predecir", 374.0f, 528.0f, 20, TEXT_COLOR);

        draw_text("Prediccion", 500.0f, 48.0f, 20, TEXT_COLOR);
        sf::Text predicted_text(
            font_,
            has_prediction_ ? std::to_string(predicted_digit_) : "-",
            68
        );
        const sf::FloatRect predicted_bounds = predicted_text.getLocalBounds();
        const float panel_width = static_cast<float>(WINDOW_WIDTH) - 500.0f;
        const float centered_x = 500.0f +
            (panel_width - predicted_bounds.size.x) / 2.0f - predicted_bounds.position.x;
        predicted_text.setPosition(sf::Vector2f(centered_x, 58.0f));
        predicted_text.setFillColor(BAR_COLOR);
        window_.draw(predicted_text);

        // Las diez clases y sus porcentajes permanecen visibles hasta limpiar o predecir de nuevo.
        for (std::size_t i = 0; i < probabilities_.size(); ++i) {
            const float y = 150.0f + static_cast<float>(i) * 39.0f;
            draw_text(std::to_string(i), 500.0f, y, 18, TEXT_COLOR);

            sf::RectangleShape background(sf::Vector2f(120.0f, 13.0f));
            background.setPosition(sf::Vector2f(526.0f, y + 7.0f));
            background.setFillColor(BAR_BACKGROUND);
            window_.draw(background);

            const float probability = static_cast<float>(probabilities_[i]);
            sf::RectangleShape bar(sf::Vector2f(120.0f * probability, 13.0f));
            bar.setPosition(sf::Vector2f(526.0f, y + 7.0f));
            bar.setFillColor(i == predicted_digit_ && has_prediction_ ? BAR_COLOR : PREDICT_BUTTON_COLOR);
            window_.draw(bar);

            std::ostringstream percentage;
            percentage << std::fixed << std::setprecision(1) << probabilities_[i] * 100.0 << '%';
            draw_text(percentage.str(), 654.0f, y + 2.0f, 15, TEXT_COLOR);
        }
    }

    window_.display();
}

void DrawingWindow::draw_text(
    const std::string& value,
    float x,
    float y,
    unsigned int size,
    sf::Color color
) {
    sf::Text text(font_, value, size);
    text.setPosition(sf::Vector2f(x, y));
    text.setFillColor(color);
    window_.draw(text);
}

void DrawingWindow::draw_centered_text(
    const std::string& value,
    float center_x,
    float y,
    unsigned int size,
    sf::Color color
) {
    sf::Text text(font_, value, size);
    const sf::FloatRect bounds = text.getLocalBounds();
    text.setPosition(sf::Vector2f(
        center_x - bounds.size.x / 2.0f - bounds.position.x,
        y
    ));
    text.setFillColor(color);
    window_.draw(text);
}

void DrawingWindow::draw_line(int x0, int y0, int x1, int y1, std::uint8_t value) {
    // Interpola entre eventos del mouse para mantener el trazo continuo.
    int dx = std::abs(x1 - x0);
    int sx = x0 < x1 ? 1 : -1;
    int dy = -std::abs(y1 - y0);
    int sy = y0 < y1 ? 1 : -1;
    int error = dx + dy;

    while (true) {
        // El pincel de 7x7 se reduce a un trazo más delgado en la imagen 28x28.
        for (int offset_y = -3; offset_y <= 3; ++offset_y) {
            for (int offset_x = -3; offset_x <= 3; ++offset_x) {
                const int pixel_x = x0 + offset_x;
                const int pixel_y = y0 + offset_y;
                if (pixel_x >= 0 && pixel_x < IMAGE_SIZE &&
                    pixel_y >= 0 && pixel_y < IMAGE_SIZE) {
                    image_.set_pixel(
                        static_cast<std::size_t>(pixel_x),
                        static_cast<std::size_t>(pixel_y),
                        value
                    );
                }
            }
        }

        if (x0 == x1 && y0 == y1) {
            break;
        }

        const int doubled_error = 2 * error;
        if (doubled_error >= dy) {
            error += dy;
            x0 += sx;
        }
        if (doubled_error <= dx) {
            error += dx;
            y0 += sy;
        }
    }
}

void DrawingWindow::paint_at(int window_x, int window_y) {
    const int pixel_x = (window_x - CANVAS_X) / CANVAS_SCALE;
    const int pixel_y = (window_y - CANVAS_Y) / CANVAS_SCALE;

    if (pixel_x < 0 || pixel_x >= IMAGE_SIZE || pixel_y < 0 || pixel_y >= IMAGE_SIZE) {
        previous_x_ = -1;
        previous_y_ = -1;
        return;
    }

    if (previous_x_ >= 0 && previous_y_ >= 0) {
        draw_line(previous_x_, previous_y_, pixel_x, pixel_y, 0);
    } else {
        draw_line(pixel_x, pixel_y, pixel_x, pixel_y, 0);
    }

    previous_x_ = pixel_x;
    previous_y_ = pixel_y;
}

void DrawingWindow::predict() {
    // Reduce la imagen y conserva el formato de entrada usado con MNIST.
    const Vector<double> input = ImagePreprocessor::to_vector(image_);
    const Vector<double> logits = network_.forward_propagation(input);
    probabilities_ = softmax(logits);

    if (probabilities_.size() != 10) {
        throw DimensionError(
            "(DrawingWindow::predict) El modelo debe devolver diez clases."
        );
    }

    predicted_digit_ = 0;
    for (std::size_t i = 1; i < probabilities_.size(); ++i) {
        if (probabilities_[i] > probabilities_[predicted_digit_]) {
            predicted_digit_ = i;
        }
    }

    has_prediction_ = true;
    std::cout << "Predicción: " << predicted_digit_
              << " (probabilidad " << probabilities_[predicted_digit_] * 100.0
              << "%)\n";
}

void DrawingWindow::train_example() {
    if (!label_selected_) {
        training_status_ = "Elige un label primero.";
        return;
    }

    bool has_ink = false;
    for (std::size_t y = 0; y < image_.height() && !has_ink; ++y) {
        for (std::size_t x = 0; x < image_.width(); ++x) {
            if (image_.pixel(x, y) < 255) {
                has_ink = true;
                break;
            }
        }
    }

    if (!has_ink) {
        training_status_ = "Dibuja un numero primero.";
        return;
    }

    // Hace una actualización de la red con el dibujo y la etiqueta elegida.
    const Vector<double> input = ImagePreprocessor::to_vector(image_);
    last_loss_ = network_.train_epoch(input, selected_label_, LEARNING_RATE);

    // Guarda el modelo para conservar el ajuste al cerrar la ventana.
    ModelStorage::save(network_, model_path_);

    ++trained_examples_;
    has_training_result_ = true;
    training_status_ = "Ejemplo entrenado y guardado.";
    std::cout << "Ejemplo " << trained_examples_
              << " entrenado con label " << selected_label_
              << ", perdida: " << last_loss_ << '\n';
}
