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
// Dimensiones y ubicación del contenido de la interfaz.
constexpr unsigned int WINDOW_WIDTH = 740;
constexpr unsigned int WINDOW_HEIGHT = 600;
constexpr int CANVAS_X = 32;
constexpr int CANVAS_Y = 44;
constexpr int CANVAS_SCALE = 4;
constexpr int IMAGE_SIZE = 112;
constexpr int CANVAS_SIZE = IMAGE_SIZE * CANVAS_SCALE;

// Configuración del entrenamiento desde el lienzo.
constexpr double LEARNING_RATE = 0.05;

// Distribución de los botones para elegir una etiqueta.
constexpr int LABEL_GRID_X = 500;
constexpr int LABEL_GRID_Y = 100;
constexpr int LABEL_BUTTON_WIDTH = 96;
constexpr int LABEL_BUTTON_HEIGHT = 44;
constexpr int LABEL_COLUMN_GAP = 16;
constexpr int LABEL_ROW_GAP = 8;

// Colores compartidos por los dos modos.
const sf::Color BACKGROUND_COLOR(48, 54, 61);
const sf::Color PAPER_COLOR(255, 255, 220);
const sf::Color INK_COLOR(0, 0, 0);
const sf::Color CLEAR_BUTTON_COLOR(190, 20, 60);
const sf::Color PREDICT_BUTTON_COLOR(46, 139, 87);
const sf::Color BAR_COLOR(255, 130, 0);
const sf::Color BAR_BACKGROUND(70, 77, 86);
const sf::Color TEXT_COLOR(255, 255, 255);
}

DrawingWindowBase::DrawingWindowBase(
    NeuralNetwork& network,
    const std::string& model_path,
    const std::string& title
):
    network_(network),
    model_path_(model_path),
    image_(IMAGE_SIZE, IMAGE_SIZE),
    window_(
        sf::VideoMode({WINDOW_WIDTH, WINDOW_HEIGHT}),
        title,
        sf::Style::Titlebar | sf::Style::Close
    ),
    drawing_(false),
    previous_x_(-1),
    previous_y_(-1)
{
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
            "(DrawingWindowBase::DrawingWindowBase) No se encontró una fuente normal compatible."
        );
    }

    // Limita la frecuencia de dibujo para evitar un ciclo demasiado rápido.
    window_.setFramerateLimit(60);
}

// Repite la lectura de eventos y el dibujo mientras la ventana siga abierta.
void DrawingWindowBase::run() {
    while (window_.isOpen()) {
        handle_events();
        if (window_.isOpen()) draw();
    }
}

void DrawingWindowBase::handle_events() {
    // Se procesan todos los eventos pendientes antes de redibujar la ventana.
    while (const std::optional event = window_.pollEvent()) {
        if (event->is<sf::Event::Closed>()) {
            window_.close();
        } else if (const auto* button = event->getIf<sf::Event::MouseButtonPressed>()) {
            // El lienzo y sus controles solo responden al botón izquierdo.
            if (button->button != sf::Mouse::Button::Left) {
                continue;
            }

            const int x = button->position.x;
            const int y = button->position.y;

            // El botón izquierdo inferior borra el dibujo y el estado del modo.
            if (x >= 32 && x < 244 && y >= 512 && y < 568) {
                image_.clear();
                clear_mode_state();

            // El botón derecho inferior ejecuta la acción del modo actual.
            } else if (x >= 268 && x < 480 && y >= 512 && y < 568) {
                handle_primary_action();

            // Los modos pueden responder a sus propios controles, como los labels.
            } else if (handle_mode_click(x, y)) {
                continue;

            // Si el clic cayó dentro del lienzo, empieza un trazo nuevo.
            } else if (x >= CANVAS_X && x < CANVAS_X + CANVAS_SIZE &&
                       y >= CANVAS_Y && y < CANVAS_Y + CANVAS_SIZE) {
                drawing_ = true;
                previous_x_ = previous_y_ = -1;
                paint_at(x, y);
            }
        } else if (event->is<sf::Event::MouseButtonReleased>()) {
            // Al soltar el mouse termina el trazo actual.
            drawing_ = false;
            previous_x_ = previous_y_ = -1;
        } else if (const auto* move = event->getIf<sf::Event::MouseMoved>()) {
            // Mientras se arrastra, se conectan las posiciones consecutivas.
            if (drawing_) paint_at(move->position.x, move->position.y);
        }
    }
}

void DrawingWindowBase::draw() {
    // Limpia el frame anterior antes de dibujar los elementos actuales.
    window_.clear(BACKGROUND_COLOR);

    // Dibuja el fondo del lienzo; cada pixel interno se representa más grande en pantalla.
    sf::RectangleShape canvas(sf::Vector2f(
        static_cast<float>(CANVAS_SIZE),
        static_cast<float>(CANVAS_SIZE)
    ));
    canvas.setPosition(sf::Vector2f(static_cast<float>(CANVAS_X), static_cast<float>(CANVAS_Y)));
    canvas.setFillColor(PAPER_COLOR);
    canvas.setOutlineColor(sf::Color(221, 211, 190));
    canvas.setOutlineThickness(2.0f);
    window_.draw(canvas);

    // Recorre la imagen y dibuja únicamente los pixeles que contienen tinta.
    for (std::size_t y = 0; y < image_.height(); ++y) {
        for (std::size_t x = 0; x < image_.width(); ++x) {
            if (image_.pixel(x, y) == 255) {
                continue;
            }

            sf::RectangleShape pixel(sf::Vector2f(4.0f, 4.0f));
            pixel.setPosition(sf::Vector2f(
                static_cast<float>(CANVAS_X + static_cast<int>(x) * CANVAS_SCALE),
                static_cast<float>(CANVAS_Y + static_cast<int>(y) * CANVAS_SCALE)
            ));
            pixel.setFillColor(INK_COLOR);
            window_.draw(pixel);
        }
    }

    // El botón para borrar es común a los dos modos.
    sf::RectangleShape clear_button(sf::Vector2f(212.0f, 56.0f));
    clear_button.setPosition(sf::Vector2f(32.0f, 512.0f));
    clear_button.setFillColor(CLEAR_BUTTON_COLOR);
    window_.draw(clear_button);
    draw_centered_text("Limpiar", 138.0f, 528.0f, 20, TEXT_COLOR);

    // La clase derivada dibuja sus controles y su información particular.
    draw_mode_panel();

    // Presenta el frame ya completo en pantalla.
    window_.display();
}

// Crea y dibuja un texto con la fuente compartida por la ventana.
void DrawingWindowBase::draw_text(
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

// Calcula el inicio del texto para centrarlo y luego lo dibuja.
void DrawingWindowBase::draw_centered_text(
    const std::string& value,
    float center_x,
    float y,
    unsigned int size,
    sf::Color color
) {
    sf::Text text(font_, value, size);
    const sf::FloatRect bounds = text.getLocalBounds();
    text.setPosition(sf::Vector2f(center_x - bounds.size.x / 2.0f - bounds.position.x, y));
    text.setFillColor(color);
    window_.draw(text);
}

// Usa el algoritmo de Bresenham para que el trazo no deje huecos entre eventos.
void DrawingWindowBase::draw_line(int x0, int y0, int x1, int y1, std::uint8_t value) {
    const int dx = std::abs(x1 - x0);
    const int sx = x0 < x1 ? 1 : -1;
    const int dy = -std::abs(y1 - y0);
    const int sy = y0 < y1 ? 1 : -1;
    int error = dx + dy;

    while (true) {
        // Pinta un pincel de 7x7 alrededor del punto actual.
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

        // Termina al llegar al último punto de la línea.
        if (x0 == x1 && y0 == y1) {
            break;
        }

        // Ajusta el siguiente punto horizontal, vertical o diagonal.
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

// Convierte la coordenada del mouse en la coordenada del pixel interno y pinta.
void DrawingWindowBase::paint_at(int x, int y) {
    const int px = (x - CANVAS_X) / CANVAS_SCALE;
    const int py = (y - CANVAS_Y) / CANVAS_SCALE;
    if (px < 0 || px >= IMAGE_SIZE || py < 0 || py >= IMAGE_SIZE) {
        // Reinicia el punto anterior para no unir trazos a través del borde.
        previous_x_ = previous_y_ = -1;
        return;
    }

    // Une este punto con el anterior; si es un trazo nuevo, pinta solo el punto.
    if (previous_x_ >= 0 && previous_y_ >= 0) draw_line(previous_x_, previous_y_, px, py, 0);
    else draw_line(px, py, px, py, 0);
    previous_x_ = px;
    previous_y_ = py;
}

PredictionWindow::PredictionWindow(NeuralNetwork& network, const std::string& model_path)
    : DrawingWindowBase(network, model_path, "NeuroTrace - prediccion"),
      predicted_digit_(0),
      probabilities_(10, 0.0),
      has_prediction_(false) {}

// El botón principal ejecuta una predicción para el dibujo actual.
void PredictionWindow::handle_primary_action() {
    predict();
}

// Reinicia el resultado visible cuando el usuario limpia el lienzo.
void PredictionWindow::clear_mode_state() {
    probabilities_ = Vector<double>(10, 0.0);
    predicted_digit_ = 0;
    has_prediction_ = false;
}

// El modo de predicción no tiene controles adicionales en su panel.
bool PredictionWindow::handle_mode_click(int, int) {
    return false;
}

// Convierte el dibujo a entrada de red y obtiene la clase más probable.
void PredictionWindow::predict() {
    // El preprocesador reduce la imagen a los 784 valores esperados por la red.
    const Vector<double> input = ImagePreprocessor::to_vector(image_);

    // La red genera puntuaciones (logits) y softmax las vuelve probabilidades.
    const Vector<double> logits = network_.forward_propagation(input);
    probabilities_ = softmax(logits);

    if (probabilities_.size() != 10) {
        throw DimensionError("(PredictionWindow::predict) El modelo debe devolver diez clases.");
    }

    // Busca el índice con el valor de probabilidad más alto.
    predicted_digit_ = 0;
    for (std::size_t i = 1; i < probabilities_.size(); ++i) {
        if (probabilities_[i] > probabilities_[predicted_digit_]) {
            predicted_digit_ = i;
        }
    }

    has_prediction_ = true;
    std::cout << "Predicción: " << predicted_digit_ << " (probabilidad "
              << probabilities_[predicted_digit_] * 100.0 << "%)\n";
}

// Dibuja los controles y resultados particulares del modo de predicción.
void PredictionWindow::draw_mode_panel() {
    sf::RectangleShape button(sf::Vector2f(212.0f, 56.0f));
    button.setPosition(sf::Vector2f(268.0f, 512.0f));
    button.setFillColor(PREDICT_BUTTON_COLOR);
    window_.draw(button);
    draw_centered_text("Predecir", 374.0f, 528.0f, 20, TEXT_COLOR);
    draw_text("Prediccion", 500.0f, 48.0f, 20, TEXT_COLOR);
    const std::string digit_value = has_prediction_
        ? std::to_string(predicted_digit_)
        : "-";
    sf::Text digit(font_, digit_value, 68);
    const sf::FloatRect bounds = digit.getLocalBounds();
    const float centered_x = 500.0f + (240.0f - bounds.size.x) / 2.0f - bounds.position.x;
    digit.setPosition(sf::Vector2f(centered_x, 58.0f));
    digit.setFillColor(BAR_COLOR);
    window_.draw(digit);
    // Muestra una barra y un porcentaje por cada uno de los diez dígitos.
    for (std::size_t i = 0; i < probabilities_.size(); ++i) {
        const float y = 150.0f + static_cast<float>(i) * 39.0f;
        draw_text(std::to_string(i), 500.0f, y, 18, TEXT_COLOR);
        sf::RectangleShape bg(sf::Vector2f(120.0f, 13.0f));
        bg.setPosition(sf::Vector2f(526.0f, y + 7.0f));
        bg.setFillColor(BAR_BACKGROUND);
        window_.draw(bg);

        const float bar_width = 120.0f * static_cast<float>(probabilities_[i]);
        sf::RectangleShape bar(sf::Vector2f(bar_width, 13.0f));
        bar.setPosition(sf::Vector2f(526.0f, y + 7.0f));
        bar.setFillColor(i == predicted_digit_ && has_prediction_ ? BAR_COLOR : PREDICT_BUTTON_COLOR);
        window_.draw(bar);
        std::ostringstream percent;
        percent << std::fixed << std::setprecision(1)
                << probabilities_[i] * 100.0 << '%';
        draw_text(percent.str(), 654.0f, y + 2.0f, 15, TEXT_COLOR);
    }
}

TrainingWindow::TrainingWindow(NeuralNetwork& network, const std::string& model_path)
    : DrawingWindowBase(network, model_path, "NeuroTrace - entrenamiento"),
      selected_label_(0),
      label_selected_(false),
      trained_examples_(0),
      last_loss_(0.0),
      has_training_result_(false),
      training_status_("Dibuja un ejemplo y elige el label.") {}

// El botón principal entrena con el dibujo y la etiqueta seleccionada.
void TrainingWindow::handle_primary_action() {
    train_example();
}

// Reinicia la etiqueta seleccionada al borrar, para evitar usarla por accidente.
void TrainingWindow::clear_mode_state() {
    selected_label_ = 0;
    label_selected_ = false;
    training_status_ = "Dibuja otro ejemplo y elige el label.";
}

// Revisa si el clic seleccionó alguno de los diez botones de etiqueta.
bool TrainingWindow::handle_mode_click(int x, int y) {
    for (std::size_t label = 0; label < 10; ++label) {
        const int column = static_cast<int>(label % 2);
        const int row = static_cast<int>(label / 2);
        const int button_x = LABEL_GRID_X + column * (LABEL_BUTTON_WIDTH + LABEL_COLUMN_GAP);
        const int button_y = LABEL_GRID_Y + row * (LABEL_BUTTON_HEIGHT + LABEL_ROW_GAP);

        if (x >= button_x && x < button_x + LABEL_BUTTON_WIDTH &&
            y >= button_y && y < button_y + LABEL_BUTTON_HEIGHT) {
            selected_label_ = label;
            label_selected_ = true;
            training_status_ = "Label seleccionado.";
            return true;
        }
    }
    return false;
}

// Dibuja los botones de etiquetas, el estado de entrenamiento y el botón principal.
void TrainingWindow::draw_mode_panel() {
    draw_centered_text(training_status_, WINDOW_WIDTH / 2.0f, 8.0f, 16, TEXT_COLOR);
    draw_text("Elige el label", 500.0f, 60.0f, 20, TEXT_COLOR);

    for (std::size_t label = 0; label < 10; ++label) {
        const int column = static_cast<int>(label % 2);
        const int row = static_cast<int>(label / 2);
        const float button_x = static_cast<float>(
            LABEL_GRID_X + column * (LABEL_BUTTON_WIDTH + LABEL_COLUMN_GAP)
        );
        const float button_y = static_cast<float>(
            LABEL_GRID_Y + row * (LABEL_BUTTON_HEIGHT + LABEL_ROW_GAP)
        );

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

    draw_text("N_entrenamiento: " + std::to_string(trained_examples_), 500.0f, 390.0f, 17, TEXT_COLOR);

    // Antes del primer ejemplo todavía no existe una pérdida que mostrar.
    std::ostringstream loss;
    if (has_training_result_) {
        loss << std::fixed << std::setprecision(4) << last_loss_;
    } else {
        loss << "--";
    }
    draw_text("Perdida: " + loss.str(), 500.0f, 422.0f, 17, TEXT_COLOR);

    sf::RectangleShape train_button(sf::Vector2f(212.0f, 56.0f));
    train_button.setPosition(sf::Vector2f(268.0f, 512.0f));
    train_button.setFillColor(PREDICT_BUTTON_COLOR);
    window_.draw(train_button);
    draw_centered_text("Entrenar", 374.0f, 528.0f, 20, TEXT_COLOR);
}

// Valida el dibujo y la etiqueta, actualiza la red y guarda el modelo.
void TrainingWindow::train_example() {
    if (!label_selected_) {
        training_status_ = "Elige un label primero.";
        return;
    }

    // Confirma que el usuario realmente haya dibujado algo en el lienzo.
    bool has_ink = false;
    for (std::size_t y = 0; y < image_.height() && !has_ink; ++y)
        for (std::size_t x = 0; x < image_.width(); ++x)
            if (image_.pixel(x, y) < 255) {
                has_ink = true;
                break;
            }

    if (!has_ink) {
        training_status_ = "Dibuja un numero primero.";
        return;
    }

    // Convierte la imagen, realiza una actualización y conserva el nuevo modelo.
    const Vector<double> input = ImagePreprocessor::to_vector(image_);
    last_loss_ = network_.train_epoch(input, selected_label_, LEARNING_RATE);
    ModelStorage::save(network_, model_path_);

    // Actualiza la información visible de la ventana.
    ++trained_examples_;
    has_training_result_ = true;
    training_status_ = "Ejemplo entrenado y guardado.";
    std::cout << "Ejemplo " << trained_examples_ << " entrenado con label " << selected_label_
              << ", perdida: " << last_loss_ << '\n';
}
