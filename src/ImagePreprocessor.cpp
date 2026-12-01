#include "ImagePreprocessor.hpp"

Vector<double> ImagePreprocessor::to_vector(const GrayImage& image) {
    constexpr std::size_t source_width = 112;
    constexpr std::size_t source_height = 112;
    constexpr std::size_t scale = 4;
    constexpr std::size_t output_width = source_width / scale;
    constexpr std::size_t output_height = source_height / scale;

    if (image.width() != source_width || image.height() != source_height) {
        throw DimensionError(
            "(ImagePreprocessor::to_vector) La imagen debe medir 112x112 pixeles."
        );
    }

    // Cada pixel de salida promedia un bloque 4x4 de la imagen dibujada.
    Vector<double> input(output_width * output_height);

    for (std::size_t output_y = 0; output_y < output_height; ++output_y) {
        for (std::size_t output_x = 0; output_x < output_width; ++output_x) {
            unsigned int pixel_sum = 0;

            for (std::size_t y = 0; y < scale; ++y) {
                for (std::size_t x = 0; x < scale; ++x) {
                    pixel_sum += image.pixel(output_x * scale + x, output_y * scale + y);
                }
            }

            const double average_gray = static_cast<double>(pixel_sum) / (scale * scale);
            const std::size_t index = output_y * output_width + output_x;

            // Invierte el contraste: el papel claro queda en cero y el trazo oscuro en uno.
            input[index] = (255.0 - average_gray) / 255.0;
        }
    }

    return input;
}
