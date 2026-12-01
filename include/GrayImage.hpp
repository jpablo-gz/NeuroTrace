#ifndef GRAYIMAGE_HPP
#define GRAYIMAGE_HPP

#include "NeuroTraceError.hpp"
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

class GrayImage {
private:
    std::size_t width_;
    std::size_t height_;
    std::vector<std::uint8_t> pixels_;

public:
    // Crea una imagen en escala de grises inicializada en blanco.
    GrayImage(std::size_t width, std::size_t height):
        width_(width),
        height_(height),
        pixels_(width * height, 255) {
        if (width == 0 || height == 0) {
            throw DimensionError(
                "(GrayImage::GrayImage) Las dimensiones deben ser mayores a cero."
            );
        }
    }

    // Devuelve el ancho de la imagen.
    std::size_t width() const {
        return width_;
    }

    // Devuelve el alto de la imagen.
    std::size_t height() const {
        return height_;
    }

    // Devuelve el valor del pixel en la posición indicada.
    std::uint8_t pixel(std::size_t x, std::size_t y) const {
        if (x >= width_ || y >= height_) {
            throw IndexError(
                "(GrayImage::pixel) La posición está fuera de la imagen."
            );
        }

        return pixels_[y * width_ + x];
    }

    // Cambia el valor del pixel en la posición indicada.
    void set_pixel(std::size_t x, std::size_t y, std::uint8_t value) {
        if (x >= width_ || y >= height_) {
            throw IndexError(
                "(GrayImage::set_pixel) La posición está fuera de la imagen."
            );
        }

        pixels_[y * width_ + x] = value;
    }

    // Limpia la imagen y deja todos sus pixeles en blanco.
    void clear() {
        std::fill(pixels_.begin(), pixels_.end(), 255);
    }
};

#endif // GRAYIMAGE_HPP
