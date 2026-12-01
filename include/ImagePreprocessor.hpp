#ifndef IMAGEPREPROCESSOR_HPP
#define IMAGEPREPROCESSOR_HPP

#include "GrayImage.hpp"
#include "Vector.hpp"

class ImagePreprocessor {
public:
    // Reduce una imagen de 112x112 a 28x28 y devuelve 784 valores entre 0 y 1.
    static Vector<double> to_vector(const GrayImage& image);
};

#endif // IMAGEPREPROCESSOR_HPP
