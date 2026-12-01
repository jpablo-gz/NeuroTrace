#ifndef MNISTDATASET_HPP
#define MNISTDATASET_HPP

#include "NeuroTraceError.hpp"
#include "Vector.hpp"
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

class MnistDataset {
private:
    // Las imágenes se guardan juntas como bytes para reducir memoria.
    std::vector<std::uint8_t> images_;
    std::vector<std::uint8_t> labels_;
    std::size_t rows_;
    std::size_t columns_;

public:
    // Crea un dataset vacío que se llena con load.
    MnistDataset(): rows_(0), columns_(0) {}

    // Lee imágenes y etiquetas desde archivos IDX descomprimidos.
    void load(const std::string& images_path, const std::string& labels_path);

    // Devuelve la cantidad de ejemplos cargados.
    std::size_t size() const;

    // Devuelve una imagen aplanada y normalizada entre 0 y 1.
    Vector<double> get_image(std::size_t index) const;

    // Devuelve la etiqueta del ejemplo, entre 0 y 9.
    std::size_t get_label(std::size_t index) const;

    // Devuelve las dimensiones de cada imagen.
    std::size_t rows() const;
    std::size_t columns() const;
};

#endif // MNISTDATASET_HPP
