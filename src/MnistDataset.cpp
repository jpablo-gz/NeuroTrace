#include "MnistDataset.hpp"

#include <fstream>
#include <limits>
#include <utility>

// Lee un entero de 32 bits guardado en orden big-endian.
static std::uint32_t read_u32_be(std::ifstream& file) {
    unsigned char bytes[4]{};
    file.read(reinterpret_cast<char*>(bytes), 4);

    if (!file) {
        throw InvalidInputError(
            "(read_u32_be) Archivo IDX incompleto o dañado."
        );
    }

    return (static_cast<std::uint32_t>(bytes[0]) << 24) | (static_cast<std::uint32_t>(bytes[1]) << 16) |
           (static_cast<std::uint32_t>(bytes[2]) << 8) | static_cast<std::uint32_t>(bytes[3]);
}

// Cuenta los bytes pendientes para validar el archivo antes de reservar memoria.
static std::uint64_t remaining_bytes(std::ifstream& file) {
    const std::streampos current = file.tellg();

    if (current == std::streampos(-1)) {
        throw InvalidInputError(
            "(remaining_bytes) Posición de archivo inválida."
        );
    }

    file.seekg(0, std::ios::end);
    const std::streampos end = file.tellg();
    file.seekg(current);

    if (!file || end == std::streampos(-1) || end < current) {
        throw InvalidInputError(
            "(remaining_bytes) No se pudo determinar el tamaño del archivo IDX."
        );
    }

    return static_cast<std::uint64_t>(end - current);
}

void MnistDataset::load(const std::string& images_path, const std::string& labels_path) {
    // Abrimos los archivos IDX ya descomprimidos en modo binario.
    std::ifstream images_file(images_path, std::ios::binary);
    std::ifstream labels_file(labels_path, std::ios::binary);

    if (!images_file) {
        throw InvalidInputError(
            "(MnistDataset::load) No se pudo abrir el archivo de imágenes."
        );
    }

    if (!labels_file) {
        throw InvalidInputError(
            "(MnistDataset::load) No se pudo abrir el archivo de etiquetas."
        );
    }

    // Leemos y validamos los encabezados de ambos archivos.
    const std::uint32_t images_magic = read_u32_be(images_file);
    const std::uint32_t image_count = read_u32_be(images_file);
    const std::uint32_t rows = read_u32_be(images_file);
    const std::uint32_t columns = read_u32_be(images_file);

    const std::uint32_t labels_magic = read_u32_be(labels_file);
    const std::uint32_t label_count = read_u32_be(labels_file);

    if (images_magic != 2051 || labels_magic != 2049) {
        throw InvalidInputError(
            "(MnistDataset::load) Los archivos no tienen el formato IDX esperado."
        );
    }

    if (image_count == 0 || image_count != label_count) {
        throw DimensionError(
            "(MnistDataset::load) La cantidad de imágenes y etiquetas no coincide."
        );
    }

    if (rows != 28 || columns != 28) {
        throw DimensionError(
            "(MnistDataset::load) Las imágenes MNIST deben medir 28 por 28 píxeles."
        );
    }

    // Calculamos la cantidad de bytes necesaria y evitamos desbordamiento.
    const std::size_t image_rows = rows;
    const std::size_t image_columns = columns;
    const std::size_t count = image_count;

    if (image_rows > std::numeric_limits<std::size_t>::max() / image_columns) {
        throw DimensionError(
            "(MnistDataset::load) Las dimensiones de imagen son demasiado grandes."
        );
    }

    const std::size_t image_size = image_rows * image_columns;

    if (count > std::numeric_limits<std::size_t>::max() / image_size) {
        throw DimensionError(
            "(MnistDataset::load) La cantidad de imágenes es demasiado grande."
        );
    }

    const std::size_t pixel_count = count * image_size;

    if (pixel_count > static_cast<std::size_t>(std::numeric_limits<std::streamsize>::max())) {
        throw DimensionError(
            "(MnistDataset::load) El archivo de imágenes es demasiado grande."
        );
    }

    // Comprobamos el tamaño real antes de reservar memoria para los datos.
    if (remaining_bytes(images_file) != pixel_count || remaining_bytes(labels_file) != count) {
        throw InvalidInputError(
            "(MnistDataset::load) El tamaño de los archivos no coincide con sus encabezados."
        );
    }

    // Cargamos los píxeles y las etiquetas en memoria temporal.
    std::vector<std::uint8_t> loaded_images(pixel_count);
    std::vector<std::uint8_t> loaded_labels(count);

    images_file.read(
        reinterpret_cast<char*>(loaded_images.data()),
        static_cast<std::streamsize>(loaded_images.size())
    );

    if (!images_file) {
        throw InvalidInputError(
            "(MnistDataset::load) Faltan píxeles en el archivo de imágenes."
        );
    }

    labels_file.read(
        reinterpret_cast<char*>(loaded_labels.data()),
        static_cast<std::streamsize>(loaded_labels.size())
    );

    if (!labels_file) {
        throw InvalidInputError(
            "(MnistDataset::load) Faltan etiquetas en el archivo de etiquetas."
        );
    }

    // Verificamos que todas las etiquetas representen dígitos del 0 al 9.
    for (const std::uint8_t label : loaded_labels) {
        if (label > 9) {
            throw InvalidInputError(
                "(MnistDataset::load) Se encontró una etiqueta fuera del rango de 0 a 9."
            );
        }
    }

    // Reemplazamos el contenido solo cuando ambos archivos son válidos.
    images_ = std::move(loaded_images);
    labels_ = std::move(loaded_labels);
    rows_ = image_rows;
    columns_ = image_columns;
}

std::size_t MnistDataset::size() const {
    return labels_.size();
}

Vector<double> MnistDataset::get_image(std::size_t index) const {
    if (index >= size()) {
        throw IndexError(
            "(MnistDataset::get_image) Índice fuera del rango del dataset."
        );
    }

    // Aplanamos la imagen por filas y normalizamos cada píxel a 0..1.
    const std::size_t image_size = rows_ * columns_;
    const std::size_t start = index * image_size;
    Vector<double> image(image_size);

    for (std::size_t i = 0; i < image_size; ++i) {
        image[i] = static_cast<double>(images_[start + i]) / 255.0;
    }

    return image;
}

std::size_t MnistDataset::get_label(std::size_t index) const {
    if (index >= size()) {
        throw IndexError(
            "(MnistDataset::get_label) Índice fuera del rango del dataset."
        );
    }

    return labels_[index];
}

std::size_t MnistDataset::rows() const {
    return rows_;
}

std::size_t MnistDataset::columns() const {
    return columns_;
}
