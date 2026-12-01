#include "ModelStorage.hpp"

constexpr char FILE_MAGIC[] = "NTRACE01";
constexpr std::uint32_t FORMAT_VERSION = 1;

// Funciones auxiliares --------------------------------------------------------------------------

template <typename UInt>
static void write_unsigned_le(std::ofstream& file, UInt value) {
    static_assert(std::is_unsigned_v<UInt>);

    // Escribimos primero el byte menos significativo para fijar little-endian.
    for (std::size_t i = 0; i < sizeof(UInt); ++i) {
        const unsigned char byte = static_cast<unsigned char>(value & 0xFFu);
        file.put(static_cast<char>(byte));
        value >>= 8;

        if (!file) {
            throw InvalidInputError(
                "(ModelStorage::save) Error de escritura."
            );
        }
    }
}

template <typename UInt>
static UInt read_unsigned_le(std::ifstream& file) {
    static_assert(std::is_unsigned_v<UInt>);

    UInt value = 0;

    // Reconstruimos el entero leyendo primero el byte menos significativo.
    for (std::size_t i = 0; i < sizeof(UInt); ++i) {
        const int next_byte = file.get();

        if (next_byte == std::char_traits<char>::eof()) {
            throw InvalidInputError(
                "(ModelStorage::load) Archivo incompleto o dañado."
            );
        }

        const UInt byte = static_cast<unsigned char>(next_byte);
        value |= byte << (i * 8);
    }

    return value;
}

template <typename T>
static void write_value(std::ofstream& file, const T& value) {
    if constexpr (std::is_same_v<T, double>) {
        static_assert(sizeof(double) == sizeof(std::uint64_t));
        static_assert(std::numeric_limits<double>::is_iec559);

        // Convertimos double a sus bits IEEE 754 y guardamos esos bits en little-endian.
        std::uint64_t bits = 0;
        std::memcpy(&bits, &value, sizeof(bits));
        write_unsigned_le(file, bits);
    } else {
        static_assert(std::is_unsigned_v<T>);
        write_unsigned_le(file, value);
    }
}

template <typename T>
static T read_value(std::ifstream& file) {
    if constexpr (std::is_same_v<T, double>) {
        static_assert(sizeof(double) == sizeof(std::uint64_t));
        static_assert(std::numeric_limits<double>::is_iec559);

        // Leemos los bits little-endian y los reconstruimos como double IEEE 754.
        const std::uint64_t bits = read_unsigned_le<std::uint64_t>(file);
        double value = 0.0;
        std::memcpy(&value, &bits, sizeof(value));
        return value;
    } else {
        static_assert(std::is_unsigned_v<T>);
        return read_unsigned_le<T>(file);
    }
}

static std::size_t to_size_t(std::uint64_t value) {

    if (value > std::numeric_limits<std::size_t>::max()){
        throw InvalidInputError(
            "(ModelStorage::load) Dimensión demasiado grande."
        );
    }

    return static_cast<std::size_t>(value);
}

static std::uint64_t remaining_bytes(std::ifstream& file) {

    const auto current = file.tellg();

    file.seekg(0, std::ios::end);
    const auto end = file.tellg();

    file.seekg(current);

    if (!file || current < 0 || end < current) {
        throw InvalidInputError(
            "(ModelStorage::load) Posición de archivo inválida."
        );
    }

    return static_cast<std::uint64_t>(end - current);
}

static double validate_parameter(double value) {

    if (!std::isfinite(value)) {
        throw InvalidInputError(
            "(validate_parameter) Parámetro no finito."
        );
    }

    return value;
}

// Guardar modelo --------------------------------------------------------------------------------

void ModelStorage::save(const NeuralNetwork& network, const std::string& file_path) {

    if (network.layers_.empty()) {
        throw InvalidInputError(
            "(ModelStorage::save) La red no tiene capas."
        );
    }

    const std::filesystem::path path(file_path);

    if (path.empty()) {
        throw InvalidInputError(
            "(ModelStorage::save) Ruta vacía."
        );
    }

    if (path.has_parent_path()) {
        std::error_code error;
        std::filesystem::create_directories(path.parent_path(), error);

        if (error) {
            throw InvalidInputError(
                "(ModelStorage::save) No se pudo crear el directorio."
            );
        }
    }

    std::ofstream file(path, std::ios::binary | std::ios::trunc);

    if (!file) {
        throw InvalidInputError(
            "(ModelStorage::save) No se pudo abrir el archivo."
        );
    }

    // Encabezado

    file.write(FILE_MAGIC, sizeof(FILE_MAGIC) - 1);

    write_value(file, FORMAT_VERSION);
    write_value(file, static_cast<std::uint64_t>(network.input_size_));
    write_value(file, static_cast<std::uint64_t>(network.layers_.size()));

    // Capas

    for (const auto& layer : network.layers_) {
        write_value(file, static_cast<std::uint64_t>(layer.input_size_));
        write_value(file, static_cast<std::uint64_t>(layer.neuronsCount_));
        write_value(file, static_cast<std::uint32_t>(layer.activation_));

        for (std::size_t row = 0; row < layer.neuronsCount_; ++row) {
            for (std::size_t col = 0; col < layer.input_size_; ++col) {
                write_value( file, validate_parameter(layer.weights_(row, col)));
            }
        }

        for (std::size_t i = 0; i < layer.neuronsCount_; ++i) {
            write_value(file, validate_parameter(layer.biases_[i]));
        }
    }

    file.close();

    if (!file) {
        throw InvalidInputError(
            "(ModelStorage::save) No se pudo finalizar la escritura."
        );
    }
}

// Cargar modelo -------------------------------------------------------------------------------

NeuralNetwork ModelStorage::load(const std::string& file_path) {
    std::ifstream file(file_path, std::ios::binary);

    if (!file) {
        throw InvalidInputError(
            "(ModelStorage::load) No se pudo abrir el archivo."
        );
    }

    // Encabezado

    char magic[sizeof(FILE_MAGIC) - 1]{};

    if (!file.read(magic, sizeof(magic)) || std::memcmp(magic, FILE_MAGIC, sizeof(magic)) != 0) {
        throw InvalidInputError(
            "(ModelStorage::load) Formato de archivo inválido."
        );
    }

    if (read_value<std::uint32_t>(file) != FORMAT_VERSION) {
        throw InvalidInputError(
            "(ModelStorage::load) Versión incompatible."
        );
    }

    const auto input_size = to_size_t(read_value<std::uint64_t>(file));
    const auto layer_count = to_size_t(read_value<std::uint64_t>(file));

    if (input_size == 0 || layer_count == 0) {
        throw InvalidInputError(
            "(ModelStorage::load) Arquitectura inválida."
        );
    }

    NeuralNetwork network(input_size);
    std::size_t expected_input = input_size;

    // Capas

    for (std::size_t i = 0; i < layer_count; ++i) {
        const auto layer_input = to_size_t(read_value<std::uint64_t>(file));
        const auto neurons = to_size_t(read_value<std::uint64_t>(file));
        const auto activation_raw = read_value<std::uint32_t>(file);

        if (layer_input != expected_input || neurons == 0) {
            throw InvalidInputError(
                "(ModelStorage::load) Dimensiones incompatibles."
            );
        }

        if (activation_raw > static_cast<std::uint32_t>(ActivationType::LINEAR)) {
            throw InvalidInputError(
                "(ModelStorage::load) Activación desconocida."
            );
        }

        // Validar dimensiones antes de reservar memoria.

        const auto available = remaining_bytes(file) / sizeof(double);

        if (neurons > available || layer_input > (available - neurons) / neurons ||
            layer_input > std::numeric_limits<std::size_t>::max() / neurons) {
            throw InvalidInputError(
                "(ModelStorage::load) Dimensiones excesivas o datos incompletos."
            );
        }

        network.add_layer(neurons, static_cast<ActivationType>(activation_raw));

        auto& layer = network.layers_.back();

        for (std::size_t row = 0; row < neurons; ++row) {
            for (std::size_t col = 0; col < layer_input; ++col) {
                layer.weights_(row, col) =
                    validate_parameter(read_value<double>(file));
            }
        }

        for (std::size_t j = 0; j < neurons; ++j) {
            layer.biases_[j] =
                validate_parameter(read_value<double>(file));
        }

        expected_input = neurons;
    }

    if (file.peek() != std::char_traits<char>::eof() || file.bad()) {
        throw InvalidInputError(
            "(ModelStorage::load) Archivo inválido o con datos sobrantes."
        );
    }

    return network;
}
