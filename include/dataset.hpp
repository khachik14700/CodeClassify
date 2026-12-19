#pragma once
#include "types.hpp"
#include "encoder.hpp"
#include <algorithm>
#include <array>
#include <filesystem>
#include <fstream>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;
constexpr std::array names{"csharp","java","javascript","python"};
constexpr std::array display_names{"C#","Java","JavaScript","Python"};
constexpr size_t K = names.size();

struct Documents {
    std::vector<std::string> texts;
    std::vector<size_t> labels;

    void add(const fs::path& path, size_t label);
    std::vector<Sample> transform(const Encoder& enc) const;
};

void read_split(const fs::path& root, Documents& data, Documents* validation=nullptr);
