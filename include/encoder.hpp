#pragma once
#include "types.hpp"
#include <algorithm>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <map>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

class Encoder {
    std::unordered_map<std::string, size_t> index;
    Vector idf;
public:
    void fit(const std::vector<std::string>& texts, bool tfidf);
    Sparse encode(std::string_view text) const;
    size_t size() const { return idf.size(); }
    void save(std::ostream&) const;
    static Encoder load(std::istream&);
};
