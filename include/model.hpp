#pragma once
#include "types.hpp"
#include "math.hpp"
#include <algorithm>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <span>
#include <stdexcept>
#include <vector>

class Model {
    Vector weights, bias;
public:
    Model(size_t features, size_t classes);
    Vector scores(const Sparse&) const;
    size_t predict(const Sparse&) const;
    void update(std::span<const Sample> batch, double rate);
    void save(std::ostream&) const;
    static Model load(std::istream&, size_t features, size_t classes);
};
