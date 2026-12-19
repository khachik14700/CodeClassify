#pragma once
#include "types.hpp"
#include <algorithm>
#include <cmath>
#include <stdexcept>

Vector softmax(Vector logits);
double loss(const Vector& logits, size_t label);
