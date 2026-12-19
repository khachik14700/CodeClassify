#pragma once
#include <cstddef>
#include <utility>
#include <vector>

using std::size_t;
using Sparse = std::vector<std::pair<size_t, double>>;
using Vector = std::vector<double>;
struct Sample { Sparse x; size_t label; };
