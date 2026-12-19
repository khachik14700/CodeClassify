#pragma once
#include "types.hpp"
#include "math.hpp"
#include "model.hpp"
#include "dataset.hpp"
#include <iomanip>
#include <iostream>
#include <vector>

double evaluate(const Model& m,const std::vector<Sample>& rows,bool report=false);
