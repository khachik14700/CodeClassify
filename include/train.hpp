#pragma once
#include "types.hpp"
#include "encoder.hpp"
#include "model.hpp"
#include "dataset.hpp"
#include "evaluate.hpp"
#include <algorithm>
#include <cmath>
#include <fstream>
#include <iostream>
#include <random>
#include <span>
#include <stdexcept>
#include <string>

void train(const fs::path& root,const std::string& path,std::string mode,std::string method);
