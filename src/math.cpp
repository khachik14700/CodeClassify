#include "math.hpp"

Vector softmax(Vector z) {
    if (z.empty()) throw std::invalid_argument("Empty logits");
    double peak = *std::max_element(z.begin(),z.end());
    double sum = 0;
    for (double& v : z) sum += (v = std::exp(v-peak));
    for (double& v : z) v /= sum;
    return z;
}

double loss(const Vector& z, size_t label) {
    double target = z.at(label);
    double peak = *std::max_element(z.begin(),z.end());
    double sum = 0;
    for (double v : z) sum += std::exp(v-peak);
    return (peak-target)+std::log(sum);
}
