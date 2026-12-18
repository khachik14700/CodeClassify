#include "model.hpp"

Model::Model(size_t features, size_t classes)
    : weights(features*classes), bias(classes) {
    if (!features || !classes) throw std::invalid_argument("Invalid dimensions");
}

Vector Model::scores(const Sparse& x) const {
    Vector z = bias;
    for (auto [i,v] : x) {
        if (i >= weights.size()/bias.size()) throw std::out_of_range("Feature index");
        for (size_t k=0; k<z.size(); ++k) z[k] += weights[i*z.size()+k]*v;
    }
    return z;
}

size_t Model::predict(const Sparse& x) const {
    auto z = scores(x);
    return std::max_element(z.begin(),z.end())-z.begin();
}

void Model::update(std::span<const Sample> batch, double rate) {
    if (batch.empty()) throw std::invalid_argument("Empty batch");
    std::vector<Vector> errors;
    errors.reserve(batch.size());
    for (auto& s : batch) {
        errors.push_back(softmax(scores(s.x)));
        errors.back().at(s.label) -= 1;
    }
    double scale = rate/batch.size();
    for (size_t j=0; j<batch.size(); ++j) {
        for (size_t k=0; k<bias.size(); ++k) {
            double delta = scale*errors[j][k];
            bias[k] -= delta;
            for (auto [i,v] : batch[j].x) weights[i*bias.size()+k] -= delta*v;
        }
    }
}

void Model::save(std::ostream& out) const {
    out << std::setprecision(17);
    for (double v : bias) out << v << '\n';
    for (double v : weights) out << v << '\n';
}

Model Model::load(std::istream& in, size_t features, size_t classes) {
    Model m(features,classes);
    for (auto vec : {&m.bias,&m.weights})
        for (double& v : *vec)
            if (!(in >> v) || !std::isfinite(v)) throw std::runtime_error("Invalid parameters");
    return m;
}
