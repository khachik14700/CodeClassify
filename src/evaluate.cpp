#include "evaluate.hpp"

double evaluate(const Model& m,const std::vector<Sample>& rows,bool report) {
    size_t matrix[K][K]{}, correct=0;
    double total=0;
    for (auto& s : rows) {
        auto prediction = m.predict(s.x);
        ++matrix[s.label][prediction];
        correct += prediction==s.label;
        total += loss(m.scores(s.x),s.label);
    }
    if (!report) {
        std::cout << " n=" << rows.size() << " accuracy=" << 100.0*correct/rows.size()
             << "% loss=" << total/rows.size() << '\n';
        return total/rows.size();
    }
    std::ios format(nullptr);
    format.copyfmt(std::cout);
    std::cout << std::fixed
              << "\nTest questions: " << rows.size() << '\n'
              << "Accuracy:       " << std::setprecision(2) << 100.0*correct/rows.size() << "%\n"
              << "Loss:           " << std::setprecision(4) << total/rows.size() << "\n\n"
              << "Confusion matrix (rows: actual, columns: predicted)\n\n"
              << std::setw(10) << "";
    for (size_t j=0; j<K; ++j) std::cout << std::setw(12) << display_names[j];
    std::cout << std::setw(10) << "F1" << '\n';
    double macro=0;
    for (size_t k=0; k<K; ++k) {
        std::cout << std::left << std::setw(10) << display_names[k] << std::right;
        size_t denominator=0;
        for (size_t j=0; j<K; ++j) {
            std::cout << std::setw(12) << matrix[k][j];
            denominator += matrix[k][j]+matrix[j][k];
        }
        double f1 = denominator ? 2.0*matrix[k][k]/denominator : 0;
        macro += f1;
        std::cout << std::setw(10) << f1 << '\n';
    }
    std::cout << "\nMacro F1:       " << macro/K << '\n';
    std::cout.copyfmt(format);
    return total/rows.size();
}
