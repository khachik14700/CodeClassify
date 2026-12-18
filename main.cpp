#include "encoder.hpp"
#include "math.hpp"
#include "model.hpp"
#include "dataset.hpp"
#include "evaluate.hpp"
#include "train.hpp"
#include "help.hpp"
#include <exception>
#include <fstream>
#include <iostream>
#include <string_view>

int main(int argc,char** argv) try {
    if (argc==2 && (std::string_view(argv[1])=="help" || std::string_view(argv[1])=="-h"
                    || std::string_view(argv[1])=="--help")) {
        print_help();
    } else if (argc>=4 && argc<=6 && std::string_view(argv[1])=="train") {
        train(argv[2],argv[3],argc>4?argv[4]:"tfidf",argc>5?argv[5]:"mini");
    } else if (argc==4 && (std::string_view(argv[1])=="test" || std::string_view(argv[1])=="predict")) {
        std::ifstream in(argv[2]);
        auto enc=Encoder::load(in);
        auto m=Model::load(in,enc.size(),K);
        if (std::string_view(argv[1])=="test") {
            Documents docs;
            read_split(fs::path(argv[3])/"test",docs);
            evaluate(m,docs.transform(enc),true);
        } else {
            auto x=enc.encode(argv[3]);
            if (x.empty()) throw std::runtime_error("No known tokens in question");
            auto p=softmax(m.scores(x));
            std::cout << "\nPrediction: " << display_names[m.predict(x)] << "\n\n";
            for (size_t k=0; k<K; ++k) std::cout << display_names[k] << " " << p[k]*100 << "%\n";
        }
    } else {
        print_usage();
        return 2;
    }
    return 0;
} catch (const std::exception& e) {
    std::cerr << "Error: " << e.what() << '\n';
    return 1;
}
