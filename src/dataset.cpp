#include "dataset.hpp"

void Documents::add(const fs::path& path, size_t label) {
    std::ifstream file(path,std::ios::binary);
    std::ostringstream buf;
    if (!file || !(buf << file.rdbuf())) throw std::runtime_error("Cannot read "+path.string());
    texts.push_back(buf.str());
    labels.push_back(label);
}

std::vector<Sample> Documents::transform(const Encoder& enc) const {
    std::vector<Sample> rows;
    for (size_t i=0; i<texts.size(); ++i)
        rows.push_back({enc.encode(texts[i]),labels[i]});
    return rows;
}

void read_split(const fs::path& root, Documents& data, Documents* validation) {
    std::mt19937 rng(42);
    for (size_t k=0; k<K; ++k) {
        std::vector<fs::path> files;
        for (auto& f : fs::directory_iterator(root/names[k]))
            if (f.is_regular_file() && f.path().extension()==".txt") files.push_back(f.path());
        if (files.size() < 5) throw std::runtime_error("Too few questions in "+root.string());
        std::sort(files.begin(),files.end());
        std::shuffle(files.begin(),files.end(),rng);
        for (size_t i=0; i<files.size(); ++i) {
            auto& dest = validation && i<files.size()/5 ? *validation : data;
            dest.add(files[i],k);
        }
    }
}
