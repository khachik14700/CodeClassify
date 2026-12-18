#include "encoder.hpp"

static std::map<std::string,int> counts(std::string_view text) {
    std::map<std::string,int> result;
    std::string word;
    auto flush = [&] {
        if (!word.empty() && word != "blank") ++result[word];
        word.clear();
    };
    for (char c : text) {
        if (c >= 'A' && c <= 'Z') c += 'a' - 'A';
        if ((c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') || c == '_')
            word += c;
        else flush();
    }
    flush();
    return result;
}

void Encoder::fit(const std::vector<std::string>& texts, bool tfidf) {
    std::unordered_map<std::string,size_t> df;
    for (const auto& text : texts)
        for (const auto& entry : counts(text)) ++df[entry.first];
    std::vector<std::pair<std::string,size_t>> terms(df.begin(),df.end());
    std::sort(terms.begin(),terms.end(),[](const auto& a,const auto& b) {
        return a.second != b.second ? a.second > b.second : a.first < b.first;
    });
    if (terms.empty()) throw std::runtime_error("No training tokens");
    index.clear();
    idf.clear();
    for (const auto& [word,freq] : terms) {
        if (size() == 10000) break;
        index.emplace(word,size());
        idf.push_back(tfidf ? 1 + std::log((texts.size()+1.0)/(freq+1.0)) : 1);
    }
}

Sparse Encoder::encode(std::string_view text) const {
    Sparse x;
    double norm = 0;
    for (const auto& [word,n] : counts(text)) {
        auto it = index.find(word);
        if (it == index.end()) continue;
        double value = n * idf[it->second];
        x.emplace_back(it->second,value);
        norm += value * value;
    }
    if (norm > 0)
        for (auto& item : x) item.second /= std::sqrt(norm);
    return x;
}

void Encoder::save(std::ostream& out) const {
    out << "SO1 " << size() << '\n' << std::setprecision(17);
    std::vector<std::string> words(size());
    for (auto& [word,i] : index) words[i] = word;
    for (size_t i=0; i<size(); ++i) out << words[i] << ' ' << idf[i] << '\n';
}

Encoder Encoder::load(std::istream& in) {
    Encoder enc;
    std::string tag,word;
    size_t n;
    if (!(in >> tag >> n) || tag!="SO1" || !n || n>10000)
        throw std::runtime_error("Invalid model header");
    enc.idf.resize(n);
    for (size_t i=0; i<n; ++i)
        if (!(in >> word >> enc.idf[i]) || !std::isfinite(enc.idf[i]) ||
            enc.idf[i]<=0 || !enc.index.emplace(word,i).second)
            throw std::runtime_error("Invalid vocabulary");
    return enc;
}
