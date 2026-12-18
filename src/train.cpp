#include "train.hpp"

void train(const fs::path& root,const std::string& path,std::string mode,std::string method) {
    if (mode!="bow" && mode!="tfidf") throw std::invalid_argument("Choose bow or tfidf");
    if (method!="sgd" && method!="mini" && method!="batch")
        throw std::invalid_argument("Choose sgd, mini or batch");
    Documents trainDocs,valDocs;
    read_split(root/"train",trainDocs,&valDocs);
    Encoder enc;
    enc.fit(trainDocs.texts,mode=="tfidf");
    auto rows=trainDocs.transform(enc), val=valDocs.transform(enc);
    Model m(enc.size(),K), best=m;
    size_t batch=method=="sgd" ? 1 : method=="mini" ? 32 : rows.size();
    double rate=method=="sgd" ? 0.15 : method=="mini" ? 2.0 : 5.0;
    int epochs=method=="batch" ? 200 : 20;
    std::cout << "Train=" << rows.size() << " features=" << enc.size()
         << " batch=" << batch << " rate=" << rate << std::endl;
    std::mt19937 rng(42);
    double minimum=INFINITY;
    for (int epoch=1; epoch<=epochs; ++epoch) {
        std::shuffle(rows.begin(),rows.end(),rng);
        for (size_t i=0; i<rows.size(); i+=batch)
            m.update(std::span<const Sample>(rows).subspan(i,std::min(batch,rows.size()-i)),rate);
        std::cout << "Epoch " << epoch << " validation";
        double value=evaluate(m,val);
        if (!std::isfinite(value)) throw std::runtime_error("Loss diverged");
        if (value<minimum) {
            minimum=value;
            best=m;
        }
    }
    std::ofstream out;
    out.exceptions(std::ios::failbit | std::ios::badbit);
    out.open(path);
    enc.save(out);
    best.save(out);
    out.close();
    std::cout << "Saved " << path << " validation loss=" << minimum << '\n';
}
