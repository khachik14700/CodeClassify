#include "types.hpp"
#include "encoder.hpp"
#include "math.hpp"
#include "model.hpp"
#include <cmath>
#include <iostream>
#include <numeric>
#include <sstream>
#include <stdexcept>
using namespace std;

void check(bool ok) {
    if (!ok) throw runtime_error("Test failed");
}
void near(double a,double b) { check(abs(a-b)<1e-7); }

int main() {
    for (size_t k : {3,4}) {
        Vector zeros(k);
        near(loss(zeros,0),log(k));
        for (double p : softmax(zeros)) near(p,1.0/k);
    }
    auto p=softmax({10000,9999,-10000});
    near(accumulate(p.begin(),p.end(),0.0),1);
    near(loss({10000,-10000},1),20000);

    Model m(3,3);
    vector<Sample> rows{
        {{{0,4},{1,2},{2,6}},0},
        {{{0,2},{1,1}},1},
        {{{0,2},{1,3},{2,-3}},2}
    };
    for (auto& row : rows) m.update(span<const Sample>(&row,1),0.1);
    check(m.predict({{0,2},{1,3},{2,5}})==0);
    check(m.predict({{0,5},{1,2},{2,1}})==0);
    check(m.predict({{0,2},{1,3},{2,-1}})==2);
    near(m.scores({})[0],-0.007655522210602809);
    near(m.scores({{0,2},{1,3},{2,5}})[0],2.5340224848679425);
    Model repeat(3,3);
    for (auto& row : rows) repeat.update(span<const Sample>(&row,1),0.1);
    check(repeat.scores(rows.front().x)==m.scores(rows.front().x));

    auto before=m.scores(rows[0].x);
    m.update(rows,0);
    check(before==m.scores(rows[0].x));
    Model stepped=m;
    stepped.update(rows,0.1);
    // Perturb one weight and one bias for each class.
    for (size_t k=0;k<3;++k) {
        for (bool bias : {false,true}) {
            auto objective=[&](double h) {
                double total=0;
                for (auto& row : rows) {
                    auto z=m.scores(row.x);
                    z[k]+=h*(bias ? 1.0 : row.x.front().second);
                    total+=loss(z,row.label);
                }
                return total/rows.size();
            };
            auto parameter=[&](const Model& model) {
                double b=model.scores({})[k];
                return bias ? b : model.scores({{0,1}})[k]-b;
            };
            near((parameter(m)-parameter(stepped))/0.1,
                 (objective(1e-5)-objective(-1e-5))/2e-5);
        }
    }
    Encoder enc;
    enc.fit({"cat cat dog","dog"},true);
    check(enc.encode("BLANK unknown").empty());
    auto x=enc.encode("CAT dog");
    check(x.size()==2 && x[0].second>x[1].second);
    stringstream stream;
    enc.save(stream);
    m.save(stream);
    check(Encoder::load(stream).encode("cat dog")==x);
    check(Model::load(stream,3,3).scores(rows[0].x)==before);
    enc.fit({"cat cat dog","dog"},false);
    auto bow=enc.encode("cat dog");
    near(bow.at(0).second,bow.at(1).second);
    cout << "All tests passed\n";
}
