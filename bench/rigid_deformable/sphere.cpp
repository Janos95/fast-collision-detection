#include "detector.hpp"
int main(int argc,char**argv) {
 try {
    if(argc!=3) return 2;
    auto s=rd::makeScenes(std::stoi(argv[1]),48,std::stoi(argv[2])!=0).at(1);
    fcd::CollisionMesh m(s.rest.data(),unsigned(s.body.size()),s.faces.data(),unsigned(s.faces.size()/3));
    Detector a(s,m,"global4"),b(s,m,"global8"),c(s,m,"critical4");
    std::puts("n,reversed,frame,policy,kind,emitted,excluded,global_hit,global_slots,cross_hit,cross_slots,all_hit,all_slots");
    for(int t=0;t<48;++t) {
        auto p=s.frame(t);
        auto g=rd::evaluate(s,m,p);
        for(auto d:{&a,&b,&c}) {
            d->step(p);
            for(bool ee:{false,true}) {
                std::printf("%d,%d,%d,",s.subdivisions,int(s.reversed),t);
                d->score(g,m,ee);
            }
        }
        std::fflush(stdout);
    }
 } catch(const std::exception& e) {std::fprintf(stderr,"%s\n",e.what());return 1;}
}
