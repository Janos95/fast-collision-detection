#include "solver.hpp"
#include "fast_collision.h"
#include <chrono>
#include <cstdio>
#include <string>

extern "C" size_t peakDeviceBytes();
extern "C" size_t liveDeviceBytes();

namespace sleeve {
constexpr Id slots=FCD_ST_KNN_SLOTS;
static_assert(slots==FCD_BVH_TOP_K);

struct Detector {
    FcdDetector* handle=nullptr;
    std::vector<Id> vi,fi,ei,ej;
    std::vector<uint8_t> usedV,usedE;
    Id capV=0,capE=0,peakV=0,peakE=0,maxV=0,maxE=0;
    size_t vt=0,ee=0;
    const Search& g;
    std::string mode;
    std::vector<float> packed;

    Detector(const Search& geom, std::string name):g(geom),mode(name),packed(g.m.restPositions) {
        if (name=="none" || name=="native") return;
        check(name=="hash" || name=="bvh","unknown backend");
        FcdConfig cfg{};
        auto& m=g.m;
        fcd_default_config(name=="hash" ? FCD_BACKEND_ST_KNN:FCD_BACKEND_BVH8,radius,&cfg);
        cfg.hash_stride=2; cfg.bvh_stride=1;
        cfg.max_vt_pairs=m.vertexCount*slots;
        cfg.max_ee_pairs=m.edgeCount*slots;
        handle=fcd_create(packed.data(),m.vertexCount,m.faces.data(),m.faceCount,&cfg);
        check(handle,"detector creation failed");
        fcd_set_fast_budget(handle,0);
        fcd_get_pair_capacity(handle,&capV,&capE);
        check(capV==cfg.max_vt_pairs && capE==cfg.max_ee_pairs,"capacity mismatch");
        vi.resize(capV); fi.resize(capV); ei.resize(capE); ej.resize(capE);
        usedV.resize(m.vertexCount); usedE.resize(m.edgeCount);
        check(m.edgeCount==fcd_edge_count(handle),"edge count mismatch");
        std::vector<Id> edges(m.edges.size());
        fcd_get_edges(handle,edges.data());
        check(edges==m.edges,"edge order mismatch");
    }
    ~Detector() {if (handle) fcd_destroy(handle);}
    Detector(const Detector&)=delete;

    Pairs query(const Positions& x) {
        for (Id i=0; i<cloth; ++i) {
            packed[3*i]=float(x[i].x);
            packed[3*i+1]=float(x[i].y);
            packed[3*i+2]=float(x[i].z);
        }
        Pairs out;
        if (mode=="none") return out;
        if (mode=="native") out=g.native(x,packed);
        else {
            FcdDetectStats data{};
            check(fcd_detect(handle,packed.data(),radius,vi.data(),fi.data(),ei.data(),ej.data(),&data)==0,
                  "detect failed");
            Id nv,ne;
            fcd_get_found_counts(handle,&nv,&ne);
            check(nv==data.vt_count && ne==data.ee_count && nv<=capV && ne<=capE,"truncated output");
            peakV=std::max(peakV,nv); peakE=std::max(peakE,ne);
            std::fill(usedV.begin(),usedV.end(),0);
            std::fill(usedE.begin(),usedE.end(),0);
            for (Id k=0; k<nv; ++k) {
                Id i=vi[k],j=fi[k];
                check(i<g.m.vertexCount && j<g.m.faceCount,"invalid VT");
                maxV=std::max(maxV,Id(++usedV[i]));
                if ((i<cloth)!=(*g.face(j)<cloth)) out.push_back({false,i,j});
            }
            for (Id k=0; k<ne; ++k) {
                Id i=ei[k],j=ej[k];
                check(i<j && j<g.m.edgeCount,"invalid EE or owner");
                maxE=std::max(maxE,Id(++usedE[i]));
                if ((*g.edge(i)<cloth)!=(*g.edge(j)<cloth)) out.push_back({true,i,j});
            }
            check(maxV<=slots && maxE<=slots,"per-query limit exceeded");
        }
        std::sort(out.begin(),out.end());
        check(std::adjacent_find(out.begin(),out.end())==out.end(),"duplicate cross-body pair");
        for (Pair p:out) {if (p.ee) ++ee; else ++vt;}
        return out;
    }
};

void selfTest(const Search& g,const Positions& start) {
    V a{},b{1,0,0},c{0,1,0},p{.25,.25,1},q{.25,.25,-1};
    check(pierces(p,q,a,b,c) && pierces(q,p,a,c,b),"missed crossing");
    check(!pierces(p,{.25,.25,0},a,b,c) && !pierces({2,2,1},{2,2,-1},a,b,c)
          && !pierces(a,b,a,b,c),"spurious crossing");
    check(triangle(p,a,b,c)==Weights{1,-.5,-.25,-.25},"triangle coordinates");
    check(segments({-1,0,1},{1,0,1},{0,-1,0},{0,1,0})==Weights{.5,.5,-.5,-.5},
          "segment coordinates");
    for (int shift:{0,1}) {
        auto x=start;
        if (shift) for (Id i=0; i<cloth; ++i) x[i].z+=.105;
        Detector native(g,"native");
        auto pairs=native.query(x);
        auto full=g.native(x,native.packed,true);
        std::sort(full.begin(),full.end());
        check(full==pairs && !full.empty(),"native search differs from brute force");
        for (auto pair:pairs) {
            auto planeData=plane(g,pair,x);
            const Id i=pair.i,j=pair.j;
            auto point=[&](Id k){return oracle::readV3(native.packed,k);};
            const Id* t=g.face(pair.ee ? 0:j);
            double d2=pair.ee ? oracle::edgeDistSq(point(g.edge(i)[0]),point(g.edge(i)[1]),
                                                   point(g.edge(j)[0]),point(g.edge(j)[1]))
                             : oracle::triDistSq(point(t[0]),point(t[1]),point(t[2]),point(i));
            check(std::abs(length(planeData.offset(x))-std::sqrt(d2))<1e-7,"projection distance");
        }
        auto hits=g.crossings(x);
        check(hits==g.crossings(x,true) && ((hits[0]+hits[1]>0)==bool(shift)),"crossing oracle");
        std::printf("pose %d: %zu pairs, %d + %d crossings, matches full enumeration\n",
                    shift,full.size(),hits[0],hits[1]);
    }
}

void simulate(const Search& g,const std::string& name,bool audit) {
    Solver sim(g.m);
    Detector d(g,name);
    check(g.crossings(sim.x)==std::array<int,2>{0,0},"initial crossing");
    using Clock=std::chrono::steady_clock;
    std::printf("frame,cloth_edge,rigid_edge,ms,vt,ee,tail_mm,motion_mm,found_vt_max,found_ee_max,cap_vt,cap_ee,max_vt_k,max_ee_k,bytes,ref_vt,hit_vt,ref_ee,hit_ee\n");
    for (int frame=1; frame<=frames; ++frame) {
        size_t vt=d.vt,ee=d.ee;
        size_t target[2]{},hit[2]{};
        auto begin=Clock::now();
        for (int i=0; i<steps; ++i) {
            Pairs pairs=d.query(sim.x);
            if (audit) {
                // All arms see the same native-driven trajectory in this separate pass.
                auto gold=g.native(sim.x,d.packed);
                std::sort(gold.begin(),gold.end());
                for (Pair p:gold) {
                    if (length(plane(g,p,sim.x).offset(sim.x))>=radius*.5) continue;
                    ++target[p.ee];
                    if (std::binary_search(pairs.begin(),pairs.end(),p)) ++hit[p.ee];
                }
                pairs.swap(gold);
            }
            sim.step(g,pairs,(frame-1)*steps+i+1);
        }
        auto end=Clock::now();
        auto n=g.crossings(sim.x);
        double tail=0;
        for (Id i=0; i<around; ++i) tail+=sim.x[i].z/around;
        double ms=std::chrono::duration<double,std::milli>(end-begin).count();
        std::printf("%d,%d,%d,%.6f,%zu,%zu,%.9f,%.9f,%u,%u,%u,%u,%u,%u,%zu,%zu,%zu,%zu,%zu\n",
                    frame,n[0],n[1],audit ? 0.:ms,d.vt-vt,d.ee-ee,tail*1000,sim.maxMotion*1000,
                    d.peakV,d.peakE,d.capV,d.capE,d.maxV,d.maxE,peakDeviceBytes(),
                    target[0],hit[0],target[1],hit[1]);
    }
}
} // namespace sleeve

int main(int argc,char** argv) try {
    using namespace sleeve;
    check(argc==2 || (argc==3 && std::string(argv[2])=="audit"),
          "usage: sleeve{4,8} test|none|native|bvh|hash [audit]");
    auto m=generate();
    auto x=rest(m);
    Search g(m,x);
    if (std::string(argv[1])=="test") selfTest(g,x);
    else simulate(g,argv[1],argc==3);
    check(liveDeviceBytes()==0,"detector allocations still live");
    return 0;
} catch(const std::exception& e) {
    std::fprintf(stderr,"%s\n",e.what());
    return 1;
}
