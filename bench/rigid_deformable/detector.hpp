#pragma once
#define NOMINMAX
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include "fast_collision.h"
#include "scoring.hpp"
#include <cstdio>
namespace rd = rigid_deformable;

struct Detector {
    HMODULE lib = nullptr;
    FcdDetector* handle = nullptr;
    decltype(&fcd_detect) detect;
    decltype(&fcd_destroy) destroy;
    decltype(&fcd_get_found_counts) found;
    std::vector<unsigned> v,f,a,b;
    FcdDetectStats counts{};
    std::string tag;
    const unsigned k;
    const float radius;
    template<class T> T get(const char* name) {
        auto p=GetProcAddress(lib,name);
        if(!p) throw std::runtime_error(name);
        return reinterpret_cast<T>(p);
    }
    Detector(const rd::Scene& s, const fcd::CollisionMesh& m, std::string name)
        : v(m.vertexCount*64u),f(v.size()),a(m.edgeCount*64u),b(a.size()),
          tag(name),k(name=="global8"?8:4),radius(s.radius) {
        lib=LoadLibraryA((name+".dll").c_str());
        if (!lib) throw std::runtime_error("cannot load backend");
        detect=get<decltype(detect)>("fcd_detect");
        destroy=get<decltype(destroy)>("fcd_destroy");
        found=get<decltype(found)>("fcd_get_found_counts");
        if(name=="critical4") {
            unsigned ends[2]={UINT32_MAX,UINT32_MAX};
            unsigned n=0;
            for(unsigned i=1;i<s.body.size();++i) if(s.body[i]!=s.body[i-1]) {
                if(n==2) throw std::runtime_error("only three contiguous bodies supported");
                ends[n++]=i;
            }
            if(get<int(*)(unsigned,unsigned)>("fcd_budget_bodies")(ends[0],ends[1]))
                throw std::runtime_error("body setup failed");
        }
        FcdConfig c{};
        get<decltype(&fcd_default_config)>("fcd_default_config")(FCD_BACKEND_BVH8,radius,&c);
        c.bvh_stride=1;
        c.max_vt_pairs=unsigned(v.size()); c.max_ee_pairs=unsigned(a.size());
        handle=get<decltype(&fcd_create)>("fcd_create")(s.rest.data(),m.vertexCount,s.faces.data(),m.faceCount,&c);
        if(!handle) throw std::runtime_error("creation failed");
    }
    Detector(const Detector&)=delete;
    ~Detector(){destroy(handle);FreeLibrary(lib);}
    void step(const std::vector<float>& p) {
        if(detect(handle,p.data(),radius,v.data(),f.data(),a.data(),b.data(),&counts))
            throw std::runtime_error("detection failed");
        unsigned nv,ne;
        found(handle,&nv,&ne);
        if(nv!=counts.vt_count || ne!=counts.ee_count || nv>v.size() || ne>a.size())
            throw std::runtime_error("truncated contacts");
    }
    rd::Set pairs(bool ee,const fcd::CollisionMesh& m) const {
        rd::Set result;
        std::vector<unsigned> used(ee ? m.edgeCount : m.vertexCount);
        unsigned total=ee ? counts.ee_count : counts.vt_count;
        result.reserve(total);
        for(unsigned i=0;i<total;++i) {
            auto x=ee?a[i]:v[i],y=ee?b[i]:f[i];
            if(ee && y<x) std::swap(x,y);
            if(x>=used.size() || y>=(ee?m.edgeCount:m.faceCount) || ++used[x]>k ||
               !result.insert(rd::oracle::packKey(x,y)).second)
                throw std::runtime_error("invalid output, duplicate or exceeded per-query capacity");
        }
        return result;
    }
    void score(const rd::Gold& g,const fcd::CollisionMesh& m,bool ee) const {
        const auto out=pairs(ee,m);
        const auto& valid=ee?g.validEe:g.validVt;
        size_t excluded=0;
        for(auto key:out) excluded+=!valid.count(key);
        auto cross=rd::score(ee?g.cross.eeCrit:g.cross.vtCrit,out);
        auto global=rd::score(ee?g.global.eeCrit:g.global.vtCrit,out);
        auto all=rd::scoreAll(ee?g.crossCritEe:g.crossCritVt,out);
        std::printf("%s,%s,%zu,%zu,%llu,%llu,%llu,%llu,%llu,%llu\n",tag.c_str(),ee?"ee":"vt",
            out.size(),excluded,global.hit,global.slots,cross.hit,cross.slots,all.hit,all.slots);
    }
};
