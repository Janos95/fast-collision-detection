#pragma once
#include "../../cuda/bench/oracle.hpp"
#include <array>
#include <stdexcept>
#include <tuple>

namespace sleeve {
namespace oracle = fcd_bench::oracle;
using V = oracle::D3;
using Id = uint32_t;
using Mesh = fcd::CollisionMesh;
using Positions = std::vector<V>;
inline V operator+(V p, V q) { return {p.x+q.x, p.y+q.y, p.z+q.z}; }
inline double length(V v) { return std::sqrt(dot(v,v)); }
inline double clamp01(double t) { return std::clamp(t, 0., 1.); }
inline void check(bool ok, const char* why) { if (!ok) throw std::runtime_error(why); }

constexpr int around = 28, rows = 15, cloth = rows*around, grip = cloth-around;
constexpr int frames = 144, steps = 4, iterations = 5;
constexpr double dt = 1./480, gap = .0015;
constexpr float radius = .0075f;
constexpr double tau = 6.283185307179586;

inline Mesh generate() {
    std::vector<float> x;
    std::vector<Id> f;
    auto vertex = [&](double r, double a, double z) {
        x.insert(x.end(), {float(r*std::cos(a)),float(r*std::sin(a)),float(z)});
    };
    auto strip = [&](Id start, Id n) {
        for (Id i=0; i<n; i++) {
            Id a=start+i, b=start+(i+1)%n;
            if (i%2) f.insert(f.end(), {a,b,a+n, b,b+n,a+n});
            else f.insert(f.end(), {a,b,b+n, a,b+n,a+n});
        }
    };
    for (int j=0; j<rows; ++j) {
        for (int i=0; i<around; ++i)
            vertex(.023, tau*i/around, -.140+.006*j);
        if (j) strip((j-1)*around,around);
    }
    // The stationary mandrel has an eccentric shoulder and closed ends.
    constexpr Id sides=23, rings=48;
    for (Id j=0; j<rings; ++j) {
        double z=-.162+.006*j, shoulder=std::exp(-std::pow((z-.006)/.025,2));
        for (Id i=0; i<sides; ++i) {
            double a=.071+tau*i/sides;
            vertex(.018+(.008+.0015*std::cos(a))*shoulder,a,z);
        }
        if (j) strip(cloth+(j-1)*sides,sides);
    }
    Id lo=Id(x.size()/3), hi=lo+1;
    vertex(0,0,-.162);
    vertex(0,0,-.162+.006*(rings-1));
    for (Id i=0; i<sides; ++i) {
        Id a=cloth+i, b=cloth+(i+1)%sides, end=sides*(rings-1);
        f.insert(f.end(), {lo,b,a, hi,a+end,b+end});
    }
    return Mesh(x.data(),Id(x.size()/3),f.data(),Id(f.size()/3));
}

inline Positions rest(const Mesh& m) {
    Positions x;
    for (Id i=0; i<m.vertexCount; ++i)
        x.push_back(oracle::toDouble(oracle::readV3(m.restPositions,i)));
    return x;
}

struct Box {
    V lo,hi;
    explicit Box(V p):lo(p),hi(p){}
    void add(V p) {
        lo={std::min(lo.x,p.x),std::min(lo.y,p.y),std::min(lo.z,p.z)};
        hi={std::max(hi.x,p.x),std::max(hi.y,p.y),std::max(hi.z,p.z)};
    }
    bool overlaps(const Box& b,double r) const {
        return lo.x<=b.hi.x+r && hi.x+r>=b.lo.x &&
               lo.y<=b.hi.y+r && hi.y+r>=b.lo.y &&
               lo.z<=b.hi.z+r && hi.z+r>=b.lo.z;
    }
};

inline Box bounds(const Positions& x,const Id* ids,int n) {
    Box b(x[ids[0]]);
    for (int k=1; k<n; ++k) b.add(x[ids[k]]);
    return b;
}

// Static primitives sorted by minimum z. The largest span provides a safe
// lower bound even for a triangle that extends across the entire query box.
struct Index {
    struct Entry { Box box; Id id; };
    std::vector<Entry> entries;
    double span=0;
    void add(Box box,Id id) {
        entries.push_back({box,id});
        span=std::max(span,box.hi.z-box.lo.z);
    }
    void finish() {
        std::sort(entries.begin(),entries.end(),[](const Entry& a,const Entry& b){
            return a.box.lo.z<b.box.lo.z;
        });
    }
    template<class Fn> void visit(Box q,double r,Fn fn,bool brute=false) const {
        auto it=entries.begin();
        if (!brute)
            it=std::lower_bound(it,entries.end(),q.lo.z-span-r-1e-12,
                               [](const Entry& e,double z){return e.box.lo.z<z;});
        for (; it!=entries.end(); ++it) {
            if (!brute && it->box.lo.z>q.hi.z+r) break;
            if (brute || q.overlaps(it->box,r)) fn(it->id);
        }
    }
};

// Proper plane crossing of the open segment. Include the triangle boundary.
// Coplanar contact and an endpoint resting on the face are not crossings.
inline bool pierces(V p,V q,V a,V b,V c) {
    V ab=b-a, ac=c-a, n=cross(ab,ac);
    double s=dot(p-a,n),t=dot(q-a,n);
    if (s*t>=0) return false;
    V offset=(p-a)+(s/(s-t))*(q-p);
    double u=dot(cross(offset,ac),n), v=dot(cross(ab,offset),n);
    return u>=0 && v>=0 && u+v<=dot(n,n);
}

struct Pair {
    bool ee;
    Id i,j;
    bool operator<(const Pair& p) const {
        return std::tie(ee,i,j)<std::tie(p.ee,p.i,p.j);
    }
    bool operator==(const Pair& p) const {return ee==p.ee && i==p.i && j==p.j;}
};
using Pairs = std::vector<Pair>;

struct Search {
    const Mesh& m;
    Index verts,faces,edges;
    std::vector<Id> sleeveFaces,sleeveEdges;
    const Id* face(Id i) const {return &m.faces[3*i];}
    const Id* edge(Id i) const {return &m.edges[2*i];}

    Search(const Mesh& mesh,const Positions& x):m(mesh) {
        for (Id i=cloth; i<m.vertexCount; ++i) verts.add(Box(x[i]),i);
        for (Id i=0; i<m.faceCount; ++i) {
            if (*face(i)<cloth) sleeveFaces.push_back(i);
            else faces.add(bounds(x,face(i),3),i);
        }
        for (Id i=0; i<m.edgeCount; ++i) {
            if (*edge(i)<cloth) sleeveEdges.push_back(i);
            else edges.add(bounds(x,edge(i),2),i);
        }
        verts.finish(); faces.finish(); edges.finish();
    }

    Pairs native(const Positions& x,const std::vector<float>& packed,bool brute=false) const {
        Pairs out;
        auto pos=[&](Id i){return oracle::readV3(packed,i);};
        auto vt=[&](Id i,Id j){
            const Id* f=face(j);
            if (oracle::triDistSq(pos(f[0]),pos(f[1]),pos(f[2]),pos(i))<radius*radius)
                out.push_back({false,i,j});
        };
        // Enclose float input rounding in the broad phase; use the repository's
        // distance routines for the actual untruncated in-radius decision.
        constexpr double r=radius+1e-7;
        for (Id i=0; i<cloth; ++i)
            faces.visit(Box(x[i]),r,[&](Id j){vt(i,j);},brute);
        for (Id j:sleeveFaces)
            verts.visit(bounds(x,face(j),3),r,[&](Id i){vt(i,j);},brute);
        for (Id i:sleeveEdges) {
            const Id* a=edge(i);
            edges.visit(bounds(x,a,2),r,[&](Id j){
                const Id* b=edge(j);
                if (oracle::edgeDistSq(pos(a[0]),pos(a[1]),pos(b[0]),pos(b[1]))<radius*radius)
                    out.push_back({true,std::min(i,j),std::max(i,j)});
            },brute);
        }
        return out;
    }

    // Independent of detector outputs. Test both directions on post-solve positions.
    std::array<int,2> crossings(const Positions& x,bool brute=false) const {
        std::array<int,2> counts{};
        auto hit=[&](Id i,Id j) {
            const Id *a=edge(i),*b=face(j);
            return pierces(x[a[0]],x[a[1]],x[b[0]],x[b[1]],x[b[2]]);
        };
        for (Id i:sleeveEdges)
            faces.visit(bounds(x,edge(i),2),0,[&](Id j){counts[0]+=hit(i,j);},brute);
        for (Id j:sleeveFaces)
            edges.visit(bounds(x,face(j),3),0,[&](Id i){counts[1]+=hit(i,j);},brute);
        return counts;
    }
};
} // namespace sleeve
