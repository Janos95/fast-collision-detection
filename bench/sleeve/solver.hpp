#pragma once
#include "geometry.hpp"

namespace sleeve {
using Weights = std::array<double,4>;

// Signed coefficients of the closest-point difference. Find the orthogonal
// projection if it is inside a triangle, otherwise try its three edges.
inline Weights triangle(V p,V a,V b,V c) {
    V n=cross(b-a,c-a);
    double den=dot(n,n);
    if (den>0) {
        double u=dot(cross(p-a,c-a),n)/den, v=dot(cross(b-a,p-a),n)/den;
        if (u>=0 && v>=0 && u+v<=1) return {1,u+v-1,-u,-v};
    }
    V pts[]={a,b,c};
    double best=1e30;
    Weights w{};
    for(int i=0; i<3; ++i) {
        int j=(i+1)%3;
        V d=pts[j]-pts[i], q=p-pts[i];
        double t=clamp01(dot(q,d)/std::max(dot(d,d),1e-30));
        if (lenSq(q-t*d)<best) {
            best=lenSq(q-t*d);
            w={1,0,0,0}; w[1+i]=t-1; w[1+j]=-t;
        }
    }
    return w;
}

inline Weights segments(V a,V b,V c,V d) {
    V u=b-a,v=d-c,w=c-a,n=cross(u,v);
    double den=dot(n,n);
    double s=den>0 ? clamp01(dot(cross(w,v),n)/den) : 0;
    double t=clamp01(dot(s*u-w,v)/std::max(dot(v,v),1e-30));
    s=clamp01(dot(w+t*v,u)/std::max(dot(u,u),1e-30));
    return {1-s,s,t-1,-t};
}

struct Plane {
    std::array<Id,4> ids;
    Weights w;
    V normal;
    double inv;
    V offset(const Positions& x) const {
        V v{};
        for(int j=0; j<4; ++j) v=v+w[j]*x[ids[j]];
        return v;
    }
    void project(Positions& x) const {
        double correction=(gap-dot(offset(x),normal))*inv;
        if (correction>0) for (int j=0; j<4; ++j)
            if (ids[j]<grip) x[ids[j]]=x[ids[j]]+(w[j]*correction)*normal;
    }
};

inline Plane plane(const Search& g, Pair p, const Positions& x) {
    Plane c{};
    if (p.ee) {
        const Id *e=g.edge(p.i),*f=g.edge(p.j);
        c.ids={e[0],e[1],f[0],f[1]};
        c.w=segments(x[e[0]],x[e[1]],x[f[0]],x[f[1]]);
    } else {
        const Id* t=g.face(p.j);
        c.ids={p.i,t[0],t[1],t[2]};
        c.w=triangle(x[p.i],x[t[0]],x[t[1]],x[t[2]]);
    }
    V v=c.offset(x);
    double d=length(v), mass=0;
    for (int j=0; j<4; ++j)
        if (c.ids[j]<grip) mass+=c.w[j]*c.w[j];
    if (mass>1e-12 && d>1e-12) {
        c.normal=(1/d)*v;
        c.inv=1/mass;
    }
    return c;
}

struct Link {
    Id i,j;
    double distance,stiffness;
    void project(Positions& x) const {
        V delta=x[j]-x[i];
        double d=length(delta);
        double movable=(i<grip)+(j<grip);
        if (d==0 || movable==0) return;
        V push=(stiffness*(1-distance/d)/movable)*delta;
        if (i<grip) x[i]=x[i]+push;
        if (j<grip) x[j]=x[j]-push;
    }
};

inline double ease(double t) {
    t=clamp01(t);
    return t*t*(3-2*t);
}

struct Solver {
    Positions x,velocity,old;
    std::vector<Plane> planes;
    std::vector<Link> links;
    double maxMotion=0;
    explicit Solver(const Mesh& m):x(rest(m)),velocity(cloth),old(cloth) {
        auto link=[&](Id i,Id j,double stiffness){
            links.push_back({i,j,length(x[i]-x[j]),stiffness});
        };
        for (Id i=0; i<cloth; ++i) {
            Id j=i/around*around+(i+1)%around;
            link(i,j,.65); // hoop
            link(i,i/around*around+(i+2)%around,.08);
            if (i+around<cloth) {
                link(i,i+around,.85); // axial
                link(i,j+around,.18); link(j,i+around,.18); // shear
            }
            if (i+2*around<cloth) link(i,i+2*around,.08);
        }
    }

    void step(const Search& g,const Pairs& pairs,int tick) {
        // Linearize before predicting motion. Hold the same contact stencil
        // throughout the five projections. No signed-distance fallback.
        planes.clear();
        for (Pair p:pairs) {
            Plane c=plane(g,p,x);
            if (c.inv>0) planes.push_back(c);
        }
        std::copy_n(x.begin(),cloth,old.begin());
        for (Id i=0; i<grip; ++i) {
            velocity[i].z-=9.81*dt;
            x[i]=x[i]+dt*velocity[i];
        }
        double time=tick*dt;
        for (Id i=grip; i<cloth; ++i) {
            double a=tau*(i-grip)/around+.37*ease((time-.16)/.72);
            double r=.023+.008*ease(time/.22);
            x[i]={r*std::cos(a),r*std::sin(a),-.056+.132*ease((time-.12)/.91)};
        }
        for (int pass=0; pass<iterations; ++pass) {
            if (pass%2) {
                for (auto it=links.rbegin(); it!=links.rend(); ++it) it->project(x);
            } else {
                for (auto& l:links) l.project(x);
            }
            for (auto& c:planes) c.project(x);
        }
        for (Id i=0; i<cloth; ++i) {
            V dx=x[i]-old[i];
            check(lenSq(dx)<.01,"non-finite motion or unstable simulation");
            maxMotion=std::max(maxMotion,length(dx));
            velocity[i]=(.984/dt)*dx;
        }
    }
};
} // namespace sleeve
