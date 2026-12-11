#include "detector.hpp"
#include <chrono>
#include <memory>

// Guided pinch. The two contact skins are Winkler foundations (independent
// viscoelastic columns). The guide transmits no vertical force. Compressive
// pressure supports tangential elastic traction up to the Coulomb limit.
namespace {
constexpr double dt=0.0005, mass=0.08, gravity=9.81, mu=0.5;
constexpr double padK=5e6, normalK=40e6, shearK=3e6, damping=60000;
constexpr double margin=0.00375, padHalf=0.016;
constexpr int blockN=8;
constexpr int release=240, steps=1200;
int n=16;
constexpr float half=0.010f;
double pitch=0.002;
double area=pitch*pitch;
enum class Rule { Both, Pad, Block };

rd::Scene makeGrasp() {
    rd::Scene s;
    s.name="pinch"; s.steps=steps; s.radius=0.0075f;
    // Rigid body first for all variants. Use both x-facing block surfaces.
    rd::appendClosedBody(s,blockN,0,{half,half,half},false);
    for(unsigned pad:{1u,2u}) {
        unsigned start=unsigned(s.body.size());
        for(int j=0;j<=n;++j) for(int i=0;i<=n;++i) {
            s.body.push_back(pad);
            s.local.push_back({pad==1?-1.f:1.f,float((i-n/2)*pitch),float((j-n/2)*pitch)});
            if (!i || !j) continue;
            unsigned c=start+j*(n+1)+i,b=c-n-1,a=b-1,d=c-1;
            if(pad==1) s.faces.insert(s.faces.end(),{a,b,c,a,c,d});
            else s.faces.insert(s.faces.end(),{a,c,b,a,d,c});
        }
    }
    for(size_t i=0;i<s.local.size();++i) {
        auto q=s.local[i];
        if(s.body[i]) q.x*=half+.005f;
        s.rest.insert(s.rest.end(),{q.x,q.y,q.z});
    }
    return s;
}


// Tensor-product quadrature on the projected overlap of the two faces.
// Split at midpoints between interior samples. Extend the end cells to the
// footprint boundary. Missing candidates never increase a neighbor's weight.
double width(double q, double lo, double hi, double h) {
    constexpr double tol=2e-9;
    if (hi<=lo || q<lo-tol || q>hi+tol) return 0;
    return (q+h>hi+tol ? hi : q+h/2) - (q-h<lo-tol ? lo : q-h/2);
}

struct Stencil {
    unsigned node[3]{};
    double w[3]{};
};

struct Patch {
    unsigned vertex;
    int side;
    bool pad;
};

struct State {
    double y=0, speed=0;
    std::vector<double> compression, shear;
    explicit State(size_t size): compression(size), shear(size) {}
};

struct Stats {
    double maxSlip=0, maxOverlap=0, maxSolid=0, maxCompression=0, forceAtRelease=0;
    uint64_t hit[2]{}, eligible[2]{};
    double wall=0;
};

struct Pinch {
    rd::Scene s=makeGrasp();
    unsigned firstPad=unsigned(std::find(s.body.begin(),s.body.end(),1u)-s.body.begin());
    unsigned stride=(n+1)*(n+1);
    std::vector<float> p=s.rest;
    std::vector<int> faceSide, vertexSide;
    std::vector<unsigned> face;
    std::vector<double> load;
    std::vector<Patch> points;
    Rule rule;

    explicit Pinch(Rule mode):faceSide(s.faces.size()/3),vertexSide(s.body.size()),
        face(s.body.size()),load(s.body.size()),rule(mode) {
        for (unsigned i=0;i<s.body.size();++i) {
            bool pad=i>=firstPad;
            if (!pad && std::abs(s.local[i].x)!=half) continue;
            vertexSide[i]=s.local[i].x<0 ? -1 : 1;
            if ((pad && mode!=Rule::Block) || (!pad && mode!=Rule::Pad))
                points.push_back({i,vertexSide[i],pad});
        }
        for (unsigned f=0;f<faceSide.size();++f) {
            int a=vertexSide[s.faces[3*f]];
            if (a==vertexSide[s.faces[3*f+1]] && a==vertexSide[s.faces[3*f+2]]) faceSide[f]=a;
        }
    }

    void positions(const State& z,int t) {
        const double u=std::min(1.,double(t)/release);
        const double gap=.005-.00215*u*u*(3-2*u);
        for (unsigned i=0;i<firstPad;++i) p[3*i+1]=float(s.local[i].y-z.y);
        for (unsigned i=firstPad;i<s.body.size();++i)
            p[3*i]=float(s.local[i].x*(half+gap+z.compression[i]));
    }

    // Check the normal projection onto the candidate triangle. Exactly one
    // triangle supplies the reaction at a shared edge or vertex.
    bool covers(unsigned v,unsigned f) const {
        auto a=s.faces[3*f], b=s.faces[3*f+1], c=s.faces[3*f+2];
        auto orient=[&](unsigned i,unsigned j) {
            return double(p[3*i+1]-p[3*v+1])*(p[3*j+2]-p[3*v+2])-
                   double(p[3*i+2]-p[3*v+2])*(p[3*j+1]-p[3*v+1]);
        };
        double x=orient(a,b), y=orient(b,c), z=orient(c,a);
        return std::min({x,y,z})>=-1e-12 || std::max({x,y,z})<=1e-12;
    }

    void contacts(Detector& d) {
        std::fill(face.begin(),face.end(),UINT32_MAX);
        d.step(p);
        for (unsigned k=0;k<d.counts.vt_count;++k) {
            unsigned v=d.v[k], f=d.f[k];
            if ((v<firstPad)==(s.faces[3*f]<firstPad)) continue;
            if (vertexSide[v] && vertexSide[v]==faceSide[f] && f<face[v] && covers(v,f))
                face[v]=f;
        }
    }

    // Pad coordinates are fixed in yz. The regular grid and its diagonal
    // define the exact interpolation stencil independently of the detector.
    Stencil grid(const Patch& q) const {
        if (q.pad) return {{q.vertex,0,0},{1,0,0}};
        double y=std::clamp((p[3*q.vertex+1]+padHalf)/pitch,0.,double(n));
        double z=std::clamp((p[3*q.vertex+2]+padHalf)/pitch,0.,double(n));
        int i=std::min(int(y),n-1), j=std::min(int(z),n-1);
        double u=y-i, v=z-j;
        unsigned a=firstPad+(q.side>0 ? stride : 0)+j*(n+1)+i, c=a+n+2;
        if (u>=v) return {{a,a+1,c},{1-u,u-v,v}};
        return {{a,a+n+1,c},{1-v,v-u,u}};
    }

    // Use the actual triangle returned by the detector. In particular,
    // block vertices apply force to the columns of the returned pad face.
    Stencil fromFace(const Patch& q) const {
        if (q.pad) return {{q.vertex,0,0},{1,0,0}};
        unsigned f=face[q.vertex];
        unsigned a=s.faces[3*f], b=s.faces[3*f+1], c=s.faces[3*f+2];
        auto orient=[&](unsigned i,unsigned j) {
            return (double(p[3*i+1])-p[3*q.vertex+1])*(double(p[3*j+2])-p[3*q.vertex+2])-
                   (double(p[3*i+2])-p[3*q.vertex+2])*(double(p[3*j+1])-p[3*q.vertex+1]);
        };
        double x=std::abs(orient(b,c)), y=std::abs(orient(c,a)), z=std::abs(orient(a,b));
        const double total=x+y+z;
        if (!(total>0)) throw std::runtime_error("degenerate pad triangle");
        return {{a,b,c},{x/total,y/total,z/total}};
    }

    double clearance(const Stencil& a) const {
        double gap=-half;
        for (int j=0;j<3;++j) gap+=a.w[j]*std::abs(double(p[3*a.node[j]]));
        return gap;
    }

    double weight(const Patch& q,double slip) const {
        double h=q.pad ? pitch : 2.*half/blockN;
        double y=width(p[3*q.vertex+1],std::max(-padHalf,-half-slip),
                       std::min(padHalf,half-slip),h);
        return (rule==Rule::Both ? 0.5 : 1.)*y*width(p[3*q.vertex+2],-half,half,h);
    }

    // Integrate pressure in both directions, then project the block-side
    // reaction onto the three pad columns using the same shape functions
    // used for gap interpolation. Apply the friction law once per column.
    void advance(State& z,Stats& stats,int t,bool analytic,bool measure=true) {
        std::fill(load.begin(),load.end(),0.);
        double normal=0;
        for (auto q:points) {
            double A=weight(q,z.y);
            if (A<=0) continue;
            const bool covered=analytic || face[q.vertex]!=UINT32_MAX;
            if (!covered && !measure) continue;
            auto a=analytic || !covered ? grid(q) : fromFace(q);
            double gap=clearance(a);
            if (measure && !analytic && covered && std::abs(clearance(grid(q))-gap)>1e-8)
                throw std::runtime_error("face interpolation disagrees with analytic grid");
            stats.maxSolid=std::max(stats.maxSolid,-gap);
            if (gap>=margin) continue;
            stats.maxOverlap=std::max(stats.maxOverlap,margin-gap);
            ++stats.eligible[q.pad ? 0 : 1];
            if (!covered) continue;
            ++stats.hit[q.pad ? 0 : 1];
            double force=A*normalK*(margin-gap);
            normal+=force;
            for (int j=0;j<3;++j) load[a.node[j]]+=a.w[j]*force;
        }
        double friction=0, reaction=0;
        for (unsigned i=firstPad;i<s.body.size();++i) {
            double pressure=load[i]/area;
            double limit=mu*pressure/shearK;
            z.shear[i]=std::clamp(z.shear[i]+z.speed*dt,-limit,limit);
            friction+=shearK*z.shear[i]*area;
            z.compression[i]+=dt*(pressure-padK*z.compression[i])/damping;
            stats.maxCompression=std::max(stats.maxCompression,z.compression[i]);
            reaction+=load[i];
        }
        if (std::abs(normal-reaction)>1e-9 || std::abs(friction)>mu*normal+1e-9)
            throw std::runtime_error("unbalanced load or friction above Coulomb limit");
        if (t==release) stats.forceAtRelease=normal;
        if (t>=release) {
            z.speed+=dt*(gravity-friction/mass);
            z.y+=dt*z.speed;
            stats.maxSlip=std::max(stats.maxSlip,std::abs(z.y));
        }
        if (!std::isfinite(z.y) || !std::isfinite(normal)) throw std::runtime_error("nonfinite state");
    }
};


using Trajectory=std::vector<State>;

Trajectory reference(Rule rule) {
    Pinch sim(rule);
    Trajectory states;
    states.reserve(steps);
    State z(sim.s.body.size());
    Stats stats;
    for (int t=0;t<steps;++t) {
        states.push_back(z);
        sim.positions(z,t);
        sim.advance(z,stats,t,true);
    }
    return states;
}

// A flat uniform pressure must integrate to the same force for either
// orientation or the two passes together, including at an off-grid pose.
void patchTest() {
    for (auto mode:{Rule::Pad,Rule::Block,Rule::Both}) for (double offset:{0.,.00037}) {
        Pinch sim(mode);
        State z(sim.s.body.size());
        Stats stats;
        z.y=offset;
        sim.positions(z,release);
        sim.advance(z,stats,release,true);
        const double expected=2.*.02*.02*normalK*(margin-.00285);
        if (std::abs(stats.forceAtRelease-expected)>0.0001)
            throw std::runtime_error("incorrect integrated contact area");
    }
    // A detector returning no contacts must produce discrete free fall.
    Pinch empty(Rule::Both);
    State z(empty.s.body.size());
    Stats stats;
    std::fill(empty.face.begin(),empty.face.end(),UINT32_MAX);
    for (int t=0;t<steps;++t) {
        empty.positions(z,t);
        empty.advance(z,stats,t,false,false);
    }
    double ticks=steps-release;
    if (std::abs(z.y-gravity*dt*dt*ticks*(ticks+1)/2)>1e-10)
        throw std::runtime_error("missed contacts generated force");
}

void simulate(Rule rule,const std::string& name,int rep,bool audit,const Trajectory& replay,bool measure) {
    Pinch sim(rule);
    auto& s=sim.s;
    fcd::CollisionMesh mesh(s.rest.data(),unsigned(s.body.size()),s.faces.data(),unsigned(s.faces.size()/3));
    std::unique_ptr<Detector> det;
    if (name!="all") det=std::make_unique<Detector>(s,mesh,name);
    State z(s.body.size());
    Stats stats;
    for (int t=0;t<steps;++t) {
        if (!replay.empty()) z=replay[t];
        auto start=std::chrono::steady_clock::now();
        sim.positions(z,t);
        if (det) sim.contacts(*det);
        sim.advance(z,stats,t,!det,measure);
        stats.wall+=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count();
        if (audit && det && (t==0 || t==release || t==steps-1 || (t>=120 && t%100==0))) {
            auto gold=rd::evaluate(s,mesh,sim.p);
            for (bool ee:{false,true}) {
                std::printf("score,%d,",t);
                det->score(gold,mesh,ee);
            }
            std::fflush(stdout);
        }
    }
    if (!measure) {
        std::printf("timing,%s,%d,%.9f,%.8f,%.8f\n",name.c_str(),rep,stats.wall/steps,
                    1000*z.y,1000*stats.maxSlip);
        std::fflush(stdout);
        return;
    }
    std::printf("summary,%s,%d,%d,%.8f,%.8f,%.8f,%.8f,%.8f,%.8f,%llu,%llu,%llu,%llu,%.8f\n",
                name.c_str(),rep,steps,1000*z.y,1000*stats.maxSlip,1000*stats.maxOverlap,
                1000*stats.maxSolid,1000*stats.maxCompression,stats.forceAtRelease,
                stats.hit[0],stats.eligible[0],stats.hit[1],stats.eligible[1],stats.wall/steps);
    std::fflush(stdout);
}
} // namespace

int main(int argc,char** argv) {
    try {
        if (argc<3 || argc>5) return 2;
        int reps=std::stoi(argv[1]);
        n=std::stoi(argv[2]);
        if (n<6 || n>40 || n%2) return 2;
        pitch=2*padHalf/n;
        area=pitch*pitch;
        std::string mode=argc>=4 ? argv[3] : "both";
        if (mode!="both" && mode!="pad" && mode!="block") return 2;
        Rule rule=mode=="both" ? Rule::Both : mode=="pad" ? Rule::Pad : Rule::Block;
        if (argc==5 && std::string(argv[4])!="replay") return 2;
        patchTest();
        Trajectory replay=argc==5 ? reference(rule) : Trajectory{};
        if (reps<=0) {
            for (auto s:{"all","global4","critical4","global8"}) simulate(rule,s,0,reps==0,replay,true);
        } else {
            const char* modes[]={"global4","critical4","global8"};
            for (auto s:modes) simulate(rule,s,-1,false,replay,false);
            for (int i=0;i<reps;++i) for (int j=0;j<3;++j)
                simulate(rule,modes[(i%3+(i/3%2?2-j:j))%3],i,false,replay,false);
        }
    } catch(const std::exception& e) {std::fprintf(stderr,"%s\n",e.what());return 1;}
}
