#include "budget_policy.hpp"
#include "scoring.hpp"
#include <cstdio>
#include <stdexcept>

namespace rd=rigid_deformable;
static void require(bool ok,const char* message) { if(!ok) throw std::runtime_error(message); }
// Cross-body slots are a floor. Spare slots must return to global distance order.
static void checkBudget() {
    const std::vector<rd::Partner> ranked{
        {1,0,false}, {2,1,false}, {3,2,false}, {4,3,false},
        {5,4,true}, {6,5,true}, {7,6,true}, {8,7,true}, {9,8,true}
    };
    auto check = [&](rd::Policy rule, std::vector<unsigned> expected) {
        std::vector<unsigned> selected;
        rd::choose(ranked, rule, 7.f, [&](rd::Partner p) { selected.push_back(p.id); });
        require(selected == expected, "incorrect reservation, cutoff or refill");
    };
    check({"global",4,0,false}, {0,1,2,3});
    check({"wider",8,0,false}, {0,1,2,3,4,5,6,7});
    check({"reserve",4,1,false}, {4,0,1,2});
    check({"all",4,4,false}, {4,5,6,7});
    check({"critical",4,4,true}, {4,5,0,1}); // d2 == 7 is outside the strict gate
    std::vector<rd::Partner> shortList{{1,0,true},{2,1,true}};
    unsigned count=0;
    rd::choose(shortList, {"short",4,1,true}, 7.f, [&](rd::Partner p) {
        require(p.id==count++, "lost or repeated cross-body partner");
    });
    require(count==2, "underfilled short list");
}

int main() {
    try {
        checkBudget();
        unsigned frames=0;
        std::map<std::string,std::vector<std::array<size_t,4>>> referenceCounts;
        for(bool reversed:{false,true}) for(const auto& s:rd::makeScenes(3,8,reversed)) {
            fcd::CollisionMesh m(s.rest.data(),uint32_t(s.body.size()),s.faces.data(),uint32_t(s.faces.size()/3));
            std::map<std::pair<uint32_t,uint32_t>,std::pair<int,int>> edges;
            for(size_t f=0;f<s.faces.size();f+=3) for(int j=0;j<3;++j) {
                uint32_t a=s.faces[f+j],b=s.faces[f+(j+1)%3];
                require(s.body[a]==s.body[b],"face bridges bodies");
                auto& e=edges[{std::min(a,b),std::max(a,b)}]; ++e.first; e.second+=(a<b?1:-1);
            }
            for(auto e:edges) require(e.second.first==2 && e.second.second==0,"boundary is not closed/oriented");
            if(!reversed) referenceCounts[s.name].resize(s.steps);
            uint64_t contacts=0; bool empty=false,softMoved=false;
            for(int t=0;t<s.steps;++t) {
                auto p=s.frame(t); auto gold=rd::evaluate(s,m,p);
                const std::array<size_t,4> counts{gold.crossAllVt,gold.crossAllEe,gold.crossCritVt.size(),gold.crossCritEe.size()};
                if(!reversed) referenceCounts[s.name][t]=counts;
                else require(referenceCounts[s.name][t]==counts,"body order changed exhaustive contact counts");
                const auto global=rd::oracle::evaluate(m,p,s.radius,4);
                auto checkGlobal = [&](const std::vector<fcd_bench::TieGroup>& groups, const rd::Set& expected) {
                    const auto c = rd::score(groups, expected);
                    require(c.hit == c.slots, "global Top-4 differs from frozen oracle");
                };
                checkGlobal(gold.global.vtTop, global.vtTopK);
                checkGlobal(gold.global.vtCrit, global.vtCrit);
                checkGlobal(gold.global.eeTop, global.eeTopK);
                checkGlobal(gold.global.eeCrit, global.eeCrit);
                rd::Set bruteV,bruteE;
                for(uint32_t v=0;v<m.vertexCount;++v) for(uint32_t f=0;f<m.faceCount;++f)
                    if(rd::crossVt(s,m,v,f) && rd::distance(m,p,v,f,false)<s.radius*s.radius)
                        bruteV.insert(rd::oracle::packKey(v,f));
                for(uint32_t a=0;a<m.edgeCount;++a) for(uint32_t b=a+1;b<m.edgeCount;++b)
                    if(rd::crossEe(s,m,a,b) && rd::distance(m,p,a,b,true)<s.radius*s.radius)
                        bruteE.insert(rd::oracle::packKey(a,b));
                rd::Set hashV,hashE;
                for(auto k:gold.validVt) if(rd::crossVt(s,m,uint32_t(k>>32),uint32_t(k))) hashV.insert(k);
                for(auto k:gold.validEe) if(rd::crossEe(s,m,uint32_t(k>>32),uint32_t(k))) hashE.insert(k);
                require(hashV==bruteV && hashE==bruteE,"spatial-hash cross-body oracle differs from exhaustive enumeration");
                for(auto g:{&gold.cross.vtTop,&gold.cross.vtCrit}) {auto c=rd::score(*g,bruteV); require(c.hit==c.slots,"VT scoring mismatch");}
                for(auto g:{&gold.cross.eeTop,&gold.cross.eeCrit}) {auto c=rd::score(*g,bruteE); require(c.hit==c.slots,"EE scoring mismatch");}
                contacts+=bruteV.size()+bruteE.size(); empty|=bruteV.empty()&&bruteE.empty();
                for(uint32_t e=0;e<m.edgeCount;++e) {
                    auto a=m.edges[2*e],b=m.edges[2*e+1];
                    auto length=[&](const std::vector<float>& q) {double d=0;for(int j=0;j<3;++j){double v=q[3*a+j]-q[3*b+j];d+=v*v;}return std::sqrt(d);};
                    double change=std::abs(length(p)-length(s.rest));
                    if(s.body[a]!=0) require(change<2e-7,"rigid body deformed"); else softMoved|=change>1e-5;
                }
                for(size_t f=0;f<s.faces.size();f+=3) {
                    auto a=rd::oracle::toDouble(rd::oracle::readV3(p,s.faces[f]));
                    auto b=rd::oracle::toDouble(rd::oracle::readV3(p,s.faces[f+1]));
                    auto c=rd::oracle::toDouble(rd::oracle::readV3(p,s.faces[f+2]));
                    require(rd::oracle::lenSq(rd::oracle::cross(b-a,c-a))>1e-18,"degenerate triangle");
                }
                ++frames;
            }
            require(contacts>0 && empty && softMoved,"trajectory must include deformation, contact and separation");
        }
        std::vector<fcd_bench::TieGroup> tie{{2,{11,12,13}}};
        require(rd::score(tie,rd::Set{11,13}).hit==2,"ties must permit alternate partners");
        require(rd::score(tie,rd::Set{11}).hit==1,"missing slot hidden");
        std::printf("PASS: closed bodies, rigid transforms, deformation/contact/separation, exhaustive cross-body oracle and tie scoring (%u frames)\n",frames);
        return 0;
    } catch(const std::exception& e) {std::fprintf(stderr,"FAIL: %s\n",e.what());return 1;}
}
