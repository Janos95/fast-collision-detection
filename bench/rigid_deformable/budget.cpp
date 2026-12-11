#include "budget_policy.hpp"
#include "scoring.hpp"
#include <cstdio>
#include <cstdlib>

namespace rd = rigid_deformable;

using rd::Partner;
using rd::policies;

enum class Owner { Canonical, Soft, Rigid };

static void run(const rd::Scene& s, const fcd::CollisionMesh& mesh, int t,
                const std::vector<float>& pos, const rd::Gold& gold, bool ee, Owner owner) {
    const auto& valid = ee ? gold.validEe : gold.validVt;
    const auto& allCross = ee ? gold.crossCritEe : gold.crossCritVt;
    const auto& globalCrit = ee ? gold.global.eeCrit : gold.global.vtCrit;
    const auto& globalTop = ee ? gold.global.eeTop : gold.global.vtTop;
    const auto& crossCrit = ee ? gold.cross.eeCrit : gold.cross.vtCrit;
    const auto& crossTop = ee ? gold.cross.eeTop : gold.cross.vtTop;
    const float crit = 0.25f * s.radius * s.radius;
    std::vector<std::vector<Partner>> hits(ee ? mesh.edgeCount : mesh.vertexCount);
    size_t sameSlots = 0;
    for (auto key : valid) {
        uint32_t a = uint32_t(key >> 32), b = uint32_t(key);
        bool cross = ee ? rd::crossEe(s, mesh, a, b) : rd::crossVt(s, mesh, a, b);
        // Compute distance once in canonical orientation, even if ownership changes.
        float d2 = rd::distance(mesh, pos, a, b, ee);
        if (!cross && d2 < crit) ++sameSlots;
        if (ee && cross && owner != Owner::Canonical) {
            bool soft = s.body[mesh.edges[2*a]] == 0;
            if (soft != (owner == Owner::Soft)) std::swap(a,b);
        }
        hits[a].push_back({d2,b,cross});
    }
    for (auto& row : hits)
        std::sort(row.begin(), row.end(), [](auto a, auto b) {
            return a.d2 == b.d2 ? a.id < b.id : a.d2 < b.d2;
        });

    for (auto rule : policies) {
        rd::Set out;
        out.reserve(std::min(valid.size(), hits.size()*rule.k));
        size_t sameHits = 0;
        for (uint32_t a = 0; a < hits.size(); ++a) {
            choose(hits[a], rule, crit, [&](const Partner& cand) {
                const auto b = cand.id;
                const auto key = ee && b < a ? rd::oracle::packKey(b,a) : rd::oracle::packKey(a,b);
                if (!out.insert(key).second) throw std::runtime_error("duplicate pair");
                if (!cand.cross && cand.d2 < crit) ++sameHits;
            });
        }
        const auto gc = rd::score(globalCrit, out), gt = rd::score(globalTop, out);
        const auto cc = rd::score(crossCrit, out), ct = rd::score(crossTop, out);
        const auto ac = rd::scoreAll(allCross, out);
        if (owner == Owner::Canonical && rule.reserve == 0 && (gc.hit != gc.slots || gt.hit != gt.slots))
            throw std::runtime_error("global ranking disagrees with frozen scoring");
        if (owner == Owner::Canonical && rule.reserve == 4 && cc.hit != cc.slots)
            throw std::runtime_error("cross-body critical slots missing");
        std::printf("%d,%d,%d,%s,%s,%s,%u,%zu",s.subdivisions,int(s.reversed),t,ee?"ee":"vt",
                    owner == Owner::Canonical ? "canonical" : owner == Owner::Soft ? "soft" : "rigid",
                    rule.name,rule.k,out.size());
        for (auto c : {gc,gt,cc,ct,ac,rd::Count{sameHits,sameSlots}})
            std::printf(",%llu,%llu",(unsigned long long)c.hit,(unsigned long long)c.slots);
        std::puts("");
    }
}

int main(int argc, char** argv) {
    try {
        if (argc != 3) throw std::runtime_error("expected subdivisions and body order (0 or 1)");
        const auto scene = rd::makeScenes(std::stoi(argv[1]),48,std::stoi(argv[2]) != 0).at(1);
        if (scene.name != "rolling_sphere") throw std::runtime_error("unexpected scene");
        const fcd::CollisionMesh mesh(scene.rest.data(),uint32_t(scene.body.size()),scene.faces.data(),uint32_t(scene.faces.size()/3));
        std::puts("n,reversed,frame,kind,owner,policy,k,emitted,global_hit,global_slots,global_top_hit,global_top_slots,cross_hit,cross_slots,cross_top_hit,cross_top_slots,all_hit,all_slots,same_hit,same_slots");
        for (int t=0; t<scene.steps; ++t) {
            auto p = scene.frame(t);
            auto gold = rd::evaluate(scene,mesh,p);
            run(scene,mesh,t,p,gold,false,Owner::Canonical);
            for (auto owner : {Owner::Canonical,Owner::Soft,Owner::Rigid})
                run(scene,mesh,t,p,gold,true,owner);
            std::fflush(stdout);
        }
    } catch (const std::exception& e) { std::fprintf(stderr,"%s\n",e.what()); return 1; }
}
