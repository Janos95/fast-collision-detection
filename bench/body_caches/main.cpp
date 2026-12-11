#include "detector.hpp"
#include "pinch.inc"
#include <iomanip>
#include <iostream>

using Modes = std::vector<Mode>;
// Split policy suffixes give the self width first and external width second.
static const Modes original = {
    {"global4", {Filter::Global, 4}},
    {"global8", {Filter::Global, 8}},
    {"cross4", {Filter::Cross, 4}},
    {"serial", {Filter::Self, 4}, 4},
    {"parallel", {Filter::Self, 4}, 4, true},
};
static const Modes widths = {
    {"global8", {Filter::Global, 8}},
    {"parallel44", {Filter::Self, 4}, 4, true},
    {"parallel48", {Filter::Self, 4}, 8, true},
    {"parallel84", {Filter::Self, 8}, 4, true},
    {"parallel88", {Filter::Self, 8}, 8, true},
    {"serial88", {Filter::Self, 8}, 8},
};
static const std::vector<string> backends = {"hash", "meshlet", "high"};

void validate(const rd::Scene &s) {
    for (size_t i = 0; i < s.faces.size(); ++i)
        if (s.body.at(s.faces[i]) != s.body.at(s.faces[i - i % 3]))
            throw std::runtime_error("mixed body face");
}

void grasp(int size, int reps, const Modes &modes) {
    n = size;
    pitch = 2 * padHalf / n;
    area = pitch * pitch;
    patchTest();
    auto ref = reference(Rule::Both);
    auto run = [&](const string &backend, const Mode &mode, int rep) {
        Pinch sim(Rule::Both);
        auto &s = sim.s;
        validate(s);
        Mesh mesh(s.rest.data(), s.body.size(), s.faces.data(), s.faces.size() / 3);
        std::unique_ptr<Detector> det;
        if (mode.name != "all")
            det = std::make_unique<Detector>(s, mesh, backend, mode);
        State z(s.body.size());
        Stats stats;
        for (int t = 0; t < steps; ++t) {
            if (rep < 0)
                z = ref[t];
            sim.positions(z, t);
            if (det)
                sim.contacts(*det);
            sim.advance(z, stats, t, !det);
        }
        std::cout << n << ',' << backend << ',' << mode.name << ',' << rep << ',' << stats.hit[0] << ','
                  << stats.eligible[0] << ',' << stats.hit[1] << ',' << stats.eligible[1] << ','
                  << stats.forceAtRelease << ',' << (rep < 0 ? 0 : 1000 * stats.maxSlip) << ','
                  << 1000 * stats.maxSolid << std::endl;
    };
    run("analytic", {"all", {Filter::Global, 0}}, 0);
    // rep -1 replays the same analytic states. Only rep >= 0 integrates a trajectory.
    for (int r = -1; r < reps; ++r)
        for (auto &b : backends)
            for (unsigned j = 0; j < modes.size(); ++j)
                run(b, modes[(j + r + 1) % modes.size()], r);
}
// Form the self-only Top-4 target independently of the global and cross lists.
struct SelfTarget {
    rd::Groups groups;
    rd::Set critical[2];
};

SelfTarget selfTarget(const rd::Scene &s, const Mesh &m, const std::vector<float> &p, const rd::Gold &g,
                      bool extended) {
    rd::Gold self;
    SelfTarget result;
    for (bool ee : {false, true}) {
        rd::Set pairs;
        for (auto key : (ee ? g.validEe : g.validVt)) {
            uint32_t x = key >> 32, y = uint32_t(key);
            if (!(ee ? rd::crossEe(s, m, x, y) : rd::crossVt(s, m, x, y))) {
                pairs.insert(key);
                if (extended && rd::distance(m, p, x, y, ee) < 0.25f * s.radius * s.radius)
                    result.critical[ee].insert(key);
            }
        }
        rd::rank(s, m, p, pairs, ee, self);
    }
    result.groups = std::move(self.global);
    return result;
}

// Maximum actual output of each class and their sum for a single owner.
// Class maxima alone need not occur on the same query.
std::array<unsigned, 3> peakUse(const Detector &d, bool ee) {
    const auto &x = ee ? d.a : d.v;
    const auto &y = ee ? d.b : d.f;
    std::vector<std::array<unsigned, 2>> used(ee ? d.m.edgeCount : d.m.vertexCount);
    std::array<unsigned, 3> peak{};
    for (size_t i = 0; i < x.size(); ++i) {
        bool cross = ee ? rd::crossEe(d.s, d.m, x[i], y[i]) : rd::crossVt(d.s, d.m, x[i], y[i]);
        auto &u = used[x[i]];
        peak[cross] = std::max(peak[cross], ++u[cross]);
        peak[2] = std::max(peak[2], u[0] + u[1]);
    }
    return peak;
}

// Capacity regression only. Give each body multiple disconnected triangles
// and interleave their labels so a component ID or index range cannot stand
// in for a body. Both classes fit within the search radius.
void checkWidths() {
    rd::Scene s;
    for (unsigned i = 0; i < 24; ++i) {
        float z = 0.0002f * i;
        s.rest.insert(s.rest.end(), {0.f, 0.f, z, 0.003f, 0.f, z, 0.f, 0.003f, z});
        s.faces.insert(s.faces.end(), {3 * i, 3 * i + 1, 3 * i + 2});
        s.body.insert(s.body.end(), 3, i % 2);
    }
    validate(s);
    Mesh m(s.rest.data(), s.body.size(), s.faces.data(), s.faces.size() / 3);
    auto gold = rd::evaluate(s, m, s.rest);
    for (const auto &backend : backends) {
        for (const auto &mode : widths) {
            Detector d(s, m, backend, mode);
            const unsigned capacity = mode.first.k + mode.external;
            unsigned peak[2]{};
            for (int t = 0; t < 32; ++t) {
                d.step(s.rest, true);
                for (bool ee : {false, true}) {
                    const auto &valid = ee ? gold.validEe : gold.validVt;
                    for (auto pair : d.pairs(ee))
                        if (!valid.count(pair))
                            throw std::runtime_error("out-of-oracle pair");
                    peak[ee] = std::max(peak[ee], peakUse(d, ee)[2]);
                }
            }
            std::cout << backend << ',' << mode.name << ',' << peak[0] << ',' << peak[1] << '\n';
            if (peak[0] != capacity || peak[1] != capacity)
                throw std::runtime_error("did not fill the combined budget");
        }
    }
}

void score(const rd::Scene &s, int reps, const Modes &modes, bool extended) {
    validate(s);
    Mesh mesh(s.rest.data(), s.body.size(), s.faces.data(), s.faces.size() / 3);
    // Hold the reference for one trajectory. Reuse across all methods.
    std::vector<rd::Gold> gold;
    std::vector<SelfTarget> self;
    for (int t = 0; t < s.steps; ++t) {
        auto p = s.frame(t);
        gold.push_back(rd::evaluate(s, mesh, p));
        self.push_back(selfTarget(s, mesh, p, gold.back(), extended));
    }
    const auto &selfGroups = self;
    for (auto &backend : backends)
        for (auto &mode : modes) {
            Detector d(s, mesh, backend, mode);
            for (int r = 0; r < reps; ++r) {
                if (r)
                    d.reset();
                for (int t = 0; t < s.steps; ++t) {
                    d.step(s.frame(t), true);
                    const auto &g = gold[t];
                    for (bool ee : {false, true}) {
                        auto out = d.pairs(ee);
                        auto &valid = ee ? g.validEe : g.validVt;
                        size_t extra = 0;
                        for (auto key : out)
                            extra += !valid.count(key);
                        std::cout << s.name << ',' << s.reversed << ',' << backend << ',' << mode.name << ','
                                  << r << ',' << t << ',' << (ee ? "ee" : "vt") << ',' << out.size() << ','
                                  << extra;
                        for (auto group : {&g.global, &g.cross, &selfGroups[t].groups}) {
                            auto c = rd::score(ee ? group->eeCrit : group->vtCrit, out);
                            std::cout << ',' << c.hit << ',' << c.slots;
                        }
                        auto c = rd::scoreAll(ee ? g.crossCritEe : g.crossCritVt, out);
                        std::cout << ',' << c.hit << ',' << c.slots;
                        if (extended) {
                            auto allSelf = rd::scoreAll(self[t].critical[ee], out);
                            std::cout << ',' << allSelf.hit << ',' << allSelf.slots;
                            for (auto count : peakUse(d, ee))
                                std::cout << ',' << count;
                        }
                        std::cout << '\n';
                    }
                }
                std::cout.flush();
            }
        }
}

struct Stamp {
    cudaEvent_t event;
    Stamp() { check(cudaEventCreate(&event)); }
    ~Stamp() { cudaEventDestroy(event); }
};

// GPU-resident replay with fixed input address for Meshlet graph reuse.
// Device copies precede the start event. The stop event follows both lanes.
void timing(const rd::Scene &s, int reps, const Modes &modes) {
    validate(s);
    Mesh mesh(s.rest.data(), s.body.size(), s.faces.data(), s.faces.size() / 3);
    size_t width = s.rest.size(), bytes = width * sizeof(float);
    Buffer<float> frames(width * s.steps);
    for (int t = 0; t < s.steps; ++t)
        check(cudaMemcpy(frames.data + t * width, s.frame(t).data(), bytes, cudaMemcpyHostToDevice));
    check(cudaDeviceSynchronize());
    std::vector<Stamp> start(s.steps), stop(s.steps);
    for (auto &backend : backends) {
        std::vector<std::unique_ptr<Detector>> det;
        std::vector<size_t> allocated;
        for (auto &mode : modes) {
            size_t base = liveBytes();
            auto d = std::make_unique<Detector>(s, mesh, backend, mode);
            d->step(s.rest);
            size_t delta = liveBytes() - base;
            if (delta <= bytes + 8 * (d->first.nv + d->first.ne) + 8)
                throw std::runtime_error("allocation tracking missing");
            allocated.push_back(delta);
            det.push_back(std::move(d));
        }
        for (int r = -1; r < reps; ++r)
            for (size_t j = 0; j < modes.size(); ++j) {
                // With an even number of modes, reversing and rotating every
                // round would keep each policy in only odd or only even positions.
                size_t offset = modes.size() % 2 ? r + 1 : (r + 1) / 2;
                size_t i = (offset + (r % 2 == 0 ? j : modes.size() - 1 - j)) % modes.size();
                auto &d = *det[i];
                d.reset();
                for (int t = 0; t < s.steps; ++t) {
                    check(cudaMemcpyAsync(d.input.data, frames.data + t * width, bytes,
                                          cudaMemcpyDeviceToDevice, d.lane));
                    check(cudaEventRecord(start[t].event, d.lane));
                    d.submit();
                    check(cudaEventRecord(stop[t].event, d.lane));
                }
                check(cudaStreamSynchronize(d.lane));
                if (r < 0)
                    continue;
                double ms = 0;
                for (int t = 4; t < s.steps; ++t) {
                    float elapsed;
                    check(cudaEventElapsedTime(&elapsed, start[t].event, stop[t].event));
                    ms += elapsed;
                }
                std::cout << s.name << ',' << s.reversed << ',' << backend << ',' << modes[i].name << ',' << r
                          << ',' << allocated[i] << ',' << ms * 1000 / (s.steps - 4) << std::endl;
            }
    }
}

int main(int argc, char **argv) try {
    if (argc == 2 && string(argv[1]) == "check") {
        checkWidths();
        if (liveBytes())
            throw std::runtime_error("unfreed device buffers");
        return 0;
    }
    std::cout << std::setprecision(10);
    if (argc != 4 && argc != 5)
        throw std::runtime_error("expected check or grasp|score|time repeats case [widths|policy]");
    Modes modes = argc == 5 ? widths : original;
    if (argc == 5 && string(argv[4]) != "widths") {
        // Allow isolated timings without loading the other libraries.
        auto match =
            std::find_if(widths.begin(), widths.end(), [&](const Mode &m) { return m.name == argv[4]; });
        if (match == widths.end())
            throw std::runtime_error("unknown width policy");
        modes = {*match};
    }
    string what = argv[1];
    int reps = std::stoi(argv[2]);
    int size = std::stoi(argv[3]);
    if (reps < 1)
        return 2;
    if (what == "grasp") {
        if (size && (size < 6 || size > 40 || size % 2))
            return 2;
        std::cout << "n,backend,mode,rep,pad_hit,pad_total,block_hit,block_total,release_N,peak_mm,"
                     "penetration_mm\n";
        if (size > 0)
            grasp(size, reps, modes);
        else
            for (int i : {10, 12, 14, 16, 18})
                grasp(i, reps, modes);
    } else if (what == "score" || what == "time") {
        if (size < 0 || size > 6)
            return 2;
        if (what == "time")
            std::cout << "scene,reverse,backend,mode,rep,bytes,us\n";
        else {
            std::cout << "scene,reverse,backend,mode,rep,frame,type,emitted,outside,global_hit,global_total,"
                         "cross_hit,cross_total,self_hit,self_total,all_hit,all_total";
            if (argc == 5)
                std::cout << ",all_self_hit,all_self_total,max_self,max_cross,max_combined";
            std::cout << '\n';
        }
        int id = 0;
        for (bool reverse : {false, true})
            for (auto &s : rd::makeScenes(24, 48, reverse)) {
                ++id;
                if (size && size != id)
                    continue;
                if (what == "time")
                    timing(s, reps, modes);
                else
                    score(s, reps, modes, argc == 5);
            }
    } else
        return 2;
    if (liveBytes())
        throw std::runtime_error("unfreed device buffers");
    return 0;
} catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
}
