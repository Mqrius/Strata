// Windows + HIP: WHICH HARDWARE QUEUE A STREAM LANDS ON, CHOSEN INSTEAD OF INHERITED.
//
// The runtime's rule (rocclr/device/pal/palvirtual.cpp): the first GPU_MAX_HW_QUEUES (4) streams each get a hardware
// queue of their own, queue k on compute engine k % 2; every later stream shares the queue that has the fewest streams
// at that moment (ties: the lowest).  So a stream's place follows from how many streams exist when it is made - and
// this engine makes about 90, 80 of them temporary.  What shares a queue or an engine with the long-running window
// kernel then decides everything: measured on an RX 7900 XT with the EXL3 staging stream one creation earlier or later:
// a deadlock, 1 tok/s, or 45 tok/s.
//
// With STRATA_STREAM_MAP set, the first stream creation makes a pool of streams in one go (pool[i] is on queue i % 4,
// nothing else exists yet), and every creation site is handed a pool stream on the queue the map names for it:
//     STRATA_STREAM_MAP="verify.cpp:820=1;exl3_experts.cu:1431=0;*=3"      (file:line = queue; * = the rest)
// A stream that is destroyed goes back to the pool.  Unset: hipStreamCreate / hipStreamDestroy, as before.
// STRATA_STREAM_LOG=1 prints every creation in order, with its site (and its queue when the map is on).
#pragma once
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <vector>

namespace strata_stream_place {
struct State {
    std::mutex mu;
    bool init = false, on = false, log = false;
    std::vector<hipStream_t> pool;      // pool[i] sits on queue i % kQueues
    std::vector<char> used;
    std::vector<std::pair<std::string, int>> map;   // site -> queue
    int rest = -1;                                   // the queue of unlisted sites; -1: not placed (a plain stream)
    int n = 0;
    std::vector<std::pair<std::string, int>> per_file;   // file -> streams it has created so far
};
inline State g_state;
constexpr int kQueues = 4, kPerQueue = 12;

inline const char* base_name(const char* file) {
    const char* b = file;
    for (const char* p = file; *p; ++p) if (*p == '/' || *p == '\\') b = p + 1;
    return b;
}

inline void init_locked(State& s) {
    s.init = true;
    s.log = std::getenv("STRATA_STREAM_LOG") != nullptr;
    const char* m = std::getenv("STRATA_STREAM_MAP");
    if (m == nullptr || m[0] == '\0') return;
    std::string all(m);
    size_t at = 0;
    while (at < all.size()) {
        size_t end = all.find(';', at);
        if (end == std::string::npos) end = all.size();
        const std::string item = all.substr(at, end - at);
        const size_t eq = item.rfind('=');
        if (eq != std::string::npos) {
            const std::string key = item.substr(0, eq);
            const int q = std::atoi(item.c_str() + eq + 1) % kQueues;
            if (key == "*") s.rest = q; else s.map.push_back({key, q});
        }
        at = end + 1;
    }
    s.pool.assign((size_t) kQueues * kPerQueue, nullptr);
    s.used.assign(s.pool.size(), 0);   // (never cleared: see destroy)
    for (size_t i = 0; i < s.pool.size(); ++i)
        if (hipStreamCreateWithFlags(&s.pool[i], hipStreamNonBlocking) != hipSuccess) { s.pool.resize(i); s.used.resize(i); break; }
    s.on = s.pool.size() >= (size_t) kQueues;
    std::fprintf(stderr, "strata: stream placement %s: %zu streams made up front, %zu sites mapped, the rest on queue %d "
                         "(STRATA_STREAM_MAP)\n", s.on ? "on" : "FAILED", s.pool.size(), s.map.size(), s.rest);
}

inline hipError_t create(hipStream_t* out, unsigned int flags, bool with_flags, const char* file, int line) {
    State& s = g_state;
    const std::lock_guard<std::mutex> lk(s.mu);
    if (!s.init) init_locked(s);
    const std::string fname = base_name(file);
    const std::string site = fname + ":" + std::to_string(line);
    int nth = 1;
    {
        bool found = false;
        for (auto& kv : s.per_file) if (kv.first == fname) { nth = ++kv.second; found = true; break; }
        if (!found) s.per_file.push_back({fname, 1});
    }
    const std::string ordinal = fname + "#" + std::to_string(nth);   // the n-th stream this file creates: a key that survives edits
    const int n = s.n++;
    if (s.on) {
        int q = s.rest;
        for (const auto& kv : s.map) if (kv.first == site || kv.first == ordinal) { q = kv.second; break; }
        for (size_t i = (size_t) (q < 0 ? s.pool.size() : q); i < s.pool.size(); i += kQueues)
            if (!s.used[i]) {
                s.used[i] = 1;
                *out = s.pool[i];
                if (s.log) { std::fprintf(stderr, "stream log: #%d %s (%s) -> queue %d (pool %zu)\n", n, site.c_str(), ordinal.c_str(), q, i); std::fflush(stderr); }
                return hipSuccess;
            }
        if (q >= 0) std::fprintf(stderr, "strata: stream placement: queue %d has no pool stream left for %s; a plain stream instead\n", q, site.c_str());
    }
    const hipError_t e = with_flags ? hipStreamCreateWithFlags(out, flags) : hipStreamCreate(out);
    if (s.log) { std::fprintf(stderr, "stream log: #%d %s (%s) (not placed)\n", n, site.c_str(), ordinal.c_str()); std::fflush(stderr); }
    return e;
}

inline hipError_t destroy(hipStream_t st) {
    State& s = g_state;
    {
        const std::lock_guard<std::mutex> lk(s.mu);
        if (s.on)
            for (size_t i = 0; i < s.pool.size(); ++i)
                if (s.pool[i] == st) { s.pool[i] = nullptr; break; }   // a pool stream is never handed out twice: it is destroyed like any other
    }
    return hipStreamDestroy(st);
}
}  // namespace strata_stream_place
