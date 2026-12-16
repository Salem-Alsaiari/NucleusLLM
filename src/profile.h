#ifndef PROFILE_H
#define PROFILE_H

// PROF_SCOPE("name") times the rest of the enclosing function. It compiles to
// nothing unless NUCLEUS_PROFILE is defined (make profile does that), so
// normal builds pay no cost. Times are inclusive: a function's time contains
// everything it calls.

#ifdef NUCLEUS_PROFILE

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <map>
#include <mutex>
#include <string>
#include <vector>

struct ProfStat { double ms = 0; long calls = 0; };

inline std::map<std::string, ProfStat>& prof_stats() {
    static std::map<std::string, ProfStat> stats;
    return stats;
}
inline std::mutex& prof_mutex() {
    static std::mutex m;
    return m;
}

struct ProfScope {
    const char* name;
    std::chrono::steady_clock::time_point start = std::chrono::steady_clock::now();
    explicit ProfScope(const char* n) : name(n) {}
    ~ProfScope() {
        double ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - start).count();
        std::lock_guard<std::mutex> lock(prof_mutex());
        ProfStat& s = prof_stats()[name];
        s.ms += ms;
        s.calls++;
    }
};

// Prints every timed function, slowest first, averaged over reps.
inline void prof_report(int reps) {
    std::vector<std::pair<std::string, ProfStat>> rows(prof_stats().begin(), prof_stats().end());
    std::sort(rows.begin(), rows.end(),
              [](const auto& a, const auto& b) { return a.second.ms > b.second.ms; });
    std::printf("%-32s %10s %8s %10s\n", "function (inclusive)", "ms/rep", "calls", "us/call");
    for (const auto& [name, s] : rows) {
        std::printf("%-32s %10.2f %8ld %10.1f\n", name.c_str(), s.ms / reps,
                    s.calls / reps, 1000.0 * s.ms / static_cast<double>(s.calls));
    }
}
inline void prof_reset() { prof_stats().clear(); }

#define PROF_SCOPE(name) ProfScope prof_scope_(name)

#else
#define PROF_SCOPE(name) ((void)0)
#endif

#endif
