// RAM bandwidth benchmark: STREAM-like triad + read scan, thread sweep, optional CCX affinity.
// Usage: mem_bench [threads...] [--pin-ccx N] [--huge]
//   Without a number of threads: 1,2,3,4,6,8,10,12,16,24.
//   --pin-ccx N: pin thread i to the i-th CPU of L3 group N.
//   --huge: transparent huge pages (madvise) in place of malloc.
// Build: g++ -O3 -march=native -pthread mem_bench.cpp -o mem_bench
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <chrono>
#include <vector>
#include <thread>
#include <atomic>
#include <pthread.h>
#include <string>
#include <fstream>
#include <sstream>
#include <algorithm>
#include <sys/mman.h>
#include <unistd.h>

static const size_t N = 48ull * 1024 * 1024; // doubles per array; 3 arrays -> ~1.15 GiB
static double *A = nullptr, *B = nullptr, *C = nullptr;

static double *alloc_huge(size_t bytes) {
    // 2 MiB-aligned anonymous mapping with THP forced on, like mmap'd model weights
    void *p = mmap(nullptr, bytes, PROT_READ | PROT_WRITE,
                   MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (p == MAP_FAILED) { perror("mmap"); exit(1); }
    if (madvise(p, bytes, MADV_HUGEPAGE) != 0) perror("madvise");
    return (double *)p;
}

static void print_thp() {
    std::ifstream f("/proc/self/smaps_rollup");
    std::string line;
    while (std::getline(f, line)) {
        if (line.compare(0, 14, "AnonHugePages:") == 0) { printf("%s\n", line.c_str()); return; }
    }
}

struct Cfg {
    int nthreads;
    std::vector<int> cpus; // empty = default scheduling
};

static void worker(int tid, int nthreads, double sink) {
    size_t chunk = N / nthreads;
    size_t lo = (size_t)tid * chunk;
    size_t hi = (tid == nthreads - 1) ? N : lo + chunk;
    for (size_t i = lo; i < hi; i++) {
        A[i] = B[i] + sink * C[i]; // triad: 2 reads + 1 write per element
    }
}

static double triad(int nthreads, const std::vector<int> &cpus) {
    std::vector<std::thread> th;
    double sink = 1.0000001;
    for (int t = 0; t < nthreads; t++) {
        th.emplace_back([t, nthreads, sink, &cpus]() {
            if (!cpus.empty()) {
                cpu_set_t set;
                CPU_ZERO(&set);
                CPU_SET(cpus[t % cpus.size()], &set);
                pthread_setaffinity_np(pthread_self(), sizeof(set), &set);
            }
            worker(t, nthreads, sink);
        });
    }
    auto t0 = std::chrono::steady_clock::now();
    for (auto &x : th) x.join();
    auto t1 = std::chrono::steady_clock::now();
    double dt = std::chrono::duration<double>(t1 - t0).count();
    // triad traffic: 3 arrays * 8 bytes * N (write counted once)
    double bytes = 3.0 * 8.0 * (double)N;
    return bytes / dt / 1e9; // GB/s
}

static double readscan(int nthreads, const std::vector<int> &cpus) {
    std::vector<std::thread> th;
    double sink = 0.0;
    for (int t = 0; t < nthreads; t++) {
        th.emplace_back([t, nthreads, &sink, &cpus]() {
            if (!cpus.empty()) {
                cpu_set_t set;
                CPU_ZERO(&set);
                CPU_SET(cpus[t % cpus.size()], &set);
                pthread_setaffinity_np(pthread_self(), sizeof(set), &set);
            }
            size_t chunk = N / nthreads;
            size_t lo = (size_t)t * chunk;
            size_t hi = (t == nthreads - 1) ? N : lo + chunk;
            double s = 0;
            for (size_t i = lo; i < hi; i++) s += B[i];
            sink += s;
        });
    }
    auto t0 = std::chrono::steady_clock::now();
    for (auto &x : th) x.join();
    auto t1 = std::chrono::steady_clock::now();
    double dt = std::chrono::duration<double>(t1 - t0).count();
    double bytes = 8.0 * (double)N;
    if (sink == 12345.678) printf(""); // keep sink alive
    return bytes / dt / 1e9;
}

// Parse L3 groups from sysfs: returns vector of vectors of cpu ids per shared_cpu_list.
static std::vector<std::vector<int>> l3_groups() {
    std::vector<std::vector<int>> groups;
    for (int c = 0; c < 64; c++) {
        std::string p = "/sys/devices/system/cpu/cpu" + std::to_string(c) + "/cache/index3/shared_cpu_list";
        std::ifstream f(p);
        if (!f) continue;
        std::string line;
        if (!std::getline(f, line)) continue;
        // format like "0-5" or "0,1,2-5"
        std::vector<int> cpus;
        size_t i = 0;
        while (i < line.size()) {
            size_t j = line.find(',', i);
            if (j == std::string::npos) j = line.size();
            std::string tok = line.substr(i, j - i);
            size_t dash = tok.find('-');
            if (dash != std::string::npos) {
                int a = std::stoi(tok.substr(0, dash)), b = std::stoi(tok.substr(dash + 1));
                for (int k = a; k <= b; k++) cpus.push_back(k);
            } else {
                cpus.push_back(std::stoi(tok));
            }
            i = j + 1;
        }
        std::sort(cpus.begin(), cpus.end());
        cpus.erase(std::unique(cpus.begin(), cpus.end()), cpus.end());
        if (std::find(groups.begin(), groups.end(), cpus) == groups.end()) groups.push_back(cpus);
    }
    return groups;
}

int main(int argc, char **argv) {
    bool huge = false;
    int pin_ccx = -1;
    std::vector<int> thread_list;
    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--huge") == 0) {
            huge = true;
        } else if (strcmp(argv[i], "--pin-ccx") == 0 && i + 1 < argc) {
            pin_ccx = atoi(argv[++i]);
        } else if (argv[i][0] == '-') {
            // unknown flag, ignore
        } else {
            thread_list.push_back(atoi(argv[i]));
        }
    }
    if (thread_list.empty()) thread_list = {1, 2, 3, 4, 6, 8, 10, 12, 16, 24};
    if (huge) {
        A = alloc_huge(N * 8); B = alloc_huge(N * 8); C = alloc_huge(N * 8);
    } else {
        A = (double *)malloc(N * 8);
        B = (double *)malloc(N * 8);
        C = (double *)malloc(N * 8);
    }
    for (size_t i = 0; i < N; i++) { A[i] = 0; B[i] = 1.0; C[i] = 2.0; }

    auto groups = l3_groups();
    printf("L3 groups:\n");
    for (size_t g = 0; g < groups.size(); g++) {
        printf("  group %zu: cpus", g);
        for (int c : groups[g]) printf(" %d", c);
        printf("\n");
    }

    std::vector<int> cpus;
    if (pin_ccx >= 0 && pin_ccx < (int)groups.size()) cpus = groups[pin_ccx];

    printf("buffer: %.2f GiB per array x3%s\n", N * 8.0 / (1024.0 * 1024 * 1024), huge ? "  [THP mmap]" : "  [malloc]");
    if (huge) print_thp();
    printf("%-10s %12s %12s\n", "threads", "triad GB/s", "read GB/s");
    for (int nt : thread_list) {
        // warm up once
        triad(nt, cpus);
        double t1 = triad(nt, cpus);
        double t2 = triad(nt, cpus);
        double r1 = readscan(nt, cpus);
        double r2 = readscan(nt, cpus);
        printf("%-10d %12.2f %12.2f   (triad %.2f/%.2f, read %.2f/%.2f)%s\n",
               nt, std::max(t1, t2), std::max(r1, r2), t1, t2, r1, r2,
               pin_ccx >= 0 ? "  [pinned to one CCX]" : "");
    }
    return 0;
}
