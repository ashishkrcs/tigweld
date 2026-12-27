// NVMe read benchmark via io_uring + O_DIRECT: sequential and random 4K, queue depths 1..64.
// Usage: nvme_bench <file> [create]
// Build: gcc -O2 nvme_bench.c -o nvme_bench -luring
#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <fcntl.h>
#include <unistd.h>
#include <liburing.h>
#include <time.h>
#include <stdint.h>
#include <errno.h>

static double now_s(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

static uint64_t xs64(uint64_t *s) {
    uint64_t x = *s;
    x ^= x << 13; x ^= x >> 7; x ^= x << 17;
    return *s = x;
}

static void die(const char *msg) { perror(msg); exit(1); }

static void create_file(const char *path, size_t size) {
    int fd = open(path, O_RDWR | O_CREAT | O_TRUNC, 0644);
    if (fd < 0) die("open create");
    if (fallocate(fd, 0, 0, size)) die("fallocate");
    size_t bs = 1 << 20;
    char *buf = aligned_alloc(4096, bs);
    memset(buf, 0xAB, bs);
    double t0 = now_s();
    for (size_t off = 0; off < size; off += bs) {
        ssize_t w = pwrite(fd, buf, bs, off);
        if (w != (ssize_t)bs) die("pwrite");
    }
    fsync(fd);
    double dt = now_s() - t0;
    printf("created %s (%.2f GiB), write %.1f MiB/s\n", path, size / (1024.0 * 1024 * 1024),
           size / dt / (1024.0 * 1024));
    free(buf);
    close(fd);
}

// mode 0 = sequential, mode 1 = random offsets. Sliding-window QD via io_uring.
static double run_reads(int fd, size_t filesize, size_t bsize, int qd, long nreq, int mode,
                        uint64_t seed) {
    struct io_uring ring;
    int r = io_uring_queue_init(qd + 8, &ring, 0);
    if (r) { fprintf(stderr, "io_uring_queue_init: %s\n", strerror(-r)); exit(1); }

    char **bufs = calloc(qd, sizeof(char *));
    int *freebuf = calloc(qd, sizeof(int));
    for (int i = 0; i < qd; i++) {
        if (posix_memalign((void **)&bufs[i], 4096, bsize)) die("posix_memalign");
        freebuf[i] = i;
    }
    int nfree = qd;

    uint64_t rng = seed;
    size_t maxoff = (filesize - bsize) & ~511ull; // O_DIRECT: offsets 512-aligned
    uint64_t *offs = NULL;
    if (mode == 1) {
        offs = malloc(sizeof(uint64_t) * nreq);
        for (long i = 0; i < nreq; i++) offs[i] = (xs64(&rng) % (maxoff / 512 + 1)) * 512;
    }

    long done = 0, inflight = 0, next = 0;
    size_t seq_off = 0;
    double t0 = now_s();

    while (done < nreq) {
        while (inflight < qd && next < nreq) {
            struct io_uring_sqe *sqe = io_uring_get_sqe(&ring);
            if (!sqe) { io_uring_submit(&ring); sqe = io_uring_get_sqe(&ring); }
            size_t off = (mode == 1) ? offs[next] : seq_off;
            int bi = freebuf[--nfree];
            io_uring_prep_read(sqe, fd, bufs[bi], bsize, (off_t)off);
            sqe->user_data = ((uint64_t)next << 8) | (uint64_t)bi;
            inflight++;
            next++;
            if (mode == 0) seq_off += bsize;
        }
        io_uring_submit(&ring);
        struct io_uring_cqe *c = NULL;
        io_uring_wait_cqe(&ring, &c);
        while (io_uring_peek_cqe(&ring, &c) == 0) {
            if (c->res != (int32_t)bsize) {
                fprintf(stderr, "short/error read: res=%d (want %zu)\n", c->res, bsize);
                exit(1);
            }
            int bi = c->user_data & 0xFF;
            freebuf[nfree++] = bi;
            done++;
            inflight--;
            io_uring_cqe_seen(&ring, c);
        }
    }
    double dt = now_s() - t0;
    io_uring_queue_exit(&ring);
    for (int i = 0; i < qd; i++) free(bufs[i]);
    free(bufs); free(freebuf); free(offs);
    return dt;
}

static void report(const char *name, double dt, long nreq, size_t bsize) {
    double bytes = (double)nreq * bsize;
    printf("%-24s %7.2f s  %8.1f MiB/s  %9.0f IOPS\n", name, dt,
           bytes / dt / (1024.0 * 1024), nreq / dt);
}

int main(int argc, char **argv) {
    setvbuf(stdout, NULL, _IOLBF, 0);
    if (argc < 2) { fprintf(stderr, "usage: %s <file> [create]\n", argv[0]); return 1; }
    const char *path = argv[1];
    size_t filesize = 4ull << 30; // 4 GiB

    if (argc > 2 && strcmp(argv[2], "create") == 0) create_file(path, filesize);

    int fd = open(path, O_RDONLY | O_DIRECT);
    if (fd < 0) die("open O_DIRECT");

    printf("== sequential read, 1 MiB blocks ==\n");
    int qds1[] = {1, 4, 16, 32};
    for (int i = 0; i < 4; i++) {
        long nreq = 2048;
        double dt = run_reads(fd, filesize, 1 << 20, qds1[i], nreq, 0, 12345);
        char name[64]; snprintf(name, sizeof name, "seq 1M QD%d", qds1[i]);
        report(name, dt, nreq, 1 << 20);
    }

    printf("== sequential read, 4 KiB blocks ==\n");
    for (int i = 0; i < 4; i++) {
        long nreq = 16384;
        double dt = run_reads(fd, filesize, 4096, qds1[i], nreq, 0, 12345);
        char name[64]; snprintf(name, sizeof name, "seq 4K QD%d", qds1[i]);
        report(name, dt, nreq, 4096);
    }

    printf("== random read, 4 KiB blocks ==\n");
    int qds[] = {1, 2, 4, 8, 16, 32, 64};
    for (int i = 0; i < (int)(sizeof qds / sizeof qds[0]); i++) {
        long nreq = 16384;
        double dt = run_reads(fd, filesize, 4096, qds[i], nreq, 1, 0xDEADBEEF + i);
        char name[64]; snprintf(name, sizeof name, "rand 4K QD%d", qds[i]);
        report(name, dt, nreq, 4096);
    }

    close(fd);
    return 0;
}
