// rtmstat -- the array statistics behind the reference metrics (decision D08).
//
//   rtmstat stats   FILE [--adcig NA NZ] [--cap N] [--sample-out S.bin]
//   rtmstat compare FILE --sample REF.bin --stride S [--adcig NA NZ]
//
// FILE is raw little-endian float32, as the upstream programs write it. With --adcig the judged
// array is the angle stack: FILE is (outer, NA, NZ) with NZ fastest, and the stack sums over NA.
// A partial last block is stacked over the angles it holds. "stats" prints the judged array's statistics and, with --sample-out, writes its sample: every
// S-th value, S the smallest prime >= ceil(n / cap) (1 when n <= cap). "compare" takes the same
// sample of FILE and compares it with REF.bin. Both print one JSON object on stdout. Sums are in
// double. Exit 0 ok, 2 unreadable input or bad arguments.
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

static void die(const char *m, const char *a = "") { std::fprintf(stderr, "rtmstat: %s%s\n", m, a); std::exit(2); }

static bool is_prime(long n) {
    if (n < 2) return false;
    for (long d = 2; d * d <= n; ++d) if (n % d == 0) return false;
    return true;
}

struct Judged {               // the array a metric is taken on
    long file_count = 0;      // float32 values in the file
    long nonfinite = 0;       // NaN/Inf in the file
    std::vector<double> stack; // used with --adcig
};

// Stream FILE; call f(index, value) for every value of the judged array.
template <class F> static Judged scan(const char *path, long na, long nz, F f) {
    FILE *fp = std::fopen(path, "rb");
    if (!fp) die("cannot open ", path);
    std::fseek(fp, 0, SEEK_END);
    long bytes = std::ftell(fp);
    std::fseek(fp, 0, SEEK_SET);
    if (bytes % 4) die("size is not a multiple of 4: ", path);
    Judged j;
    j.file_count = bytes / 4;
    const bool adcig = na > 0;
    if (adcig) {
        // A file may end inside its last (NA, NZ) block (vti2d's smiled_adcigs keeps
        // nz*nx/dAdcigs*nangle values); that block is stacked over the angles it holds.
        long blocks = (j.file_count + na * nz - 1) / (na * nz);
        j.stack.assign(blocks * nz, 0.0);
    }
    std::vector<float> buf(1 << 20);
    long i = 0;
    while (i < j.file_count) {
        size_t want = (size_t)std::min<long>((long)buf.size(), j.file_count - i);
        size_t got = std::fread(buf.data(), 4, want, fp);
        if (got != want) die("short read: ", path);
        for (size_t k = 0; k < got; ++k, ++i) {
            float v = buf[k];
            if (!std::isfinite(v)) { ++j.nonfinite; continue; }
            if (adcig) {
                long outer = i / (na * nz), iz = i % nz;
                j.stack[outer * nz + iz] += v;
            } else {
                f(i, (double)v);
            }
        }
    }
    std::fclose(fp);
    if (adcig) for (long k = 0; k < (long)j.stack.size(); ++k) f(k, j.stack[k]);
    return j;
}

int main(int argc, char **argv) {
    if (argc < 3) die("usage: rtmstat stats|compare FILE ...");
    std::string verb = argv[1];
    const char *path = argv[2];
    long na = 0, nz = 0, cap = 131072, stride = 0;
    const char *sample_out = nullptr, *sample_ref = nullptr;
    for (int a = 3; a < argc; ++a) {
        std::string s = argv[a];
        if (s == "--adcig" && a + 2 < argc) { na = std::atol(argv[++a]); nz = std::atol(argv[++a]); }
        else if (s == "--cap" && a + 1 < argc) cap = std::atol(argv[++a]);
        else if (s == "--sample-out" && a + 1 < argc) sample_out = argv[++a];
        else if (s == "--sample" && a + 1 < argc) sample_ref = argv[++a];
        else if (s == "--stride" && a + 1 < argc) stride = std::atol(argv[++a]);
        else die("bad argument: ", argv[a]);
    }
    if (na < 0 || nz < 0 || (na > 0 && nz <= 0)) die("bad --adcig");

    // Pass 1 gives n (the judged length); the sample stride depends on it.
    double l2 = 0, sum = 0, maxabs = 0;
    long n = 0;
    std::vector<float> sample;
    auto acc = [&](long, double v) { l2 += v * v; sum += v; maxabs = std::fmax(maxabs, std::fabs(v)); ++n; };

    if (verb == "stats") {
        // n is known from the file size before the scan.
        FILE *fp = std::fopen(path, "rb");
        if (!fp) die("cannot open ", path);
        std::fseek(fp, 0, SEEK_END);
        long count = std::ftell(fp) / 4;
        std::fclose(fp);
        long judged_n = na > 0 ? (count + na * nz - 1) / (na * nz) * nz : count;
        long s = (judged_n + cap - 1) / cap;
        if (s < 1) s = 1;
        if (s > 1) while (!is_prime(s)) ++s;
        stride = s;
        Judged j = scan(path, na, nz, [&](long i, double v) {
            acc(i, v);
            if (i % stride == 0) sample.push_back((float)v);
        });
        if (sample_out) {
            FILE *o = std::fopen(sample_out, "wb");
            if (!o || std::fwrite(sample.data(), 4, sample.size(), o) != sample.size()) die("cannot write ", sample_out);
            std::fclose(o);
        }
        std::printf("{\"count\": %ld, \"judged\": %ld, \"nonfinite\": %ld, \"l2\": %.9e, \"sum\": %.9e, "
                    "\"maxabs\": %.9e, \"stride\": %ld, \"nsample\": %zu}\n",
                    j.file_count, n, j.nonfinite, std::sqrt(l2), sum, maxabs, stride, sample.size());
        return 0;
    }
    if (verb == "compare") {
        if (!sample_ref || stride < 1) die("compare needs --sample and --stride");
        FILE *r = std::fopen(sample_ref, "rb");
        if (!r) die("cannot open ", sample_ref);
        std::fseek(r, 0, SEEK_END);
        long rn = std::ftell(r) / 4;
        std::fseek(r, 0, SEEK_SET);
        std::vector<float> ref(rn);
        if ((long)std::fread(ref.data(), 4, rn, r) != rn) die("short read: ", sample_ref);
        std::fclose(r);
        double d2 = 0, r2 = 0, dmax = 0, rmax = 0;
        long k = 0, extra = 0;
        Judged j = scan(path, na, nz, [&](long i, double v) {
            acc(i, v);
            if (i % stride == 0) {
                if (k < rn) {
                    double d = v - (double)ref[k];
                    d2 += d * d; r2 += (double)ref[k] * ref[k];
                    dmax = std::fmax(dmax, std::fabs(d)); rmax = std::fmax(rmax, std::fabs((double)ref[k]));
                } else {
                    ++extra;
                }
                ++k;
            }
        });
        // A sample of the wrong length is a mismatch, never a silent pass.
        double relerr = r2 > 0 ? std::sqrt(d2 / r2) : std::sqrt(d2);
        double maxerr = rmax > 0 ? dmax / rmax : dmax;
        if (k != rn || extra) { relerr = 1e30; maxerr = 1e30; }
        std::printf("{\"count\": %ld, \"judged\": %ld, \"nonfinite\": %ld, \"l2\": %.9e, \"sum\": %.9e, "
                    "\"maxabs\": %.9e, \"nsample\": %ld, \"nsample_ref\": %ld, \"relerr_l2\": %.9e, \"maxerr\": %.9e}\n",
                    j.file_count, n, j.nonfinite, std::sqrt(l2), sum, maxabs, k, rn, relerr, maxerr);
        return 0;
    }
    die("unknown verb: ", verb.c_str());
}
