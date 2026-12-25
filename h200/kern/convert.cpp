// BT.709 limited range -> RGB24. Only changed tiles are converted when there is a base.
// Swscale remains the default compatibility path for other formats/ranges.
// Tile rows are parallelized with a lightweight persistent pthread pool while
// keeping 100% bit-exact BT.709 integer arithmetic (verified by tests/film_compat.py).
#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <pthread.h>
#include <unistd.h>

static inline uint8_t sat(int v) {
    return (uint8_t)std::min(255, std::max(0, (v + 8192) >> 14));
}

namespace {

struct ConvertJob {
    const uint8_t* y;
    int ys;
    const uint8_t* u;
    int us;
    const uint8_t* v;
    int vs;
    int width;
    int height;
    int tile;
    const uint8_t* mask;
    const uint8_t* prev;
    uint8_t* dst;
    int total_ty;
    int active_workers;
};

static void convert_tile_rows(const ConvertJob& j, int ty_begin, int ty_end) {
    const int width = j.width;
    const int tile = j.tile;
    const int tw = width / tile;
    const bool copy_unchanged = (j.mask != nullptr && j.prev != nullptr && j.prev != j.dst);
    const int ys = j.ys, us = j.us, vs = j.vs;
    const uint8_t* __restrict y = j.y;
    const uint8_t* __restrict u = j.u;
    const uint8_t* __restrict v = j.v;
    const uint8_t* __restrict prev = j.prev;
    uint8_t* __restrict dst = j.dst;

    for (int ty = ty_begin; ty < ty_end; ++ty) {
        const int by = ty * tile;
        const uint8_t* mrow = j.mask ? j.mask + ty * tw : nullptr;
        if (mrow) {
            bool any_changed = false;
            for (int tx = 0; tx < tw; ++tx) {
                if (mrow[tx]) {
                    any_changed = true;
                    break;
                }
            }
            if (!any_changed) {
                if (copy_unchanged) {
                    std::memcpy(dst + 3LL * by * width,
                                prev + 3LL * by * width,
                                3LL * tile * width);
                }
                continue;
            }
        }
        for (int tx = 0; tx < tw;) {
            if (mrow && !mrow[tx]) {
                int start_tx = tx;
                while (tx < tw && !mrow[tx]) ++tx;
                if (copy_unchanged) {
                    const int start = start_tx * tile;
                    const size_t bytes = 3ULL * static_cast<size_t>(tx - start_tx) * tile;
                    for (int row = by; row < by + tile; ++row) {
                        const size_t off = 3ULL * (static_cast<size_t>(row) * width + start);
                        std::memcpy(dst + off, prev + off, bytes);
                    }
                }
                continue;
            }
            int start_tx = tx;
            while (tx < tw && (!mrow || mrow[tx])) ++tx;
            const int start = start_tx * tile;
            const int end = tx * tile;
            for (int row = by; row < by + tile; ++row) {
                const uint8_t* __restrict yr = y + static_cast<size_t>(row) * ys;
                const uint8_t* __restrict ur = u + static_cast<size_t>(row) * us;
                const uint8_t* __restrict vr = v + static_cast<size_t>(row) * vs;
                uint8_t* __restrict o = dst + 3LL * row * width;
                #pragma omp simd
                for (int i = start; i < end; ++i) {
                    int l = (yr[i] - 16) * 19078;
                    int a = ur[i] - 128, b = vr[i] - 128;
                    o[3 * i] = sat(l + 29372 * b);
                    o[3 * i + 1] = sat(l - 3494 * a - 8732 * b);
                    // Match this swscale build's signed overflow for out-of-range
                    // limited YUV. Exhaustively checked by tests/film_compat.py.
                    int blue = l + 34610 * a;
                    o[3 * i + 2] = blue >= (512 << 14) - 8192 ? 0 : sat(blue);
                }
            }
        }
    }
}

static inline void slice_bounds(int total, int workers, int id, int& begin, int& end) {
    begin = (total * id) / workers;
    end = (total * (id + 1)) / workers;
}

class RowPool {
public:
    static constexpr int kMaxWorkers = 8;

    RowPool() : owner_pid_(getpid()) {
        int want = 4;
        if (const char* env = std::getenv("FC_CONVERT_THREADS")) {
            char* end = nullptr;
            long val = std::strtol(env, &end, 10);
            if (end != env) {
                want = static_cast<int>(val);
            }
        }
        if (want < 1) want = 1;
        if (want > kMaxWorkers) want = kMaxWorkers;
        nworkers_ = 1;
        pthread_mutex_init(&run_mu_, nullptr);
        pthread_mutex_init(&mu_, nullptr);
        pthread_cond_init(&cv_work_, nullptr);
        pthread_cond_init(&cv_done_, nullptr);
        for (int i = 1; i < want; ++i) {
            args_[i] = WorkerArg{this, i};
            if (pthread_create(&threads_[i], nullptr, &RowPool::entry, &args_[i]) != 0) {
                break;
            }
            nworkers_ = i + 1;
        }
    }

    ~RowPool() {
        if (getpid() != owner_pid_) return;
        if (nworkers_ > 1) {
            pthread_mutex_lock(&mu_);
            stop_ = true;
            ++gen_;
            pthread_cond_broadcast(&cv_work_);
            pthread_mutex_unlock(&mu_);
            for (int i = 1; i < nworkers_; ++i) {
                pthread_join(threads_[i], nullptr);
            }
        }
        pthread_cond_destroy(&cv_done_);
        pthread_cond_destroy(&cv_work_);
        pthread_mutex_destroy(&mu_);
        pthread_mutex_destroy(&run_mu_);
    }

    void run(const ConvertJob& job) {
        if (nworkers_ <= 1 || job.total_ty <= 1 || getpid() != owner_pid_) {
            convert_tile_rows(job, 0, job.total_ty);
            return;
        }
        const int workers = std::min(nworkers_, job.total_ty);
        if (workers <= 1) {
            convert_tile_rows(job, 0, job.total_ty);
            return;
        }
        pthread_mutex_lock(&run_mu_);
        pthread_mutex_lock(&mu_);
        job_ = job;
        job_.active_workers = workers;
        remaining_ = workers - 1;
        ++gen_;
        pthread_cond_broadcast(&cv_work_);
        pthread_mutex_unlock(&mu_);

        int b0 = 0, e0 = 0;
        slice_bounds(job.total_ty, workers, 0, b0, e0);
        convert_tile_rows(job, b0, e0);

        pthread_mutex_lock(&mu_);
        while (remaining_ > 0) {
            pthread_cond_wait(&cv_done_, &mu_);
        }
        pthread_mutex_unlock(&mu_);
        pthread_mutex_unlock(&run_mu_);
    }

private:
    struct WorkerArg {
        RowPool* pool;
        int id;
    };

    static void* entry(void* p) {
        auto* arg = static_cast<WorkerArg*>(p);
        arg->pool->worker_loop(arg->id);
        return nullptr;
    }

    void worker_loop(int id) {
        uint64_t seen = 0;
        for (;;) {
            pthread_mutex_lock(&mu_);
            while (!stop_ && gen_ == seen) {
                pthread_cond_wait(&cv_work_, &mu_);
            }
            if (stop_) {
                pthread_mutex_unlock(&mu_);
                return;
            }
            seen = gen_;
            ConvertJob local = job_;
            pthread_mutex_unlock(&mu_);

            if (id < local.active_workers) {
                int b = 0, e = 0;
                slice_bounds(local.total_ty, local.active_workers, id, b, e);
                convert_tile_rows(local, b, e);
                pthread_mutex_lock(&mu_);
                if (--remaining_ == 0) {
                    pthread_cond_signal(&cv_done_);
                }
                pthread_mutex_unlock(&mu_);
            }
        }
    }

    pid_t owner_pid_;
    int nworkers_ = 1;
    pthread_mutex_t run_mu_{};
    pthread_mutex_t mu_{};
    pthread_cond_t cv_work_{};
    pthread_cond_t cv_done_{};
    pthread_t threads_[kMaxWorkers]{};
    WorkerArg args_[kMaxWorkers]{};
    ConvertJob job_{};
    uint64_t gen_ = 0;
    int remaining_ = 0;
    bool stop_ = false;
};

static RowPool& pool() {
    static RowPool instance;
    return instance;
}

}  // namespace

extern "C" void convert444(const uint8_t* __restrict y, int ys, const uint8_t* __restrict u, int us,
                           const uint8_t* __restrict v, int vs, int width, int height, int tile,
                           const uint8_t* mask, const uint8_t* prev, uint8_t* __restrict dst) {
    if (tile <= 0 || width <= 0 || height <= 0) return;
    const int total_ty = height / tile;
    ConvertJob job{y, ys, u, us, v, vs, width, height, tile, mask, prev, dst, total_ty, 1};
    // Avoid thread wake overhead on tiny in-place partial updates.
    if (mask != nullptr && (prev == nullptr || prev == dst)) {
        const int total_tiles = total_ty * (width / tile);
        int changed = 0;
        for (int i = 0; i < total_tiles; ++i) {
            changed += mask[i] != 0;
        }
        if (changed < 64) {
            convert_tile_rows(job, 0, total_ty);
            return;
        }
    }
    pool().run(job);
}
