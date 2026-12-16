// kt-kernel XPU mailbox: GPU-initiated hand-off of a hybrid MoE layer's CPU experts (Intel GPUs, SYCL).
//
// The GPU and a CPU proxy thread share a mailbox. All GPU work is ordinary kernels on the caller's in-order queue,
// so the whole exchange records into an XPU graph and needs no host callback, event or copy command:
//
//   dispatch  K1  copy the layer's tokens, top-k expert ids and weights into the mailbox (host USM)
//             K2  publish a sequence number (system-scope release store)
//   ...           the GPU experts run here, while the CPU works
//   combine   K3  poll the CPU's "done" word until it equals the sequence number (bounded), acknowledge
//             K4  add the CPU experts' output from the mailbox to the GPU experts' output
//
// The proxy thread polls the sequence number, runs the layer's CPU experts in place on the mailbox through a C
// entry point of the kt-kernel MoE object (MOE.forward_entry()), and publishes "done".
//
// Scope and failures:
//   * One mailbox, and one proxy thread, per context and shape. Each registered MoE layer gets its own handle, which
//     dispatch() names, so two models of the same shape share the proxy (it serialises their CPU work, as their
//     worker pools may be shared) but not their weights. The mailbox keeps a reference to every registered MoE
//     object until release(), so graphs that recorded a hand-off can keep replaying it.
//   * Each queue that dispatches gets its own slot (control words and payload), up to kMaxSlots: an eager queue and
//     a graph's capture queue never share an input/output buffer. Per queue, dispatch() and combine() must alternate.
//   * A request fails when K3 gives up waiting (timeout) or when the proxy reports an error with the sequence number
//     (the CPU forward failed, the handle is unknown, too many tokens). K4 then adds nothing, and the slot stays
//     failed: every later hand-off on it is refused at dispatch (K1 writes nothing, K2 publishes nothing) and adds
//     nothing either, so the inputs and outputs of the CPU work still outstanding are never reused. check() raises
//     once a request has failed; reset() waits for the CPU to finish and clears the failure.
//
// Where "done" lives (KT_XPU_MAILBOX_DONE):
//   device (default)  GPU memory mapped into the host through a Level Zero IPC handle, as Intel SHMEM maps its
//                     completion array. The CPU writes it through the PCI BAR; K3 polls local memory.
//   host              host USM. Devices that do not declare aspect::usm_atomic_host_allocations (Arc B60 does not)
//                     give no guarantee here: their atomic loads write the value they read back and can lose the
//                     CPU's store, so the proxy re-publishes "done" until the GPU acknowledges it. Diagnostic only.
// Plain loads compile to cached loads, so nothing guarantees that they observe the CPU's write inside a running
// kernel (on Arc B60 they did only in runs where another process used, or may have used, the card). K3 uses
// acquire loads, which also order K4's plain reads of the result.
//
// Keep-warm (KT_XPU_MAILBOX_KEEPWARM_CPUS=c0,c1,...): while the GPU works between two hand-offs, helper threads
// pinned to the listed CPUs read one cache line per 4 KiB page of a private buffer, pausing
// KT_XPU_MAILBOX_KEEPWARM_PAUSE_US (default 1) between 1 MiB strides. On 2x Xeon 6980P the uncore clock otherwise
// falls from 2.2 to about 1.4 GHz while the CPU waits for the GPU, and the next CPU step runs 30-40% slower; in
// SGLang decoding the helpers kept it at 1.9-2.2 GHz. Raising the uncore's minimum frequency does the same.
// Other knobs: KT_XPU_MAILBOX_SPIN_US (proxy polling before it backs off to 100 us sleeps, default 2000),
// KT_XPU_MAILBOX_STATS_FILE (JSON line of counters each time the proxy goes idle), KT_XPU_MAILBOX_ZERO_ANSWER=1
// (answer with zeros without running the experts; timing experiments only).
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

namespace py = pybind11;

#include <immintrin.h>
#include <level_zero/ze_api.h>
#include <pthread.h>
#include <sched.h>
#include <sys/mman.h>
#include <time.h>

#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <sycl/ext/oneapi/backend/level_zero.hpp>
#include <sycl/sycl.hpp>
#include <thread>
#include <vector>

class KtMbxDispatch64;
class KtMbxDispatch32;
class KtMbxPublish;
class KtMbxWait;
class KtMbxCombine;

namespace {

using SysAtomic = sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::system,
                                   sycl::access::address_space::global_space>;
constexpr auto kSys = sycl::memory_scope::system;
constexpr size_t kPage = 4096;
constexpr int kMaxSlots = 4;
// "done" carries the request's sequence number (31 bits, never 0) and, in the top bit, whether it failed.
constexpr uint32_t kSeqMask = 0x7FFFFFFFu;
constexpr uint32_t kErrorBit = 0x80000000u;

// int(moe, &qlen, k, expert_ids, weights, input, output): one CPU MoE forward on the calling thread; 0 on success.
using Handler = int (*)(void*, int*, int, const int64_t*, const float*, const void*, void*);

enum Mode : int { kServe = 0, kEmpty = 1 };  // kEmpty: answer with zeros, no CPU expert work (for breakdowns)

// Device USM words of a slot, written by the kernels.
enum DevWord : int { kSeq = 0, kPolls = 1, kTimeouts = 2, kFailed = 3, kCpuErrors = 4, kRefused = 5 };
// Host USM words of a slot, written by K2/K3 for the host to read.
enum StatWord : int {
  kStatLastPolls = 0,
  kStatTotalPolls = 1,
  kStatTimeouts = 2,
  kStatFailed = 3,
  kStatCpuErrors = 4,
  kStatRefused = 5
};

struct Registration {
  Handler fn = nullptr;  // nullptr once released
  void* obj = nullptr;
  int capacity = 0;           // most tokens the layer's buffers take
  PyObject* owner = nullptr;  // strong reference to the MoE object, dropped by release()
};

struct Slot {
  sycl::queue* queue = nullptr;  // the queue this slot serves; a key, never dereferenced by the proxy
  // Control words, each on its own page of host USM.
  uint32_t* submit = nullptr;    // sequence number published by the GPU
  int32_t* req = nullptr;        // [0] handle, [1] number of tokens; written by K1
  uint32_t* done = nullptr;      // sequence number (| kErrorBit) published by the proxy: the address the CPU writes
  uint32_t* done_gpu = nullptr;  // the same word as the GPU addresses it (== done when it lives in host USM)
  bool done_on_device = false;
  uint32_t* ack = nullptr;   // last sequence number the GPU's wait kernel observed
  uint32_t* stat = nullptr;  // StatWord
  // Payload, host USM.
  int64_t* ids = nullptr;
  float* weights = nullptr;
  uint16_t* x = nullptr;    // bf16 tokens, GPU -> CPU
  uint16_t* out = nullptr;  // bf16 CPU expert output, CPU -> GPU
  uint32_t* dev = nullptr;  // device USM, DevWord
  // Proxy thread only.
  uint32_t last = 0;       // last sequence number served
  uint32_t last_word = 0;  // the "done" value published for it
  bool pending_ack = false;
  std::atomic<uint32_t> served{0};  // == last, for reset()
  // Enqueue side, guarded by Mailbox::mu.
  bool dispatched = false;
  int dispatched_tokens = 0;
};

struct Mailbox {
  sycl::context ctx;
  sycl::device device;
  std::optional<sycl::queue> maint;  // for the mailbox's own memsets, never for the caller's work
  int max_tokens = 0, hidden = 0, topk = 0;
  bool want_done_on_device = true;

  std::mutex mu;                   // guards regs, slot creation, the enqueue state of the slots and last_error
  std::vector<Registration> regs;  // index = handle
  std::array<std::unique_ptr<Slot>, kMaxSlots> slots;
  std::atomic<int> nslots{0};
  std::string last_error;

  std::thread proxy;
  std::atomic<bool> stop{false};
  std::atomic<int> mode{kServe};
  std::atomic<uint64_t> served{0}, republished{0}, cpu_ns{0}, errors{0}, parks{0};
  std::atomic<uint64_t> gap_ns{0}, gaps{0};  // done -> next request, counted when under 5 ms (same token stream)
  std::string stats_file;                    // KT_XPU_MAILBOX_STATS_FILE: one JSON line each time the proxy goes idle
  std::atomic<int> keepwarm{0};              // 1 while the GPU works between hand-offs (helpers generate traffic)
  std::vector<std::thread> helpers;
  std::atomic<uint64_t> keepwarm_lines{0};
  uint64_t spin_ns = 2'000'000;  // keep polling this long after the last request before parking
};
// Never destroyed: proxies are joined by shutdown(), and owners must not be released after the interpreter is gone.
std::vector<std::unique_ptr<Mailbox>>& boxes() {
  static auto* const instance = new std::vector<std::unique_ptr<Mailbox>>();
  return *instance;
}
std::mutex g_boxes_mu;
// Held around every CPU forward, by every proxy: two mailboxes (two shapes) may still share a kt-kernel worker pool.
// Lock order: g_cpu_mu before Mailbox::mu.
std::mutex g_cpu_mu;

inline uint64_t now_ns() {
  return static_cast<uint64_t>(
      std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch())
          .count());
}

uint32_t stat_load(const Slot& sl, StatWord w) { return __atomic_load_n(&sl.stat[w], __ATOMIC_ACQUIRE); }

void record_error(Mailbox* m, const std::string& message) {
  std::fprintf(stderr, "[kt-xpu-mailbox] %s\n", message.c_str());
  m->errors.fetch_add(1, std::memory_order_relaxed);
  std::lock_guard<std::mutex> lock(m->mu);
  m->last_error = message;
}

// Runs request s of a slot and publishes its "done" word. Returns the CPU time.
uint64_t serve(Mailbox* m, Slot& sl, uint32_t s) {
  const int handle = sl.req[0];
  int qlen = sl.req[1];
  const uint64_t t0 = now_ns();
  bool ok = false;
  if (m->mode.load(std::memory_order_relaxed) == kEmpty) {
    if (qlen > 0 && qlen <= m->max_tokens) std::memset(sl.out, 0, static_cast<size_t>(qlen) * m->hidden * 2);
    ok = true;
  } else if (qlen <= 0 || qlen > m->max_tokens) {
    record_error(
        m, "request with " + std::to_string(qlen) + " tokens, outside [1, " + std::to_string(m->max_tokens) + "]");
  } else {
    // Looked up and called under g_cpu_mu, so release() cannot drop the MoE object in between.
    std::lock_guard<std::mutex> cpu_lock(g_cpu_mu);
    Registration r;
    {
      std::lock_guard<std::mutex> lock(m->mu);
      if (handle >= 0 && handle < static_cast<int>(m->regs.size())) r = m->regs[handle];
    }
    if (r.fn == nullptr) {
      record_error(m, "no CPU experts registered for handle " + std::to_string(handle));
    } else if (qlen > r.capacity) {
      record_error(m, "request with " + std::to_string(qlen) + " tokens for handle " + std::to_string(handle) +
                          ", whose layer takes at most " + std::to_string(r.capacity));
    } else {
      const int status = r.fn(r.obj, &qlen, m->topk, sl.ids, sl.weights, sl.x, sl.out);
      if (status == 0) {
        ok = true;
      } else {
        record_error(
            m, "CPU experts of handle " + std::to_string(handle) + " failed (status " + std::to_string(status) + ")");
      }
    }
  }
  const uint64_t t1 = now_ns();
  const uint32_t word = ok ? s : (s | kErrorBit);
  __atomic_store_n(sl.done, word, __ATOMIC_RELEASE);
  if (sl.done_on_device) _mm_sfence();  // the BAR mapping is write-combining: push the store out now
  sl.last = s;
  sl.last_word = word;
  sl.pending_ack = !sl.done_on_device;
  sl.served.store(s, std::memory_order_release);
  return t1 - t0;
}

void proxy_loop(Mailbox* m) {
  (void)pthread_setname_np(pthread_self(), "kt-mbx-proxy");
  uint64_t last_active = now_ns();
  uint32_t idle = 0;
  uint64_t seen_timeouts = 0;
  uint64_t dumped = 0;
  while (!m->stop.load(std::memory_order_relaxed)) {
    bool worked = false;
    const int n = m->nslots.load(std::memory_order_acquire);
    for (int i = 0; i < n; ++i) {
      Slot& sl = *m->slots[i];
      const uint32_t s = __atomic_load_n(sl.submit, __ATOMIC_ACQUIRE);
      if (s == sl.last) {
        if (sl.pending_ack) {
          // Host placement only: the GPU's polls may have written the old value back over ours.
          if (__atomic_load_n(sl.ack, __ATOMIC_ACQUIRE) == sl.last) {
            sl.pending_ack = false;
          } else if (__atomic_load_n(sl.done, __ATOMIC_ACQUIRE) != sl.last_word) {
            __atomic_store_n(sl.done, sl.last_word, __ATOMIC_RELEASE);
            m->republished.fetch_add(1, std::memory_order_relaxed);
          }
        }
        continue;
      }
      worked = true;
      idle = 0;
      m->keepwarm.store(0, std::memory_order_relaxed);
      const uint64_t t0 = now_ns();
      if (t0 - last_active < 5'000'000) {
        m->gap_ns.fetch_add(t0 - last_active, std::memory_order_relaxed);
        m->gaps.fetch_add(1, std::memory_order_relaxed);
      }
      const uint64_t cpu = serve(m, sl, s);
      last_active = now_ns();
      if (!m->helpers.empty()) m->keepwarm.store(1, std::memory_order_relaxed);
      m->cpu_ns.fetch_add(cpu, std::memory_order_relaxed);
      m->served.fetch_add(1, std::memory_order_relaxed);
    }
    if (worked) continue;
    _mm_pause();
    if ((++idle & 0x3FF) == 0 && now_ns() - last_active > m->spin_ns) {
      // Idle: the GPU cannot interrupt us, so keep polling, but from a sleep. The first request after an
      // idle period pays up to this interval plus the wake-up.
      uint64_t timeouts = 0, total_polls = 0;
      for (int i = 0; i < n; ++i) {
        timeouts += stat_load(*m->slots[i], kStatTimeouts);
        total_polls += stat_load(*m->slots[i], kStatTotalPolls);
      }
      if (timeouts != seen_timeouts) {
        std::fprintf(stderr,
                     "[kt-xpu-mailbox] the GPU gave up waiting for the CPU experts %llu time(s); "
                     "those requests failed (see check())\n",
                     (unsigned long long)(timeouts - seen_timeouts));
        seen_timeouts = timeouts;
      }
      if (!m->stats_file.empty() && m->served.load(std::memory_order_relaxed) != dumped) {
        dumped = m->served.load(std::memory_order_relaxed);
        if (FILE* f = std::fopen(m->stats_file.c_str(), "a")) {
          std::fprintf(f,
                       "{\"served\": %llu, \"cpu_ns\": %llu, \"gap_ns\": %llu, \"gaps\": %llu, \"republished\": %llu, "
                       "\"total_polls\": %llu, \"timeouts\": %llu, \"errors\": %llu}\n",
                       (unsigned long long)dumped, (unsigned long long)m->cpu_ns.load(),
                       (unsigned long long)m->gap_ns.load(), (unsigned long long)m->gaps.load(),
                       (unsigned long long)m->republished.load(), (unsigned long long)total_polls,
                       (unsigned long long)timeouts, (unsigned long long)m->errors.load());
          std::fclose(f);
        }
      }
      m->keepwarm.store(0, std::memory_order_relaxed);
      m->parks.fetch_add(1, std::memory_order_relaxed);
      timespec ts{0, 100'000};
      nanosleep(&ts, nullptr);
    }
  }
}

void keepwarm_loop(Mailbox* m, int cpu, int pause_us) {
  cpu_set_t set;
  CPU_ZERO(&set);
  CPU_SET(cpu, &set);
  (void)pthread_setaffinity_np(pthread_self(), sizeof(set), &set);
  (void)pthread_setname_np(pthread_self(), "kt-mbx-warm");
  const size_t n = 512ul << 20;
  auto* buf = static_cast<volatile uint8_t*>(std::aligned_alloc(4096, n));
  if (buf == nullptr) return;
  std::memset(const_cast<uint8_t*>(buf), 1, n);  // first touch from this CPU: the buffer lives on its node
  size_t off = 0;
  uint64_t sum = 0, lines = 0;
  while (!m->stop.load(std::memory_order_relaxed)) {
    if (m->keepwarm.load(std::memory_order_relaxed) == 0) {
      for (int i = 0; i < 64; ++i) _mm_pause();
      continue;
    }
    for (int i = 0; i < 256; ++i) {
      sum += buf[off];
      off += 4096;
      if (off >= n) off = 0;
    }
    lines += 256;
    const uint64_t until = now_ns() + static_cast<uint64_t>(pause_us) * 1000;
    while (now_ns() < until && m->keepwarm.load(std::memory_order_relaxed)) _mm_pause();
  }
  m->keepwarm_lines.fetch_add(lines + (sum & 0), std::memory_order_relaxed);
  std::free(const_cast<uint8_t*>(buf));
}

Mailbox& box(int id) {
  std::lock_guard<std::mutex> lock(g_boxes_mu);
  if (id < 0 || id >= static_cast<int>(boxes().size())) throw std::invalid_argument("kt-xpu-mailbox: unknown mailbox");
  return *boxes()[static_cast<size_t>(id)];
}

inline float bf16_to_f32(uint16_t v) { return sycl::bit_cast<float>(static_cast<uint32_t>(v) << 16); }
inline uint16_t f32_to_bf16(float f) {
  uint32_t u = sycl::bit_cast<uint32_t>(f);
  if ((u & 0x7FFFFFFFu) > 0x7F800000u) return 0x7FC0;  // NaN
  u += 0x7FFFu + ((u >> 16) & 1u);                     // round to nearest even
  return static_cast<uint16_t>(u >> 16);
}

// Allocates and zeroes a slot for queue q. Mailbox::mu must be held.
std::unique_ptr<Slot> make_slot(Mailbox& m, sycl::queue* q) {
  auto sl = std::make_unique<Slot>();
  sl->queue = q;
  auto host = [&](size_t bytes) {
    const size_t n = (bytes + kPage - 1) / kPage * kPage;
    void* p = sycl::aligned_alloc_host(kPage, n, m.ctx);
    if (p == nullptr) throw std::runtime_error("kt-xpu-mailbox: host USM allocation failed");
    std::memset(p, 0, n);
    return p;
  };
  const size_t t = static_cast<size_t>(m.max_tokens);
  sl->submit = static_cast<uint32_t*>(host(kPage));
  sl->req = static_cast<int32_t*>(host(kPage));
  sl->done = static_cast<uint32_t*>(host(kPage));
  sl->ack = static_cast<uint32_t*>(host(kPage));
  sl->stat = static_cast<uint32_t*>(host(kPage));
  sl->ids = static_cast<int64_t*>(host(t * m.topk * sizeof(int64_t)));
  sl->weights = static_cast<float*>(host(t * m.topk * sizeof(float)));
  sl->x = static_cast<uint16_t*>(host(t * m.hidden * 2));
  sl->out = static_cast<uint16_t*>(host(t * m.hidden * 2));
  sl->dev = static_cast<uint32_t*>(sycl::aligned_alloc_device(kPage, kPage, m.device, m.ctx));
  if (sl->dev == nullptr) throw std::runtime_error("kt-xpu-mailbox: device USM allocation failed");
  m.maint->memset(sl->dev, 0, kPage).wait();
  sl->done_gpu = sl->done;
  if (m.want_done_on_device) {
    // "done" in GPU memory, mapped into the host: 2 MiB so the allocation is its own buffer object.
    const size_t len = 2u << 20;
    auto* d = static_cast<uint32_t*>(sycl::aligned_alloc_device(len, len, m.device, m.ctx));
    void* map = MAP_FAILED;
    if (d != nullptr) {
      m.maint->memset(d, 0, len).wait();
      auto zctx = sycl::get_native<sycl::backend::ext_oneapi_level_zero>(m.ctx);
      ze_ipc_mem_handle_t h{};
      if (zeMemGetIpcHandle(zctx, d, &h) == ZE_RESULT_SUCCESS) {
        int fd;
        std::memcpy(&fd, &h, sizeof(fd));
        map = mmap(nullptr, len, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
        zeMemPutIpcHandle(zctx, h);
      }
    }
    if (map != MAP_FAILED) {
      sl->done = static_cast<uint32_t*>(map);
      sl->done_gpu = d;
      sl->done_on_device = true;
    } else {
      std::fprintf(stderr, "[kt-xpu-mailbox] cannot map device memory into the host; keeping \"done\" in host USM\n");
      if (d != nullptr) sycl::free(d, m.ctx);
    }
  }
  return sl;
}

// The slot serving queue q, created on first use. Mailbox::mu must be held.
Slot& slot_locked(Mailbox& m, sycl::queue* q) {
  const int n = m.nslots.load(std::memory_order_relaxed);
  for (int i = 0; i < n; ++i)
    if (m.slots[i]->queue == q) return *m.slots[i];
  if (n == kMaxSlots) {
    throw std::runtime_error("kt-xpu-mailbox: a mailbox serves at most " + std::to_string(kMaxSlots) +
                             " queues, and this is one more");
  }
  m.slots[n] = make_slot(m, q);
  m.nslots.store(n + 1, std::memory_order_release);  // publishes the slot to the proxy
  return *m.slots[n];
}

Slot* find_slot_locked(Mailbox& m, sycl::queue* q) {
  const int n = m.nslots.load(std::memory_order_relaxed);
  for (int i = 0; i < n; ++i)
    if (m.slots[i]->queue == q) return m.slots[i].get();
  return nullptr;
}

// Test hook: the C entry point of a CPU forward that always fails, as one that threw would.
int failing_forward(void*, int*, int, const int64_t*, const float*, const void*, void*) { return 2; }

}  // namespace

int create(intptr_t queue_ptr, int max_tokens, int hidden, int topk) {
  auto* q = reinterpret_cast<sycl::queue*>(queue_ptr);
  if (max_tokens <= 0 || hidden <= 0 || topk <= 0) throw std::invalid_argument("kt-xpu-mailbox: bad shape");
  if (!q->get_device().has(sycl::aspect::usm_host_allocations))
    throw std::runtime_error("kt-xpu-mailbox: the device cannot access host USM");
  std::lock_guard<std::mutex> boxes_lock(g_boxes_mu);
  // One mailbox (and one proxy thread) per context and shape: every MoE layer of a model shares it, and so do
  // same-shaped models (each layer has its own handle).
  for (size_t i = 0; i < boxes().size(); ++i) {
    const Mailbox& b = *boxes()[i];
    if (b.ctx == q->get_context() && b.max_tokens == max_tokens && b.hidden == hidden && b.topk == topk)
      return static_cast<int>(i);
  }
  auto m = std::make_unique<Mailbox>();
  m->ctx = q->get_context();
  m->device = q->get_device();
  m->maint.emplace(m->ctx, m->device, sycl::property::queue::in_order());
  m->max_tokens = max_tokens;
  m->hidden = hidden;
  m->topk = topk;
  if (const char* e = std::getenv("KT_XPU_MAILBOX_SPIN_US")) m->spin_ns = std::strtoull(e, nullptr, 10) * 1000ull;
  if (const char* e = std::getenv("KT_XPU_MAILBOX_ZERO_ANSWER")) m->mode.store(std::atoi(e) != 0 ? kEmpty : kServe);
  if (const char* e = std::getenv("KT_XPU_MAILBOX_STATS_FILE")) m->stats_file = e;
  const char* where = std::getenv("KT_XPU_MAILBOX_DONE");
  m->want_done_on_device = where == nullptr || std::string(where) != "host";
  {
    std::lock_guard<std::mutex> lock(m->mu);
    (void)slot_locked(*m, q);
  }
  m->proxy = std::thread(proxy_loop, m.get());
  if (const char* e = std::getenv("KT_XPU_MAILBOX_KEEPWARM_CPUS")) {
    int pause_us = 1;
    if (const char* p = std::getenv("KT_XPU_MAILBOX_KEEPWARM_PAUSE_US")) pause_us = std::atoi(p);
    std::string list(e);
    size_t pos = 0;
    while (pos < list.size()) {
      size_t comma = list.find(',', pos);
      const std::string tok = list.substr(pos, comma == std::string::npos ? std::string::npos : comma - pos);
      if (!tok.empty()) m->helpers.emplace_back(keepwarm_loop, m.get(), std::atoi(tok.c_str()), pause_us);
      if (comma == std::string::npos) break;
      pos = comma + 1;
    }
  }
  boxes().push_back(std::move(m));
  return static_cast<int>(boxes().size()) - 1;
}

// moe.forward_entry() must return (fn, obj, capacity, hidden_size, num_experts_per_tok). Returns the handle that
// dispatch() takes; registering the same layer again returns its existing handle.
int register_layer(int id, py::object moe) {
  py::tuple e = moe.attr("forward_entry")();
  if (e.size() != 5) {
    throw std::invalid_argument(
        "kt-xpu-mailbox: forward_entry() must return (fn, obj, capacity, hidden_size, num_experts_per_tok)");
  }
  const auto fn = reinterpret_cast<Handler>(e[0].cast<intptr_t>());
  auto* obj = reinterpret_cast<void*>(e[1].cast<intptr_t>());
  const int capacity = e[2].cast<int>();
  const int hidden = e[3].cast<int>();
  const int topk = e[4].cast<int>();
  Mailbox& m = box(id);
  if (fn == nullptr) throw std::invalid_argument("kt-xpu-mailbox: forward_entry() returned no function");
  if (hidden != m.hidden || topk != m.topk) {
    throw std::invalid_argument("kt-xpu-mailbox: the layer has hidden size " + std::to_string(hidden) + " and top-k " +
                                std::to_string(topk) + ", the mailbox " + std::to_string(m.hidden) + " and " +
                                std::to_string(m.topk));
  }
  if (capacity < 1) throw std::invalid_argument("kt-xpu-mailbox: the layer takes no tokens (capacity < 1)");
  std::lock_guard<std::mutex> lock(m.mu);
  for (size_t h = 0; h < m.regs.size(); ++h)
    if (m.regs[h].fn == fn && m.regs[h].obj == obj) return static_cast<int>(h);
  Registration r;
  r.fn = fn;
  r.obj = obj;
  r.capacity = capacity;
  r.owner = moe.inc_ref().ptr();
  m.regs.push_back(r);
  return static_cast<int>(m.regs.size()) - 1;
}

// Drops the handle and the reference to its MoE object. Only once no graph that dispatches to it can replay: a later
// hand-off to the handle fails.
void release(int id, int handle) {
  Mailbox& m = box(id);
  PyObject* owner = nullptr;
  {
    py::gil_scoped_release nogil;  // the proxy may be inside a forward; it does not need the GIL to finish it
    std::lock_guard<std::mutex> cpu_lock(g_cpu_mu);
    std::lock_guard<std::mutex> lock(m.mu);
    if (handle < 0 || handle >= static_cast<int>(m.regs.size()) || m.regs[handle].fn == nullptr)
      throw std::invalid_argument("kt-xpu-mailbox: not a registered handle");
    owner = m.regs[handle].owner;
    m.regs[handle] = Registration{};
  }
  Py_XDECREF(owner);
}

// Tokens x_dev [n, hidden] bf16, ids_dev [n, topk] int64 or int32, weights_dev [n, topk] float32: device USM.
void dispatch(intptr_t queue_ptr, int id, int handle, uintptr_t x_dev, uintptr_t ids_dev, int ids_bits,
              uintptr_t weights_dev, int n_tokens) {
  auto* q = reinterpret_cast<sycl::queue*>(queue_ptr);
  Mailbox& m = box(id);
  if (ids_bits != 64 && ids_bits != 32)
    throw std::invalid_argument("kt-xpu-mailbox: expert ids must be int32 or int64");
  Slot* slp = nullptr;
  {
    std::lock_guard<std::mutex> lock(m.mu);
    if (handle < 0 || handle >= static_cast<int>(m.regs.size()) || m.regs[handle].fn == nullptr)
      throw std::invalid_argument("kt-xpu-mailbox: not a registered handle");
    const int cap = std::min(m.regs[handle].capacity, m.max_tokens);
    if (n_tokens <= 0 || n_tokens > cap) {
      throw std::invalid_argument("kt-xpu-mailbox: " + std::to_string(n_tokens) + " tokens, outside [1, " +
                                  std::to_string(cap) + "] (the layer takes " +
                                  std::to_string(m.regs[handle].capacity) + ", the mailbox " +
                                  std::to_string(m.max_tokens) + ")");
    }
    slp = &slot_locked(m, q);
    if (slp->dispatched)
      throw std::runtime_error("kt-xpu-mailbox: dispatch() twice on one queue without combine() in between");
    slp->dispatched = true;
    slp->dispatched_tokens = n_tokens;
  }
  Slot& sl = *slp;
  const size_t nx = static_cast<size_t>(n_tokens) * m.hidden;
  const size_t nk = static_cast<size_t>(n_tokens) * m.topk;
  const auto* dx = reinterpret_cast<const uint16_t*>(x_dev);
  const auto* dw = reinterpret_cast<const float*>(weights_dev);
  uint16_t* hx = sl.x;
  int64_t* hids = sl.ids;
  float* hw = sl.weights;
  int32_t* req = sl.req;
  const uint32_t* failed = sl.dev + kFailed;
  if (ids_bits == 64) {
    const auto* dids = reinterpret_cast<const int64_t*>(ids_dev);
    q->parallel_for<KtMbxDispatch64>(sycl::range<1>(nx), [=](sycl::id<1> idx) {
      if (failed[0] != 0) return;  // the CPU may still be reading this slot's inputs
      const size_t i = idx[0];
      hx[i] = dx[i];
      if (i < nk) {
        hids[i] = dids[i];
        hw[i] = dw[i];
      }
      if (i == 0) {
        req[0] = handle;
        req[1] = n_tokens;
      }
    });
  } else {
    const auto* dids = reinterpret_cast<const int32_t*>(ids_dev);
    q->parallel_for<KtMbxDispatch32>(sycl::range<1>(nx), [=](sycl::id<1> idx) {
      if (failed[0] != 0) return;
      const size_t i = idx[0];
      hx[i] = dx[i];
      if (i < nk) {
        hids[i] = static_cast<int64_t>(dids[i]);
        hw[i] = dw[i];
      }
      if (i == 0) {
        req[0] = handle;
        req[1] = n_tokens;
      }
    });
  }
  uint32_t* submit = sl.submit;
  uint32_t* dev = sl.dev;
  uint32_t* stat = sl.stat;
  q->single_task<KtMbxPublish>([=] {
    if (dev[kFailed] != 0) {  // refused: nothing is published, so the CPU never sees this request
      dev[kRefused] += 1;
      SysAtomic r(stat[kStatRefused]);
      r.store(dev[kRefused], sycl::memory_order::release, kSys);
      return;
    }
    uint32_t s = (dev[kSeq] + 1) & kSeqMask;
    if (s == 0) s = 1;
    dev[kSeq] = s;
    SysAtomic a(submit[0]);
    a.store(s, sycl::memory_order::release, kSys);
  });
}

// y_dev [n, hidden] bf16 on the device: y += CPU expert output, unless the request failed. max_polls bounds the wait
// (about 0.25 us per poll with "done" in device memory, 1.5 us in host USM).
void combine(intptr_t queue_ptr, int id, uintptr_t y_dev, int n_tokens, int64_t max_polls) {
  auto* q = reinterpret_cast<sycl::queue*>(queue_ptr);
  Mailbox& m = box(id);
  if (max_polls < 0 || max_polls > UINT32_MAX) throw std::invalid_argument("kt-xpu-mailbox: max_polls out of range");
  Slot* slp = nullptr;
  {
    std::lock_guard<std::mutex> lock(m.mu);
    slp = find_slot_locked(m, q);
    if (slp == nullptr || !slp->dispatched)
      throw std::runtime_error("kt-xpu-mailbox: combine() without a dispatch() on this queue");
    if (n_tokens != slp->dispatched_tokens) {
      throw std::invalid_argument("kt-xpu-mailbox: combine() for " + std::to_string(n_tokens) +
                                  " tokens after a dispatch() of " + std::to_string(slp->dispatched_tokens));
    }
    slp->dispatched = false;
  }
  Slot& sl = *slp;
  uint32_t* done = sl.done_gpu;
  uint32_t* ack = sl.ack;
  uint32_t* stat = sl.stat;
  uint32_t* dev = sl.dev;
  const uint32_t cap = static_cast<uint32_t>(max_polls);
  q->single_task<KtMbxWait>([=] {
    if (dev[kFailed] != 0) return;  // refused at dispatch: nothing to wait for, and K4 adds nothing
    const uint32_t target = dev[kSeq];
    uint32_t polls = 0;
    uint32_t word = 0;
    bool answered = false;
    SysAtomic d(done[0]);
    for (; polls < cap; ++polls) {
      word = d.load(sycl::memory_order::acquire, kSys);
      if ((word & kSeqMask) == target) {
        answered = true;
        break;
      }
    }
    SysAtomic a(ack[0]);
    a.store(target, sycl::memory_order::release, kSys);
    dev[kPolls] += polls;
    stat[kStatLastPolls] = polls;
    stat[kStatTotalPolls] = dev[kPolls];
    if (!answered) {
      dev[kTimeouts] += 1;
      SysAtomic t(stat[kStatTimeouts]);
      t.store(dev[kTimeouts], sycl::memory_order::release, kSys);
    } else if ((word & kErrorBit) != 0) {
      dev[kCpuErrors] += 1;
      SysAtomic c(stat[kStatCpuErrors]);
      c.store(dev[kCpuErrors], sycl::memory_order::release, kSys);
    }
    if (!answered || (word & kErrorBit) != 0) {
      dev[kFailed] = 1;  // K4 and every later hand-off on this slot see it
      SysAtomic f(stat[kStatFailed]);
      f.store(1, sycl::memory_order::release, kSys);
    }
  });
  const size_t nx = static_cast<size_t>(n_tokens) * m.hidden;
  auto* dy = reinterpret_cast<uint16_t*>(y_dev);
  const uint16_t* hout = sl.out;
  const uint32_t* failed = dev + kFailed;
  q->parallel_for<KtMbxCombine>(sycl::range<1>(nx), [=](sycl::id<1> idx) {
    if (failed[0] != 0) return;  // never add an answer that is late, stale or missing
    const size_t i = idx[0];
    dy[i] = f32_to_bf16(bf16_to_f32(dy[i]) + bf16_to_f32(hout[i]));
  });
}

// Raises if a hand-off of this mailbox failed (timeout or CPU error) since the last reset(). Call it once the queues
// that use the mailbox are synchronised, before the forward pass's output is used: from the first failure on, the
// GPU skipped the CPU experts' contribution.
void check(int id) {
  Mailbox& m = box(id);
  bool failed = false;
  uint64_t timeouts = 0, cpu_errors = 0, refused = 0;
  const int n = m.nslots.load(std::memory_order_acquire);
  for (int i = 0; i < n; ++i) {
    const Slot& sl = *m.slots[i];
    failed = failed || stat_load(sl, kStatFailed) != 0;
    timeouts += stat_load(sl, kStatTimeouts);
    cpu_errors += stat_load(sl, kStatCpuErrors);
    refused += stat_load(sl, kStatRefused);
  }
  if (!failed) return;
  std::string last;
  {
    std::lock_guard<std::mutex> lock(m.mu);
    last = m.last_error;
  }
  throw std::runtime_error(
      "kt-xpu-mailbox: a CPU expert hand-off failed (timeouts so far: " + std::to_string(timeouts) +
      ", CPU errors so far: " + std::to_string(cpu_errors) + ", hand-offs refused since: " + std::to_string(refused) +
      "). The GPU added no CPU expert output from then on, so this forward pass's output is wrong; call reset() "
      "before the next one." +
      (last.empty() ? std::string() : " Last CPU error: " + last));
}

// Clears a failure once the CPU has answered every published request (waits up to timeout_ms), so that new requests
// cannot overwrite inputs the CPU is still reading. The queues that use the mailbox must be idle.
void reset(int id, int timeout_ms) {
  Mailbox& m = box(id);
  const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
  const int n = m.nslots.load(std::memory_order_acquire);
  for (int i = 0; i < n; ++i) {
    Slot& sl = *m.slots[i];
    while (sl.served.load(std::memory_order_acquire) != __atomic_load_n(sl.submit, __ATOMIC_ACQUIRE)) {
      if (std::chrono::steady_clock::now() > deadline)
        throw std::runtime_error("kt-xpu-mailbox: reset() timed out waiting for the CPU to finish a request");
      std::this_thread::sleep_for(std::chrono::microseconds(100));
    }
  }
  std::lock_guard<std::mutex> lock(m.mu);
  for (int i = 0; i < n; ++i) {
    Slot& sl = *m.slots[i];
    m.maint->memset(sl.dev + kFailed, 0, sizeof(uint32_t));
    m.maint->memset(sl.dev + kRefused, 0, sizeof(uint32_t));
    __atomic_store_n(&sl.stat[kStatRefused], 0u, __ATOMIC_RELEASE);
    __atomic_store_n(&sl.stat[kStatFailed], 0u, __ATOMIC_RELEASE);
    sl.dispatched = false;
  }
  m.maint->wait();
  m.last_error.clear();
}

void set_mode(int id, int mode) { box(id).mode.store(mode); }

std::map<std::string, int64_t> stats(int id) {
  Mailbox& m = box(id);
  int64_t timeouts = 0, cpu_errors = 0, refused = 0, total_polls = 0, failed = 0;
  const int n = m.nslots.load(std::memory_order_acquire);
  for (int i = 0; i < n; ++i) {
    const Slot& sl = *m.slots[i];
    timeouts += stat_load(sl, kStatTimeouts);
    cpu_errors += stat_load(sl, kStatCpuErrors);
    refused += stat_load(sl, kStatRefused);
    total_polls += stat_load(sl, kStatTotalPolls);
    failed += stat_load(sl, kStatFailed) != 0 ? 1 : 0;
  }
  const Slot& first = *m.slots[0];
  int64_t live = 0;
  {
    std::lock_guard<std::mutex> lock(m.mu);
    for (const auto& r : m.regs) live += r.fn != nullptr ? 1 : 0;
  }
  return {{"served", static_cast<int64_t>(m.served.load())},
          {"republished", static_cast<int64_t>(m.republished.load())},
          {"cpu_ns", static_cast<int64_t>(m.cpu_ns.load())},
          {"errors", static_cast<int64_t>(m.errors.load())},
          {"cpu_errors_seen", cpu_errors},
          {"refused", refused},
          {"failed_slots", failed},
          {"parks", static_cast<int64_t>(m.parks.load())},
          {"gap_ns", static_cast<int64_t>(m.gap_ns.load())},
          {"gaps", static_cast<int64_t>(m.gaps.load())},
          {"last_polls", static_cast<int64_t>(stat_load(first, kStatLastPolls))},
          {"total_polls", total_polls},
          {"timeouts", timeouts},
          {"slots", n},
          {"layers", live},
          {"done_on_device", first.done_on_device ? 1 : 0},
          {"keepwarm_helpers", static_cast<int64_t>(m.helpers.size())},
          {"max_tokens", m.max_tokens}};
}

void shutdown() {
  std::lock_guard<std::mutex> boxes_lock(g_boxes_mu);
  for (auto& m : boxes()) {
    m->stop.store(true);
    m->keepwarm.store(0);
    if (m->proxy.joinable()) m->proxy.join();
    for (auto& h : m->helpers)
      if (h.joinable()) h.join();
  }
}

PYBIND11_MODULE(kt_xpu_mailbox, m) {
  m.doc() = "GPU-initiated CPU expert hand-off for hybrid MoE on Intel XPU (see xpu_mailbox/kt_xpu_mailbox.cpp)";
  m.def("create", &create, py::arg("queue"), py::arg("max_tokens"), py::arg("hidden"), py::arg("topk"),
        "Mailbox on the queue's context for up to max_tokens tokens (the existing one if the context and shape match); "
        "starts the CPU proxy thread.");
  m.def("register_layer", &register_layer, py::arg("box"), py::arg("moe"),
        "Register a kt-kernel MoE layer (anything with forward_entry()); returns the handle dispatch() takes. Keeps "
        "the object alive until release().");
  m.def("release", &release, py::arg("box"), py::arg("handle"),
        "Forget a handle and drop the reference to its MoE object; later hand-offs to it fail.");
  m.def("dispatch", &dispatch, py::arg("queue"), py::arg("box"), py::arg("handle"), py::arg("x"), py::arg("ids"),
        py::arg("ids_bits"), py::arg("weights"), py::arg("n_tokens"));
  m.def("combine", &combine, py::arg("queue"), py::arg("box"), py::arg("y"), py::arg("n_tokens"), py::arg("max_polls"));
  m.def("check", &check, py::arg("box"), py::call_guard<py::gil_scoped_release>(),
        "Raise RuntimeError if a hand-off failed since the last reset() (call after synchronising, before using the "
        "output).");
  m.def("reset", &reset, py::arg("box"), py::arg("timeout_ms") = 10000, py::call_guard<py::gil_scoped_release>(),
        "Wait for the CPU to finish every published request, then clear a failure.");
  m.def("set_mode", &set_mode, "0: run the CPU experts, 1: answer with zeros.");
  m.def("stats", &stats);
  m.def("shutdown", &shutdown, py::call_guard<py::gil_scoped_release>(),
        "Stop and join every proxy and keep-warm thread; idempotent. Registered with atexit.");
  m.def(
      "_failing_entry",
      [](int capacity, int hidden, int topk) {
        return py::make_tuple(reinterpret_cast<intptr_t>(&failing_forward), intptr_t{0}, capacity, hidden, topk);
      },
      "Test hook: a forward_entry() tuple whose forward always fails, as one that threw would.");
  // Joinable std::threads must not reach static destruction: join them before the interpreter exits.
  py::module_::import("atexit").attr("register")(py::cpp_function([] {
    py::gil_scoped_release nogil;
    shutdown();
  }));
}
