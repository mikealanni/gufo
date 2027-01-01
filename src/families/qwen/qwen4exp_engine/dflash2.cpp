#include "src/families/qwen/qwen4exp_engine/dflash2.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <gufo/ext/experimental/hip_utils.hpp>
#include <gufo/ext/experimental/weight_upload.hpp>
#include <gufo/ext/gguf_reader.hpp>
#include <gufo/ext/platform/prefault.hpp>
#include <span>
#include <stdexcept>
#include <string_view>
#include <unordered_map>

#include "src/families/qwen/qwen4exp_engine/dflash2_metadata.hpp"
#include "src/families/qwen/qwen4exp_engine/dspine2.hpp"
#include "src/families/qwen/qwen4exp_engine/rocm/dflash2_kernels.hpp"
#include "src/runtime/logging/logging.hpp"

namespace gufo::models::qwen4exp {
namespace {
void Check(hipError_t e, const char* what) {
  if (e != hipSuccess)
    throw std::runtime_error(std::string("dflash2: ") + what + ": " +
                             hipGetErrorString(e));
}

using core::GgmlType;
using core::GgufReader;
using core::GgufTensorInfo;

constexpr int B = d2::kBlock;
constexpr int S = Dflash2::kMaxSessions;
// Rows per context GEMV pass. The GEMVs pick kernels by row count (Q4_K
// rounds differently above 16 rows, Q2_K above 8), and a position's row comes
// from a prompt pass, a decode commit (1..8 rows) or a restored window: the
// context launches are row-invariant (GemvK's `row_invariant`), so every row
// rounds as a commit does and the context, and a seeded request's drafts, do
// not depend on how its rows arrived. 512 rows per pass (groups of 64 along
// the GEMV grid, each row as in a 64-row pass) take a 2,112-row window in five
// passes instead of 33: one launch each instead of a chain of 128-block ones.
constexpr int kInjectRows = d2::kMaxGemvRows;
// one session's attention split workspace (floats)
std::size_t AttnWs(const d2::Shape& sh) {
  return static_cast<std::size_t>(sh.heads) * d2::kAttnSplits * B *
         (d2::kHead + 2);
}
static_assert(d2::kTableRows == static_cast<int>(Dflash2::kTableRows));
static_assert(d2::kFeatures == 5);

/// A K-quant weight matrix of the Q4_K_M recipe (Q4_K or Q6_K).
struct Mat {
  const void* w = nullptr;
  int type = 0;  // ggml type
};

}  // namespace

struct Dflash2::Impl {
  std::unique_ptr<GgufReader> reader;
  std::unique_ptr<::gufo::hip::WeightUpload> upload;
  Target target{};
  d2::Shape sh{};  // the drafter's widths (a d2::kShapes entry)
  std::vector<void*> allocs;
  float theta = 1e4f, eps = 1e-6f, softcap = 0.f;
  bool causal = false;  // dflash.attention.causal: block-causal attention
  int mask_id = 0;
  int head_rows = 0;
  void* head2 = nullptr;  // draft-only Q2_K copy of the target head

  struct Layer {
    const float *attn_norm, *ffn_norm, *q_norm, *k_norm, *aconv_base,
        *fconv_base;
    Mat wq, wk, wv, wo, wg, wu, wd, aconv, fconv;
  };
  std::array<Layer, kLayers> layer{};
  Mat fc, sel_hidden, pcb, scb;
  const float *enc_norm = nullptr, *out_norm = nullptr;

  // block scratch: kMaxSessions blocks of 8 rows
  float *x, *h, *q, *k, *v, *y, *g, *u, *coef, *hid, *logits, *wsa, *tk_ws,
      *tk_vals, *mask, *d_conf;
  int *tk_ids, *d_anchor, *d_pos, *d_tok;
  unsigned* d_mass;
  _Float16 *h16, *hc16, *a16, *o16;
  float *cand_v, *cand_x, *tab_x;
  int* cand_i;
  float *succ_f, *pred_f, *panc_f;
  void* qa = nullptr;
  float *qs = nullptr, *xs = nullptr, *xs16 = nullptr;
  // injection scratch
  _Float16* c16;
  float *c, *kraw, *vraw;
  // pinned transfers
  int* h_in = nullptr;
  char* h_out = nullptr;
  /// kMaxPenalties entries per session.
  static constexpr std::size_t kMaxPenalties = 8192;
  d2::TokenPenalty* d_penalties = nullptr;
  d2::TokenPenalty* h_penalties = nullptr;
  std::size_t h_out_bytes = 0;

  // Single-session Propose() HIP graph cache (Embed through DequantRows256).
  struct ProposeKey {
    std::uint64_t graph_id;
    const void* st_k0;
    const void* st_table;
    int n;
    int first;
    int nsplits;
    int table_count;
    bool subset;
    bool operator==(const ProposeKey&) const = default;
  };
  struct ProposeKeyHash {
    std::size_t operator()(const ProposeKey& k) const noexcept {
      std::size_t h = static_cast<std::size_t>(k.graph_id);
      h ^= reinterpret_cast<std::uintptr_t>(k.st_k0) * 0x9e3779b97f4a7c15ULL;
      h ^= reinterpret_cast<std::uintptr_t>(k.st_table) * 0xbf58476d1ce4e5b9ULL;
      h ^= static_cast<std::size_t>(k.n) << 1;
      h ^= static_cast<std::size_t>(k.first) << 8;
      h ^= static_cast<std::size_t>(k.nsplits) << 20;
      h ^= static_cast<std::size_t>(k.table_count) << 28;
      h ^= static_cast<std::size_t>(k.subset);
      return h;
    }
  };
  mutable std::uint64_t next_state_id = 0;
  std::unordered_map<ProposeKey, hipGraphExec_t, ProposeKeyHash> propose_graphs;
  void ClearGraphs() noexcept {
    for (auto& [k, g] : propose_graphs)
      (void)hipGraphExecDestroy(g);
    propose_graphs.clear();
  }

  template<class T>
  T* Alloc(std::size_t n) {
    void* p = nullptr;
    Check(hipMalloc(&p, std::max<std::size_t>(1, n) * sizeof(T)), "scratch");
    allocs.push_back(p);
    return static_cast<T*>(p);
  }
  ~Impl() {
    ClearGraphs();
    if (upload) {
      std::string ignored;
      (void)upload->Finish(&ignored);
    }
    for (void* p : allocs)
      (void)hipFree(p);
    if (h_in)
      (void)hipHostFree(h_in);
    if (h_out)
      (void)hipHostFree(h_out);
    if (h_penalties)
      (void)hipHostFree(h_penalties);
  }

  /// y[i] = W[i] x for `n` matrices of one input (F16 rows of `k`
  /// values), the input quantized once; `ready`: its producer already wrote
  /// the int8 copy.
  void Gemv(hipStream_t s, int n, const Mat* w, const int* m, int kdim,
            const _Float16* x16, float* const* y, int rows, bool ready = false,
            bool row_invariant = false) {
    bool quantized = ready;
    for (const int type : {12, 14}) {
      const void* p[d2::kMaxGemvMats] = {};
      int mm[d2::kMaxGemvMats] = {};
      float* yy[d2::kMaxGemvMats] = {};
      int cnt = 0;
      for (int i = 0; i < n; ++i)
        if (w[i].type == type) {
          p[cnt] = w[i].w;
          mm[cnt] = m[i];
          yy[cnt++] = y[i];
        }
      if (cnt == 0)
        continue;
      d2::GemvK(s, type, cnt, p, mm, kdim, x16, yy, rows, qa, qs, xs, xs16,
                quantized, row_invariant);
      quantized = true;
    }
  }
  void Gemv(hipStream_t s, const Mat& w, int m, int kdim, const _Float16* x16,
            float* y, int rows, bool ready = false,
            bool row_invariant = false) {
    Gemv(s, 1, &w, &m, kdim, x16, &y, rows, ready, row_invariant);
  }
  d2::KqOut Kq() { return {.qa = qa, .qs = qs, .xs = xs}; }
};

Dflash2::Dflash2(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
Dflash2::~Dflash2() = default;

std::unique_ptr<Dflash2> Dflash2::Open(const std::string& path,
                                       const Target& target,
                                       std::string* error) {
  try {
    auto ip = std::make_unique<Impl>();
    Impl& D = *ip;
    std::string err;
    D.reader = GgufReader::OpenFile(path, &err);
    if (!D.reader)
      throw std::runtime_error(err);
    if (D.reader->GetMetadataString("general.architecture").value_or("") ==
        "dspine2") {
      std::unique_ptr<Dflash2> out(new Dflash2(std::make_unique<Impl>()));
      out->impl_->target = target;
      out->spine_ = Dspine2::Open(std::move(D.reader), target);
      out->weight_bytes_ = out->spine_->WeightBytes();
      out->width_ = static_cast<std::size_t>(target.width);
      out->feature_ = Feature::kMixedRead;
      out->target_layers_.assign(Dspine2::kTapLayers.begin(),
                                 Dspine2::kTapLayers.end());
      return out;
    }
    const auto spec = ResolveDflash2Metadata(*D.reader, target);
    D.sh = spec.shape;
    D.theta = spec.theta;
    D.eps = spec.eps;
    D.softcap = spec.softcap;
    D.causal = spec.causal;
    D.mask_id = spec.mask_id;
    const d2::Shape& sh = D.sh;
    const int E = sh.embd;
    D.target = target;
    D.head_rows = target.vocab;
    std::size_t total = 0;
    auto copy = [&](const void* src, std::size_t bytes, void* dst) {
      std::string e;
      if (!D.upload)
        D.upload =
            ::gufo::hip::WeightUpload::Create(D.reader->GetMappedRegions(), &e);
      if (!D.upload || !D.upload->CopyMapped(src, bytes, dst, &e))
        throw std::runtime_error("weight upload: " + e);
    };
    auto upload = [&](const GgufTensorInfo& t) -> const void* {
      void* p = D.Alloc<char>(t.size_bytes);
      copy(t.data, t.size_bytes, p);
      total += t.size_bytes;
      return p;
    };
    auto f32 = [&](std::string_view n, std::uint64_t e) -> const float* {
      const GgufTensorInfo* t = D.reader->FindTensor(n);
      if (t == nullptr || t->type != GgmlType::kF32 || t->ElementCount() != e)
        throw std::runtime_error("unexpected tensor " + std::string(n));
      return static_cast<const float*>(upload(*t));
    };
    auto mat = [&](std::string_view n, std::uint64_t rows, std::uint64_t cols) {
      const GgufTensorInfo* t = D.reader->FindTensor(n);
      if (t == nullptr)
        throw std::runtime_error("missing tensor " + std::string(n));
      if ((t->type != GgmlType::kQ4_K && t->type != GgmlType::kQ6_K) ||
          t->ElementCount() != rows * cols)
        throw std::runtime_error("unexpected tensor " + std::string(n) +
                                 " (the Q4_K_M recipe: Q4_K or Q6_K)");
      return Mat{upload(*t), static_cast<int>(t->type)};
    };
    const std::uint64_t V = static_cast<std::uint64_t>(target.vocab);
    D.fc = mat("fc.weight", E, sh.feat());
    D.enc_norm = f32("enc.output_norm.weight", E);
    D.out_norm = f32("output_norm.weight", E);
    D.sel_hidden = mat("selector_hidden.weight", d2::kRank, E);
    D.pcb = mat("selector_predecessor.weight", V, d2::kRank);
    D.scb = mat("selector_successor.weight", V, d2::kRank);
    for (int l = 0; l < kLayers; ++l) {
      const std::string b = "blk." + std::to_string(l) + ".";
      auto& Y = D.layer[l];
      Y.attn_norm = f32(b + "attn_norm.weight", E);
      Y.ffn_norm = f32(b + "ffn_norm.weight", E);
      Y.q_norm = f32(b + "attn_q_norm.weight", d2::kHead);
      Y.k_norm = f32(b + "attn_k_norm.weight", d2::kHead);
      Y.wq = mat(b + "attn_q.weight", sh.q(), E);
      Y.wk = mat(b + "attn_k.weight", sh.kv(), E);
      Y.wv = mat(b + "attn_v.weight", sh.kv(), E);
      Y.wo = mat(b + "attn_output.weight", E, sh.q());
      Y.wg = mat(b + "ffn_gate.weight", sh.ff, E);
      Y.wu = mat(b + "ffn_up.weight", sh.ff, E);
      Y.wd = mat(b + "ffn_down.weight", E, sh.ff);
      Y.aconv_base = f32(b + "attn_conv_base", 4ull * E);
      Y.fconv_base = f32(b + "ffn_conv_base", 4ull * E);
      Y.aconv = mat(b + "attn_conv_proj.weight", sh.conv_coef(), E);
      Y.fconv = mat(b + "ffn_conv_proj.weight", sh.conv_coef(), E);
    }
    if (D.upload) {
      std::string e;
      const bool ok = D.upload->Finish(&e);
      D.upload.reset();
      if (!ok)
        throw std::runtime_error("weight upload: " + e);
    }
    constexpr std::size_t R = static_cast<std::size_t>(S) * B;
    D.x = D.Alloc<float>(R * E);
    D.h = D.Alloc<float>(R * E);
    D.y = D.Alloc<float>(R * E);
    D.h16 = D.Alloc<_Float16>(R * E);
    D.hc16 = D.Alloc<_Float16>(R * E);
    D.a16 = D.Alloc<_Float16>(R * sh.ff);
    D.q = D.Alloc<float>(R * sh.q());
    D.o16 = D.Alloc<_Float16>(R * sh.q());
    D.succ_f = D.Alloc<float>(R * d2::kTopK * d2::kRank);
    D.pred_f = D.Alloc<float>(R * d2::kTopK * d2::kRank);
    D.panc_f = D.Alloc<float>(static_cast<std::size_t>(S) * d2::kRank);
    D.k = D.Alloc<float>(R * sh.kv());
    D.v = D.Alloc<float>(R * sh.kv());
    D.g = D.Alloc<float>(R * sh.ff);
    D.u = D.Alloc<float>(R * sh.ff);
    D.coef = D.Alloc<float>(R * sh.conv_coef());
    D.hid = D.Alloc<float>(R * d2::kRank);
    D.logits = D.Alloc<float>(R * static_cast<std::size_t>(D.head_rows));
    D.head2 =
        D.Alloc<char>(static_cast<std::size_t>(D.head_rows) * (E / 256) * 84);
    d2::Q8ToQ2K(nullptr, target.output, D.head_rows, E, D.head2);
    D.cand_v = D.Alloc<float>(R * d2::kShortlist);
    D.cand_x = D.Alloc<float>(R * d2::kShortlist);
    D.cand_i = D.Alloc<int>(R * d2::kShortlist);
    D.tab_x = D.Alloc<float>(R * d2::kTableRows);
    D.wsa = D.Alloc<float>(static_cast<std::size_t>(S) * AttnWs(sh));
    D.tk_ws =
        D.Alloc<float>(d2::TopKWorkspace(static_cast<int>(R), D.head_rows));
    D.tk_vals = D.Alloc<float>(R * d2::kTopK);
    D.tk_ids = D.Alloc<int>(R * d2::kTopK);
    D.mask = D.Alloc<float>(E);
    D.d_anchor = D.Alloc<int>(S);
    D.d_pos = D.Alloc<int>(S);
    D.d_tok = D.Alloc<int>(R);
    D.d_conf = D.Alloc<float>(R);
    D.d_mass = D.Alloc<unsigned>(R * d2::kTopK);
    constexpr std::size_t kPenalties = d2::kMaxSelect * Impl::kMaxPenalties;
    D.d_penalties = D.Alloc<d2::TokenPenalty>(kPenalties);
    Check(hipHostMalloc(reinterpret_cast<void**>(&D.h_penalties),
                        kPenalties * sizeof(d2::TokenPenalty)),
          "drafter penalties");
    // GEMV activation scratch: kInjectRows rows of up to feat() inputs
    const std::size_t qrows = kInjectRows;
    D.qa = D.Alloc<char>(qrows * sh.feat());
    D.qs = D.Alloc<float>(qrows * (sh.feat() / 32));
    D.xs = D.Alloc<float>(qrows * (sh.feat() / 32));
    D.xs16 = D.Alloc<float>(qrows * (sh.feat() / 16));
    D.c16 = D.Alloc<_Float16>(static_cast<std::size_t>(kInjectRows) * E);
    D.c = D.Alloc<float>(static_cast<std::size_t>(kInjectRows) * E);
    D.kraw = D.Alloc<float>(static_cast<std::size_t>(kLayers) * kInjectRows *
                            sh.kv());
    D.vraw = D.Alloc<float>(static_cast<std::size_t>(kLayers) * kInjectRows *
                            sh.kv());
    Check(hipHostMalloc(reinterpret_cast<void**>(&D.h_in), 2 * S * sizeof(int)),
          "pinned");
    D.h_out_bytes = R * (2 * sizeof(int) + d2::kTopK * 2 * sizeof(int));
    Check(hipHostMalloc(reinterpret_cast<void**>(&D.h_out), D.h_out_bytes),
          "pinned");
    // The mask row: the target's embedding of the mask token.
    Check(hipMemcpy(D.d_anchor, &D.mask_id, sizeof(int), hipMemcpyHostToDevice),
          "mask");
    d2::EmbedRow(nullptr, sh, target.token_embd, D.d_anchor, D.mask);
    Check(hipDeviceSynchronize(), "mask");
    for (const auto& region : D.reader->GetMappedRegions())
      ::gufo::platform::ReleaseMappedPages(region.data, region.size);
    std::unique_ptr<Dflash2> out(new Dflash2(std::move(ip)));
    out->weight_bytes_ = total;
    out->width_ = static_cast<std::size_t>(E);
    out->feature_ = spec.feature;
    out->target_layers_.assign(spec.target_layers.begin(),
                               spec.target_layers.end());
    if (server::Logger::Enabled(server::LogLevel::kInfo))
      server::Logger::Info("gufo.dflash2", spec.Info());
    return out;
  } catch (const std::exception& e) {
    if (error)
      *error = std::string("DFlash2 draft ") + path + ": " + e.what();
    return nullptr;
  }
}

std::size_t Dflash2::StateBytes() const noexcept {
  if (spine_)
    return Dspine2::HistoryRows() * FeatureValues() * sizeof(_Float16) +
           kTableRows * sizeof(std::int32_t);
  return static_cast<std::size_t>(kLayers) * 2 * kRingRows * impl_->sh.kv() *
             sizeof(_Float16) +
         (kRingRows + kWindow) * WindowRowBytes() +
         kTableRows * sizeof(std::int32_t);
}

bool Dflash2::HasSubset() const noexcept {
  return impl_->target.prefix > 0;
}

void Dflash2::SetTable(hipStream_t s, State& st, std::size_t at,
                       std::span<const std::int32_t> ids) {
  if (at + ids.size() > kTableRows)
    throw std::runtime_error("dflash2: table overflow");
  if (!ids.empty()) {
    std::copy(ids.begin(), ids.end(), st.host_table + at);
    Check(hipMemcpyAsync(st.table + at, st.host_table + at, ids.size() * 4,
                         hipMemcpyHostToDevice, s),
          "table");
  }
  st.table_count = at + ids.size();
}

bool Dflash2::NewState(State* st, std::string* error) const {
  void* p = nullptr;
  if (hipMalloc(&p, StateBytes()) != hipSuccess) {
    if (error)
      *error = "DFlash2 session state allocation failed";
    return false;
  }
  if (spine_) {
    if (hipHostMalloc(reinterpret_cast<void**>(&st->host_table),
                      kTableRows * sizeof(std::int32_t)) != hipSuccess ||
        hipEventCreateWithFlags(&st->stored, hipEventDisableTiming) !=
            hipSuccess) {
      (void)hipHostFree(st->host_table);
      (void)hipFree(p);
      *st = {};
      if (error)
        *error = "DSpine2 session event creation failed";
      return false;
    }
    st->memory = p;
    st->taps = static_cast<_Float16*>(p);
    st->table = reinterpret_cast<std::int32_t*>(
        st->taps + Dspine2::HistoryRows() * FeatureValues());
    st->width = width_;
    st->graph_id = ++impl_->next_state_id;
    return true;
  }
  auto* base = static_cast<_Float16*>(p);
  const std::size_t ring = kRingRows * impl_->sh.kv();
  for (int l = 0; l < kLayers; ++l) {
    st->k[l] = base + (2 * l) * ring;
    st->v[l] = base + (2 * l + 1) * ring;
  }
  st->width = width_;
  st->ctx = base + 2 * kLayers * ring;
  st->restore = st->ctx + kRingRows * width_;
  st->table = reinterpret_cast<std::int32_t*>(st->restore + kWindow * width_);
  if (hipHostMalloc(reinterpret_cast<void**>(&st->host_table),
                    kTableRows * sizeof(std::int32_t)) != hipSuccess) {
    (void)hipFree(p);
    if (error)
      *error = "DFlash2 session table allocation failed";
    return false;
  }
  if (hipEventCreateWithFlags(&st->stored, hipEventDisableTiming) !=
      hipSuccess) {
    (void)hipHostFree(st->host_table);
    (void)hipFree(p);
    *st = {};
    if (error)
      *error = "DFlash2 session event creation failed";
    return false;
  }
  st->table_count = 0;
  st->memory = p;
  st->first = st->valid = st->pending = st->pending_end = 0;
  st->graph_id = ++impl_->next_state_id;
  return true;
}

void Dflash2::FreeState(State& st) noexcept {
  if (st.memory)
    (void)hipFree(st.memory);
  if (st.host_table)
    (void)hipHostFree(st.host_table);
  if (st.stored)
    (void)hipEventDestroy(st.stored);
  st = {};
}

void Dflash2::Truncate(State& st, std::size_t pos) noexcept {
  if (pos >= st.valid)
    return;
  st.valid = pos;
  // a tap history holds only the last rows: none precede an older position
  st.first = st.taps != nullptr ? pos : std::min(st.first, pos);
}

Dflash2::Window Dflash2::LiveWindow(const State& st) noexcept {
  Window w;
  w.header.end = st.valid;
  if (st.taps != nullptr)
    return w;
  const std::size_t lo =
      std::max(st.first, st.valid > kWindow ? st.valid - kWindow : 0);
  const std::size_t rows = st.valid - lo;
  w.header.rows = static_cast<std::uint32_t>(rows);
  const std::size_t r0 = lo % kRingRows;
  const std::size_t head = std::min(rows, kRingRows - r0);
  w.data[0] = st.ctx + r0 * st.width;
  w.bytes[0] = head * st.width * sizeof(_Float16);
  w.data[1] = st.ctx;
  w.bytes[1] = (rows - head) * st.width * sizeof(_Float16);
  return w;
}

void Dflash2::AwaitStored(const State& st) {
  if (st.stored != nullptr)
    Check(hipEventSynchronize(st.stored), "context wait");
}

void Dflash2::StoreContext(hipStream_t s, State& st, const _Float16* c16,
                           std::size_t pos0, int n, bool quantized) {
  Impl& D = *impl_;
  const d2::Shape& sh = D.sh;
  const int E = sh.embd;
  Mat w[2 * kLayers];
  int mm[2 * kLayers];
  float* y[2 * kLayers];
  const std::size_t kv = static_cast<std::size_t>(kInjectRows) * sh.kv();
  for (int l = 0; l < kLayers; ++l) {
    w[2 * l] = D.layer[l].wk;
    w[2 * l + 1] = D.layer[l].wv;
    mm[2 * l] = mm[2 * l + 1] = sh.kv();
    y[2 * l] = D.kraw + l * kv;
    y[2 * l + 1] = D.vraw + l * kv;
  }
  for (int done = 0; done < n; done += kInjectRows) {
    const int m = std::min(n - done, kInjectRows);
    const _Float16* c = c16 + static_cast<std::size_t>(done) * E;
    const int p = static_cast<int>(pos0 + static_cast<std::size_t>(done));
    // every layer's K and V of the same rows, quantized once
    D.Gemv(s, 2 * kLayers, w, mm, E, c, y, m, quantized && n <= kInjectRows,
           true);
    d2::KvStore5Args ka{};
    for (int l = 0; l < kLayers; ++l) {
      ka.k[l] = D.kraw + l * kv;
      ka.v[l] = D.vraw + l * kv;
      ka.knorm[l] = D.layer[l].k_norm;
      ka.kc[l] = st.k[l];
      ka.vc[l] = st.v[l];
      ka.cap[l] = static_cast<int>(kRingRows);
    }
    ka.ld = sh.kv();
    ka.pos0 = p;
    ka.n = m;
    ka.theta = D.theta;
    ka.eps = D.eps;
    d2::KvStore5(s, sh, ka);
    d2::StoreRing(s, sh, c, st.ctx, static_cast<int>(kRingRows), p, m);
  }
  // Context rows are queued between passes, never inside a graph capture.
  if (n > 0)
    Check(hipEventRecord(st.stored, s), "context stored");
}

void Dflash2::Inject(hipStream_t s, State& st, const _Float16* feats,
                     std::size_t pos0, int n) {
  Impl& D = *impl_;
  const d2::Shape& sh = D.sh;
  const int E = sh.embd;
  if (n <= 0)
    return;
  if (spine_) {
    if (pos0 != st.valid)
      st.first = pos0;
    spine_->Store(s, st.taps, feats, pos0, n);
    st.valid = pos0 + static_cast<std::size_t>(n);
    Check(hipEventRecord(st.stored, s), "taps stored");
    return;
  }
  // a gap (or a rewrite reaching back past the ring's slack): the context
  // before pos0 is missing
  if (pos0 > st.valid || pos0 < st.first ||
      st.valid - pos0 > kRingRows - kWindow)
    st.first = pos0;
  // The ring keeps the last kRingRows positions: earlier rows of a longer
  // injection would be overwritten before this call returns, so a long
  // prompt pass encodes only its tail and leaves the same ring.
  const int skip =
      n > static_cast<int>(kRingRows) ? n - static_cast<int>(kRingRows) : 0;
  for (int done = skip; done < n; done += kInjectRows) {
    const int m = std::min(n - done, kInjectRows);
    D.Gemv(s, D.fc, E, sh.feat(),
           feats + static_cast<std::size_t>(done) * sh.feat(), D.c, m, false,
           true);
    // the encoded rows, and their int8 copy for the K/V projections
    d2::RmsNorm(s, sh, D.c, D.enc_norm, nullptr, D.c16, m, D.eps, D.Kq());
    StoreContext(s, st, D.c16, pos0 + static_cast<std::size_t>(done), m, true);
  }
  st.valid = pos0 + static_cast<std::size_t>(n);
}

void Dflash2::Encode(hipStream_t s, const _Float16* feats, int n,
                     _Float16* out) {
  Impl& D = *impl_;
  const d2::Shape& sh = D.sh;
  const int E = sh.embd;
  for (int done = 0; done < n; done += kInjectRows) {
    const int m = std::min(n - done, kInjectRows);
    D.Gemv(s, D.fc, E, sh.feat(),
           feats + static_cast<std::size_t>(done) * sh.feat(), D.c, m, false,
           true);
    d2::RmsNorm(s, sh, D.c, D.enc_norm, nullptr,
                out + static_cast<std::size_t>(done) * E, m, D.eps);
  }
}

void Dflash2::Rebuild(hipStream_t s, State& st) {
  if (st.pending == 0)
    return;
  const std::size_t n = std::min(st.pending, kWindow);
  const std::size_t pos0 = st.pending_end - n;
  st.pending = 0;
  StoreContext(s, st, st.restore, pos0, static_cast<int>(n), false);
  st.first = pos0;
  st.valid = st.pending_end;
}

void Dflash2::Propose(hipStream_t s, std::span<Request> req,
                      const std::function<void()>& queued) {
  Impl& D = *impl_;
  const d2::Shape& sh = D.sh;
  const int E = sh.embd;
  if (spine_) {
    for (Request& rq : req)
      spine_->Propose(s, rq,
                      &rq == &req.back() ? queued : std::function<void()>{});
    return;
  }
  const int ns = static_cast<int>(req.size());
  if (ns < 1 || ns > kMaxSessions)
    throw std::runtime_error("dflash2: bad proposal batch");
  int nmax = 0;
  // A sampled session's drafts decide its text: with one in the batch every
  // row rounds as when its session drafts alone.
  bool invariant = false;
  for (int g = 0; g < ns; ++g) {
    req[g].n = std::clamp(req[g].n, 0, kMaxDraft);
    nmax = std::max(nmax, req[g].n);
    invariant = invariant || (ns > 1 && req[g].sampled);
    D.h_in[g] = req[g].anchor;
    D.h_in[S + g] = static_cast<int>(req[g].pos);
  }
  if (nmax == 0)
    return;
  // TEMPORARY measurement build (not for commit): GUFO_D2EV_PROF splits the
  // propose wall into GPU phases with stream events (pass = memcpys + the
  // draft pass, sel = selector kernels + device-to-host copies).
  const bool d2ev = std::getenv("GUFO_D2EV_PROF") != nullptr;
  hipEvent_t ev0 = nullptr, ev1 = nullptr, ev2 = nullptr;
  if (d2ev) {
    static hipEvent_t s_ev0 = nullptr, s_ev1 = nullptr, s_ev2 = nullptr;
    if (s_ev0 == nullptr) {
      (void)hipEventCreateWithFlags(&s_ev0, hipEventDefault);
      (void)hipEventCreateWithFlags(&s_ev1, hipEventDefault);
      (void)hipEventCreateWithFlags(&s_ev2, hipEventDefault);
    }
    ev0 = s_ev0;
    ev1 = s_ev1;
    ev2 = s_ev2;
    (void)hipEventRecord(ev0, s);
  }
  Check(hipMemcpyAsync(D.d_anchor, D.h_in, 4 * ns, hipMemcpyHostToDevice, s),
        "anchor");
  Check(hipMemcpyAsync(D.d_pos, D.h_in + S, 4 * ns, hipMemcpyHostToDevice, s),
        "pos");
  const auto row = [](int g) { return static_cast<std::size_t>(g) * B; };
  const int rows = B * ns;
  // The head and the selector read only the rows proposals come from:
  // proposal j of session g comes from block row j + 1 (compacted).
  int off[S] = {};
  int hrows = 0;
  for (int g = 0; g < ns; ++g) {
    off[g] = hrows;
    hrows += req[g].n;
  }
  bool subset = D.target.prefix > 0;
  for (int g = 0; g < ns; ++g)
    subset = subset && (req[g].n == 0 || req[g].subset);

  // TEMPORARY measurement build (not for commit): GUFO_D2_PHASE_PROF records
  // four stream events inside the pass (captured as graph nodes): layers,
  // head, selector phases.
  const bool d2ph = std::getenv("GUFO_D2_PHASE_PROF") != nullptr;
  static hipEvent_t s_pe[1 + kLayers * 4 + 5] = {};
  hipEvent_t(&pe)[1 + kLayers * 4 + 5] = s_pe;
  if (d2ph && s_pe[0] == nullptr) {
    for (int i = 0; i < 1 + kLayers * 4 + 5; ++i)
      (void)hipEventCreateWithFlags(&s_pe[i], hipEventDefault);
    std::fprintf(stderr,
                 "D2DIM E=%d head_rows=%d prefix=%d q=%d kv=%d ff=%d coef=%d "
                 "rows=%d\n",
                 E, D.head_rows, D.target.prefix, sh.q(), sh.kv(), sh.ff,
                 sh.conv_coef(), rows);
  }

  const auto run_body = [&]() {
    // Every matrix is a K-quant: each producer writes the int8 copy its
    // consumer reads, no F16 copies.
    if (d2ph)
      (void)hipEventRecord(pe[0], s);
    d2::Embed(s, sh, D.target.token_embd, D.d_anchor, D.mask,
              D.layer[0].attn_norm, D.x, D.h, nullptr, ns, D.eps, D.Kq());
    for (int l = 0; l < kLayers; ++l) {
      const auto& Y = D.layer[l];
      // attention, wrapped in the attention convolution
      D.Gemv(s, Y.aconv, sh.conv_coef(), E, D.h16, D.coef, rows, true,
             invariant);
      d2::DynConv(s, sh, D.h, D.coef, Y.aconv_base, 0, nullptr, nullptr, rows,
                  D.Kq());
      {
        const Mat w[3] = {Y.wq, Y.wk, Y.wv};
        const int m[3] = {sh.q(), sh.kv(), sh.kv()};
        float* y[3] = {D.q, D.k, D.v};
        D.Gemv(s, 3, w, m, E, D.a16, y, rows, true, invariant);
      }
      d2::QkNormRope(s, sh, D.q, D.k, Y.q_norm, Y.k_norm, D.d_pos, D.theta,
                     D.eps, ns);
      if (d2ph)
        (void)hipEventRecord(pe[1 + l * 4], s);
      d2::AttnBatch ab{};
      ab.count = ns;
      for (int g = 0; g < ns; ++g) {
        const State& st = *req[g].st;
        d2::AttnArgs& aa = ab.a[g];
        aa.q = D.q + row(g) * sh.q();
        aa.k = D.k + row(g) * sh.kv();
        aa.v = D.v + row(g) * sh.kv();
        aa.kc = st.k[l];
        aa.vc = st.v[l];
        aa.cap = static_cast<int>(kRingRows);
        aa.pos = D.d_pos + g;
        // block row 0 sees keys within kWindow - 1 positions
        aa.window = static_cast<int>(kWindow) - 1;
        aa.first = static_cast<int>(st.first);
        aa.ws = D.wsa + static_cast<std::size_t>(g) * AttnWs(sh);
        aa.out16 = nullptr;
        aa.kq = D.Kq();  // the wo input's int8 copy (session g's rows)
        const int pos_i = static_cast<int>(req[g].pos);
        const int lo = std::max(aa.first, std::max(0, pos_i - aa.window));
        aa.nsplits = d2::AttnSplits(std::max(0, pos_i - lo) + B);
        aa.row0 = static_cast<int>(row(g));
        aa.causal = D.causal;
      }
      d2::Attn(s, sh, ab);
      if (d2ph)
        (void)hipEventRecord(pe[2 + l * 4], s);
      D.Gemv(s, Y.wo, E, sh.q(), D.o16, D.y, rows, true, invariant);
      d2::ConvAddNorm(s, sh, D.y, D.coef, Y.aconv_base, D.x, Y.ffn_norm, D.h,
                      nullptr, rows, D.eps, D.Kq());
      if (d2ph)
        (void)hipEventRecord(pe[3 + l * 4], s);
      // MLP, wrapped in the MLP convolution
      D.Gemv(s, Y.fconv, sh.conv_coef(), E, D.h16, D.coef, rows, true,
             invariant);
      d2::DynConv(s, sh, D.h, D.coef, Y.fconv_base, 0, nullptr, nullptr, rows,
                  D.Kq());
      {
        const Mat w[2] = {Y.wg, Y.wu};
        const int m[2] = {sh.ff, sh.ff};
        float* y[2] = {D.g, D.u};
        D.Gemv(s, 2, w, m, E, D.a16, y, rows, true, invariant);
      }
      d2::Swiglu(s, sh, D.g, D.u, nullptr, rows * sh.ff, D.Kq());
      D.Gemv(s, Y.wd, E, sh.ff, D.a16, D.y, rows, true, invariant);
      // the last norm writes F16 rows for the head (compacted below)
      const bool last = l + 1 == kLayers;
      d2::ConvAddNorm(s, sh, D.y, D.coef, Y.fconv_base, D.x,
                      last ? D.out_norm : D.layer[l + 1].attn_norm, D.h,
                      last ? D.h16 : nullptr, rows, D.eps,
                      last ? d2::KqOut{} : D.Kq());
      if (d2ph)
        (void)hipEventRecord(pe[4 + l * 4], s);
    }
    const _Float16* hh = D.h16 + E;  // one session: rows 1..n of its block
    if (ns > 1) {
      for (int g = 0; g < ns; ++g)
        if (req[g].n > 0)
          Check(hipMemcpyAsync(D.hc16 + static_cast<std::size_t>(off[g]) * E,
                               D.h16 + (row(g) + 1) * E,
                               static_cast<std::size_t>(req[g].n) * E * 2,
                               hipMemcpyDeviceToDevice, s),
                "head rows");
      hh = D.hc16;
    }
    // a shortlist from the draft-only Q2_K head, its exact Q8_0 logits, the
    // best 16. The draft vocabulary shortlists the head's leading rows and
    // adds its table's rows, exactly scored.
    {
      const void* w = D.head2;
      float* y = D.logits;
      const int m = subset ? D.target.prefix : D.head_rows;
      const int n = subset ? D.target.prefix : D.target.vocab;
      d2::GemvK(s, 10, 1, &w, &m, E, hh, &y, hrows, D.qa, D.qs, D.xs, D.xs16,
                false, invariant);
      if (d2ph)
        (void)hipEventRecord(pe[1 + kLayers * 4 + 1], s);
      d2::TopK(s, D.logits, m, n, hrows, D.tk_ws, D.cand_v, D.cand_i,
               d2::kShortlist);
      if (d2ph)
        (void)hipEventRecord(pe[1 + kLayers * 4 + 2], s);
      d2::Rescore(s, sh, D.target.output, hh, D.cand_i, hrows, D.cand_x);
      if (d2ph)
        (void)hipEventRecord(pe[1 + kLayers * 4 + 3], s);
      if (subset) {
        d2::TableBatch tb{};
        for (int g = 0; g < ns; ++g)
          if (req[g].n > 0)
            tb.seq[tb.count++] = {
                .ids = req[g].st->table,
                .count = static_cast<int>(req[g].st->table_count),
                .row0 = off[g],
                .rows = req[g].n};
        d2::RescoreTable(s, sh, D.target.output, hh, tb, D.tab_x);
        d2::Top16OfListTable(s, D.cand_x, D.cand_i, D.tab_x, tb, hrows,
                             D.tk_vals, D.tk_ids);
      } else {
        d2::Top16OfList(s, D.cand_x, D.cand_i, hrows, D.tk_vals, D.tk_ids);
      }
    }
    if (d2ph)
      (void)hipEventRecord(pe[1 + kLayers * 4], s);
    // the selector's GEMV reads the Q2_K head's int8 copy of the rows
    D.Gemv(s, D.sel_hidden, d2::kRank, E, hh, D.hid, hrows, true, invariant);
    d2::DequantRows256(s, D.scb.type, D.scb.w, D.tk_ids, hrows * d2::kTopK,
                       D.succ_f);
    d2::DequantRows256(s, D.pcb.type, D.pcb.w, D.tk_ids, hrows * d2::kTopK,
                       D.pred_f);
    d2::DequantRows256(s, D.pcb.type, D.pcb.w, D.d_anchor, ns, D.panc_f);
    if (d2ph)
      (void)hipEventRecord(pe[5 + kLayers * 4], s);
  };

  if (ns == 1) {
    const State& st = *req[0].st;
    const int pos_i = static_cast<int>(req[0].pos);
    const int first_i = static_cast<int>(st.first);
    const int lo =
        std::max(first_i, std::max(0, pos_i - (static_cast<int>(kWindow) - 1)));
    const int nsplits = d2::AttnSplits(std::max(0, pos_i - lo) + B);
    const Impl::ProposeKey key{st.graph_id,
                               st.k[0],
                               subset ? st.table : nullptr,
                               req[0].n,
                               first_i,
                               nsplits,
                               subset ? static_cast<int>(st.table_count) : -1,
                               subset};
    auto it = D.propose_graphs.find(key);
    // TEMPORARY measurement build (not for commit): GUFO_D2GRAPH_PROF counts
    // propose-graph cache hits and misses; a miss re-captures the whole pass.
    if (std::getenv("GUFO_D2GRAPH_PROF") != nullptr) {
      static std::atomic<unsigned long long> hits{0};
      static std::atomic<unsigned long long> misses{0};
      if (it == D.propose_graphs.end())
        ++misses;
      else
        ++hits;
      const unsigned long long tot = hits.load() + misses.load();
      if (tot % 64 == 0)
        std::fprintf(stderr, "D2GRAPH t=%llu hits=%llu misses=%llu\n", tot,
                     hits.load(), misses.load());
    }
    if (d2ph) {
      // GUFO_D2_PHASE_PROF: run eagerly so the phase events live on the
      // executed stream; event records inside a capture break it here.
      run_body();
    } else if (it == D.propose_graphs.end()) {
      if (D.propose_graphs.size() >= 32)
        D.ClearGraphs();
      hipGraph_t graph = nullptr;
      if (hipStreamBeginCapture(s, hipStreamCaptureModeThreadLocal) ==
          hipSuccess) {
        try {
          run_body();
        } catch (...) {
          (void)hipStreamEndCapture(s, &graph);
          if (graph != nullptr)
            (void)hipGraphDestroy(graph);
          throw;
        }
        if (hipStreamEndCapture(s, &graph) == hipSuccess && graph != nullptr) {
          hipGraphExec_t exec = nullptr;
          if (gufo::hip::InstantiateGraph(&exec, graph) == hipSuccess &&
              exec != nullptr) {
            it = D.propose_graphs.emplace(key, exec).first;
          }
          (void)hipGraphDestroy(graph);
        }
      }
    }
    if (!d2ph) {
      if (it != D.propose_graphs.end()) {
        Check(hipGraphLaunch(it->second, s), "propose graph launch");
      } else {
        run_body();
      }
    }
  } else {
    run_body();
  }
  if (d2ev)
    (void)hipEventRecord(ev1, s);
  d2::SelectBatch sb{};
  sb.count = 0;
  for (int g = 0; g < ns; ++g) {
    if (req[g].n == 0)
      continue;
    d2::SelectSeq& q = sb.seq[sb.count++];
    const std::size_t o = static_cast<std::size_t>(off[g]);
    q.vals = D.tk_vals + o * d2::kTopK;
    q.ids = D.tk_ids + o * d2::kTopK;
    q.hid = D.hid + o * d2::kRank;
    q.sf = D.succ_f + o * d2::kTopK * d2::kRank;
    q.pf = D.pred_f + o * d2::kTopK * d2::kRank;
    q.pa = D.panc_f + static_cast<std::size_t>(g) * d2::kRank;
    q.tokens = D.d_tok + o;
    q.conf = D.d_conf + o;
    q.mass = D.d_mass + o * d2::kTopK;
    q.n = req[g].n;
    q.temperature = req[g].sampled ? std::max(req[g].temperature, 1e-3f) : 0.f;
    q.top_p = req[g].top_p;
    q.min_p = req[g].min_p;
    std::memcpy(q.u, req[g].u.data(), sizeof q.u);
    const auto& penalties = req[g].penalties;
    if (req[g].sampled && penalties.size() <= Impl::kMaxPenalties) {
      const std::size_t at =
          static_cast<std::size_t>(sb.count - 1) * Impl::kMaxPenalties;
      static_assert(sizeof(d2::TokenPenalty) == sizeof(sampling::TokenPenalty));
      if (!penalties.empty()) {
        std::memcpy(D.h_penalties + at, penalties.data(),
                    penalties.size_bytes());
        Check(hipMemcpyAsync(D.d_penalties + at, D.h_penalties + at,
                             penalties.size_bytes(), hipMemcpyHostToDevice, s),
              "drafter penalties");
      }
      q.penalties = D.d_penalties + at;
      q.penalty_count = static_cast<int>(penalties.size());
      q.repeat = req[g].repeat;
      q.frequency = req[g].frequency;
      q.presence = req[g].presence;
    }
  }
  d2::Select(s, D.softcap, sb);
  // one transfer: tokens, confidences, candidate ids, masses (hrows rows)
  const std::size_t hr = static_cast<std::size_t>(hrows);
  int* out_tok = reinterpret_cast<int*>(D.h_out);
  float* out_conf = reinterpret_cast<float*>(out_tok + hr);
  int* out_ids = reinterpret_cast<int*>(out_conf + hr);
  unsigned* out_mass = reinterpret_cast<unsigned*>(out_ids + hr * d2::kTopK);
  bool any_candidates = false;
  for (int g = 0; g < ns; ++g)
    any_candidates = any_candidates ||
                     ((req[g].sampled || req[g].constrained) && req[g].n > 0);
  Check(hipMemcpyAsync(out_tok, D.d_tok, hr * 4, hipMemcpyDeviceToHost, s),
        "drafts");
  Check(hipMemcpyAsync(out_conf, D.d_conf, hr * 4, hipMemcpyDeviceToHost, s),
        "confidence");
  if (any_candidates) {
    Check(hipMemcpyAsync(out_ids, D.tk_ids, hr * d2::kTopK * 4,
                         hipMemcpyDeviceToHost, s),
          "candidates");
    Check(hipMemcpyAsync(out_mass, D.d_mass, hr * d2::kTopK * 4,
                         hipMemcpyDeviceToHost, s),
          "masses");
  }
  if (d2ev)
    (void)hipEventRecord(ev2, s);
  if (queued)
    queued();
  Check(hipStreamSynchronize(s), "propose sync");
  // TEMPORARY measurement build (not for commit): latched HIP error probe.
  {
    const hipError_t lk = hipPeekAtLastError();
    if (lk != hipSuccess)
      std::fprintf(stderr, "D2LOCK peek=%d (%s)\n", static_cast<int>(lk),
                   hipGetErrorString(lk));
  }
  if (d2ev) {
    static std::atomic<unsigned long long> evn{0};
    static std::atomic<double> ev_pass{0}, ev_sel{0}, ev_sync{0};
    float ms = 0;
    const unsigned long long t = ++evn;
    if (hipEventElapsedTime(&ms, ev0, ev1) == hipSuccess)
      ev_pass.fetch_add(static_cast<double>(ms) * 1000.0);
    if (hipEventElapsedTime(&ms, ev1, ev2) == hipSuccess)
      ev_sel.fetch_add(static_cast<double>(ms) * 1000.0);
    if (t % 8 == 0)
      std::fprintf(stderr, "D2EV t=%llu pass_us=%.1f sel_us=%.1f\n", t,
                   ev_pass.load() / static_cast<double>(t),
                   ev_sel.load() / static_cast<double>(t));
  }
  if (d2ph && !std::getenv("GUFO_D2_NO_DUMP")) {
    static std::atomic<unsigned long long> phn{0};
    static std::atomic<double> ph_pre{0}, ph_attn{0}, ph_wo{0}, ph_ffn{0},
        ph_head{0}, ph_sel{0}, ph_gemm{0}, ph_topk{0}, ph_rsc{0}, ph_rst{0};
    static std::atomic<double> ph_lmax{0};
    static std::atomic<unsigned long long> ph_fail{0};
    static std::atomic<int> ph_fidx{-1};
    const unsigned long long t = ++phn;
    if (t <= 3)
      std::fprintf(stderr, "D2PH0 t=%llu enter\n", t);
    // TEMPORARY measurement build (not for commit): latch-safe elapsed-time
    // helper. A failed hipEventElapsedTime leaves its error latched, and the
    // next kernel launch anywhere absorbs it; report and clear it here.
    auto el = [&](int idx, hipEvent_t a, hipEvent_t b) -> double {
      float ms = 0;
      const hipError_t e = hipEventElapsedTime(&ms, a, b);
      const hipError_t lk = hipGetLastError();
      if (e != hipSuccess || lk != hipSuccess) {
        if (ph_fidx.load() == -1)
          ph_fidx.store(idx);
        ++ph_fail;
        return -1;
      }
      return static_cast<double>(ms) * 1000.0;
    };
    double pre = 0, attn = 0, wo = 0, ffn = 0, lmax = 0;
    for (int l = 0; l < kLayers; ++l) {
      const int b = 1 + l * 4;
      const int prev = l == 0 ? 0 : b - 1;
      double lp = 0;
      const double v0 = el(b, pe[prev], pe[b]);
      const double v1 = el(b + 1, pe[b], pe[b + 1]);
      const double v2 = el(b + 2, pe[b + 1], pe[b + 2]);
      const double v3 = el(b + 3, pe[b + 2], pe[b + 3]);
      if (v0 >= 0) {
        pre += v0;
        lp += v0;
      }
      if (v1 >= 0) {
        attn += v1;
        lp += v1;
      }
      if (v2 >= 0) {
        wo += v2;
        lp += v2;
      }
      if (v3 >= 0) {
        ffn += v3;
        lp += v3;
      }
      if (lp > 0)
        lmax = std::max(lmax, lp);
    }
    pre /= kLayers;
    attn /= kLayers;
    wo /= kLayers;
    ffn /= kLayers;
    ph_pre.fetch_add(pre);
    ph_attn.fetch_add(attn);
    ph_wo.fetch_add(wo);
    ph_ffn.fetch_add(ffn);
    ph_lmax.fetch_add(lmax);
    const int hb = 1 + kLayers * 4;  // head-end boundary (pe[21])
    const double vh = el(hb, pe[hb - 1], pe[hb]);
    const double vs = el(hb + 4, pe[hb], pe[hb + 4]);
    const double vg = el(hb + 1, pe[hb - 1], pe[hb + 1]);
    const double vt = el(hb + 2, pe[hb + 1], pe[hb + 2]);
    const double vr = el(hb + 3, pe[hb + 2], pe[hb + 3]);
    const double vx = el(hb + 5, pe[hb + 3], pe[hb]);
    if (vh >= 0)
      ph_head.fetch_add(vh);
    if (vs >= 0)
      ph_sel.fetch_add(vs);
    if (vg >= 0)
      ph_gemm.fetch_add(vg);
    if (vt >= 0)
      ph_topk.fetch_add(vt);
    if (vr >= 0)
      ph_rsc.fetch_add(vr);
    if (vx >= 0)
      ph_rst.fetch_add(vx);
    if (t <= 3)
      std::fprintf(stderr, "D2PH1 t=%llu fail=%llu fidx=%d\n", t,
                   ph_fail.load(), ph_fidx.load());
    if (t % 8 == 0) {
      const double d = static_cast<double>(t);
      std::fprintf(stderr,
                   "D2PH t=%llu pre_us=%.1f attn_us=%.1f wo_us=%.1f "
                   "ffn_us=%.1f head_us=%.1f sel_us=%.1f gemv_us=%.1f "
                   "topk_us=%.1f rsc_us=%.1f rst_us=%.1f layer_max=%.1f "
                   "fail=%llu fidx=%d\n",
                   t, ph_pre.load() / d, ph_attn.load() / d, ph_wo.load() / d,
                   ph_ffn.load() / d, ph_head.load() / d, ph_sel.load() / d,
                   ph_gemm.load() / d, ph_topk.load() / d, ph_rsc.load() / d,
                   ph_rst.load() / d, ph_lmax.load() / d, ph_fail.load(),
                   ph_fidx.load());
    }
  }
  for (int g = 0; g < ns; ++g) {
    Request& rq = req[g];
    const std::size_t o = static_cast<std::size_t>(off[g]);
    for (int j = 0; j < rq.n; ++j) {
      rq.tokens[j] = out_tok[o + j];
      rq.confidence[j] = out_conf[o + j];
      rq.top[j] = rq.confidence[j];  // greedy draws the top candidate
      if (rq.sampled || rq.constrained) {
        std::memcpy(rq.ids[j].data(), out_ids + (o + j) * d2::kTopK,
                    d2::kTopK * 4);
        std::memcpy(rq.mass[j].data(), out_mass + (o + j) * d2::kTopK,
                    d2::kTopK * 4);
      }
      if (rq.sampled) {
        const std::uint32_t top =
            *std::max_element(rq.mass[j].begin(), rq.mass[j].end());
        rq.top[j] = static_cast<float>(top) / static_cast<float>(1U << 24);
      }
    }
  }
}

}  // namespace gufo::models::qwen4exp
