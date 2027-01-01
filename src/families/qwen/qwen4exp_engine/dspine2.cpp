#include "src/families/qwen/qwen4exp_engine/dspine2.hpp"

#include <algorithm>
#include <cstring>
#include <gufo/ext/experimental/hip_utils.hpp>
#include <gufo/ext/experimental/weight_upload.hpp>
#include <gufo/ext/gguf_reader.hpp>
#include <gufo/ext/platform/prefault.hpp>
#include <initializer_list>
#include <stdexcept>
#include <unordered_map>
#include <utility>
#include <vector>

#include "src/families/qwen/qwen4exp_engine/rocm/dflash2_kernels.hpp"
#include "src/families/qwen/qwen4exp_engine/rocm/dspine2_kernels.hpp"

namespace gufo::models::qwen4exp {
namespace {
using core::GgmlType;
constexpr int H = ds2::kWidth, R = ds2::kRows, N = ds2::kDraft;
constexpr int kFf = d2::kQwen4Shape.ff;
constexpr int kAuxRank = 512, kAdaptRank = 256, kReadRank = 384,
              kReadRankPadded = 512, kCoreTokens = 8192, kHops = 2,
              kFirstHopLayer = 3, kQ2kSuperblockBytes = 84;
constexpr int kQ2K = 10;
static_assert(N == Dflash2::kMaxDraft);

void Check(hipError_t e, const char* what) {
  if (e != hipSuccess)
    throw std::runtime_error(std::string("dspine2: ") + what + ": " +
                             hipGetErrorString(e));
}

struct Mat {
  const void* w = nullptr;
  int type = 0;
  int rows = 0;
  int cols = 0;
};
struct Product {
  const Mat& w;
  float* y;
};
}  // namespace

struct Dspine2::Impl {
  Dflash2::Target target{};
  std::vector<void*> allocs;
  std::size_t weight_bytes = 0;
  float theta = 0.f, eps = 0.f;

  const float *aux_norm, *mtp_enorm, *mtp_hnorm, *slot_enorm, *slot_hnorm,
      *slot_embed, *ctx_norm, *ctx_mix, *output_norm, *tail_hnorm, *tail_enorm;
  const _Float16 *slot_up, *bridge_embd;
  Mat aux_down, aux_up, mtp_eh, slot_down, ctx_proj, tail_h, tail_e, tail_down;
  struct Layer {
    const float *attn_norm, *ffn_norm, *attn_base, *ffn_base, *q_norm, *q_scale,
        *k_norm, *sink;
    Mat inject, attn_conv, ffn_conv, q, gate, k, v, out, adapt_down, adapt_up,
        ffn_gate, ffn_up, ffn_down;
    int reader = -1;  // index of kRecurrentLayers
    bool block = false;
    Mat ssm_q, ssm_kv, ssm_ab, ssm_z, ssm_out;
    const float *ssm_conv, *ssm_dt, *ssm_a, *ssm_norm;
  };
  std::array<Layer, ds2::kLayers> layer{};
  struct Hop {
    const float *read_norm, *embd_norm, *state_norm;
    Mat gate, down, up, write;
    float beta = 0.f, scale = 0.f;
  };
  std::array<Hop, kHops> hop{};
  Mat bridge_head, bridge_q, bridge_k, bridge_v;
  void* head2 = nullptr;  // draft-only Q2_K copy of the target head

  // entry
  _Float16 *taps16, *bound16, *mtp16, *slot16;
  float *embd, *aux_lat, *aux_out, *rms, *delta, *latent, *base, *ctx;
  // block rows
  float *x, *h, *coef, *q, *gate, *k, *v, *attn_ws, *y, *low, *up, *ssm_q,
      *ssm_kv, *ssm_ab, *ssm_z, *ssm_y, *ffn_g, *ffn_u, *core_logits, *topk_ws,
      *core_vals;
  std::array<float*, ds2::kLayers> old_q{}, old_kv{};
  _Float16* h16;
  int* core_ids;
  // head and tail
  float *logits, *cand_v, *tail_ha, *tail_ea, *tail_y, *conf;
  int *cand_i, *ids, *token;
  unsigned* mass;
  void* qa;
  float *qs, *xs, *xs16;
  char* h_out = nullptr;
  struct Inputs {
    ds2::Control control;
    int anchor;
    int picked;
  };
  Inputs* h_in = nullptr;
  ds2::Control* control = nullptr;
  float* table_x = nullptr;
  float* scores = nullptr;
  int* table_i = nullptr;
  struct GraphKey {
    std::uint64_t state;
    const void *k, *recurrent, *ring;
    int n, splits;
    bool subset;
    bool operator==(const GraphKey&) const = default;
  };
  struct GraphKeyHash {
    std::size_t operator()(const GraphKey& g) const noexcept {
      std::size_t h = g.state * 0x9e3779b97f4a7c15ULL;
      h ^= reinterpret_cast<std::uintptr_t>(g.k) * 0xbf58476d1ce4e5b9ULL;
      h ^= static_cast<std::size_t>(g.n) << 1;
      h ^= static_cast<std::size_t>(g.splits) << 8;
      return h ^ static_cast<std::size_t>(g.subset);
    }
  };
  static constexpr std::size_t kMaxGraphs = 32;
  std::unordered_map<GraphKey, hipGraphExec_t, GraphKeyHash> graphs;
  void ClearGraphs() noexcept {
    for (auto& [key, exec] : graphs)
      (void)hipGraphExecDestroy(exec);
    graphs.clear();
  }
  d2::TokenPenalty *d_penalties = nullptr, *h_penalties = nullptr;
  static constexpr std::size_t kMaxPenalties = 8192;
  static constexpr std::size_t kOutWords =
      static_cast<std::size_t>(N) * (2 + 2 * d2::kTopK);

  ~Impl() {
    ClearGraphs();
    for (void* p : allocs)
      (void)hipFree(p);
    for (void* p : {static_cast<void*>(h_out), static_cast<void*>(h_in),
                    static_cast<void*>(h_penalties)})
      if (p)
        (void)hipHostFree(p);
  }
  template<class T>
  T* Alloc(std::size_t n) {
    void* p = nullptr;
    Check(hipMalloc(&p, n * sizeof(T)), "scratch");
    allocs.push_back(p);
    Check(hipMemset(p, 0, n * sizeof(T)), "scratch");
    return static_cast<T*>(p);
  }
  /// Every product of one input, quantized once.
  /// (`in` null: its producer wrote the int8 copy, Kq()).
  void Mul(hipStream_t s, const _Float16* in, int rows,
           std::initializer_list<Product> products,
           const int* skip = nullptr) const {
    bool quantized = in == nullptr;
    for (const int type : {static_cast<int>(GgmlType::kQ4_K),
                           static_cast<int>(GgmlType::kQ6_K), kQ2K}) {
      const void* w[d2::kMaxGemvMats] = {};
      int m[d2::kMaxGemvMats] = {};
      float* out[d2::kMaxGemvMats] = {};
      int n = 0, cols = 0;
      for (const Product& p : products)
        if (p.w.type == type) {
          w[n] = p.w.w;
          m[n] = p.w.rows;
          cols = p.w.cols;
          out[n++] = p.y;
        }
      if (n == 0)
        continue;
      d2::GemvK(s, type, n, w, m, cols, in, out, rows, qa, qs, xs, xs16,
                quantized, false, skip);
      quantized = true;
    }
  }
  [[nodiscard]] d2::KqOut Kq() const { return {.qa = qa, .qs = qs, .xs = xs}; }
  /// Layer l's injection of context row `row`.
  [[nodiscard]] float* Context(int l, int row) const {
    return ctx + static_cast<std::size_t>(l * ds2::kLayers + row) * H;
  }
  void Bridge(hipStream_t s, const Hop& p);
  void Entry(hipStream_t s, const _Float16* history);
  void Body(hipStream_t s, const Dflash2::Request& rq, int splits);
  /// Body and Tail as one captured graph per session and shape.
  void Replay(hipStream_t s, const Dflash2::Request& rq, int splits);
  void Tail(hipStream_t s, const Dflash2::Request& rq);
};

Dspine2::Dspine2(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
Dspine2::~Dspine2() = default;

std::size_t Dspine2::TapValues() noexcept {
  return static_cast<std::size_t>(ds2::kTaps) * H;
}
std::size_t Dspine2::HistoryRows() noexcept {
  return ds2::kHistory;
}
std::size_t Dspine2::WeightBytes() const noexcept {
  return impl_->weight_bytes;
}

std::unique_ptr<Dspine2> Dspine2::Open(std::unique_ptr<core::GgufReader> reader,
                                       const Dflash2::Target& target) {
  auto ip = std::make_unique<Impl>();
  Impl& D = *ip;
  const core::GgufReader& r = *reader;
  const auto dim = [&](const char* key) {
    return static_cast<int>(r.GetMetadataUint32(key).value_or(0));
  };
  if (target.width != H || target.layers != 40 || target.vocab % 16 != 0 ||
      dim("dspine2.embedding_length") != H ||
      dim("dspine2.block_count") != ds2::kLayers ||
      dim("dspine2.num_proposals") != N)
    throw std::runtime_error("DSpine2 drafter of another target");
  D.target = target;
  D.theta = r.GetMetadataFloat32("dspine2.rope.freq_base").value_or(1e7f);
  D.eps = r.GetMetadataFloat32("dspine2.attention.layer_norm_rms_epsilon")
              .value_or(1e-6f);
  std::string err;
  auto upload = ::gufo::hip::WeightUpload::Create(r.GetMappedRegions(), &err);
  if (!upload)
    throw std::runtime_error("weight upload: " + err);
  const auto tensor = [&](const std::string& name, std::uint64_t count) {
    const auto* t = r.FindTensor(name);
    if (t == nullptr || t->ElementCount() != count)
      throw std::runtime_error("missing or unexpected tensor " + name);
    return t;
  };
  const auto put = [&](const core::GgufTensorInfo& t) -> const void* {
    void* p = nullptr;
    Check(hipMalloc(&p, t.size_bytes), "weights");
    D.allocs.push_back(p);
    if (!upload->CopyMapped(t.data, t.size_bytes, p, &err))
      throw std::runtime_error("weight upload: " + err);
    D.weight_bytes += t.size_bytes;
    return p;
  };
  const auto f32 = [&](const std::string& name, std::uint64_t count) {
    const auto* t = tensor(name, count);
    if (t->type != GgmlType::kF32)
      throw std::runtime_error("unexpected type of " + name);
    return static_cast<const float*>(put(*t));
  };
  const auto f16 = [&](const std::string& name, std::uint64_t count) {
    const auto* t = tensor(name, count);
    if (t->type != GgmlType::kF16)
      throw std::runtime_error("unexpected type of " + name);
    return static_cast<const _Float16*>(put(*t));
  };
  const auto mat = [&](const std::string& name, int rows, int cols) {
    const auto* t = tensor(name, static_cast<std::uint64_t>(rows) * cols);
    if (t->type != GgmlType::kQ4_K && t->type != GgmlType::kQ6_K)
      throw std::runtime_error("unexpected type of " + name);
    return Mat{put(*t), static_cast<int>(t->type), rows, cols};
  };
  const auto scalar = [&](const std::string& name, int i) {
    return static_cast<const float*>(tensor(name, kHops)->data)[i];
  };
  D.aux_norm = f32("aux_norm", ds2::kAux * H);
  D.aux_down = mat("aux_down", kAuxRank, ds2::kAux * H);
  D.aux_up = mat("aux_up", H, kAuxRank);
  D.mtp_enorm = f32("mtp_enorm", H);
  D.mtp_hnorm = f32("mtp_hnorm", H);
  D.mtp_eh = mat("mtp_eh", H, 2 * H);
  D.slot_enorm = f32("slot_enorm", H);
  D.slot_hnorm = f32("slot_hnorm", H);
  D.slot_down = mat("slot_down", (N - 1) * ds2::kSlotRank, 2 * H);
  D.slot_up = f16("slot_up", std::uint64_t{N - 1} * ds2::kSlotRank * H);
  D.slot_embed = f32("slot_embed", (N - 1) * H);
  D.ctx_proj = mat("ctx_proj", H, (ds2::kAux + 1) * H);
  D.ctx_norm = f32("ctx_norm", H);
  D.ctx_mix = f32("ctx_mix", ds2::kLayers * (ds2::kAux + 1));
  D.output_norm = f32("output_norm", H);
  constexpr std::array<int, ds2::kLayers> kReader{-1, -1, 0, 0, 1};
  for (int l = 0; l < ds2::kLayers; ++l) {
    const std::string b = "blk." + std::to_string(l) + ".";
    auto& Y = D.layer[l];
    Y.inject = mat(b + "ctx_inject", H, H);
    Y.attn_norm = f32(b + "attn_norm", H);
    Y.ffn_norm = f32(b + "ffn_norm", H);
    Y.attn_base = f32(b + "attn_conv_base", 4 * H);
    Y.ffn_base = f32(b + "ffn_conv_base", 4 * H);
    Y.attn_conv = mat(b + "attn_conv_proj", ds2::kCoef, H);
    Y.ffn_conv = mat(b + "ffn_conv_proj", ds2::kCoef, H);
    Y.q = mat(b + "attn_q", ds2::kQ, H);
    Y.gate = mat(b + "attn_gate", ds2::kQ, H);
    Y.k = mat(b + "attn_k", ds2::kKv, H);
    Y.v = mat(b + "attn_v", ds2::kKv, H);
    Y.out = mat(b + "attn_output", H, ds2::kQ);
    Y.adapt_down = mat(b + "attn_adapt_down", kAdaptRank, H);
    Y.adapt_up = mat(b + "attn_adapt_up", H, kAdaptRank);
    Y.q_norm = f32(b + "attn_q_norm", ds2::kHeadDim);
    Y.q_scale = f32(b + "attn_q_scale", ds2::kQ);
    Y.k_norm = f32(b + "attn_k_norm", ds2::kHeadDim);
    Y.sink = f32(b + "attn_sink", ds2::kHeads);
    Y.ffn_gate = mat(b + "ffn_gate", kFf, H);
    Y.ffn_up = mat(b + "ffn_up", kFf, H);
    Y.ffn_down = mat(b + "ffn_down", H, kFf);
    Y.reader = kReader[l];
    if (Y.reader < 0)
      continue;
    Y.block = r.FindTensor(b + "ssm_kv") != nullptr;
    const int keys = ds2::kKeys, kv = ds2::kKeys + ds2::kValues;
    Y.ssm_q = mat(b + "ssm_q", keys, H);
    Y.ssm_z = mat(b + "ssm_z", ds2::kValues, H);
    Y.ssm_out = mat(b + "ssm_out", H, ds2::kValues);
    Y.ssm_norm = f32(b + "ssm_norm", ds2::kGdnHead);
    Y.ssm_conv = f32(b + "ssm_conv", 4 * (keys + (Y.block ? kv : 0)));
    if (!Y.block)
      continue;
    Y.ssm_kv = mat(b + "ssm_kv", kv, H);
    Y.ssm_ab = mat(b + "ssm_ab", 2 * ds2::kValueHeads, H);
    Y.ssm_dt = f32(b + "ssm_dt", ds2::kValueHeads);
    Y.ssm_a = f32(b + "ssm_a", ds2::kValueHeads);
  }
  D.bridge_embd = f16("bridge_embd", std::uint64_t{kCoreTokens} * H);
  D.bridge_head = mat("bridge_head", kCoreTokens, H);
  D.bridge_q = mat("bridge_q", ds2::kSpine, H);
  D.bridge_k = mat("bridge_k", ds2::kSpine, H);
  D.bridge_v = mat("bridge_v", ds2::kSpine, H);
  for (int i = 0; i < kHops; ++i) {
    const std::string b = "bridge." + std::to_string(i) + ".";
    auto& P = D.hop[i];
    P.read_norm = f32(b + "read_norm", H);
    P.embd_norm = f32(b + "embd_norm", H);
    P.state_norm = f32(b + "state_norm", H);
    P.gate = mat(b + "read_gate", kReadRank, H);
    P.down = mat(b + "read_down", kReadRank, H);
    P.up = mat(b + "read_up", H, kReadRankPadded);
    P.write = mat(b + "write", H, ds2::kSpine);
    P.beta = scalar("bridge_beta", i);
    P.scale = scalar("bridge_scale", i);
  }
  D.tail_hnorm = f32("tail_hnorm", H);
  D.tail_enorm = f32("tail_enorm", H);
  D.tail_h = mat("tail_h", 2 * ds2::kTailFf, H);
  D.tail_e = mat("tail_e", 2 * ds2::kTailFf, H);
  D.tail_down = mat("tail_down", H, ds2::kTailFf);
  if (!upload->Finish(&err))
    throw std::runtime_error("weight upload: " + err);
  upload.reset();

  D.taps16 = D.Alloc<_Float16>((ds2::kAux + 1) * H);
  D.bound16 = D.Alloc<_Float16>(ds2::kReaders * ds2::kBoundary * H);
  D.mtp16 = D.Alloc<_Float16>(2 * H);
  D.slot16 = D.Alloc<_Float16>(2 * H);
  D.embd = D.Alloc<float>(H);
  D.aux_lat = D.Alloc<float>(kAuxRank);
  D.aux_out = D.Alloc<float>(H);
  D.rms = D.Alloc<float>(1);
  D.delta = D.Alloc<float>(H);
  D.latent = D.Alloc<float>((N - 1) * ds2::kSlotRank);
  D.base = D.Alloc<float>(H);
  D.ctx = D.Alloc<float>(ds2::kLayers * ds2::kLayers * H);
  D.x = D.Alloc<float>(R * H);
  D.h = D.Alloc<float>(R * H);
  D.h16 = D.Alloc<_Float16>(R * H);
  D.coef = D.Alloc<float>(R * ds2::kCoef);
  D.q = D.Alloc<float>(R * ds2::kQ);
  D.gate = D.Alloc<float>(R * ds2::kQ);
  D.k = D.Alloc<float>(R * ds2::kKv);
  D.v = D.Alloc<float>(R * ds2::kKv);
  D.attn_ws = D.Alloc<float>(std::size_t{ds2::kHeads} * ds2::kSplits * R *
                             (ds2::kHeadDim + 2));
  D.y = D.Alloc<float>(R * H);
  D.low = D.Alloc<float>(R * ds2::kSpine);
  D.up = D.Alloc<float>(R * ds2::kSpine);
  D.ssm_q = D.Alloc<float>(R * ds2::kKeys);
  D.ssm_kv = D.Alloc<float>(R * (ds2::kKeys + ds2::kValues));
  D.ssm_ab = D.Alloc<float>(R * 2 * ds2::kValueHeads);
  D.ssm_z = D.Alloc<float>(R * ds2::kValues);
  D.ssm_y = D.Alloc<float>(R * H);
  D.ffn_g = D.Alloc<float>(R * kFf);
  D.ffn_u = D.Alloc<float>(R * kFf);
  for (int l = 0; l < ds2::kLayers; ++l)
    if (D.layer[l].reader >= 0) {
      D.old_q[l] = D.Alloc<float>(R * ds2::kKeys);
      D.old_kv[l] = D.Alloc<float>(R * (ds2::kKeys + ds2::kValues));
    }
  D.core_logits = D.Alloc<float>(R * kCoreTokens);
  D.core_vals = D.Alloc<float>(R * d2::kTopK);
  D.core_ids = D.Alloc<int>(R * d2::kTopK);
  const auto vocab = static_cast<std::size_t>(target.vocab);
  D.logits = D.Alloc<float>(R * vocab);
  D.topk_ws = D.Alloc<float>(d2::TopKWorkspace(R, target.vocab));
  D.cand_v = D.Alloc<float>(R * d2::kShortlist);
  D.cand_i = D.Alloc<int>(R * d2::kShortlist);
  D.tail_ha = D.Alloc<float>(R * 2 * ds2::kTailFf);
  D.tail_ea = D.Alloc<float>(2 * ds2::kTailFf);
  D.tail_y = D.Alloc<float>(H);
  D.table_x = D.Alloc<float>(R * d2::kTableRows);
  D.table_i = D.Alloc<int>(R * ds2::kExtra);
  D.control = D.Alloc<ds2::Control>(1);
  D.scores = D.Alloc<float>(d2::kShortlist + ds2::kExtra);
  D.ids = D.Alloc<int>(N * d2::kTopK);
  D.conf = D.Alloc<float>(N);
  D.mass = D.Alloc<unsigned>(N * d2::kTopK);
  D.token = D.Alloc<int>(N + 1);
  D.d_penalties = D.Alloc<d2::TokenPenalty>(Impl::kMaxPenalties);
  constexpr int kMaxCols = (ds2::kAux + 1) * H;
  D.qa = D.Alloc<char>(16 * kMaxCols);
  D.qs = D.Alloc<float>(kMaxCols / 2);
  D.xs = D.Alloc<float>(kMaxCols / 2);
  D.xs16 = D.Alloc<float>(kMaxCols);
  D.head2 = D.Alloc<char>(vocab * (H / 256) * kQ2kSuperblockBytes);
  d2::Q8ToQ2K(nullptr, target.output, target.vocab, H, D.head2);
  Check(hipHostMalloc(reinterpret_cast<void**>(&D.h_out), Impl::kOutWords * 4),
        "pinned");
  Check(hipHostMalloc(reinterpret_cast<void**>(&D.h_in), sizeof(*D.h_in)),
        "pinned");
  Check(hipHostMalloc(reinterpret_cast<void**>(&D.h_penalties),
                      Impl::kMaxPenalties * sizeof(d2::TokenPenalty)),
        "pinned");
  Check(hipDeviceSynchronize(), "load");
  for (const auto& region : r.GetMappedRegions())
    ::gufo::platform::ReleaseMappedPages(region.data, region.size);
  return std::unique_ptr<Dspine2>(new Dspine2(std::move(ip)));
}

void Dspine2::Store(hipStream_t s, _Float16* history, const _Float16* feats,
                    std::size_t pos0, int n) const {
  const int skip = std::max(0, n - ds2::kHistory);
  ds2::StoreTaps(s, feats + static_cast<std::size_t>(skip) * TapValues(),
                 static_cast<int>(pos0) + skip, n - skip, history);
}

void Dspine2::Impl::Bridge(hipStream_t s, const Hop& p) {
  ds2::Norm(s, x, p.read_norm, eps, h, nullptr, Kq(), R);
  Mul(s, nullptr, R, {{p.gate, low}, {p.down, up}});
  ds2::Silu(s, low, up, R, kReadRank, kReadRankPadded, Kq());
  Mul(s, nullptr, R, {{p.up, y}});
  ds2::Sum(s, h, y, nullptr, nullptr, Kq(), R);
  Mul(s, nullptr, R, {{bridge_head, core_logits}});
  d2::TopK(s, core_logits, kCoreTokens, kCoreTokens, R, topk_ws, core_vals,
           core_ids);
  ds2::BridgeEmbed(s, core_vals, core_ids, p.beta, bridge_embd, embd,
                   p.embd_norm, eps, Kq());
  Mul(s, nullptr, R, {{bridge_k, k}, {bridge_v, v}});
  ds2::Norm(s, x, p.state_norm, eps, nullptr, nullptr, Kq(), R);
  Mul(s, nullptr, R, {{bridge_q, low}});
  ds2::BridgeSpine(s, low, k, v, Kq());
  Mul(s, nullptr, R, {{p.write, y}});
  ds2::BridgeWrite(s, y, p.scale, x);
}

void Dspine2::Impl::Entry(hipStream_t s, const _Float16* history) {
  d2::EmbedRow(s, d2::kQwen4Shape, target.token_embd, token, embd);
  ds2::LoadTaps(s, history, control, aux_norm, eps, Kq(), taps16, bound16);
  Mul(s, nullptr, 1, {{aux_down, aux_lat}});
  ds2::Silu(s, aux_lat, nullptr, 1, kAuxRank, kAuxRank, Kq());
  Mul(s, nullptr, 1, {{aux_up, aux_out}});
  ds2::EntryInputs(s, embd, taps16 + ds2::kAux * H, aux_out, mtp_enorm,
                   mtp_hnorm, slot_enorm, slot_hnorm, eps, mtp16, slot16, rms);
  Mul(s, mtp16, 1, {{mtp_eh, delta}});
  Mul(s, slot16, 1, {{slot_down, latent}});
  Mul(s, taps16, 1, {{ctx_proj, base}});
  // Every matrix over every row in one launch: each uses its own rows.
  ds2::ContextRows(s, base, ctx_mix, taps16, ctx_norm, eps, Kq());
  Mul(s, nullptr, ds2::kLayers,
      {{layer[0].inject, Context(0, 0)},
       {layer[1].inject, Context(1, 0)},
       {layer[2].inject, Context(2, 0)},
       {layer[3].inject, Context(3, 0)},
       {layer[4].inject, Context(4, 0)}});
  Mul(s, bound16, ds2::kReaders * ds2::kBoundary,
      {{layer[2].ssm_q, old_q[2]},
       {layer[3].ssm_q, old_q[3]},
       {layer[3].ssm_kv, old_kv[3]},
       {layer[4].ssm_q, old_q[4]},
       {layer[4].ssm_kv, old_kv[4]}});
  ds2::BlockRows(s, embd, delta, latent, slot_up, slot_embed, rms,
                 Context(0, 0), x);
}

void Dspine2::Impl::Body(hipStream_t s, const Dflash2::Request& rq,
                         int splits) {
  const d2::Shape& sh = d2::kQwen4Shape;
  const ds2::TargetState& t = *rq.target;
  Entry(s, rq.st->taps);
  ds2::Norm(s, x, layer[0].attn_norm, eps, h, nullptr, Kq(), R);
  ds2::AttnArgs at{};
  at.q = q;
  at.k = k;
  at.v = v;
  at.gate = gate;
  at.c = control;
  at.splits = splits;
  at.ws = attn_ws;
  at.out = Kq();
  for (int l = 0; l < ds2::kLayers; ++l) {
    const Layer& Y = layer[l];
    Mul(s, nullptr, R, {{Y.attn_conv, coef}});
    d2::DynConv(s, sh, h, coef, Y.attn_base, 0, nullptr, nullptr, R, Kq());
    if (Y.block)
      Mul(s, nullptr, R,
          {{Y.q, q},
           {Y.gate, gate},
           {Y.k, k},
           {Y.v, v},
           {Y.ssm_q, ssm_q},
           {Y.ssm_z, ssm_z},
           {Y.ssm_kv, ssm_kv},
           {Y.ssm_ab, ssm_ab}});
    else if (Y.reader >= 0)
      Mul(s, nullptr, R,
          {{Y.q, q},
           {Y.gate, gate},
           {Y.k, k},
           {Y.v, v},
           {Y.ssm_q, ssm_q},
           {Y.ssm_z, ssm_z}});
    else
      Mul(s, nullptr, R, {{Y.q, q}, {Y.gate, gate}, {Y.k, k}, {Y.v, v}});
    ds2::HeadNormRope(s, q, k, Y.q_norm, Y.q_scale, Y.k_norm, control, theta,
                      eps);
    at.kc = t.k[l];
    at.vc = t.v[l];
    at.sink = Y.sink;
    ds2::Attention(s, at);
    Mul(s, nullptr, R, {{Y.out, y}});
    ds2::Sum(s, y, nullptr, nullptr, nullptr, Kq(), R);
    Mul(s, nullptr, R, {{Y.adapt_down, low}});
    ds2::Silu(s, low, nullptr, R, kAdaptRank, kAdaptRank, Kq());
    Mul(s, nullptr, R, {{Y.adapt_up, h}});
    if (Y.reader >= 0) {
      // the reader's rows of the boundary launch
      const int row = Y.reader * ds2::kBoundary;
      ds2::GdnArgs g{};
      g.q = ssm_q;
      g.z = ssm_z;
      g.q_old = old_q[l] + row * ds2::kKeys;
      g.conv = Y.ssm_conv;
      g.norm = Y.ssm_norm;
      if (Y.block) {
        g.kv = ssm_kv;
        g.ab = ssm_ab;
        g.kv_old = old_kv[l] + row * (ds2::kKeys + ds2::kValues);
        g.dt = Y.ssm_dt;
        g.a = Y.ssm_a;
      }
      g.state = t.state[Y.reader];
      g.ring = t.ring[Y.reader];
      g.c = control;
      g.eps = eps;
      g.out = Kq();
      ds2::GdnRead(s, g);
      Mul(s, nullptr, R, {{Y.ssm_out, ssm_y}});
    }
    ds2::Sum(s, y, h, Y.reader >= 0 ? ssm_y : nullptr, y, {}, R);
    if (l >= kFirstHopLayer) {
      ds2::Residual(s, y, coef, Y.attn_base, nullptr, x);
      Bridge(s, hop[l - kFirstHopLayer]);
      ds2::Norm(s, x, Y.ffn_norm, eps, h, nullptr, Kq(), R);
    } else {
      ds2::Residual(s, y, coef, Y.attn_base, nullptr, x, Y.ffn_norm, eps, h,
                    nullptr, Kq());
    }
    Mul(s, nullptr, R, {{Y.ffn_conv, coef}});
    d2::DynConv(s, sh, h, coef, Y.ffn_base, 0, nullptr, nullptr, R, Kq());
    Mul(s, nullptr, R, {{Y.ffn_gate, ffn_g}, {Y.ffn_up, ffn_u}});
    ds2::Silu(s, ffn_g, ffn_u, R, kFf, kFf, Kq());
    Mul(s, nullptr, R, {{Y.ffn_down, y}});
    const bool last = l + 1 == ds2::kLayers;
    ds2::Residual(s, y, coef, Y.ffn_base,
                  last ? nullptr : Context(l + 1, l + 1), x,
                  last ? output_norm : layer[l + 1].attn_norm, eps, h,
                  last ? h16 : nullptr, last ? d2::KqOut{} : Kq());
  }
}

void Dspine2::Impl::Tail(hipStream_t s, const Dflash2::Request& rq) {
  const int vocab = rq.subset ? target.prefix : target.vocab;
  const Mat head{head2, kQ2K, vocab, H};
  Mul(s, h16, rq.n, {{head, logits}});
  d2::TopK(s, logits, vocab, vocab, rq.n, topk_ws, cand_v, cand_i,
           d2::kShortlist);
  if (rq.subset) {
    ds2::TableScores(s, target.output, h, rq.st->table, control, rq.n, table_x);
    ds2::TableTop(s, table_x, rq.st->table, control, rq.n, table_i);
  }
  ds2::Norm(s, h, tail_hnorm, eps, nullptr, nullptr, Kq(), rq.n);
  Mul(s, nullptr, rq.n, {{tail_h, tail_ha}});
  ds2::PickArgs pick{};
  pick.head = target.output;
  pick.delta = tail_y;
  pick.c = control;
  pick.scores = scores;
  pick.penalties = d_penalties;
  pick.tokens = token;
  pick.conf = conf;
  pick.ids = ids;
  pick.mass = mass;
  for (int j = 0; j < rq.n; ++j) {
    ds2::TailEmbed(s, control, target.token_embd, token + j, tail_enorm, eps,
                   Kq());
    Mul(s, nullptr, 1, {{tail_e, tail_ea}}, &control->stop);
    ds2::TailGate(s, control,
                  tail_ha + static_cast<std::size_t>(j) * 2 * ds2::kTailFf,
                  tail_ea, Kq());
    Mul(s, nullptr, 1, {{tail_down, tail_y}}, &control->stop);
    pick.h = h + static_cast<std::size_t>(j) * H;
    pick.shortlist = cand_i + j * d2::kShortlist;
    pick.extra = rq.subset ? table_i + j * ds2::kExtra : nullptr;
    pick.j = j;
    ds2::Pick(s, pick);
  }
}

void Dspine2::Impl::Replay(hipStream_t s, const Dflash2::Request& rq,
                           int splits) {
  const auto run = [&] {
    Body(s, rq, splits);
    Tail(s, rq);
  };
  const GraphKey key{rq.st->graph_id,
                     rq.target->k[0],
                     rq.target->state[0],
                     rq.target->ring[0],
                     rq.n,
                     splits,
                     rq.subset};
  auto it = graphs.find(key);
  if (it == graphs.end()) {
    if (graphs.size() >= kMaxGraphs)
      ClearGraphs();
    hipGraph_t graph = nullptr;
    if (hipStreamBeginCapture(s, hipStreamCaptureModeThreadLocal) ==
        hipSuccess) {
      try {
        run();
      } catch (...) {
        (void)hipStreamEndCapture(s, &graph);
        if (graph != nullptr)
          (void)hipGraphDestroy(graph);
        throw;
      }
      if (hipStreamEndCapture(s, &graph) == hipSuccess && graph != nullptr) {
        hipGraphExec_t exec = nullptr;
        if (gufo::hip::InstantiateGraph(&exec, graph) == hipSuccess &&
            exec != nullptr)
          it = graphs.emplace(key, exec).first;
        (void)hipGraphDestroy(graph);
      }
    }
  }
  if (it != graphs.end())
    Check(hipGraphLaunch(it->second, s), "graph launch");
  else
    run();
}

void Dspine2::Propose(hipStream_t s, Dflash2::Request& rq,
                      const std::function<void()>& queued) {
  Impl& D = *impl_;
  const Dflash2::State& st = *rq.st;
  // The position before a proposal must have been computed here.
  rq.n = st.first >= rq.pos ? 0 : std::clamp(rq.n, 0, N);
  if (rq.n == 0)
    return;
  if (rq.target == nullptr)
    throw std::runtime_error("dspine2: no target state");
  const ds2::TargetState& t = *rq.target;
  if (t.chain_rows < 0 || t.chain_rows > ds2::kMaxChain)
    throw std::runtime_error("dspine2: recurrent chain");
  const bool penalized =
      rq.sampled && rq.penalties.size() <= Impl::kMaxPenalties;
  ds2::Control& c = D.h_in->control;
  c = {};
  c.pos = static_cast<int>(rq.pos);
  c.lo = std::max(0, c.pos - ds2::kWindow);
  c.first = static_cast<int>(st.first);
  c.chain_start = t.chain_start;
  c.chain_rows = t.chain_rows;
  c.table_count = static_cast<int>(st.table_count);
  c.penalty_count = penalized ? static_cast<int>(rq.penalties.size()) : 0;
  c.temperature = rq.sampled ? std::max(rq.temperature, 1e-3f) : 0.f;
  c.top_p = rq.top_p;
  c.min_p = rq.min_p;
  c.repeat = penalized ? rq.repeat : 1.f;
  c.frequency = penalized ? rq.frequency : 0.f;
  c.presence = penalized ? rq.presence : 0.f;
  std::ranges::copy(rq.u, c.u);
  c.survive = 1.f;
  D.h_in->anchor = rq.anchor;
  Check(hipMemcpyAsync(D.control, &D.h_in->control, sizeof c,
                       hipMemcpyHostToDevice, s),
        "control");
  Check(hipMemcpyAsync(D.token, &D.h_in->anchor, sizeof(int),
                       hipMemcpyHostToDevice, s),
        "anchor");
  if (c.penalty_count > 0) {
    std::memcpy(D.h_penalties, rq.penalties.data(), rq.penalties.size_bytes());
    Check(hipMemcpyAsync(D.d_penalties, D.h_penalties,
                         rq.penalties.size_bytes(), hipMemcpyHostToDevice, s),
          "penalties");
  }
  D.Replay(s, rq, std::clamp((c.pos - c.lo + R + 127) / 128, 2, ds2::kSplits));
  const auto n = static_cast<std::size_t>(rq.n);
  auto* tokens = reinterpret_cast<int*>(D.h_out);
  auto* conf = reinterpret_cast<float*>(tokens + n);
  auto* ids = reinterpret_cast<int*>(conf + n);
  auto* mass = reinterpret_cast<unsigned*>(ids + n * d2::kTopK);
  Check(hipMemcpyAsync(tokens, D.token + 1, n * 4, hipMemcpyDeviceToHost, s),
        "drafts");
  Check(hipMemcpyAsync(conf, D.conf, n * 4, hipMemcpyDeviceToHost, s),
        "confidence");
  Check(hipMemcpyAsync(ids, D.ids, n * d2::kTopK * 4, hipMemcpyDeviceToHost, s),
        "candidates");
  Check(
      hipMemcpyAsync(mass, D.mass, n * d2::kTopK * 4, hipMemcpyDeviceToHost, s),
      "masses");
  Check(hipMemcpyAsync(&D.h_in->picked, &D.control->picked, sizeof(int),
                       hipMemcpyDeviceToHost, s),
        "walk");
  if (queued)
    queued();
  Check(hipStreamSynchronize(s), "proposal");
  rq.n = std::clamp(D.h_in->picked, 0, rq.n);
  for (int j = 0; j < rq.n; ++j) {
    rq.tokens[j] = tokens[j];
    rq.confidence[j] = conf[j];
    std::copy_n(ids + j * d2::kTopK, d2::kTopK, rq.ids[j].begin());
    std::copy_n(mass + j * d2::kTopK, d2::kTopK, rq.mass[j].begin());
    rq.top[j] = static_cast<float>(
                    *std::max_element(rq.mass[j].begin(), rq.mass[j].end())) /
                static_cast<float>(1U << 24);
  }
}

}  // namespace gufo::models::qwen4exp
