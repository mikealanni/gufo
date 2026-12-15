#include "src/models/qwen38_flash_next/engine.hpp"

#include <fcntl.h>
#include <linux/falloc.h>
#include <poll.h>
#include <sys/mman.h>
#include <sys/socket.h>
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <mutex>
#include <future>
#include <optional>
#include <type_traits>
#include <unordered_map>
#include <utility>

#include "src/core/gguf_reader.hpp"
#include "src/core/wait_hook.hpp"
#include "src/models/qwen/hip/dflash.hpp"
#include "src/models/qwen38_flash_next/continuation_hooks.hpp"
#include "src/models/qwen38_flash_next/kernels/rocm/device_model.hpp"
#include "src/models/qwen38_flash_next/kernels/rocm/executor.hpp"
#include "src/models/qwen38_flash_next/kernels/rocm/kernels.hpp"
#include "src/models/qwen38_flash_next/mtp_sampling.hpp"
#include "src/models/qwen38_flash_next/ngram.hpp"
#include "src/models/qwen38_flash_next/rope_yarn.hpp"
#include "src/models/qwen38_flash_next/weights.hpp"

namespace gufo::models::qwen38_flash_next {
namespace {

template<typename Item, typename Run>
bool RunBySlot(std::span<const Item> items, Run&& run) {
  for (std::uint8_t slot = 0; slot < 2; ++slot) {
    std::vector<Item> group;
    for (const auto& item : items) {
      if (item.session->mtp_slot() == slot)
        group.push_back(item);
    }
    if (!group.empty() && !run(std::span<const Item>(group)))
      return false;
  }
  return true;
}

// UD-IQ4_XS 40k cold prompt, served (-j 1, no MTP or cache), 2 rounds, warm:
// 4096 gives 1533 tok/s, 8192 1582 (+3.2%) and 16384 1606 (+4.8%): routed
// experts fill their tiles better over more tokens. 8192 costs about 3 GiB of
// shared scratch, 16384 about 9 GiB. Final-position logits at 8192 vs 4096 over
// 30 long prompts: top-1 100%, KL 2e-5. NPU on, bare bench, 16384 against
// 8192: +0.5% at p=16384, +1.6% at 32768, +1.2% at 36706; 24576 and 32768
// are slower than 8192. 16384 is the default; GUFO_PREFILL_TILE overrides it.
std::uint32_t PrefillChunkTokens() {
  if (const char* const raw = std::getenv("GUFO_PREFILL_TILE");
      raw != nullptr && raw[0] != '\0') {
    char* end = nullptr;
    const unsigned long value = std::strtoul(raw, &end, 10);
    if (end != raw && value >= 128 && value <= 65536) {
      return static_cast<std::uint32_t>(value);
    }
  }
  return 16384;
}
// A prompt ending this close past a chunk finishes in that chunk: a separate
// tail pass costs about as much as this many more chunk rows.
constexpr std::uint32_t kPrefillTailTokens = 128;

void AssignError(std::string* error_msg, std::string_view message) {
  if (error_msg != nullptr) {
    *error_msg = message;
  }
}

constexpr std::array<char, 8> kSessionSnapshotMagic{'Q', 'F', 'N', 'S',
                                                    'E', 'S', 'S', '1'};

/// Host-side session fields ahead of the executor payload: the token
/// history and the logits of the last token.
struct SessionSnapshotHeader {
  std::array<char, 8> magic;
  std::uint32_t version;
  std::uint32_t vocab_size;
  std::uint32_t token_count;
  std::uint32_t hidden_rows;
  std::uint64_t executor_bytes;
  MtpLengthState draft_policy;
  std::uint32_t image_identity_bytes;
  std::uint32_t policy_concurrency;
  std::uint32_t reserved{0};
};
static_assert(std::is_trivially_copyable_v<SessionSnapshotHeader>);

std::uint64_t SessionSnapshotHostBytes(std::uint32_t token_count,
                                       std::uint32_t vocab_size,
                                       std::size_t image_bytes) {
  return sizeof(SessionSnapshotHeader) + image_bytes +
         std::uint64_t{token_count} * sizeof(std::int32_t) +
         std::uint64_t{vocab_size} * sizeof(float);
}

/// Fits the drafter's top-k distribution into the compact proposal form used
/// by verification: integer masses sum to 2^24, so the F32 q sums to exactly
/// one and matches the distribution the block drew from.
// One block forward serves every slot, so a slot only adds its verification.
constexpr float kDflashSlotScale = 0.5F;

/// Largest YaRN frequency-scaling factor accepted for the trunk RoPE. The
/// Flash-Next card validates factor 4.0, extending the native 262,144-token
/// window to 1,048,576; requesting more than this ratio is rejected.
constexpr float kMaxYarnFactor = 4.0F;

MtpProposal MakeDflashProposal(std::span<const sampling::TokenId> ids,
                               std::span<const float> probabilities,
                               sampling::TokenId token) {
  constexpr std::uint32_t kUnits = 1U << 24;
  MtpProposal proposal;
  if (ids.empty() || ids.size() > kMtpCandidates ||
      ids.size() != probabilities.size()) {
    return proposal;
  }
  double total = 0.0;
  std::size_t largest = 0;
  for (std::size_t i = 0; i < probabilities.size(); ++i) {
    if (!std::isfinite(probabilities[i]) || probabilities[i] < 0.0F) {
      return proposal;
    }
    total += probabilities[i];
    if (probabilities[i] > probabilities[largest]) {
      largest = i;
    }
  }
  if (!(total > 0.0)) {
    return proposal;
  }
  std::array<std::uint32_t, kMtpCandidates> mass{};
  std::uint32_t sum = 0;
  for (std::size_t i = 0; i < probabilities.size(); ++i) {
    mass[i] = static_cast<std::uint32_t>(
        std::floor(probabilities[i] / total * kUnits));
    sum += mass[i];
  }
  mass[largest] += kUnits - sum;
  proposal.size = ids.size();
  double selected = 0.0;
  bool found = false;
  for (std::size_t i = 0; i < ids.size(); ++i) {
    proposal.ids[i] = ids[i];
    proposal.probabilities[i] = static_cast<float>(mass[i]) / kUnits;
    if (ids[i] == token) {
      selected += static_cast<double>(proposal.probabilities[i]);
      found = true;
    }
  }
  if (!found) {
    return MtpProposal{};
  }
  proposal.token = token;
  proposal.probability = static_cast<float>(selected);
  return proposal;
}

}  // namespace

void WarmLoomSidecar();
void ShareLoomWeights();
void SetLoomDraft(bool draft);

bool LoomShareEnabled() {
  const char* share = std::getenv("GUFO_LOOM_SHARE");
  return share == nullptr || *share != '0';
}

Model::~Model() = default;

std::shared_ptr<Model> Model::Load(const std::string& model_path,
                                   const ModelOptions& options,
                                   std::string* error_msg) {
  std::shared_ptr<Model> m(new Model());
  if (options.decode_concurrency == 0 || options.decode_concurrency > 8) {
    AssignError(error_msg, "decode concurrency must be between one and eight");
    return nullptr;
  }
  if (options.max_draft_tokens == 0) {
    AssignError(error_msg, "draft token limit must be positive");
    return nullptr;
  }
  if ((!options.mtp_model_path.empty() || !options.dflash_model_path.empty()) &&
      options.max_draft_tokens > kMaxMtpDraftTokens) {
    AssignError(error_msg,
                "Flash-Next drafting supports at most seven draft tokens");
    return nullptr;
  }
  m->options_ = options;
  m->reader_ = core::GgufReader::OpenFile(model_path, error_msg);
  if (!m->reader_) {
    return nullptr;
  }
  auto weights = ModelWeights::Bind(*m->reader_, error_msg);
  if (!weights) {
    return nullptr;
  }
  if (!weights->config.HasKernelGeometry()) {
    AssignError(error_msg, "unsupported Qwen3.8-Flash-Next kernel geometry");
    return nullptr;
  }
  m->weights_ = std::make_unique<ModelWeights>(std::move(*weights));
  const Config& c = m->weights_->config;
  // Native context is accepted verbatim. Beyond it, YaRN rescales the RoPE
  // frequencies so the model generalises past its trained length; the
  // Flash-Next card validates factor 4.0 (262,144 -> 1,048,576), so that is
  // the ceiling. `yarn_factor` reaches Executor::Create through Options; a
  // factor of 1 keeps the plain path byte-identical.
  if (options.max_context == 0) {
    AssignError(error_msg, "a non-zero max_context is required");
    return nullptr;
  }
  float yarn_factor = 1.0F;
  if (options.max_context > c.context_length) {
    if (c.context_length == 0) {
      AssignError(error_msg, "model declares no native context length");
      return nullptr;
    }
    yarn_factor = static_cast<float>(options.max_context) /
                  static_cast<float>(c.context_length);
    if (yarn_factor > kMaxYarnFactor) {
      AssignError(error_msg, "context " + std::to_string(options.max_context) +
                                 " exceeds YaRN's limit of " +
                                 std::to_string(static_cast<std::uint32_t>(
                                     static_cast<float>(c.context_length) *
                                     kMaxYarnFactor)) +
                                 " tokens");
      return nullptr;
    }
  }
  try {
    m->vision_ = qwen::vision::Encoder::Open(
        model_path, options.vision_model_path, c.hidden_size);
  } catch (const std::exception& e) {
    AssignError(error_msg, e.what());
    return nullptr;
  }
  m->tokenizer_ =
      tokenization::QwenTokenizer::CreateFromGguf(*m->reader_, error_msg);
  if (!m->tokenizer_) {
    return nullptr;
  }
  if (c.ple_layer >= 0) {
    const auto& t = m->weights_->ple_table;
    m->ngram_ = NgramTable::Open(
        m->reader_->GetMappedRegions()[t.shard].file_descriptor, t.file_offset,
        t.rows, c.ple_head_dim, t.type, error_msg);
    if (!m->ngram_) {
      return nullptr;
    }
  }
  if (!options.mtp_model_path.empty()) {
    m->mtp_reader_ =
        core::GgufReader::OpenFile(options.mtp_model_path, error_msg);
    if (!m->mtp_reader_) {
      return nullptr;
    }
    auto mtp = MtpWeights::Bind(*m->mtp_reader_, c, error_msg);
    if (!mtp) {
      return nullptr;
    }
    m->mtp_weights_ = std::make_unique<MtpWeights>(std::move(*mtp));
  }
  if (!options.mtp_code_model_path.empty()) {
    if (!m->mtp_weights_) {
      AssignError(error_msg, "the coding MTP head needs the primary MTP head");
      return nullptr;
    }
    m->mtp_code_reader_ =
        core::GgufReader::OpenFile(options.mtp_code_model_path, error_msg);
    if (!m->mtp_code_reader_) {
      return nullptr;
    }
    auto code = MtpWeights::Bind(*m->mtp_code_reader_, c, error_msg);
    if (!code) {
      return nullptr;
    }
    m->mtp_code_weights_ = std::make_unique<MtpWeights>(std::move(*code));
  }
  SetLoomDraft(!options.mtp_model_path.empty() ||
               !options.dflash_model_path.empty());
  if (LoomShareEnabled()) {
    WarmLoomSidecar();
    ShareLoomWeights();
  }
  m->device_ = rocm::DeviceModel::Upload(
      *m->weights_, *m->reader_, m->mtp_weights_.get(), m->mtp_reader_.get(),
      error_msg, m->mtp_code_weights_.get(), m->mtp_code_reader_.get());
  if (!m->device_) {
    return nullptr;
  }
  if (!options.dflash_model_path.empty()) {
    auto dflash_reader =
        core::GgufReader::OpenFile(options.dflash_model_path, error_msg);
    if (!dflash_reader) {
      return nullptr;
    }
    const auto tensor_ref = [](const rocm::DeviceTensor& t) {
      QwenTensorRef ref;
      ref.data = t.data;
      ref.type = t.type;
      ref.num_elements = static_cast<std::size_t>(t.cols) * t.rows;
      return ref;
    };
    m->dflash_model_ = hip::QwenDFlashGpuModel::Create(
        std::move(dflash_reader), c.hidden_size, c.vocab_size, c.num_layers,
        tensor_ref(m->device_->token_embd()), tensor_ref(m->device_->output()),
        error_msg);
    if (!m->dflash_model_) {
      return nullptr;
    }
  }
  rocm::Executor::Options exec;
  exec.yarn_factor = yarn_factor;
  exec.max_batch = m->PrefillThroughCapacity();
  const bool draft_capable = m->mtp_weights_ != nullptr || m->dflash_model_;
  exec.max_logit_rows =
      draft_capable
          ? static_cast<std::uint32_t>(std::min<std::uint64_t>(
                exec.max_batch, std::uint64_t{options.max_draft_tokens} + 1))
          : 1;
  exec.max_speculative = exec.max_logit_rows;
  if (m->dflash_model_) {
    // The drafter only reads its sliding window, so the tail of the prompt is
    // all the trunk capture has to keep per forward.
    const auto& draft = m->dflash_model_->GetDFlashConfig();
    exec.dflash_rows =
        std::min<std::uint32_t>(options.max_context, draft.sliding_window);
    exec.dflash_layers = draft.target_layer_ids;
    exec.dflash_mixed_input = draft.tap_mixed_input;
  }
  m->executor_ =
      rocm::Executor::Create(*m->device_, m->ngram_.get(), exec, error_msg);
  if (!m->executor_) {
    return nullptr;
  }
  WarmLoomSidecar();
  return m;
}

std::unique_ptr<Session> Model::CreateSession(core::SessionMode mode,
                                              std::uint32_t max_context,
                                              std::string* error_msg) {
  if (max_context == 0 || max_context > options_.max_context) {
    AssignError(error_msg, "session context is outside the model limits");
    return nullptr;
  }
  auto native = executor_->CreateSession(mode, max_context, error_msg);
  if (!native) {
    return nullptr;
  }
  auto session = std::unique_ptr<Session>(
      new Session(shared_from_this(), std::move(native)));
  if (mode == core::SessionMode::kSpeculative && dflash_model_ != nullptr &&
      !session->InitDflash(error_msg)) {
    return nullptr;
  }
  return session;
}

std::vector<std::int32_t> Model::Tokenize(std::string_view text) const {
  std::vector<std::int32_t> out;
  for (auto id : tokenizer_->Encode(text)) {
    out.push_back(static_cast<std::int32_t>(id));
  }
  return out;
}

std::string Model::Decode(std::span<const std::int32_t> tokens) const {
  std::vector<tokenization::TokenId> ids(tokens.begin(), tokens.end());
  return tokenizer_->Decode(ids);
}

std::string Model::TokenText(std::int32_t token) const {
  return tokenizer_->DecodeTokenCopy(static_cast<tokenization::TokenId>(token));
}

std::int32_t Model::EosToken() const noexcept {
  return static_cast<std::int32_t>(tokenizer_->GetEosTokenId());
}

bool Model::IsStopToken(std::int32_t token) const noexcept {
  return tokenizer_->IsStopToken(static_cast<tokenization::TokenId>(token));
}

std::uint32_t Model::VocabSize() const noexcept {
  return weights_->config.vocab_size;
}

std::uint32_t Model::PrefillCapacity() const noexcept {
  return std::min(PrefillChunkTokens(), options_.max_context);
}

std::uint32_t Model::PrefillThroughCapacity() const noexcept {
  return std::min(PrefillChunkTokens() + kPrefillTailTokens,
                  options_.max_context);
}

bool Model::HasMtp() const noexcept {
  return device_->has_mtp();
}

bool Model::HasCodeMtp() const noexcept {
  return device_->has_mtp_alt();
}

std::string Model::ModelName() const {
  return std::string(reader_->GetMetadataString("general.name")
                         .value_or("Qwen3.8-Flash-Next"));
}

const Config& Model::config() const noexcept {
  return weights_->config;
}

std::size_t Model::ResidentBytes() const noexcept {
  return device_->resident_bytes() + (vision_ ? vision_->ResidentBytes() : 0);
}

std::size_t Model::SessionBytes(core::SessionMode mode,
                                std::uint32_t context) const noexcept {
  const std::size_t vision =
      vision_ ? std::size_t{context} * (config().hidden_size * sizeof(float) +
                                        3 * sizeof(std::int32_t)) +
                    64
              : 0;
  return executor_->SessionBytes(mode, context,
                                 mode == core::SessionMode::kSpeculative
                                     ? executor_->max_speculative() - 1
                                     : 0) +
         vision;
}

std::size_t Model::DeferredScratchBytes() const {
  return executor_->DeferredScratchBytes();
}

void Model::LimitCopyRows(std::uint32_t rows) noexcept {
  executor_->LimitCopyRows(rows);
}

std::size_t Session::AllocatedBytes() const noexcept {
  return session_->AllocatedBytes();
}

bool Session::MtpEnabled() const noexcept {
  return session_->mtp_enabled();
}

bool Session::MtpLoaded() const noexcept {
  return model_->HasMtp();
}

struct Session::DflashState {
  std::unique_ptr<hip::QwenDFlashGpuExecutor> executor;
  // Owns the drafter's OWN YaRN table (computed from its own rope_theta,
  // confirmed by reading its GGUF directly: 10,000, a 1000x different base
  // from the trunk's 10,000,000 - reusing the trunk's table here is a
  // confirmed, measured regression, see InitDflash). Null when YaRN is off
  // for this session.
  float* d_yarn_inv{nullptr};
  ~DflashState() {
    if (d_yarn_inv != nullptr) {
      (void)hipFree(d_yarn_inv);
    }
  }
};

bool Session::InitDflash(std::string* error_msg) {
  if (!model_->dflash_model_) {
    return true;
  }
  auto executor = hip::QwenDFlashGpuExecutor::Create(
      model_->dflash_model_, session_->max_context(), error_msg);
  if (!executor) {
    return false;
  }
  dflash_ = std::make_unique<DflashState>();
  // The drafter's own rope.freq_base (10,000) differs from the trunk's
  // (10,000,000) - it needs its OWN YaRN table, computed from its own
  // theta/rotary_dim/context_length, not the trunk's (an earlier version
  // of this code reused the trunk's table directly, which measurably made
  // DFlash2 worse: 25.3% -> 12.7% draft acceptance at 397k tokens, because
  // it applied frequencies computed from the wrong base entirely). Same
  // factor and beta_fast/beta_slow as the trunk resolved, since both share
  // the same native 262,144-token context and the caller asked for one
  // target depth, not two independent ones.
  const auto& draft_cfg = executor->GetModel().GetConfig();
  const std::uint32_t native = draft_cfg.context_length;
  if (native != 0 && session_->max_context() > native) {
    const float factor =
        std::min(kMaxYarnFactor, static_cast<float>(session_->max_context()) /
                                     static_cast<float>(native));
    const RopeScaling yarn =
        ComputeYarn(draft_cfg.rope_theta, draft_cfg.rotary_dim, factor, native,
                    32.0F, 1.0F);
    if (yarn.enabled) {
      if (hipMalloc(&dflash_->d_yarn_inv,
                    yarn.inv_freq.size() * sizeof(float)) != hipSuccess) {
        AssignError(error_msg, "DFlash YaRN table allocation failed");
        return false;
      }
      if (hipMemcpy(dflash_->d_yarn_inv, yarn.inv_freq.data(),
                    yarn.inv_freq.size() * sizeof(float),
                    hipMemcpyHostToDevice) != hipSuccess) {
        AssignError(error_msg, "DFlash YaRN table upload failed");
        return false;
      }
      executor->SetYarnScaling(dflash_->d_yarn_inv, yarn.mscale);
    }
  }
  dflash_->executor = std::move(executor);
  draft_length_.SetSlotScale(kDflashSlotScale);
  return true;
}

bool Session::DflashReady() const noexcept {
  return dflash_ && dflash_->executor &&
         dflash_->executor->GetInjectedContextLength() ==
             static_cast<std::uint32_t>(tokens_.size());
}

bool Session::DflashPrime(std::string* error_msg) {
  if (!dflash_ || !dflash_->executor) {
    return true;
  }
  const auto rows = session_->dflash_capture_rows();
  const auto position = session_->dflash_capture_position();
  const float* features = model_->executor_->dflash_capture();
  if (rows == 0 || features == nullptr) {
    return true;
  }
  if (!dflash_->executor->InjectTargetContextDevice(features, position, rows)) {
    AssignError(error_msg, "DFlash target context injection failed");
    return false;
  }
  return true;
}

bool Session::DflashCommit(std::uint32_t position, std::uint32_t rows,
                           std::string* error_msg) {
  if (!dflash_ || !dflash_->executor || rows == 0) {
    return true;
  }
  if (session_->dflash_capture_rows() < rows ||
      session_->dflash_capture_position() != position) {
    return true;
  }
  const float* features = model_->executor_->dflash_capture();
  if (features == nullptr) {
    return true;
  }
  if (!dflash_->executor->InjectTargetContextDevice(features, position, rows)) {
    AssignError(error_msg, "DFlash committed row injection failed");
    return false;
  }
  return true;
}

Session::Session(std::shared_ptr<Model> model,
                 std::unique_ptr<rocm::Session> session)
    : model_(std::move(model)),
      session_(std::move(session)),
      draft_length_(model_->options_.max_draft_tokens,
                    model_->DecodeConcurrency()) {
  logits_.resize(model_->VocabSize());
}

Session::~Session() = default;

void Session::ResetDraftPolicy() {
  if (continuation_hooks_)
    continuation_hooks_->BeforeExecution();
  draft_length_.Reset();
  // A fully reused prompt can start decoding without SyncImpl. It still
  // starts a new request: do not inherit a copy width or widen its first
  // step.
  copy_rows_ = 0;
  copy_streak_ = 0;
}

std::uint32_t Session::Position() const noexcept {
  return session_->position();
}
std::uint32_t Session::ContextSize() const noexcept {
  return session_->max_context();
}

void Session::Reset() {
  ResetImpl(false);
}

void Session::ResetImpl(bool reuse_mtp) {
  if (continuation_hooks_)
    continuation_hooks_->BeforeReset();
  valid_ = false;
  session_->Reset(reuse_mtp);
  tokens_.clear();
  lookup_ = LookupIndex{};
  suffix_cooldown_until_ = 0;
  suffix_hint_ = -1;
  copy_rows_ = 0;
  copy_streak_ = 0;
  hidden_base_ = 0;
  draft_length_.Reset();
  if (dflash_ && dflash_->executor) {
    dflash_->executor->Reset();
  }
  model_->executor_->MtpRewind(*session_, 0);
  if (continuation_hooks_)
    continuation_hooks_->AfterReset();
  valid_ = true;
}

void Session::SetCancellationCheck(std::function<bool()> check) {
  session_->SetCancellationCheck(std::move(check));
}

void Session::ConfigureVision(
    std::shared_ptr<const qwen::vision::Prompt> prompt) {
  if (continuation_hooks_)
    continuation_hooks_->BeforeExecution();
  const auto identity = prompt ? prompt->IdentityForPrefix(tokens_.size())
                               : std::span<const std::uint8_t>{};
  if (!tokens_.empty() &&
      !std::ranges::equal(identity, ImageIdentity(tokens_.size())))
    Reset();
  const bool was_valid = valid_;
  valid_ = false;
  session_->ConfigureVision(prompt, model_->vision_,
                            model_->executor_->stream());
  image_prompt_ = std::move(prompt);
  valid_ = was_valid;
}

void Session::SetMtpHead(bool code) {
  if (!tokens_.empty() || !model_->HasCodeMtp())
    return;
  if (session_->SetMtpSlot(code ? 1 : 0))
    draft_length_.Reset();
}

std::span<const std::uint8_t> Session::ImageIdentity(
    std::size_t token_count) const {
  return image_prompt_ ? image_prompt_->IdentityForPrefix(token_count)
                       : std::span<const std::uint8_t>{};
}

std::uint32_t Session::KeptHiddenRows() const noexcept {
  return MtpEnabled() && MtpLoaded()
             ? static_cast<std::uint32_t>(tokens_.size() - hidden_base_)
             : 0;
}

std::uint64_t Session::SnapshotBytes() const {
  if (!valid_)
    return 0;
  return SessionSnapshotHostBytes(static_cast<std::uint32_t>(tokens_.size()),
                                  model_->VocabSize(),
                                  ImageIdentity(tokens_.size()).size()) +
         model_->executor_->SnapshotBytes(*session_, KeptHiddenRows());
}

std::uint64_t Session::PrefillCheckpointBytes(std::uint32_t position) const {
  if (!session_->VisionLayout().images.empty())
    return 0;
  return SessionSnapshotHostBytes(position, model_->VocabSize(), 0) +
         model_->executor_->PrefillCheckpointBytes(*session_, position);
}

std::unique_ptr<SessionSnapshot> Session::SaveSnapshot(
    std::string* error_msg, SnapshotMode mode) const {
  if (!valid_ || tokens_.empty() || tokens_.size() != session_->position() ||
      tokens_.size() > std::numeric_limits<std::uint32_t>::max()) {
    AssignError(error_msg, "snapshot needs a synced, non-empty context");
    return nullptr;
  }
  if (!session_->CheckCancellation(error_msg))
    return nullptr;
  return SaveSnapshotImpl(*session_, tokens_, logits_, KeptHiddenRows(),
                          error_msg, mode);
}

std::unique_ptr<SessionSnapshot> Session::SaveSnapshotImpl(
    const rocm::Session& state, std::span<const std::int32_t> tokens,
    std::span<const float> logits, std::uint32_t hidden_rows,
    std::string* error_msg, SnapshotMode mode) const {
  const auto token_count = static_cast<std::uint32_t>(tokens.size());
  const auto identity = ImageIdentity(token_count);
  const std::uint64_t executor_bytes =
      model_->executor_->SnapshotBytes(state, hidden_rows);
  const std::uint64_t host_bytes = SessionSnapshotHostBytes(
      token_count, model_->VocabSize(), identity.size());
  std::unique_ptr<SessionSnapshot> snapshot(
      new SessionSnapshot(host_bytes + executor_bytes));
  std::uint8_t* out = snapshot->data_.get();
  const SessionSnapshotHeader header{
      .magic = kSessionSnapshotMagic,
      .version = kSnapshotPayloadVersion,
      .vocab_size = model_->VocabSize(),
      .token_count = token_count,
      .hidden_rows = hidden_rows,
      .executor_bytes = executor_bytes,
      .draft_policy = draft_length_.State(),
      .image_identity_bytes = static_cast<std::uint32_t>(identity.size()),
      .policy_concurrency = model_->DecodeConcurrency(),
  };
  std::memcpy(out, &header, sizeof(header));
  out += sizeof(header);
  if (!identity.empty())
    std::memcpy(out, identity.data(), identity.size());
  out += identity.size();
  std::memcpy(out, tokens.data(), tokens.size_bytes());
  out += tokens.size_bytes();
  std::memcpy(out, logits.data(), logits.size_bytes());
  out += logits.size_bytes();
  if (!model_->executor_->SaveSnapshot(
          state, hidden_rows,
          std::span<std::uint8_t>(out,
                                  static_cast<std::size_t>(executor_bytes)),
          error_msg,
          mode == SnapshotMode::kBorrowed ? &snapshot->deferred_ : nullptr,
          snapshot->data_)) {
    return nullptr;
  }
  return snapshot;
}

bool Session::RestoreSnapshot(const SessionSnapshot& snapshot,
                              std::string* error_msg) {
  if (continuation_hooks_)
    continuation_hooks_->BeforeRestore();
  return RestoreSnapshotImpl({snapshot.data_.get(), snapshot.size_},
                             snapshot.deferred_.get(), error_msg);
}

bool Session::OwnsSnapshot(const SessionSnapshot& snapshot) const noexcept {
  return snapshot.deferred_ && session_->OwnsSnapshot(*snapshot.deferred_);
}

std::uint64_t SessionSnapshot::DeviceBytes() const {
  return deferred_ ? deferred_->DeviceBytes() : 0;
}

bool Session::RestoreSnapshot(std::span<const std::uint8_t> payload,
                              std::string* error_msg) {
  if (continuation_hooks_)
    continuation_hooks_->BeforeRestore();
  return RestoreSnapshotImpl(payload, nullptr, error_msg);
}

bool Session::ImportLoomImage(std::span<const std::uint8_t> image,
                              std::span<const std::int32_t> tokens,
                              std::string* error_msg, bool* has_logits) {
  if (has_logits)
    *has_logits = false;
  const auto token_count = static_cast<std::uint32_t>(tokens.size());
  const auto prefix = static_cast<std::size_t>(
      SessionSnapshotHostBytes(token_count, model_->VocabSize(), 0));
  std::uint64_t gpu_bytes = 0;
  const bool gpu_import = true;
  if (gpu_import) {
    if (!model_->executor_->PrepareLoomGpuImport(*session_, image, tokens,
                                                 &loom_payload_, prefix,
                                                 &gpu_bytes, error_msg))
      return false;
  } else if (!model_->executor_->BuildLoomPayload(
                 *session_, image, tokens, &loom_payload_, prefix, error_msg))
    return false;
  const SessionSnapshotHeader header{
      .magic = kSessionSnapshotMagic,
      .version = kSnapshotPayloadVersion,
      .vocab_size = model_->VocabSize(),
      .token_count = token_count,
      .hidden_rows = 0,
      .executor_bytes = gpu_import ? gpu_bytes : loom_payload_.size() - prefix,
      .draft_policy = draft_length_.State(),
      .image_identity_bytes = 0,
      .policy_concurrency = model_->DecodeConcurrency(),
  };
  std::uint8_t* out = loom_payload_.data();
  std::memcpy(out, &header, sizeof(header));
  out += sizeof(header);
  std::memcpy(out, tokens.data(), tokens.size_bytes());
  out += tokens.size_bytes();
  constexpr std::size_t kLoomResidualRowBytes = 16384;
  if (rocm::Executor::LoomImageHasRow(image.size(), tokens.size())) {
    std::vector<float> logits(model_->VocabSize());
    if (!model_->executor_->LoomHeadLogits(image.last(kLoomResidualRowBytes),
                                           logits.data(), error_msg))
      return false;
    std::memcpy(out, logits.data(), logits.size() * sizeof(float));
    if (has_logits)
      *has_logits = true;
  }
  loom_import_committed_ = true;
  if (gpu_import)
    return RestoreSnapshotImpl(
        std::span<const std::uint8_t>(loom_payload_.data(), prefix + gpu_bytes),
        nullptr, error_msg);
  return RestoreSnapshotImpl(loom_payload_, nullptr, error_msg);
}

bool Session::RestoreSnapshotImpl(std::span<const std::uint8_t> payload,
                                  const rocm::SnapshotState* deferred,
                                  std::string* error_msg) {
  SessionSnapshotHeader header{};
  if (payload.size() < sizeof(header)) {
    AssignError(error_msg, "session snapshot is truncated");
    return false;
  }
  std::memcpy(&header, payload.data(), sizeof(header));
  if (header.magic != kSessionSnapshotMagic ||
      header.version != kSnapshotPayloadVersion) {
    AssignError(error_msg, "session snapshot format is not supported");
    return false;
  }
  if (header.vocab_size != model_->VocabSize() || header.token_count == 0 ||
      header.policy_concurrency != model_->DecodeConcurrency() ||
      header.token_count > ContextSize() ||
      (header.image_identity_bytes != 0 && header.image_identity_bytes != 32) ||
      payload.size() != SessionSnapshotHostBytes(header.token_count,
                                                 header.vocab_size,
                                                 header.image_identity_bytes) +
                            header.executor_bytes) {
    AssignError(error_msg, "session snapshot does not fit this session");
    return false;
  }
  auto restored_policy = draft_length_;
  if (!restored_policy.Restore(header.draft_policy)) {
    AssignError(error_msg, "session snapshot draft policy is invalid");
    return false;
  }
  const std::uint8_t* in = payload.data() + sizeof(header);
  std::vector<std::uint8_t> image_identity(in,
                                           in + header.image_identity_bytes);
  if (!image_identity.empty() &&
      !std::ranges::equal(image_identity, ImageIdentity(header.token_count))) {
    AssignError(error_msg,
                "image snapshot requires its matching prompt attachment");
    return false;
  }
  in += header.image_identity_bytes;
  std::vector<std::int32_t> tokens(header.token_count);
  std::memcpy(tokens.data(), in, tokens.size() * sizeof(std::int32_t));
  in += tokens.size() * sizeof(std::int32_t);
  std::vector<float> logits(header.vocab_size);
  std::memcpy(logits.data(), in, logits.size() * sizeof(float));
  in += logits.size() * sizeof(float);

  if (image_identity.empty())
    ConfigureVision(nullptr);
  valid_ = false;
  rocm::Executor::SnapshotInfo info;
  const auto remaining = ContextSize() - header.token_count;
  const auto next_drafts =
      MtpEnabled() ? restored_policy.Choose(remaining ? remaining - 1 : 0,
                                            header.token_count)
                   : 0;
  if (!model_->executor_->RestoreSnapshot(
          *session_,
          std::span<const std::uint8_t>(
              in, static_cast<std::size_t>(header.executor_bytes)),
          &info, error_msg, next_drafts, deferred)) {
    Reset();
    return false;
  }
  if (info.position != header.token_count ||
      info.hidden_rows != header.hidden_rows) {
    Reset();
    AssignError(error_msg, "session snapshot positions are inconsistent");
    return false;
  }
  tokens_ = std::move(tokens);
  lookup_ = LookupIndex{};
  logits_ = std::move(logits);
  hidden_base_ = info.position - info.hidden_rows;
  draft_token_ = 0;
  draft_length_ = restored_policy;
  stats_ = {};
  if (dflash_ && dflash_->executor) {
    // The checkpoint does not carry drafter context; drafting resumes only
    // after a trunk forward primes the restored frontier again.
    dflash_->executor->Reset();
  }
  valid_ = true;
  return true;
}

SessionSnapshot::SessionSnapshot(std::uint64_t size)
    : data_(new std::uint8_t[size]), size_(size) {
  // Leave append-only sections untouched: a warm checkpoint borrows those
  // rows from the live session, so faulting their pages here is wasted work.
}

SessionSnapshot::~SessionSnapshot() = default;

std::span<const std::uint8_t> SessionSnapshot::bytes() const {
  if (deferred_)
    deferred_->Materialize();
  return {data_.get(), size_};
}

bool SessionSnapshot::CopyTo(
    std::span<std::uint8_t> destination) const noexcept {
  if (destination.size() != size_)
    return false;
  try {
    const auto payload = bytes();
    std::memcpy(destination.data(), payload.data(), payload.size());
    return true;
  } catch (...) {
    return false;
  }
}

bool Session::DraftReplay(std::int32_t next_token,
                          std::vector<std::int32_t>* replay,
                          std::int32_t* hidden_row,
                          std::string* error_msg) const {
  // The draft block trails the trunk: MTP position i consumes token i+1 and
  // the trunk's hidden of position i, so positions up to the current one are
  // replayed once their successor token is known. The session keeps hidden
  // rows of positions [hidden_base_, tokens_.size()).
  rocm::Executor& exec = *model_->executor_;
  const auto size = static_cast<std::uint32_t>(tokens_.size());
  const std::uint32_t mp = exec.MtpPosition(*session_);
  if (mp >= size) {
    return true;
  }
  if (mp < hidden_base_) {
    AssignError(error_msg,
                "draft block fell behind the kept hidden rows (mtp " +
                    std::to_string(mp) + ", base " +
                    std::to_string(hidden_base_) + ", size " +
                    std::to_string(size) + ")");
    return false;
  }
  replay->assign(tokens_.begin() + mp + 1, tokens_.end());
  replay->push_back(next_token);
  *hidden_row = static_cast<std::int32_t>(mp - hidden_base_);
  return true;
}

[[nodiscard]] bool Session::WantFullVocab() const {
  constexpr int kFullVocabWindow = 64;
  constexpr int kFullVocabMinHigh = 3;
  constexpr std::int32_t kHighIdBase = 131072;
  constexpr std::int32_t kSpecialIdBase = 248044;

  const int count = static_cast<int>(tokens_.size());
  const int start = count > kFullVocabWindow ? count - kFullVocabWindow : 0;
  int high_count = 0;
  for (int i = start; i < count; ++i) {
    const std::int32_t id = tokens_[i];
    if (id >= kHighIdBase && id < kSpecialIdBase) {
      ++high_count;
      if (high_count >= kFullVocabMinHigh)
        return true;
    }
  }
  return false;
}

bool Session::DraftCatchUp(std::int32_t next_token, bool propose,
                           std::string* error_msg,
                           MtpCandidateLogits* candidates, bool with_token) {
  std::vector<std::int32_t> replay;
  std::int32_t hidden_row = 0;
  if (!DraftReplay(next_token, &replay, &hidden_row, error_msg))
    return false;
  if (replay.empty())
    return true;
  auto& exec = *model_->executor_;
  if (!exec.MtpForward(
          *session_, replay, hidden_row,
          {.token = propose && (candidates == nullptr || with_token)
                        ? &draft_token_
                        : nullptr,
           .candidates = candidates,
           .full_vocab = WantFullVocab(),
           .greedy = candidates == nullptr},
          error_msg)) {
    return false;
  }
  return true;
}

bool Session::DraftCatchUpBatch(std::span<const AdvanceRequest> requests,
                                std::string* error_msg) {
  if (requests.empty())
    return true;
  auto& exec = *requests.front().session->model_->executor_;
  std::vector<std::vector<std::int32_t>> replays(requests.size());
  std::vector<rocm::Executor::MtpBatchItem> items;
  for (std::size_t i = 0; i < requests.size(); ++i) {
    auto& session = *requests[i].session;
    if (!session.MtpEnabled() || !session.MtpLoaded())
      continue;
    std::int32_t hidden_row = 0;
    if (!session.DraftReplay(requests[i].token, &replays[i], &hidden_row,
                             error_msg))
      return false;
    if (replays[i].empty())
      continue;
    items.push_back({session.session_.get(), replays[i], hidden_row});
  }
  return items.empty() ||
         RunBySlot(std::span<const rocm::Executor::MtpBatchItem>(items),
                   [&](auto group) {
                     return exec.MtpForwardBatch(group, error_msg);
                   });
}

bool Session::Feed(std::span<const std::int32_t> tokens, std::string* error_msg,
                   bool prefill, std::uint32_t boundary,
                   std::unique_ptr<SessionSnapshot>* checkpoint,
                   double* capture_ms, std::span<const std::int32_t> after,
                   bool materialize) {
  rocm::Executor& exec = *model_->executor_;
  for (std::size_t off = 0; off < tokens.size();) {
    const auto remaining = tokens.size() - off;
    const auto capacity = remaining <= exec.max_batch()
                              ? exec.max_batch()
                              : model_->PrefillCapacity();
    std::size_t n = std::min<std::size_t>(capacity, remaining);
    // The two-bank path wants equal banks (a multiple of 8192 tokens; 8192 +
    // 4096 is slower than one bank). Feed that multiple now and the remainder
    // as its own chunk, unless a checkpoint boundary sits in this chunk.
    if (prefill && n > 8192 && n % 8192 != 0) {
      const std::size_t rounded = n / 8192 * 8192;
      const bool boundary_inside = checkpoint && boundary > tokens_.size() &&
                                   boundary <= tokens_.size() + n;
      if (!boundary_inside &&
          exec.CanForwardPair(*session_, rounded, 1, nullptr, nullptr)) {
        n = rounded;
      }
    }
    const auto chunk = tokens.subspan(off, n);
    if (MtpEnabled() && MtpLoaded() && !tokens_.empty() &&
        !DraftCatchUp(chunk[0], false, error_msg)) {
      return false;
    }
    const auto mode = prefill ? rocm::Executor::ForwardMode::kPrefill
                              : rocm::Executor::ForwardMode::kDecode;
    std::unique_ptr<rocm::PrefillCheckpoint> capture;
    if (checkpoint && boundary > tokens_.size() &&
        boundary <= tokens_.size() + n) {
      capture = exec.MakePrefillCheckpoint(
          *session_, chunk,
          static_cast<std::uint32_t>(boundary - tokens_.size()), error_msg);
      if (!capture)
        return false;
    }
    // The chunk this loop, or the following Sync, takes next.
    const auto rest = off + n < tokens.size() ? tokens.subspan(off + n) : after;
    const auto next = rest.first(std::min<std::size_t>(
        rest.size() <= exec.max_batch() ? exec.max_batch()
                                        : model_->PrefillCapacity(),
        rest.size()));
    bool used_pair = false;
    if (prefill && capture == nullptr) {
      std::uint32_t nA = 0;
      std::uint32_t nB = 0;
      if (exec.CanForwardPair(*session_, n, 1, &nA, &nB)) {
        if (!exec.ForwardPair(*session_, chunk, 1, logits_.data(), error_msg))
          return false;
        used_pair = true;
      }
    }
    if (!used_pair) {
      if (!exec.Forward(*session_, chunk, 1, logits_.data(), mode, error_msg,
                        capture.get(), next)) {
        return false;
      }
    }
    const auto kept = capture && capture->tokens < n ? n - capture->tokens : n;
    hidden_base_ = static_cast<std::uint32_t>(
        tokens_.size() + n -
        std::min<std::size_t>(kept, exec.max_speculative()));
    tokens_.insert(tokens_.end(), chunk.begin(), chunk.end());
    if (capture) {
      const auto started = std::chrono::steady_clock::now();
      *checkpoint = SaveSnapshotImpl(
          *capture->state,
          std::span<const std::int32_t>(tokens_).first(boundary),
          capture->logits, capture->hidden_rows, error_msg,
          materialize ? SnapshotMode::kMaterialized : SnapshotMode::kBorrowed);
      if (capture_ms)
        *capture_ms += std::chrono::duration<double, std::milli>(
                           std::chrono::steady_clock::now() - started)
                           .count();
      if (!*checkpoint)
        return false;
    }
    off += n;
  }
  // Only the final attention window of the prompt reaches the drafter; the
  // capture buffer holds it after the last forward. A following chunk will
  // overwrite it, so only the last chunk primes.
  if (!(prefill && !after.empty()) && !DflashPrime(error_msg)) {
    return false;
  }
  return true;
}

namespace {

constexpr const char* kLoomPresetDraft = "vision-mtp-512k-d7-pf8k";
constexpr const char* kLoomPresetPlain = "vision-mtp-512k-pf8k";
constexpr const char* kLoomContext = "524288";
constexpr std::size_t kLoomContextTokens = 524288;
constexpr double kLoomStartSeconds = 180.0;
constexpr double kLoomPrefillBaseSeconds = 60.0;
constexpr double kLoomPrefillFloorTokensPerSecond = 1000.0;
constexpr int kLoomExitWaitMs = 5000;
constexpr std::size_t kLoomContinueTail = 4096;
constexpr std::size_t kLoomHotImageBytes = 512ull << 20;

/// Optional Loom prefill sidecar (GUFO_LOOM_SIDECAR=<helper>): a separate
/// process owns Loom's device context and exports prompt state through a
/// persistent shared-memory image.
class LoomSidecar {
public:
  static LoomSidecar& Get() {
    static LoomSidecar instance;
    return instance;
  }
  [[nodiscard]] bool Enabled() const {
    return enabled_ && routing_.load(std::memory_order_relaxed);
  }
  [[nodiscard]] bool Configured() const { return enabled_; }
  void SetDraft(bool draft) { draft_ = draft; }
  [[nodiscard]] std::size_t WholePromptTokens() const {
    return Enabled() && usable_.load(std::memory_order_relaxed)
               ? kLoomContextTokens
               : 0;
  }
  void SetRouting(bool enabled) {
    routing_.store(enabled, std::memory_order_relaxed);
  }
  void ReleaseImage() {
    std::scoped_lock lock(mutex_);
    if (image_fd_ < 0 || capacity_ <= kLoomHotImageBytes)
      return;
    fallocate(image_fd_, FALLOC_FL_PUNCH_HOLE | FALLOC_FL_KEEP_SIZE,
              static_cast<off_t>(kLoomHotImageBytes),
              static_cast<off_t>(capacity_ - kLoomHotImageBytes));
  }
  [[nodiscard]] std::size_t ResidentPrefix(
      std::span<const std::int32_t> tokens) const {
    std::scoped_lock lock(resident_mutex_);
    if (resident_.empty() || resident_.size() > tokens.size() ||
        !std::equal(resident_.begin(), resident_.end(), tokens.begin()))
      return 0;
    return resident_.size();
  }
  [[nodiscard]] std::span<const std::uint8_t> Prefill(
      std::span<const std::int32_t> tokens) {
    return Run("PREFILL", tokens, 0);
  }
  [[nodiscard]] std::span<const std::uint8_t> Extend(
      std::span<const std::int32_t> tokens) {
    return Run("EXTEND", tokens, ResidentPrefix(tokens));
  }

private:
  void SetResident(std::span<const std::int32_t> tokens) {
    std::scoped_lock lock(resident_mutex_);
    resident_.assign(tokens.begin(), tokens.end());
  }
  void ClearResident() {
    std::scoped_lock lock(resident_mutex_);
    resident_.clear();
  }

  [[nodiscard]] std::span<const std::uint8_t> Run(
      const char* command, std::span<const std::int32_t> tokens,
      std::size_t skip) {
    std::scoped_lock lock(mutex_);
    const bool extend = skip != 0;
    if (!Start() || !usable_.load(std::memory_order_relaxed)) {
      ClearResident();
      return {};
    }
    if (extend && ResidentPrefix(tokens) != skip)
      return {};
    const auto sent = tokens.subspan(skip);
    const std::string tokens_path = shm_dir_ + "gufo_loom_tokens";
    {
      std::ofstream out(tokens_path, std::ios::binary | std::ios::trunc);
      out.write(reinterpret_cast<const char*>(sent.data()),
                static_cast<std::streamsize>(sent.size_bytes()));
    }
    std::fprintf(to_child_, "%s %s %zu %s\n", command, tokens_path.c_str(),
                 sent.size(), image_path_.c_str());
    std::fflush(to_child_);
    char line[512];
    int rc = 1;
    std::size_t bytes = 0;
    const double timeout =
        kLoomPrefillBaseSeconds +
        static_cast<double>(sent.size()) / kLoomPrefillFloorTokensPerSecond;
    if (!ReadLine(line, sizeof line, timeout)) {
      Abort("prefill did not answer");
      return {};
    }
    if (std::sscanf(line, "OK %d %*f %*f %zu", &rc, &bytes) != 2 || rc != 0 ||
        bytes > capacity_) {
      ClearResident();
      return {};
    }
    SetResident(tokens);
    if (bytes > kLoomHotImageBytes)
      madvise(static_cast<std::uint8_t*>(map_) + kLoomHotImageBytes,
              bytes - kLoomHotImageBytes, MADV_POPULATE_READ);
    return {static_cast<const std::uint8_t*>(map_), bytes};
  }

public:

  struct ExportedRoot {
    int fd{-1};
    unsigned long long offset{0};
    unsigned long long total{0};
    std::unordered_map<std::string, rocm::ExternalWeightRange> ranges;
  };

  bool ExportRoot(int index, ExportedRoot& out) {
    std::fprintf(to_child_, "EXPORT %d\n", index);
    std::fflush(to_child_);
    char line[1024];
    int rc = 1;
    unsigned long long length = 0;
    if (!std::fgets(line, sizeof line, from_child_) ||
        std::sscanf(line, "EXPORT %d %llu %llu %llu", &rc, &out.offset, &length,
                    &out.total) != 4 ||
        rc != 0) {
      return false;
    }
    char byte = 0;
    iovec io{&byte, 1};
    char control[CMSG_SPACE(sizeof(int))] = {};
    msghdr message{};
    message.msg_iov = &io;
    message.msg_iovlen = 1;
    message.msg_control = control;
    message.msg_controllen = sizeof control;
    if (recvmsg(share_socket_, &message, 0) >= 0) {
      if (const cmsghdr* header = CMSG_FIRSTHDR(&message))
        std::memcpy(&out.fd, CMSG_DATA(header), sizeof out.fd);
    }
    while (std::fgets(line, sizeof line, from_child_)) {
      if (!std::strncmp(line, "ENDMAP", 6))
        break;
      unsigned long long tensor_offset = 0, tensor_length = 0;
      char name[512];
      if (std::sscanf(line, "T %llu %llu %511s", &tensor_offset, &tensor_length,
                      name) == 3)
        out.ranges[name] = {out.offset + tensor_offset, tensor_length};
    }
    return out.fd >= 0;
  }

  void ShareWeights() {
    std::scoped_lock lock(mutex_);
    if (!started_ || share_socket_ < 0)
      return;
    constexpr int kFirstRoot = 0;
    constexpr int kEmbeddingRoot = 4;
    ExportedRoot main_root;
    if (!ExportRoot(kFirstRoot, main_root)) {
      std::fprintf(stderr, "[loom-share] export failed\n");
      return;
    }
    std::string error;
    if (!rocm::SetExternalWeights(main_root.fd, main_root.total,
                                  std::move(main_root.ranges), &error)) {
      std::fprintf(stderr, "[loom-share] import failed: %s\n", error.c_str());
      return;
    }
    ExportedRoot embedding_root;
    if (ExportRoot(kEmbeddingRoot, embedding_root) &&
        !rocm::SetExternalSecondRoot(embedding_root.fd, embedding_root.total,
                                     &error)) {
      std::fprintf(stderr, "[loom-share] second root import failed: %s\n",
                   error.c_str());
    }
  }

  void Warm() {
    constexpr std::size_t kWarmTokens = 8192;
    constexpr std::int32_t kWarmBase = 1000;
    constexpr std::int32_t kWarmSpan = 1000;
    std::vector<std::int32_t> tokens(kWarmTokens);
    for (std::size_t i = 0; i < tokens.size(); ++i)
      tokens[i] = kWarmBase + static_cast<std::int32_t>(i % kWarmSpan);
    (void)Prefill(tokens);
  }

private:
  bool ReadLine(char* line, std::size_t size, double timeout_seconds) {
    if (from_child_ == nullptr)
      return false;
    pollfd waiting{fileno(from_child_), POLLIN, 0};
    const int ready =
        poll(&waiting, 1, static_cast<int>(timeout_seconds * 1000));
    if (ready <= 0)
      return false;
    return std::fgets(line, static_cast<int>(size), from_child_) != nullptr;
  }

  void Abort(const char* reason) {
    std::fprintf(stderr,
                 "[loom] %s; stopping the helper and using the engine\n",
                 reason);
    usable_.store(false, std::memory_order_relaxed);
    enabled_.store(false, std::memory_order_relaxed);
    ClearResident();
    if (child_ > 0) {
      kill(child_, SIGTERM);
      bool exited = false;
      for (int waited = 0; waited < kLoomExitWaitMs && !exited; waited += 50) {
        exited = waitpid(child_, nullptr, WNOHANG) == child_;
        if (!exited)
          usleep(50 * 1000);
      }
      if (!exited) {
        kill(child_, SIGKILL);
        waitpid(child_, nullptr, 0);
      }
      child_ = -1;
    }
    if (to_child_ != nullptr)
      std::fclose(to_child_);
    if (from_child_ != nullptr)
      std::fclose(from_child_);
    to_child_ = nullptr;
    from_child_ = nullptr;
    if (share_socket_ >= 0)
      close(share_socket_);
    share_socket_ = -1;
    if (image_fd_ >= 0)
      close(image_fd_);
    image_fd_ = -1;
  }

  LoomSidecar() {
    const char* helper = std::getenv("GUFO_LOOM_SIDECAR");
    enabled_ = helper != nullptr && *helper != 0;
    if (enabled_)
      helper_ = helper;
    if (const char* v = std::getenv("GUFO_LOOM_LIB"))
      lib_ = v;
    if (const char* v = std::getenv("GUFO_LOOM_PACKAGE"))
      package_ = v;
    if (const char* v = std::getenv("GUFO_LOOM_SHM_DIR"))
      shm_dir_ = v;
    image_path_ = shm_dir_ + "gufo_loom_image";
  }
  bool Start() {
    if (started_)
      return map_ != nullptr;
    started_ = true;
    int to_child[2];
    int from_child[2];
    if (pipe(to_child) != 0 || pipe(from_child) != 0)
      return false;
    const bool share = LoomShareEnabled();
    int share_pair[2] = {-1, -1};
    if (share && socketpair(AF_UNIX, SOCK_STREAM, 0, share_pair) != 0)
      return false;
    const pid_t pid = fork();
    if (pid < 0)
      return false;
    child_ = pid;
    if (pid == 0) {
      dup2(to_child[0], 0);
      dup2(from_child[1], 1);
      if (share) {
        dup2(share_pair[1], 3);
        setenv("LOOM_EXPORT_WEIGHTS", "1", 1);
      }
      constexpr int kMaxInheritedFd = 4096;
      for (int fd = share ? 4 : 3; fd < kMaxInheritedFd; ++fd)
        close(fd);
      setenv("LOOM_SHM", image_path_.c_str(), 1);
      setenv("LOOM_RESROW", "1", 1);
      setenv("LOOM_PRESET", draft_ ? kLoomPresetDraft : kLoomPresetPlain, 0);
      setenv("LOOM_CTX", kLoomContext, 0);
      execl(helper_.c_str(), helper_.c_str(), lib_.c_str(), package_.c_str(),
            "serve", static_cast<char*>(nullptr));
      _exit(127);
    }
    close(to_child[0]);
    close(from_child[1]);
    if (share) {
      close(share_pair[1]);
      share_socket_ = share_pair[0];
    }
    to_child_ = fdopen(to_child[1], "w");
    from_child_ = fdopen(from_child[0], "r");
    char line[512];
    if (!to_child_ || !from_child_ ||
        !ReadLine(line, sizeof line, kLoomStartSeconds) ||
        std::sscanf(line, "READY %zu", &capacity_) != 1) {
      Abort("helper did not start");
      return false;
    }
    image_fd_ = open(image_path_.c_str(), O_RDWR);
    if (image_fd_ < 0) {
      Abort("image is missing");
      return false;
    }
    map_ = mmap(nullptr, capacity_, PROT_READ, MAP_SHARED, image_fd_, 0);
    if (map_ == MAP_FAILED)
      map_ = nullptr;
    else
      madvise(map_, std::min(capacity_, kLoomHotImageBytes),
              MADV_POPULATE_READ);
    usable_.store(map_ != nullptr, std::memory_order_relaxed);
    return map_ != nullptr;
  }
  std::mutex mutex_;
  mutable std::mutex resident_mutex_;
  std::vector<std::int32_t> resident_;
  std::atomic<bool> enabled_{false};
  std::atomic<bool> usable_{false};
  bool draft_{true};
  std::atomic<bool> routing_{true};
  bool started_{false};
  std::string helper_, lib_, package_;
  std::string shm_dir_{"/dev/shm/"};
  std::string image_path_;
  pid_t child_{-1};
  int image_fd_{-1};
  FILE* to_child_{nullptr};
  FILE* from_child_{nullptr};
  void* map_{nullptr};
  int share_socket_{-1};
  std::size_t capacity_{0};
};

}  // namespace

void SetLoomDraft(bool draft) {
  LoomSidecar::Get().SetDraft(draft);
  rocm::Executor::SetLoomDraftLayout(draft);
}

void WarmLoomSidecar() {
  if (LoomSidecar::Get().Configured())
    LoomSidecar::Get().Warm();
}

void ShareLoomWeights() {
  if (LoomSidecar::Get().Configured())
    LoomSidecar::Get().ShareWeights();
}

bool Session::LoomConfigured() {
  return LoomSidecar::Get().Configured();
}

std::size_t Session::LoomWholePromptTokens() {
  return LoomSidecar::Get().WholePromptTokens();
}

void Session::ReleaseLoomImage() {
  LoomSidecar::Get().ReleaseImage();
}

bool Session::LoomContinues(std::span<const std::int32_t> prompt) const {
  constexpr std::size_t kLoomDraftTail = 64;
  if (!LoomSidecar::Get().Enabled() || tokens_.empty() ||
      prompt.size() < tokens_.size() + kLoomContinueTail ||
      prompt.size() > LoomSidecar::Get().WholePromptTokens() ||
      !std::equal(tokens_.begin(), tokens_.end(), prompt.begin()))
    return false;
  const bool loom_whole = !MtpEnabled() && !(dflash_ && dflash_->executor);
  const std::size_t prefix =
      loom_whole ? prompt.size() : prompt.size() - (MtpEnabled() ? kLoomDraftTail : 1);
  const std::size_t resident =
      LoomSidecar::Get().ResidentPrefix(prompt.first(prefix));
  return resident != 0 && prefix >= resident + kLoomContinueTail;
}

void Session::SetLoomRouting(bool enabled) {
  LoomSidecar::Get().SetRouting(enabled);
}

bool Session::Sync(std::span<const std::int32_t> prompt, std::string* error_msg,
                   std::span<const std::int32_t> next) {
  if (continuation_hooks_)
    continuation_hooks_->BeforeExecution();
  return SyncImpl(prompt, error_msg, 0, nullptr, nullptr, next);
}

bool Session::SyncThrough(std::span<const std::int32_t> prompt,
                          std::uint32_t boundary,
                          std::unique_ptr<SessionSnapshot>* checkpoint,
                          std::string* error_msg, double* capture_ms,
                          bool materialize) {
  if (continuation_hooks_)
    continuation_hooks_->BeforeExecution();
  if (!checkpoint || boundary == 0 || boundary > prompt.size() ||
      prompt.size() - boundary > 8 || boundary <= tokens_.size()) {
    AssignError(error_msg,
                "checkpoint must extend the frontier in the text tail");
    return false;
  }
  checkpoint->reset();
  if (capture_ms)
    *capture_ms = 0;
  return SyncImpl(prompt, error_msg, boundary, checkpoint, capture_ms, {},
                  materialize);
}

bool Session::SyncImpl(std::span<const std::int32_t> prompt,
                       std::string* error_msg, std::uint32_t boundary,
                       std::unique_ptr<SessionSnapshot>* checkpoint,
                       double* capture_ms, std::span<const std::int32_t> next,
                       bool materialize) {
  if (prompt.empty()) {
    AssignError(error_msg, "prompt is empty");
    return false;
  }
  if (prompt.size() > ContextSize()) {
    AssignError(error_msg, "prompt exceeds the session context");
    return false;
  }
  copy_rows_ = 0;
  copy_streak_ = 0;
  if (!valid_)
    Reset();
  // Recurrent state cannot be rewound, so any divergence restarts the
  // session; an extension only feeds the new tail.
  std::size_t common = 0;
  while (common < tokens_.size() && common < prompt.size() &&
         tokens_[common] == prompt[common]) {
    ++common;
  }
  if (common == prompt.size() && common == tokens_.size()) {
    return true;
  }
  if (common != tokens_.size()) {
    Reset();
    common = 0;
  }
  bool loom_tail = false;
  constexpr std::size_t kLoomDraftTail = 64;
  constexpr std::size_t kLoomPlainTail = 1;
  const std::size_t kLoomMinTail =
      MtpEnabled() ? kLoomDraftTail : kLoomPlainTail;
  const bool loom_whole = !MtpEnabled() && !(dflash_ && dflash_->executor);
  const bool loom_continue = common > 0 && LoomContinues(prompt);
  constexpr std::size_t kLoomColdPrompt = 1500;
  if (loom_continue ||
      (common == 0 && tokens_.empty() && prompt.size() >= kLoomColdPrompt &&
       prompt.size() > kLoomMinTail && LoomSidecar::Get().Enabled())) {
    const std::size_t prefix =
        loom_whole ? prompt.size() : prompt.size() - kLoomMinTail;
    const auto loom_start = std::chrono::steady_clock::now();
    auto loom_job = std::async(std::launch::async, [&] {
      return loom_continue ? LoomSidecar::Get().Extend(prompt.first(prefix))
                           : LoomSidecar::Get().Prefill(prompt.first(prefix));
    });
    while (loom_job.wait_for(std::chrono::seconds(0)) !=
           std::future_status::ready) {
      const auto& hook = core::WaitHook();
      if (!hook || !hook())
        loom_job.wait_for(std::chrono::milliseconds(1));
    }
    const auto image = loom_job.get();
    const auto loom_ms = std::chrono::duration<double, std::milli>(
                             std::chrono::steady_clock::now() - loom_start)
                             .count();
    std::string import_error;
    bool whole_logits = false;
    loom_import_committed_ = false;
    const bool imported =
        !image.empty() && ImportLoomImage(image, prompt.first(prefix),
                                          &import_error, &whole_logits);
    if (imported) {
      if (prefix == prompt.size() && !whole_logits) {
        std::fprintf(stderr,
                     "[loom] image carries no final row, using the engine\n");
        Reset();
        common = 0;
        goto loom_done;
      }
      common = prefix;
      loom_tail = true;
      if (whole_logits && prefix == prompt.size()) {
        std::fprintf(stderr,
                     "[loom] prefilled %zu tokens in %.1f ms, imported\n",
                     prefix, loom_ms);
        return true;
      }
      std::fprintf(stderr, "[loom] prefilled %zu tokens in %.1f ms, imported\n",
                   prefix, loom_ms);
    } else {
      std::fprintf(stderr,
                   "[loom] sidecar prefill failed (%s), using the engine\n",
                   import_error.c_str());
      if (!loom_continue || loom_import_committed_) {
        Reset();
        common = 0;
      }
    }
  }
loom_done:
  valid_ = false;
  const bool decode_tail =
      loom_tail &&
      prompt.size() - common <= model_->executor_->max_speculative();
  const bool ok = Feed(prompt.subspan(common), error_msg, !decode_tail,
                       boundary, checkpoint, capture_ms, next, materialize);
  valid_ = ok;
  return ok;
}

bool Session::Evaluate(std::int32_t token, std::string* error_msg) {
  if (continuation_hooks_)
    continuation_hooks_->BeforeExecution();
  if (!valid_) {
    AssignError(error_msg,
                "session needs a successful Sync after a failed operation");
    return false;
  }
  if (tokens_.size() >= ContextSize()) {
    AssignError(error_msg, "session context is full");
    return false;
  }
  valid_ = false;
  const bool ok = Feed(std::span<const std::int32_t>(&token, 1), error_msg);
  valid_ = ok;
  return ok;
}

namespace {

/// Streaming sink for draft-slot calibration pairs, enabled by
/// GUFO_CALIB_LOG=<path>. Pairs are appended as verification retires them, so a
/// long-lived server writes a bounded amount per token and never accumulates
/// them in memory. Offline fitting consumes the file, not the process.
class CalibrationLog {
public:
  static void Append(const char* path, std::uint32_t depth,
                     std::uint32_t context, float confidence,
                     bool accepted) noexcept {
    if (path == nullptr || path[0] == '\0' || confidence < 0.0F) {
      return;
    }
    std::FILE* file = std::fopen(path, "ae");
    if (file == nullptr) {
      return;
    }
    std::fprintf(file, "%u,%u,%.6f,%d\n", depth, context, confidence,
                 accepted ? 1 : 0);
    std::fclose(file);
  }

  [[nodiscard]] static const char* Path() noexcept {
    const char* path = std::getenv("GUFO_CALIB_LOG");
    return path != nullptr ? path : "";
  }
};

}  // namespace

namespace {

// GUFO_MTP_LOG=1: acceptance per chain position, and where the target's token
// sat in the draft head's own ranking when a draft was rejected.
struct MtpRejectLog {
  static constexpr std::size_t kPositions = kMaxMtpDraftTokens + 1;
  static constexpr std::size_t kRanks = 5;  // 1, 2, 3, 4+ in candidates, absent
  bool enabled = [] {
    const char* v = std::getenv("GUFO_MTP_LOG");
    return v != nullptr && v[0] == '1';
  }();
  std::mutex mutex;
  std::array<std::uint64_t, kPositions> proposed{};
  std::array<std::uint64_t, kPositions> accepted{};
  std::array<std::array<std::uint64_t, kRanks>, kPositions> rank{};
  std::uint64_t cycles = 0;
  std::uint64_t sampled_cycles = 0;
  std::atomic<std::uint64_t> anchor_ns{0};
  std::atomic<std::uint64_t> verify_ns{0};
  std::atomic<std::uint64_t> verify_calls{0};
  std::atomic<std::uint64_t> prepare_ns{0};
  std::atomic<std::uint64_t> forward_ns{0};
  std::atomic<std::uint64_t> finish_ns{0};
  std::atomic<std::uint64_t> step_cycles{0};
  std::atomic<std::uint64_t> step_tokens{0};

  void Record(std::size_t position, bool accept, int target_rank,
              bool sampled) {
    const std::lock_guard lock(mutex);
    if (position >= kPositions)
      return;
    ++proposed[position];
    if (accept) {
      ++accepted[position];
    } else {
      ++rank[position][static_cast<std::size_t>(
          std::clamp(target_rank, 0, static_cast<int>(kRanks) - 1))];
    }
    if (position == 1) {
      ++cycles;
      sampled_cycles += sampled ? 1 : 0;
      if (cycles % 200 == 0)
        Print();
    }
  }
  void Print() const {
    const double sc =
        step_cycles.load() > 0 ? static_cast<double>(step_cycles.load()) : 1.0;
    std::fprintf(stderr,
                 "mtp-log step prepare=%.2f forward=%.2f finish=%.2f ms/cycle "
                 "tokens/cycle=%.2f\n",
                 static_cast<double>(prepare_ns.load()) / 1e6 / sc,
                 static_cast<double>(forward_ns.load()) / 1e6 / sc,
                 static_cast<double>(finish_ns.load()) / 1e6 / sc,
                 static_cast<double>(step_tokens.load()) / sc);
    const double c = cycles > 0 ? static_cast<double>(cycles) : 1.0;
    std::fprintf(stderr,
                 "mtp-log cycles=%llu sampled=%llu anchor=%.2fms/cycle "
                 "verify=%.2fms/cycle (%.1f calls/cycle)\n",
                 static_cast<unsigned long long>(cycles),
                 static_cast<unsigned long long>(sampled_cycles),
                 static_cast<double>(anchor_ns.load()) / 1e6 / c,
                 static_cast<double>(verify_ns.load()) / 1e6 / c,
                 static_cast<double>(verify_calls.load()) / c);
    for (std::size_t p = 1; p < kPositions; ++p) {
      if (proposed[p] == 0)
        continue;
      std::fprintf(stderr,
                   "mtp-log pos=%zu reached=%llu accept=%.1f%% reject: "
                   "2nd=%llu 3rd=%llu "
                   "4th=%llu absent=%llu\n",
                   p, static_cast<unsigned long long>(proposed[p]),
                   100.0 * static_cast<double>(accepted[p]) /
                       static_cast<double>(proposed[p]),
                   static_cast<unsigned long long>(rank[p][1]),
                   static_cast<unsigned long long>(rank[p][2]),
                   static_cast<unsigned long long>(rank[p][3]),
                   static_cast<unsigned long long>(rank[p][4]));
    }
  }
};
MtpRejectLog g_mtp_log;

}  // namespace

namespace {

/// Retrieval drafting from the token history (on; GUFO_SUFFIX=0 disables): when
/// the context ends in a phrase of at least GUFO_SUFFIX_MIN tokens that
/// occurred earlier, the tokens that followed it replace the MTP chain for that
/// cycle.
struct SuffixSettings {
  bool enabled{false};
  bool log{false};
  std::uint32_t min_match{16};
  std::uint32_t max_draft{kMaxMtpDraftTokens};
  std::uint32_t cooldown{0};
  std::uint32_t near_len{3};
  std::uint32_t near_window{64};
  std::uint32_t cool_match{48};
};

const SuffixSettings& Suffix() {
  static const SuffixSettings settings = [] {
    SuffixSettings s;
    const auto number = [](const char* name, std::uint32_t fallback,
                           std::uint32_t low, std::uint32_t high) {
      const char* raw = std::getenv(name);
      if (raw == nullptr)
        return fallback;
      return std::clamp<std::uint32_t>(
          static_cast<std::uint32_t>(std::strtoul(raw, nullptr, 10)), low,
          high);
    };
    s.enabled = number("GUFO_SUFFIX", 0, 0, 1) != 0;
    s.log = number("GUFO_SUFFIX_LOG", 0, 0, 1) != 0;
    s.min_match = number("GUFO_SUFFIX_MIN", 8, LookupIndex::kGram, 64);
    s.max_draft =
        number("GUFO_SUFFIX_MAX", kMaxMtpDraftTokens, 1, kMaxMtpDraftTokens);
    s.cooldown = number("GUFO_SUFFIX_COOL", 0, 0, 256);
    s.near_len = number("GUFO_SUFFIX_NEAR", 3, 0, 16);
    s.near_window = number("GUFO_SUFFIX_WINDOW", 64, 4, 512);
    s.cool_match = number("GUFO_SUFFIX_COOLMATCH", 48, 1, 256);
    return s;
  }();
  return settings;
}

constexpr float kDflashChainP = 0.7F;

MtpProposal PointMassProposal(std::int32_t token) {
  MtpProposal proposal;
  proposal.size = 1;
  proposal.ids[0] = static_cast<sampling::TokenId>(token);
  proposal.probabilities[0] = 1.0F;
  proposal.token = proposal.ids[0];
  proposal.probability = 1.0F;
  return proposal;
}

}  // namespace

void Session::SyncLookup() {
  if (lookup_.size() > tokens_.size())
    lookup_ = LookupIndex{};
  for (std::size_t i = lookup_.size(); i < tokens_.size(); ++i)
    lookup_.Append(tokens_[i]);
}

struct Session::PendingDecode {
  bool suffix{false};  ///< chain came from the token history, not the predictor
  std::int32_t source_end{-1};  ///< last matched source position of that chain
  std::vector<std::int32_t> chain;
  std::vector<MtpProposal> proposals;
  std::uint32_t base{0};
  bool speculative{false};
  bool sampled{false};
  bool gpu_greedy{false};
  bool gpu_verification{false};
  /// The cycle was forwarded with other sessions; the shared capture buffer
  /// does not describe this session alone.
  bool batch{false};
  std::size_t width{0};
  std::optional<sampling::SamplerState> draft_sampler;
  std::uint64_t draft_rng{0};
  MtpCandidateLogits candidates;
  std::int32_t draft{0};
  /// Top-1 mass of each drafted slot, indexed by depth and -1 when the slot
  /// carries no signal (the first draft, which the predictor does not score).
  std::array<float, kMaxMtpDraftTokens> slot_confidence{};
  /// Top four draft-head ids per chain index, filled only under GUFO_MTP_LOG.
  std::array<std::array<std::int32_t, 4>, kMaxMtpDraftTokens + 1> slot_top{};
  void NoteTop(std::size_t index) {
    if (!g_mtp_log.enabled || index >= slot_top.size())
      return;
    for (std::size_t i = 0; i < 4; ++i)
      slot_top[index][i] = i < candidates.size
                               ? static_cast<std::int32_t>(candidates.ids[i])
                               : -1;
  }
  int TopRank(std::size_t index, std::int32_t token) const {
    if (index >= slot_top.size())
      return 4;
    for (int i = 0; i < 4; ++i) {
      if (slot_top[index][static_cast<std::size_t>(i)] == token)
        return i;
    }
    return 4;
  }
  PendingDecode() { slot_confidence.fill(-1.0F); }
  /// A copy-only cycle here may verify more than max_speculative() rows.
  bool wide{false};
};

void Session::AppendDraft(PendingDecode& pending) {
  if (pending.sampled) {
    pending.proposals.push_back(SampleMtpProposal(
        pending.candidates, *pending.draft_sampler, &pending.draft_rng));
    pending.draft = static_cast<std::int32_t>(pending.proposals.back().token);
    pending.draft_sampler->Accept(pending.proposals.back().token);
  }
  pending.chain.push_back(pending.draft);
}

namespace {
constexpr double kAutoRateSmoothing = 0.3;
constexpr double kAutoSwitchMargin = 1.05;
constexpr std::uint32_t kAutoFirstProbeStep = 12;
constexpr std::uint32_t kAutoProbeSteps = 3;
constexpr std::uint32_t kAutoReprobeIdleSteps = 128;
constexpr double kAutoMaxStepSeconds = 2.0;
}  // namespace

bool Session::AutoChoosesDflash() {
  const auto now = std::chrono::steady_clock::now();
  auto& a = auto_;
  if (a.have_last) {
    const double seconds = std::chrono::duration<double>(now - a.last).count();
    if (tokens_.size() <= a.last_tokens || seconds >= kAutoMaxStepSeconds) {
      a = AutoDraft{};
    } else if (seconds > 0.0) {
      const auto idx = a.last_dflash ? 1U : 0U;
      const double observed =
          static_cast<double>(tokens_.size() - a.last_tokens) / seconds;
      a.rate[idx] = a.samples[idx] == 0
                        ? observed
                        : kAutoRateSmoothing * observed +
                              (1.0 - kAutoRateSmoothing) * a.rate[idx];
      ++a.samples[idx];
      a.idle[idx] = 0;
    }
  }
  ++a.idle[0];
  ++a.idle[1];
  bool dflash = false;
  if (a.exploring > 0) {
    --a.exploring;
    dflash = a.chose_dflash;
  } else if (a.steps == kAutoFirstProbeStep && a.samples[1] == 0) {
    a.exploring = kAutoProbeSteps - 1;
    dflash = true;
  } else if (a.steps >= kAutoFirstProbeStep) {
    const bool best_dflash = a.rate[1] > a.rate[0] * kAutoSwitchMargin;
    const auto other = best_dflash ? 0U : 1U;
    if (a.idle[other] > kAutoReprobeIdleSteps) {
      a.exploring = kAutoProbeSteps - 1;
      dflash = !best_dflash;
    } else {
      dflash = best_dflash;
    }
  }
  ++a.steps;
  a.chose_dflash = dflash;
  a.last_dflash = dflash;
  a.last_tokens = tokens_.size();
  a.last = now;
  a.have_last = true;
  return dflash;
}

bool Session::PrepareDecode(const DecodeRequest& request,
                            PendingDecode* pending, std::string* error_msg,
                            bool defer_head,
                            std::optional<std::uint32_t> batch_drafts) {
  const auto max_tokens = request.max_tokens;
  auto& sampler = *request.sampler;
  auto* result = request.result;
  const bool stop_at_eos = request.stop_at_eos;
  if (result == nullptr || max_tokens == 0 || tokens_.empty()) {
    AssignError(
        error_msg,
        "decode needs an output, a positive budget and a synced prompt");
    return false;
  }
  *result = {};
  const auto is_stop = [&](std::int32_t token) {
    return stop_at_eos && model_->IsStopToken(token);
  };
  rocm::Executor& exec = *model_->executor_;
  const std::size_t room = ContextSize() - tokens_.size();
  const std::size_t cap =
      std::min<std::size_t>({max_tokens, room, exec.max_speculative()});
  const bool draft_enabled = MtpEnabled() && (MtpLoaded() || DflashReady());
  const std::size_t width =
      draft_enabled && cap > 1
          ? 1 + (batch_drafts
                     ? std::min<std::uint32_t>(*batch_drafts, cap - 1)
                     : draft_length_.Choose(
                           static_cast<std::uint32_t>(cap - 1),
                           static_cast<std::uint32_t>(tokens_.size()),
                           // A lone greedy request pays the cohort-1
                           // cost, not the configured capacity's.
                           sampler.config().uses_random_sampling() ? 0U : 1U))
          : cap;
  if (width == 0) {
    result->stop = true;
    return true;
  }
  const auto anchor_t0 = std::chrono::steady_clock::now();
  const auto anchor =
      preanchor_ ? *std::exchange(preanchor_, std::nullopt)
                 : static_cast<std::int32_t>(sampler.Sample(logits_));
  if (g_mtp_log.enabled) {
    g_mtp_log.anchor_ns += static_cast<std::uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now() - anchor_t0)
            .count());
  }
  if (is_stop(anchor)) {
    result->stop = true;
    return true;
  }
  // Retrieval drafts: the token history may already contain what follows this
  // phrase. The index includes the anchor, which is committed in every outcome.
  // A greedy session decoding alone - or a sampled one whose rows verify
  // compactly and replays nothing (no seed) - may verify a copy wider than
  // the MTP chain (Executor::ForwardWide): the shared projections read their
  // weights once for every row. The width grows only while whole copies are
  // accepted (FinishDecode), so a copy that diverges costs at most the last
  // width.
  const bool wide_ready =
      !defer_head &&
      (sampler.config().temperature == 0.0F ||
       (sampler.config().uses_random_sampling() && sampler.config().seed < 0 &&
        rocm::Executor::CanCompactWideVerification(sampler,
                                                   exec.max_copy_rows())));
  const std::size_t wide_rows =
      wide_ready
          ? std::min<std::size_t>(
                {max_tokens, room,
                 static_cast<std::size_t>(exec.max_copy_rows()),
                 std::max<std::size_t>(copy_rows_, exec.max_speculative())})
          : 0;
  std::vector<std::int32_t> history_draft;
  if (Suffix().enabled && draft_enabled && cap > 1) {
    SyncLookup();
    lookup_.Append(anchor);
    std::uint32_t matched = 0;
    // After a poor round only a long match is trusted for a while.
    const std::uint32_t needed =
        tokens_.size() < suffix_cooldown_until_
            ? std::max(Suffix().min_match, Suffix().cool_match)
            : Suffix().min_match;
    const std::size_t draft_room = std::max<std::size_t>(
        std::min<std::size_t>(cap - 1, Suffix().max_draft),
        wide_rows > 1 ? wide_rows - 1 : 0);
    history_draft =
        lookup_.Draft(needed, draft_room, &matched, &pending->source_end);
    if (history_draft.empty() && suffix_hint_ >= 0 && Suffix().near_len > 0) {
      history_draft = lookup_.DraftNear(suffix_hint_, Suffix().near_window,
                                        Suffix().near_len, draft_room,
                                        &pending->source_end);
      matched = Suffix().near_len;
    }
    if (Suffix().log && !history_draft.empty()) {
      std::fprintf(stderr, "suffix: pos=%zu match=%u draft=%zu\n",
                   tokens_.size(), matched, history_draft.size());
    }
  }
  if (!history_draft.empty()) {
    const bool sampled = sampler.config().uses_random_sampling();
    const bool gpu_greedy = sampler.config().temperature == 0.0F;
    if (!defer_head && MtpLoaded() && !DraftCatchUp(anchor, false, error_msg))
      return false;
    pending->suffix = true;
    pending->chain = {anchor};
    for (const auto token : history_draft) {
      pending->chain.push_back(token);
      if (sampled)
        pending->proposals.push_back(PointMassProposal(token));
    }
    pending->width = pending->chain.size();
    pending->base = static_cast<std::uint32_t>(tokens_.size());
    pending->speculative = true;
    pending->sampled = sampled;
    pending->gpu_greedy = gpu_greedy;
    pending->gpu_verification =
        gpu_greedy || rocm::Executor::CanCompactMtpVerification(sampler);
    // Only a chain past the ordinary verifier width verifies through
    // ForwardWide (DecodeStep).
    pending->wide =
        wide_ready && pending->chain.size() >
                          static_cast<std::size_t>(exec.max_speculative());
    if (!pending->gpu_verification &&
        verify_logits_.size() < pending->chain.size() * model_->VocabSize())
      verify_logits_.resize(pending->chain.size() * model_->VocabSize());
    return true;
  }
  const bool auto_draft = model_->dflash_model_ != nullptr && MtpLoaded();
  const bool use_dflash = !auto_draft || (cap > 1 && !defer_head &&
                                          DflashReady() && AutoChoosesDflash());
  if (use_dflash && DflashReady() && cap > 1 && !defer_head) {
    const bool sampled = sampler.config().uses_random_sampling();
    const bool can_chain = sampler.config().temperature == 0.0F ||
                           (sampled && sampler.config().temperature > 0.0F);
    if (can_chain) {
      const auto base = static_cast<std::uint32_t>(tokens_.size());
      const bool full_block = !sampled && !batch_drafts;
      const auto want = full_block ? static_cast<std::uint32_t>(cap - 1)
                                   : static_cast<std::uint32_t>(width - 1);
      const auto selector =
          model_->dflash_model_->GetDFlashConfig().selector_top_k;
      std::uint64_t draft_rng = 0;
      std::vector<float> uniforms;
      std::vector<sampling::TokenId> candidate_ids;
      std::vector<float> candidate_probabilities;
      std::vector<tokenization::TokenId> drafted;
      if (sampled) {
        draft_rng = sampling::NextRandom(sampler.mutable_rng_state());
        uniforms.reserve(want);
        for (std::uint32_t row = 0; row < want; ++row) {
          uniforms.push_back(sampling::Uniform(&draft_rng));
        }
      }
      std::vector<float> confidences;
      try {
        drafted = dflash_->executor->ForwardBlock(
            anchor, base, want, sampled ? sampler.config().temperature : 0.0F,
            uniforms, full_block ? &confidences : nullptr,
            sampled ? &candidate_ids : nullptr,
            sampled ? &candidate_probabilities : nullptr);
      } catch (const std::exception&) {
        drafted.clear();
      }
      std::vector<MtpProposal> proposals;
      bool complete = !drafted.empty();
      if (complete && sampled) {
        complete = selector != 0 &&
                   drafted.size() * selector == candidate_ids.size() &&
                   candidate_ids.size() == candidate_probabilities.size();
        for (std::size_t row = 0; complete && row < drafted.size(); ++row) {
          auto proposal = MakeDflashProposal(
              std::span(candidate_ids).subspan(row * selector, selector),
              std::span(candidate_probabilities)
                  .subspan(row * selector, selector),
              static_cast<sampling::TokenId>(drafted[row]));
          complete =
              proposal.size != 0 &&
              proposal.token == static_cast<sampling::TokenId>(drafted[row]);
          if (complete) {
            proposals.push_back(proposal);
          }
        }
      }
      if (complete && full_block && confidences.size() == drafted.size()) {
        std::size_t kept = 0;
        float product = 1.0F;
        while (kept < drafted.size()) {
          product *= confidences[kept];
          if (product < kDflashChainP)
            break;
          ++kept;
        }
        kept = std::max<std::size_t>(1, kept);
        drafted.resize(kept);
        if (sampled)
          proposals.resize(kept);
      }
      if (complete) {
        const bool gpu_greedy =
            !sampled && sampler.config().temperature == 0.0F;
        pending->suffix = false;
        pending->chain = {anchor};
        pending->chain.insert(pending->chain.end(), drafted.begin(),
                              drafted.end());
        pending->proposals = std::move(proposals);
        pending->draft = static_cast<std::int32_t>(drafted.front());
        pending->base = base;
        pending->speculative = true;
        pending->sampled = sampled;
        pending->gpu_greedy = gpu_greedy;
        pending->gpu_verification =
            gpu_greedy || rocm::Executor::CanCompactMtpVerification(sampler);
        pending->draft_rng = draft_rng;
        pending->width = pending->chain.size();
        if (!gpu_greedy && verify_logits_.size() <
                               exec.max_speculative() * model_->VocabSize()) {
          verify_logits_.resize(exec.max_speculative() * model_->VocabSize());
        }
        return true;
      }
    }
  }
  if (!draft_enabled || width < 2 || (defer_head && !MtpLoaded())) {
    if (MtpLoaded() && !defer_head && !DraftCatchUp(anchor, false, error_msg)) {
      return false;
    }
    pending->chain = {anchor};
    pending->base = static_cast<std::uint32_t>(tokens_.size());
    return true;
  }

  const std::uint32_t base = static_cast<std::uint32_t>(tokens_.size());
  const bool sampled = sampler.config().uses_random_sampling();
  const bool gpu_greedy = sampler.config().temperature == 0.0F;
  const bool gpu_verification =
      gpu_greedy || rocm::Executor::CanCompactMtpVerification(sampler);
  const bool log_top = g_mtp_log.enabled && !defer_head;
  if (!defer_head &&
      !DraftCatchUp(anchor, true, error_msg,
                    sampled || log_top ? &pending->candidates : nullptr,
                    !sampled)) {
    return false;
  }
  if (log_top)
    pending->NoteTop(1);
  // A cycle-local proposal stream needs no pending RNG state in snapshots.
  // Target verification keeps its own draws after this independent seed.
  pending->draft_rng =
      sampled ? sampling::NextRandom(sampler.mutable_rng_state()) : 0;
  pending->draft_sampler = sampler.WithoutConstraint();
  pending->draft_sampler->Accept(static_cast<sampling::TokenId>(anchor));
  pending->chain = {anchor};
  pending->draft = draft_token_;
  pending->width = width;
  pending->base = base;
  pending->speculative = true;
  pending->sampled = sampled;
  pending->gpu_greedy = gpu_greedy;
  pending->gpu_verification = gpu_verification;
  if (!gpu_verification &&
      verify_logits_.size() < exec.max_speculative() * model_->VocabSize()) {
    verify_logits_.resize(exec.max_speculative() * model_->VocabSize());
  }
  if (!defer_head) {
    while (pending->chain.size() < width) {
      AppendDraft(*pending);
      if (pending->chain.size() < width) {
        if (!exec.MtpForward(*session_,
                             std::span<const std::int32_t>(&pending->draft, 1),
                             -1,
                             {.token = sampled ? nullptr : &pending->draft,
                              .candidates = &pending->candidates,
                              .full_vocab = WantFullVocab(),
                              .greedy = !sampled},
                             error_msg)) {
          return false;
        }
        pending->NoteTop(pending->chain.size());
        // Stop before a slot the predictor is unlikely to win. Verification is
        // unchanged, so this only gives up speculative positions.
        if (!sampled) {
          const float confidence = DraftConfidence(pending->candidates);
          if (pending->chain.size() >= 2 &&
              pending->chain.size() - 1 < kMaxMtpDraftTokens) {
            pending->slot_confidence[pending->chain.size() - 1] = confidence;
          }
          const float min_conf = MinDraftConfidence(session_->mtp_slot() != 0);
          if (min_conf > 0.0F && confidence < min_conf) {
            break;
          }
        }
      }
    }
  }
  return true;
}

bool Session::FinishDecode(const DecodeRequest& request,
                           const PendingDecode& pending,
                           std::string* error_msg) {
  auto& sampler = *request.sampler;
  auto* result = request.result;
  auto& exec = *model_->executor_;
  const auto& chain = pending.chain;
  const auto& proposals = pending.proposals;
  const auto base = pending.base;
  const bool sampled = pending.sampled;
  const bool gpu_greedy = pending.gpu_greedy;
  const bool gpu_verification = pending.gpu_verification;
  const auto anchor = chain.front();
  const auto k = static_cast<std::uint32_t>(chain.size());
  const auto vocab = model_->VocabSize();
  const auto is_stop = [&](std::int32_t token) {
    return request.stop_at_eos && model_->IsStopToken(token);
  };
  if (!pending.speculative) {
    // Ordinary decode is a cycle too. Leaving it uncounted made `cycles` a
    // speculative-only denominator, so any configuration that fell back to
    // plain decode reported an inflated per-cycle cost.
    stats_.cycles += 1;
    stats_.widths[0] += 1;
    draft_length_.ObserveArToken();
    hidden_base_ = base;
    tokens_.push_back(anchor);
    sampler.Accept(static_cast<sampling::TokenId>(anchor));
    result->tokens.push_back(anchor);
    if (!pending.batch && !DflashCommit(pending.base, 1, error_msg)) {
      return false;
    }
    return true;
  }
  sampler.Accept(static_cast<sampling::TokenId>(anchor));
  std::array<rocm::ArgmaxCandidate, rocm::Executor::kWideRows - 1> greedy{};
  if (gpu_greedy &&
      !exec.GreedyMtpPredictions(std::span(greedy).first(k - 1), sampler,
                                 std::span(chain).subspan(1), error_msg)) {
    return false;
  }
  std::uint32_t keep = 1;
  std::optional<std::int32_t> correction;
  bool cpu_rows = false;
  const auto download_remaining = [&](std::uint32_t first) {
    verify_logits_.resize(std::max<std::size_t>(exec.max_speculative(), k) *
                          vocab);
    auto rows =
        std::span(verify_logits_).subspan(first * vocab, (k - first) * vocab);
    if (!exec.ReadVerificationRows(first, rows, error_msg))
      return false;
    cpu_rows = true;
    return true;
  };
  std::array<std::span<const sampling::LogitCandidate>,
             rocm::Executor::kWideRows - 1>
      candidates{};
  if (gpu_verification && !gpu_greedy) {
    // Accepting the anchor may activate a tool grammar, reasoning budget,
    // or exceed the bounded penalty workspace. Keep the complete-row path.
    if (!rocm::Executor::CanCompactMtpVerification(sampler) ||
        (k > exec.max_speculative() &&
         !rocm::Executor::CanCompactWideVerification(sampler, k))) {
      if (!download_remaining(0))
        return false;
    } else if (!exec.SampledMtpCandidates(std::span(candidates).first(k - 1),
                                          sampler, std::span(chain).subspan(1),
                                          error_msg)) {
      return false;
    }
  }
  std::uint32_t lenient_run = 0;
  while (keep < k) {
    if (gpu_greedy && !cpu_rows) {
      const auto& prediction = greedy[keep - 1];
      if (!std::isfinite(prediction.value)) {
        AssignError(error_msg, "logit distribution contains no finite values");
        return false;
      }
      if (!sampler.CanSelectArgmax(prediction.index,
                                   /*penalties_applied=*/true)) {
        // Most native tool tokens already obey the grammar. On the first
        // forbidden argmax, download the remaining rows once and use exact
        // masked selection. Avoid one synchronization per rejected candidate.
        // SelectBatchLogits has already installed this session's row offset.
        verify_logits_.resize(std::max<std::size_t>(exec.max_speculative(), k) *
                              vocab);
        auto rows = std::span(verify_logits_)
                        .subspan((keep - 1) * vocab, (k - keep + 1) * vocab);
        if (!exec.ReadVerificationRows(keep - 1, rows, error_msg))
          return false;
        cpu_rows = true;
        continue;
      }
      if (is_stop(prediction.index)) {
        result->stop = true;
        break;
      }
      if (g_mtp_log.enabled) {
        g_mtp_log.Record(keep, prediction.index == chain[keep],
                         pending.TopRank(keep, prediction.index), false);
      }
      if (prediction.index != chain[keep]) {
        // Lenient acceptance (lossy, opt-in): a draft whose logit is within
        // the margin of the target's best is taken as the target's token.
        static const float margin = [] {
          const char* v = std::getenv("GUFO_MTP_LENIENT");
          return v != nullptr ? std::strtof(v, nullptr) : 0.0F;
        }();
        static const std::uint32_t max_run = [] {
          const char* v = std::getenv("GUFO_MTP_LENIENT_RUN");
          return v != nullptr
                     ? static_cast<std::uint32_t>(std::strtoul(v, nullptr, 10))
                     : 1U;
        }();
        static const bool look =
            std::getenv("GUFO_MTP_LENIENT_NOLOOK") == nullptr;
        static const float ptop_max = [] {
          const char* v = std::getenv("GUFO_MTP_LENIENT_PTOP");
          return v != nullptr ? std::strtof(v, nullptr) : 1.0F;
        }();
        const float ptop = exec.GreedyDraftTopProb(keep - 1);
        const float gap = exec.GreedyDraftGap(keep - 1);
        if (!(margin > 0.0F && k <= 8 && std::isfinite(gap) && gap <= margin &&
              lenient_run < max_run && !(ptop > ptop_max))) {
          break;
        }
        if (look && !(keep + 1 < k && greedy[keep].index == chain[keep + 1])) {
          break;
        }
        ++lenient_run;
      } else {
        lenient_run = 0;
      }
      sampler.Accept(static_cast<sampling::TokenId>(chain[keep]));
      ++keep;
      continue;
    }
    if (sampled) {
      const auto verify_t0 = std::chrono::steady_clock::now();
      if (gpu_verification && !cpu_rows && sampler.NeedsConstraintMask() &&
          !download_remaining(keep - 1))
        return false;
      const auto verified =
          gpu_verification && !cpu_rows
              ? VerifyMtpProposal(candidates[keep - 1], vocab,
                                  proposals[keep - 1], sampler)
              : VerifyMtpProposal(std::span<const float>(verify_logits_)
                                      .subspan((keep - 1) * vocab, vocab),
                                  proposals[keep - 1], sampler);
      if (g_mtp_log.enabled) {
        g_mtp_log.verify_ns += static_cast<std::uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(
                std::chrono::steady_clock::now() - verify_t0)
                .count());
        ++g_mtp_log.verify_calls;
      }
      const auto token = static_cast<std::int32_t>(verified.token);
      const bool accepted = verified.accepted;
      if (g_mtp_log.enabled) {
        int rank = 4;
        const auto& support = proposals[keep - 1];
        for (std::size_t i = 0; i < support.size && i < 4; ++i) {
          if (static_cast<std::int32_t>(support.ids[i]) == token) {
            rank = static_cast<int>(i);
            break;
          }
        }
        g_mtp_log.Record(keep, accepted, rank, true);
      }
      if (is_stop(token)) {
        result->stop = true;
        break;
      }
      if (!accepted) {
        correction = token;
        break;
      }
      sampler.Accept(static_cast<sampling::TokenId>(token));
      ++keep;
      continue;
    }
    const auto decision = VerifyDraft(std::span<const float>(verify_logits_)
                                          .subspan((keep - 1) * vocab, vocab),
                                      chain[keep], sampler, is_stop);
    if (decision != DraftDecision::kAccept) {
      result->stop = decision == DraftDecision::kStop;
      break;
    }
    ++keep;
  }
  if (!exec.Rollback(
          *session_, keep, error_msg,
          gpu_verification && !cpu_rows ? logits_.data() : nullptr)) {
    return false;
  }
  if (!gpu_verification || cpu_rows) {
    std::copy_n(verify_logits_.data() + (keep - 1) * vocab, vocab,
                logits_.begin());
  }
  hidden_base_ = base;
  tokens_.insert(tokens_.end(), chain.begin(), chain.begin() + keep);
  result->tokens.assign(chain.begin(), chain.begin() + keep);
  stats_.cycles += 1;
  stats_.drafted += k - 1;
  stats_.accepted += keep - 1;
  stats_.widths[std::min<std::size_t>(k - 1, kMaxMtpDraftTokens)] += 1;
  if (pending.suffix) {
    // History drafts say nothing about the predictor's acceptance, so they
    // stay out of its adaptive length controller and calibration log.
    suffix_hint_ = pending.source_end + static_cast<std::int32_t>(keep) + 1;
    stats_.suffix_cycles += 1;
    stats_.suffix_drafted += k - 1;
    stats_.suffix_accepted += keep - 1;
    // Only a copy cycle that may verify wide sets the width
    // (PrepareDecode): two whole copies in a row at the current width
    // double it, and any rejected copy returns it to the ordinary width.
    if (pending.wide) {
      const auto width = std::max(copy_rows_, exec.max_speculative());
      if (keep < k) {
        copy_rows_ = exec.max_speculative();
        copy_streak_ = 0;
      } else if (k >= width && ++copy_streak_ >= 2) {
        copy_rows_ = std::min(
            2 * width, std::max(exec.max_copy_rows(), exec.max_speculative()));
        copy_streak_ = 0;
      }
    }
    if ((keep - 1) * 2 < k - 1)
      suffix_cooldown_until_ = base + keep + Suffix().cooldown;
    if (Suffix().log) {
      std::fprintf(stderr, "suffix: round base=%u drafted=%u accepted=%u\n",
                   base, k - 1, keep - 1);
    }
  } else {
    const char* path = CalibrationLog::Path();
    for (std::uint32_t depth = 0; depth + 1 < k; ++depth) {
      CalibrationLog::Append(path, depth, base, pending.slot_confidence[depth],
                             depth + 1 < keep);
    }
    // A target stop ends the request; it does not classify the remaining
    // proposals as failed predictions.
    draft_length_.Observe(keep - 1, result->stop ? keep - 1 : k - 1, base);
    if (suffix_hint_ >= 0)
      suffix_hint_ += static_cast<std::int32_t>(keep);
  }

  if (!pending.batch && !DflashCommit(base, keep, error_msg)) {
    return false;
  }
  // The next call knows the next sampled anchor. Defer draft catch-up until
  // then, retaining this session's target hidden rows across interleaving.
  exec.MtpRewind(*session_, base);
  if (keep > exec.max_speculative()) {
    // Snapshots and batched cycles keep at most max_speculative() hidden
    // rows. Catch the draft block up to the last kept row now (K/V only,
    // as for prompt rows) and keep that row's hidden.
    const std::vector<std::int32_t> replay(tokens_.begin() + base + 1,
                                           tokens_.begin() + base + keep);
    if (!exec.MtpForward(*session_, replay, 0, {.kv_only = true}, error_msg) ||
        !exec.KeepHiddenRow(*session_, keep - 1, error_msg))
      return false;
    hidden_base_ = base + keep - 1;
  }
  if (correction) {
    // Evaluate the residual as the next cycle's anchor, avoiding a separate
    // target pass. Preserve the actual draw: resampling p would be biased.
    sampler.DeferSample(static_cast<sampling::TokenId>(*correction));
  }
  return true;
}

bool Session::DecodeStep(std::size_t max_tokens,
                         sampling::SamplerState& sampler, DecodeResult* result,
                         std::string* error_msg, bool stop_at_eos) {
  if (continuation_hooks_)
    continuation_hooks_->BeforeExecution();
  if (!valid_) {
    AssignError(error_msg,
                "session needs a successful Sync after a failed operation");
    return false;
  }
  valid_ = false;
  const DecodeRequest request{this, max_tokens, &sampler, result, stop_at_eos};
  PendingDecode pending;
  const auto step_t0 = std::chrono::steady_clock::now();
  if (!PrepareDecode(request, &pending, error_msg)) {
    rocm::ReportTrimCounters("decode_step");
    return false;
  }
  if (pending.chain.empty()) {
    valid_ = true;
    rocm::ReportTrimCounters("decode_step_empty");
    return true;
  }
  const auto step_t1 = std::chrono::steady_clock::now();
  float* logits = !pending.speculative       ? logits_.data()
                  : pending.gpu_verification ? nullptr
                                             : verify_logits_.data();
  auto& exec = *model_->executor_;
  if (pending.chain.size() > exec.max_speculative()) {
    // A wide copy (PrepareDecode): verified in one pass, with the rows read
    // like after ForwardBatch.
    if (!pending.gpu_verification)
      verify_logits_.resize(std::max(
          verify_logits_.size(), pending.chain.size() * model_->VocabSize()));
    if (!exec.ForwardWide(*session_, pending.chain, error_msg) ||
        !exec.SelectBatchLogits(
            0, static_cast<std::uint32_t>(pending.chain.size()),
            pending.gpu_verification ? nullptr : verify_logits_.data(),
            error_msg)) {
      rocm::ReportTrimCounters("decode_step_forward_wide");
      return false;
    }
  } else if (!exec.Forward(
                 *session_, pending.chain, pending.chain.size(), logits,
                 pending.speculative ? rocm::Executor::ForwardMode::kVerify
                                     : rocm::Executor::ForwardMode::kDecode,
                 error_msg)) {
    rocm::ReportTrimCounters("decode_step_forward");
    return false;
  }
  const auto step_t2 = std::chrono::steady_clock::now();
  const bool ok = FinishDecode(request, pending, error_msg);
  if (g_mtp_log.enabled && pending.speculative) {
    const auto step_t3 = std::chrono::steady_clock::now();
    const auto ns = [](auto a, auto b) {
      return static_cast<std::uint64_t>(
          std::chrono::duration_cast<std::chrono::nanoseconds>(b - a).count());
    };
    g_mtp_log.prepare_ns += ns(step_t0, step_t1);
    g_mtp_log.forward_ns += ns(step_t1, step_t2);
    g_mtp_log.finish_ns += ns(step_t2, step_t3);
    g_mtp_log.step_tokens += result->tokens.size();
    ++g_mtp_log.step_cycles;
  }
  valid_ = ok;
  rocm::ReportTrimCounters("decode_step");
  return ok;
}

template<class Request>
bool Session::RunIsolatedBatch(std::span<const Request> requests,
                               std::string* error_msg) {
  if (requests.empty() || requests.size() > 8) {
    AssignError(error_msg, "batch must contain 1..8 sessions");
    return false;
  }
  std::array<BatchOutcome, 8> outcomes{};
  std::array<std::uint64_t, 8> epochs{};
  std::array<sampling::SamplerState::DrawState, 8> draws{};
  std::vector<Request> active;
  active.reserve(requests.size());
  Model* model = nullptr;
  for (std::size_t i = 0; i < requests.size(); ++i) {
    const auto& r = requests[i];
    auto& outcome = outcomes[i];
    if (r.session)
      epochs[i] = r.session->session_->MutationEpoch();
    bool valid = r.session && r.session->valid_;
    if constexpr (std::is_same_v<Request, DecodeRequest>) {
      valid = valid && r.sampler && r.result && r.max_tokens > 0 &&
              !r.session->tokens_.empty();
    } else {
      valid = valid && r.token >= 0 &&
              static_cast<std::uint32_t>(r.token) <
                  r.session->model_->VocabSize() &&
              r.session->Position() < r.session->ContextSize();
    }
    for (std::size_t j = 0; j < requests.size(); ++j) {
      if (i == j)
        continue;
      valid = valid && r.session != requests[j].session;
      if constexpr (std::is_same_v<Request, DecodeRequest>)
        valid = valid && r.sampler != requests[j].sampler &&
                r.result != requests[j].result;
    }
    if (valid && model && r.session->model_.get() != model)
      valid = false;
    if (!valid) {
      outcome.error = "invalid or non-independent batch request";
      continue;
    }
    try {
      if (r.session->continuation_hooks_)
        r.session->continuation_hooks_->BeforeExecution();
    } catch (const std::exception& exception) {
      outcome.error = exception.what();
      continue;
    }
    if (!r.session->session_->CheckCancellation(&outcome.error))
      continue;
    model = r.session->model_.get();
    if constexpr (std::is_same_v<Request, DecodeRequest>) {
      draws[i] = r.sampler->SaveDrawState();
    }
    auto copy = r;
    copy.outcome = &outcome;
    active.push_back(copy);
  }
  std::string shared_error;
  try {
    if (!active.empty()) {
      if constexpr (std::is_same_v<Request, DecodeRequest>)
        (void)DecodeBatchImpl(active, &shared_error);
      else
        (void)EvaluateBatchImpl(active, &shared_error);
    }
  } catch (const std::exception& exception) {
    shared_error = exception.what();
  }
  bool success = true;
  for (std::size_t i = 0; i < requests.size(); ++i) {
    const auto& r = requests[i];
    auto& outcome = outcomes[i];
    if (!outcome.completed && outcome.error.empty()) {
      auto& session = *r.session;
      if (session.session_->Cancelled()) {
        outcome.error = "generation cancelled";
      } else if (session.session_->MutationEpoch() == epochs[i]) {
        // A preparation/batch-allocation failure did not touch this peer.
        // Retry it independently, without changing its cached frontier.
        session.valid_ = true;
        if constexpr (std::is_same_v<Request, DecodeRequest>) {
          r.sampler->RestoreDrawState(draws[i]);
        }
        try {
          if constexpr (std::is_same_v<Request, DecodeRequest>)
            outcome.completed =
                session.DecodeStep(r.max_tokens, *r.sampler, r.result,
                                   &outcome.error, r.stop_at_eos);
          else
            outcome.completed = session.Evaluate(r.token, &outcome.error);
        } catch (const std::exception& exception) {
          outcome.error = exception.what();
        }
      } else {
        outcome.error =
            shared_error.empty() ? "batch execution failed" : shared_error;
      }
    }
    if (!outcome.completed) {
      if (outcome.error.empty())
        outcome.error = "batch request failed";
      if (r.session && r.session->session_->MutationEpoch() != epochs[i])
        r.session->valid_ = false;
      if (success)
        AssignError(error_msg, outcome.error);
      success = false;
    } else {
      r.session->valid_ = true;
    }
    if (r.outcome)
      *r.outcome = std::move(outcome);
  }
  return success;
}

bool Session::DecodeBatch(std::span<const DecodeRequest> requests,
                          std::string* error_msg) {
  return RunIsolatedBatch(requests, error_msg);
}

bool Session::EvaluateBatch(std::span<const AdvanceRequest> requests,
                            std::string* error_msg) {
  return RunIsolatedBatch(requests, error_msg);
}

bool Session::DecodeBatchImpl(std::span<const DecodeRequest> requests,
                              std::string* error_msg) {
  if (requests.size() == 1) {
    const auto& r = requests.front();
    r.outcome->completed = r.session->DecodeStep(
        r.max_tokens, *r.sampler, r.result, &r.outcome->error, r.stop_at_eos);
    return r.outcome->completed;
  }
  auto& exec = *requests.front().session->model_->executor_;
  std::optional<std::uint32_t> batch_drafts;
  std::uint32_t batch_context = 0;
  auto& policy = requests.front().session->model_->batch_policy_;
  if (std::ranges::all_of(
          requests, [](const auto& r) { return r.session->MtpLoaded(); }) &&
      std::ranges::none_of(requests, [](const auto& request) {
        return request.sampler->config().uses_random_sampling();
      })) {
    std::array<MtpBatchController::Row, 8> rows{};
    for (std::size_t i = 0; i < requests.size(); ++i) {
      const auto& r = requests[i];
      const auto cap = std::min<std::size_t>(
          r.max_tokens, r.session->ContextSize() - r.session->Position());
      rows[i] = {&r.session->draft_length_,
                 static_cast<std::uint32_t>(
                     std::min<std::size_t>(cap, exec.max_speculative())) -
                     (cap != 0)};
      batch_context = std::max(batch_context, r.session->Position());
    }
    batch_drafts =
        policy.Choose(std::span(rows).first(requests.size()), batch_context);
  }
  const auto cycle_start = std::chrono::steady_clock::now();
  std::vector<PendingDecode> pending(requests.size());
  {
    std::vector<std::future<void>> sampling_jobs;
    sampling_jobs.reserve(requests.size());
    for (const auto& r : requests) {
      auto& session = *r.session;
      if (r.result == nullptr || r.max_tokens == 0 || session.tokens_.empty() ||
          session.ContextSize() <= session.tokens_.size() ||
          session.model_->executor_->max_speculative() == 0)
        continue;
      sampling_jobs.push_back(std::async(std::launch::async, [&session, &r] {
        try {
          session.preanchor_ = static_cast<std::int32_t>(
              r.sampler->Sample(session.logits_));
        } catch (...) {
          session.preanchor_.reset();
        }
      }));
    }
    for (auto& job : sampling_jobs)
      job.get();
  }
  for (std::size_t i = 0; i < requests.size(); ++i) {
    const auto& r = requests[i];
    try {
      const bool prepared = r.session->PrepareDecode(
          r, &pending[i], &r.outcome->error, true, batch_drafts);
      r.session->preanchor_.reset();
      if (!prepared) {
        pending[i] = {};
      } else {
        pending[i].batch = true;
      }
    } catch (const std::exception& exception) {
      r.outcome->error = exception.what();
      pending[i] = {};
    }
  }
  std::vector<AdvanceRequest> catchup;
  for (std::size_t i = 0; i < requests.size(); ++i) {
    if (!pending[i].chain.empty())
      catchup.push_back({requests[i].session, pending[i].chain.front()});
  }
  if (!DraftCatchUpBatch(catchup, error_msg))
    return false;
  // Each round shares predictor projections across ready sessions.
  // Attention state, proposal distributions and RNG streams stay private.
  for (;;) {
    std::vector<rocm::Executor::MtpHeadItem> heads;
    std::vector<rocm::Executor::MtpBatchItem> bodies;
    for (std::size_t i = 0; i < requests.size(); ++i) {
      auto& p = pending[i];
      if (!requests[i].session->session_->Cancelled() && p.speculative &&
          p.chain.size() < p.width) {
        heads.push_back({requests[i].session->session_.get(),
                         {.token = p.sampled ? nullptr : &p.draft,
                          .candidates = p.sampled ? &p.candidates : nullptr,
                          .greedy = !p.sampled}});
      }
    }
    if (heads.empty())
      break;
    if (!RunBySlot(std::span<const rocm::Executor::MtpHeadItem>(heads),
                   [&](auto group) { return exec.MtpHeads(group, error_msg); }))
      return false;
    for (std::size_t i = 0; i < requests.size(); ++i) {
      auto& p = pending[i];
      if (requests[i].session->session_->Cancelled() || !p.speculative ||
          p.chain.size() >= p.width)
        continue;
      AppendDraft(p);
      if (p.chain.size() < p.width)
        bodies.push_back({requests[i].session->session_.get(),
                          std::span<const std::int32_t>(&p.draft, 1), -1});
    }
    if (!RunBySlot(
            std::span<const rocm::Executor::MtpBatchItem>(bodies),
            [&](auto group) { return exec.MtpForwardBatch(group, error_msg); }))
      return false;
  }
  std::vector<rocm::Executor::BatchItem> items;
  for (std::size_t i = 0; i < requests.size(); ++i) {
    const auto& r = requests[i];
    if (!r.session->session_->Cancelled() && !pending[i].chain.empty()) {
      items.push_back({r.session->session_.get(), pending[i].chain,
                       pending[i].speculative});
    }
  }
  if (!items.empty() && !exec.ForwardBatch(items, error_msg))
    return false;
  std::uint32_t offset = 0;
  for (std::size_t i = 0; i < requests.size(); ++i) {
    const auto& p = pending[i];
    const auto& r = requests[i];
    auto& session = *r.session;
    const bool included =
        std::any_of(items.begin(), items.end(), [&](const auto& item) {
          return item.session == session.session_.get();
        });
    const auto row_offset = offset;
    if (included)
      offset += p.chain.size();
    if (!r.outcome->error.empty())
      continue;
    if (session.session_->Cancelled()) {
      r.outcome->error = "generation cancelled";
      continue;
    }
    if (p.chain.empty()) {
      r.outcome->completed = true;
      continue;
    }
    float* logits = !p.speculative       ? session.logits_.data()
                    : p.gpu_verification ? nullptr
                                         : session.verify_logits_.data();
    try {
      r.outcome->completed =
          exec.SelectBatchLogits(row_offset, p.chain.size(), logits,
                                 &r.outcome->error) &&
          session.FinishDecode(r, p, &r.outcome->error);
    } catch (const std::exception& exception) {
      r.outcome->error = exception.what();
    }
  }
  if (batch_drafts && items.size() == requests.size() &&
      std::none_of(pending.begin(), pending.end(),
                   [](const auto& p) { return p.suffix; }) &&
      std::ranges::all_of(requests,
                          [](const auto& r) { return r.outcome->completed; })) {
    const auto ms = std::chrono::duration<float, std::milli>(
                        std::chrono::steady_clock::now() - cycle_start)
                        .count();
    policy.Observe(requests.size(), batch_context, *batch_drafts, ms);
  }
  return true;
}

bool Session::EvaluateBatchImpl(std::span<const AdvanceRequest> requests,
                                std::string* error_msg) {
  if (requests.size() == 1) {
    const auto& r = requests.front();
    r.outcome->completed = r.session->Evaluate(r.token, &r.outcome->error);
    return r.outcome->completed;
  }
  auto& exec = *requests.front().session->model_->executor_;
  if (!DraftCatchUpBatch(requests, error_msg))
    return false;
  std::vector<rocm::Executor::BatchItem> items;
  for (const auto& r : requests) {
    items.push_back({r.session->session_.get(), {&r.token, 1}, false});
  }
  if (!exec.ForwardBatch(items, error_msg)) {
    return false;
  }
  for (std::size_t i = 0; i < requests.size(); ++i) {
    auto& session = *requests[i].session;
    auto& outcome = *requests[i].outcome;
    if (session.session_->Cancelled()) {
      outcome.error = "generation cancelled";
      continue;
    }
    try {
      if (!exec.SelectBatchLogits(i, 1, session.logits_.data(), &outcome.error))
        continue;
      session.hidden_base_ = static_cast<std::uint32_t>(session.tokens_.size());
      session.tokens_.push_back(requests[i].token);
      outcome.completed = true;
    } catch (const std::exception& exception) {
      outcome.error = exception.what();
    }
  }
  return true;
}

}  // namespace gufo::models::qwen38_flash_next
