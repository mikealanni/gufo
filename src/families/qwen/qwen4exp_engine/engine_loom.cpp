#include "src/families/qwen/qwen4exp_engine/engine_loom.hpp"

#include <fcntl.h>
#include <linux/falloc.h>
#include <poll.h>
#include <sys/mman.h>
#include <sys/socket.h>
#include <sys/wait.h>
#include <unistd.h>

#include <atomic>
#include <chrono>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <future>
#include <mutex>
#include <stop_token>
#include <thread>
#include <unordered_map>
#include <vector>

#include "src/families/qwen/qwen4exp_engine/engine.hpp"
#include "src/families/qwen/qwen4exp_engine/engine_internal.hpp"
#include "src/families/qwen/qwen4exp_engine/rocm/device_model.hpp"
#include "src/families/qwen/qwen4exp_engine/rocm/executor.hpp"
#include "src/runtime/wait_hook.hpp"

namespace gufo::models::qwen4exp {

bool LoomShareEnabled() {
  const char* share = std::getenv("GUFO_LOOM_SHARE");
  return share == nullptr || *share != '0';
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
/// Whether Loom reading `sent` tokens beats the engine reading `tail`: about
/// 0.21 s and 4,200 tokens/s against 0.08 s and 3,100 tokens/s at depth.
constexpr bool LoomContinueIsFaster(std::size_t sent, std::size_t tail) {
  return sent * 3 + 1700 <= tail * 4;
}
/// Copying the engine's state into Loom costs as much as reading this many
/// tokens there.
constexpr std::size_t kLoomPushTokens = 150;
/// Prompt tokens the engine reads itself after Loom, to fill the draft head's
/// rows; at most what one decode pass takes.
constexpr std::size_t kLoomDraftTail = 16;
/// Threads that fetch the prompt's n-gram rows ahead of Loom, which reads them
/// from the same file, and the tokens each takes at a time.
constexpr std::size_t kLoomRowThreads = 16;
constexpr std::size_t kLoomRowChunk = 128;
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
    populated_ = kLoomHotImageBytes;
  }
  [[nodiscard]] std::size_t ImageCapacity() const { return capacity_; }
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
  /// The image to write a session's state to before Resume, empty when Loom is
  /// not up.
  [[nodiscard]] std::span<std::uint8_t> WritableImage() {
    std::scoped_lock lock(mutex_);
    if (!Start() || !usable_.load(std::memory_order_relaxed))
      return {};
    return {static_cast<std::uint8_t*>(map_), capacity_};
  }
  /// Continues from the first `held` tokens' state in the image.
  [[nodiscard]] std::span<const std::uint8_t> Resume(
      std::span<const std::int32_t> tokens, std::size_t held,
      std::size_t image_bytes) {
    return Run("RESUME", tokens, held, image_bytes);
  }

  void ClearResident() {
    std::scoped_lock lock(resident_mutex_);
    resident_.clear();
  }

private:
  void SetResident(std::span<const std::int32_t> tokens) {
    std::scoped_lock lock(resident_mutex_);
    resident_.assign(tokens.begin(), tokens.end());
  }

  void Populate(std::size_t bytes) {
    if (bytes > populated_) {
      constexpr std::size_t kPage = 4096;
      const auto from = populated_ / kPage * kPage;
      madvise(static_cast<std::uint8_t*>(map_) + from, bytes - from,
              MADV_POPULATE_READ);
      populated_ = bytes;
    }
  }

  [[nodiscard]] std::span<const std::uint8_t> Run(
      const char* command, std::span<const std::int32_t> tokens,
      std::size_t skip, std::size_t image_bytes = 0) {
    std::scoped_lock lock(mutex_);
    const bool extend = skip != 0 && image_bytes == 0;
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
    std::fprintf(to_child_, "%s %s %zu %s %zu %zu\n", command,
                 tokens_path.c_str(), sent.size(), image_path_.c_str(), skip,
                 image_bytes);
    std::fflush(to_child_);
    // The pages are mapped while the prompt runs.
    Populate(
        std::min(capacity_, rocm::Executor::LoomImageBytes(tokens.size())));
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
    Populate(bytes);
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
    constexpr int kLastRoot = 8;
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
    for (int root = kFirstRoot + 1; root <= kLastRoot; ++root) {
      ExportedRoot embedding_root;
      if (!ExportRoot(root, embedding_root))
        return;
      if (embedding_root.total == main_root.total) {
        close(embedding_root.fd);
        continue;
      }
      if (!rocm::SetExternalSecondRoot(embedding_root.fd, embedding_root.total,
                                       &error)) {
        std::fprintf(stderr, "[loom-share] second root import failed: %s\n",
                     error.c_str());
      }
      return;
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
    map_ = mmap(nullptr, capacity_, PROT_READ | PROT_WRITE, MAP_SHARED,
                image_fd_, 0);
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
  std::size_t populated_{kLoomHotImageBytes};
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

bool Session::ApplyDueLptune(std::string* error_msg) {
  if (!std::exchange(lptune_due_, false))
    return true;
  // Loom's copy of the state never sees the edit, so it cannot be continued.
  LoomSidecar::Get().ClearResident();
  return model_->executor_->ApplyLptune(*session_, error_msg);
}

void Session::ReleaseLoomImage() {
  LoomSidecar::Get().ReleaseImage();
}

std::size_t Session::LoomSentTokens(std::size_t prefix,
                                    std::size_t resident) const {
  return LoomPushes(prefix, resident)
             ? prefix - tokens_.size() + kLoomPushTokens
             : prefix - resident;
}

bool Session::LoomPushes(std::size_t prefix, std::size_t resident) const {
  return resident == 0 ||
         prefix - resident > prefix - tokens_.size() + kLoomPushTokens;
}

std::size_t Session::LoomTail() const noexcept {
  return std::min<std::size_t>(kLoomDraftTail,
                               model_->executor_->max_speculative());
}

bool Session::LoomContinues(std::span<const std::int32_t> prompt) const {
  const std::size_t loom_tail = LoomTail();
  if (!LoomSidecar::Get().Enabled() || tokens_.empty() ||
      !session_->VisionLayout().images.empty() ||
      prompt.size() <= tokens_.size() + loom_tail ||
      prompt.size() > LoomSidecar::Get().WholePromptTokens() ||
      !std::equal(tokens_.begin(), tokens_.end(), prompt.begin()))
    return false;
  const bool loom_whole = !MtpEnabled() && !D2Enabled();
  const std::size_t prefix =
      loom_whole ? prompt.size() : prompt.size() - loom_tail;
  const std::size_t resident =
      LoomSidecar::Get().ResidentPrefix(prompt.first(prefix));
  return LoomContinueIsFaster(LoomSentTokens(prefix, resident),
                              prompt.size() - tokens_.size());
}

void Session::SetLoomRouting(bool enabled) {
  LoomSidecar::Get().SetRouting(enabled);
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
    if (!model_->executor_->PrepareLoomGpuImport(
            *session_, image, LoomSidecar::Get().ImageCapacity(), tokens,
            &loom_payload_, prefix, &gpu_bytes, tokens_.size(), error_msg))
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
      .lookup = {},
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

bool Session::LoomPrefill(std::span<const std::int32_t> prompt,
                          std::size_t& common, bool* loom_tail) {
  *loom_tail = false;
  // Loom reads token IDs only.
  if (!session_->VisionLayout().images.empty())
    return false;
  const std::size_t min_tail = LoomTail();
  const bool loom_whole = !MtpEnabled() && !D2Enabled();
  const bool loom_continue = common > 0 && LoomContinues(prompt);
  constexpr std::size_t kLoomColdPrompt = 2048;
  if (!loom_continue &&
      !(common == 0 && tokens_.empty() && prompt.size() >= kLoomColdPrompt &&
        prompt.size() > min_tail && LoomSidecar::Get().Enabled()))
    return false;
  const std::size_t prefix =
      loom_whole ? prompt.size() : prompt.size() - min_tail;
  const auto loom_start = std::chrono::steady_clock::now();
  std::size_t pushed = 0;
  if (loom_continue && LoomPushes(prefix, LoomSidecar::Get().ResidentPrefix(
                                              prompt.first(prefix)))) {
    std::string push_error;
    pushed = model_->executor_->ExportLoomImage(
        *session_, LoomSidecar::Get().WritableImage(), tokens_,
        LoomSidecar::Get().ResidentPrefix(tokens_), &push_error);
    if (pushed == 0) {
      LoomSidecar::Get().ClearResident();
      std::fprintf(stderr, "[loom] state push failed (%s), using the engine\n",
                   push_error.c_str());
      return false;
    }
  }
  std::atomic<std::size_t> next_row{common};
  std::vector<std::jthread> row_threads;
  for (std::size_t i = 0; i < kLoomRowThreads; ++i) {
    row_threads.emplace_back([&](const std::stop_token& stop) {
      while (!stop.stop_requested()) {
        const std::size_t first = next_row.fetch_add(kLoomRowChunk);
        if (first >= prefix)
          return;
        model_->executor_->AdviseNgramRows(
            prompt, first, std::min(first + kLoomRowChunk, prefix));
      }
    });
  }
  // Taken first: the running job holds the sidecar's lock.
  const auto writable = LoomSidecar::Get().WritableImage();
  auto loom_job = std::async(std::launch::async, [&] {
    if (pushed != 0)
      return LoomSidecar::Get().Resume(prompt.first(prefix), tokens_.size(),
                                       pushed);
    return loom_continue ? LoomSidecar::Get().Extend(prompt.first(prefix))
                         : LoomSidecar::Get().Prefill(prompt.first(prefix));
  });
  // Growing the registration takes as long as the import: do it meanwhile.
  model_->executor_->ReserveLoomImage(writable, prefix);
  while (loom_job.wait_for(std::chrono::seconds(0)) !=
         std::future_status::ready) {
    const auto round_start = std::chrono::steady_clock::now();
    const auto& hook = core::WaitHook();
    const bool yielded = model_->executor_->RunYieldHook() || (hook && hook());
    if (!yielded || std::chrono::steady_clock::now() - round_start <
                        std::chrono::milliseconds(1))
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
  if (!imported) {
    std::fprintf(stderr,
                 "[loom] sidecar prefill failed (%s), using the engine\n",
                 import_error.c_str());
    if (!loom_continue || loom_import_committed_) {
      Reset();
      common = 0;
    }
    return false;
  }
  if (prefix == prompt.size() && !whole_logits) {
    std::fprintf(stderr,
                 "[loom] image carries no final row, using the engine\n");
    Reset();
    common = 0;
    return false;
  }
  common = prefix;
  *loom_tail = true;
  if (whole_logits && prefix == prompt.size()) {
    std::fprintf(stderr, "[loom] prefilled %zu tokens in %.1f ms, imported\n",
                 prefix, loom_ms);
    return true;
  }
  std::fprintf(stderr, "[loom] prefilled %zu tokens in %.1f ms, imported\n",
               prefix, loom_ms);
  return false;
}

}  // namespace gufo::models::qwen4exp
