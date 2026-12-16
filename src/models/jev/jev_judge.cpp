#include "src/models/jev/jev_judge.hpp"

#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <optional>
#include <string>
#include <vector>

#include "gufo/ext/gguf_reader.hpp"
#include "src/models/d1/judge.hpp"
#include "src/models/lfm3/decision_forward.hpp"
#include "src/models/lfm3/weights.hpp"

namespace gufo::models::jev {
namespace {

/// The local judge when GUFO_JEV_MODEL names none: the machine's d1 snapshot.
constexpr const char* kDefaultJevModel =
    "/mnt/raid0/user_cache/huggingface/gufo-models/d1-2b/d1-2B-Q8_0.gguf";
/// One decision pass packs at most this many prompt tokens.
constexpr std::uint32_t kJevMaxTokens = 512;

std::string JsonEscape(std::string_view text) {
  static constexpr char kHex[] = "0123456789abcdef";
  std::string out;
  out.reserve(text.size() + 16);
  for (const char c : text) {
    switch (c) {
      case '"':
        out += "\\\"";
        break;
      case '\\':
        out += "\\\\";
        break;
      case '\n':
        out += "\\n";
        break;
      case '\r':
        out += "\\r";
        break;
      case '\t':
        out += "\\t";
        break;
      case '\b':
        out += "\\b";
        break;
      case '\f':
        out += "\\f";
        break;
      default:
        if (static_cast<unsigned char>(c) < 0x20) {
          out += "\\u00";
          out += kHex[static_cast<unsigned char>(c) >> 4];
          out += kHex[static_cast<unsigned char>(c) & 0xF];
        } else {
          out += c;
        }
    }
  }
  return out;
}

/// One question to the machine's guard (GUFO_JEV_PORT); empty verdict on any
/// failure, which the callers read as "no answer".
JevVerdict AskGuard(int port, std::string_view question,
                    std::string_view context) {
  JevVerdict verdict;
  const int fd = ::socket(AF_INET, SOCK_STREAM, 0);
  if (fd < 0)
    return verdict;
  timeval tv{.tv_sec = 5, .tv_usec = 0};
  ::setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
  ::setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
  sockaddr_in addr{};
  addr.sin_family = AF_INET;
  addr.sin_port = htons(static_cast<std::uint16_t>(port));
  ::inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr);
  if (::connect(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0) {
    ::close(fd);
    return verdict;
  }
  const std::string payload = "{\"question\":\"" + JsonEscape(question) +
                              "\",\"context\":\"" + JsonEscape(context) + "\"}";
  const std::string request =
      "POST /jev-guard/judge HTTP/1.1\r\nHost: 127.0.0.1\r\n"
      "Content-Type: application/json\r\nConnection: close\r\n"
      "Content-Length: " +
      std::to_string(payload.size()) + "\r\n\r\n" + payload;
  if (::send(fd, request.data(), request.size(), MSG_NOSIGNAL) !=
      static_cast<ssize_t>(request.size())) {
    ::close(fd);
    return verdict;
  }
  std::string reply;
  std::array<char, 2048> buf{};
  for (ssize_t n; (n = ::recv(fd, buf.data(), buf.size(), 0)) > 0;)
    reply.append(buf.data(), static_cast<std::size_t>(n));
  ::close(fd);
  const auto number = [&reply](const char* key) {
    const auto pos = reply.find(key);
    return pos == std::string::npos
               ? 0.0F
               : std::strtof(reply.c_str() + pos + std::strlen(key), nullptr);
  };
  verdict.yes = number("\"yes\":");
  verdict.no = number("\"no\":");
  return verdict;
}

JevForwardFactory& Factory() {
  static JevForwardFactory factory;
  return factory;
}

}  // namespace

void SetJevForwardFactory(JevForwardFactory factory) {
  Factory() = std::move(factory);
}

struct JevJudge::Impl {
  /// 0 asks no guard; a port is the machine's guard.
  int guard_port{0};
  std::unique_ptr<const core::GgufReader> reader;
  std::optional<lfm3::Weights> weights;
  std::unique_ptr<d1::Judge> judge;
  mutable std::mutex mutex;
};

JevJudge::JevJudge(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}

JevJudge::~JevJudge() = default;

std::unique_ptr<JevJudge> JevJudge::Create(std::string* error,
                                           std::string* note) {
  auto impl = std::make_unique<Impl>();
  if (const char* port_env = std::getenv("GUFO_JEV_PORT");
      port_env != nullptr && *port_env != '\0') {
    char* end = nullptr;
    const long port = std::strtol(port_env, &end, 10);
    if (end == port_env || *end != '\0' || port <= 0 || port > 65535) {
      *error = "GUFO_JEV_PORT is not a port: ";
      *error += port_env;
      return nullptr;
    }
    impl->guard_port = static_cast<int>(port);
    if (note != nullptr)
      *note = "guard=" + std::to_string(port);
    return std::unique_ptr<JevJudge>(new JevJudge(std::move(impl)));
  }
  const char* env = std::getenv("GUFO_JEV_MODEL");
  const std::string path =
      env != nullptr && *env != '\0' ? std::string(env) : kDefaultJevModel;
  impl->reader = core::GgufReader::OpenFile(path, error);
  if (!impl->reader)
    return nullptr;
  const auto architecture =
      impl->reader->GetMetadataString("general.architecture");
  if (!architecture.has_value() || *architecture != "lfm3") {
    *error = "judge model is not an lfm3 decision model: " + path;
    return nullptr;
  }
  impl->weights = lfm3::Weights::Bind(*impl->reader, error);
  if (!impl->weights)
    return nullptr;
  const lfm3::Weights* bound = &*impl->weights;
  d1::Judge::ForwardFn npu_forward;
  if (const char* flag = std::getenv("GUFO_JEV_NPU");
      (flag == nullptr || std::string_view(flag) != "0") && Factory()) {
    std::string npu_error;
    npu_forward = Factory()(*impl->reader, &npu_error);
    if (!npu_forward && note != nullptr)
      *note = "npu unavailable (" + npu_error + "), ";
  }
  const std::string npu_note = note != nullptr ? *note : std::string();
  impl->judge = d1::Judge::Create(
      *impl->reader,
      npu_forward ? npu_forward : d1::Judge::ForwardFn(
      [bound](std::span<const std::uint32_t> tokens,
              std::span<const std::int32_t> groups,
              std::span<const std::uint32_t> sequences,
              std::span<const std::uint32_t> slots,
              std::span<const std::uint32_t> vocabulary,
              std::span<float> logits) {
        // Oracle: run every packed sequence on its own, then concatenate.
        const std::size_t seq_count = sequences.empty() ? 1 : sequences.size();
        std::size_t slot_at = 0;
        for (std::size_t q = 0; q < seq_count; ++q) {
          const std::size_t lo = sequences.empty() ? 0 : sequences[q];
          const std::size_t hi = (!sequences.empty() && q + 1 < seq_count)
                                     ? sequences[q + 1]
                                     : tokens.size();
          std::vector<std::uint32_t> own_slots;
          while (slot_at + own_slots.size() < slots.size() &&
                 slots[slot_at + own_slots.size()] < hi)
            own_slots.push_back(slots[slot_at + own_slots.size()] - lo);
          const auto out = lfm3::DecisionForward(
              *bound, tokens.subspan(lo, hi - lo),
              groups.empty() ? groups : groups.subspan(lo, hi - lo), own_slots,
              vocabulary);
          std::copy(out.begin(), out.end(),
                    logits.begin() + slot_at * vocabulary.size());
          slot_at += own_slots.size();
        }
        return true;
      }),
      kJevMaxTokens, error);
  if (!impl->judge)
    return nullptr;
  if (note != nullptr)
    *note = npu_note + "model=" + path +
            (npu_forward ? " backbone=npu" : " oracle=host");
  return std::unique_ptr<JevJudge>(new JevJudge(std::move(impl)));
}

JevVerdict JevJudge::Answer(std::string_view question,
                            std::string_view context) const {
  const std::pair<std::string_view, std::string_view> item{question, context};
  const auto items =
      std::span<const std::pair<std::string_view, std::string_view>>(&item, 1);
  const auto verdicts = AnswerBatch(items);
  return verdicts.empty() ? JevVerdict{} : verdicts.front();
}

std::vector<JevVerdict> JevJudge::AnswerBatch(
    std::span<const std::pair<std::string_view, std::string_view>> items)
    const {
  std::lock_guard<std::mutex> lock(impl_->mutex);
  std::vector<JevVerdict> verdicts;
  verdicts.reserve(items.size());
  if (impl_->guard_port != 0) {
    for (const auto& [question, context] : items)
      verdicts.push_back(AskGuard(impl_->guard_port, question, context));
    return verdicts;
  }
  if (impl_->judge) {
    for (const auto verdict : impl_->judge->Answer(items))
      verdicts.push_back({verdict.yes, verdict.no});
  }
  return verdicts;
}

}  // namespace gufo::models::jev