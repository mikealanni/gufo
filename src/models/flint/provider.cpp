#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <functional>
#include <gufo/ext/generated/flint_constants.hpp>
#include <gufo/ext/registry.hpp>
#include <gufo/ext/sampling.hpp>
#include <gufo/ext/text.hpp>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "src/families/qwen/text/tokenizer.hpp"
#include "src/models/flint/chat_template.hpp"
#include "src/models/flint/gpu/engine.hpp"
#include "src/models/flint/runtime/config.hpp"
#include "src/models/qwen/hip/dflash.hpp"
#include "src/models/qwen4exp_legacy/legacy_runner.hpp"
#include "src/models/qwen4exp_legacy/mtp_sampling.hpp"

namespace gufo::models::flint {
namespace {

using gpu::Model;
using gpu::Session;
namespace qfn = qwen4exp_legacy;

qfn::MtpProposal FlintDflashProposal(std::span<const sampling::TokenId> ids,
                                     std::span<const float> probabilities,
                                     sampling::TokenId token) {
  constexpr std::uint32_t kUnits = 1U << 24;
  qfn::MtpProposal proposal;
  if (ids.empty() || ids.size() > qfn::kMtpCandidates ||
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
  std::array<std::uint32_t, qfn::kMtpCandidates> mass{};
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
    return {};
  }
  proposal.token = token;
  proposal.probability = static_cast<float>(selected);
  return proposal;
}

class FlintSession final : public qwen4exp_legacy::LegacySession {
public:
  FlintSession(std::shared_ptr<Model> model,
               std::shared_ptr<tokenization::QwenTokenizer> tokenizer,
               std::uint32_t max_context, std::uint32_t max_draft_tokens,
               bool use_draft)
      : model_(std::move(model)),
        tokenizer_(std::move(tokenizer)),
        session_(model_->CreateSession(max_context + Session::kMaxVerifyRows)),
        max_context_(max_context),
        max_draft_tokens_(max_draft_tokens),
        use_draft_(use_draft) {
    if (session_ == nullptr) {
      throw std::runtime_error("failed to create a Flint session");
    }
  }

  bool Append(std::span<const std::int32_t> tokens,
              std::string* error) override {
    return session_->Append(tokens, error);
  }
  std::span<const float> Logits() const override { return session_->Logits(); }
  std::uint32_t Position() const override { return session_->Position(); }
  std::uint32_t Capacity() const override { return session_->Capacity(); }
  void Reset() override { session_->Reset(); }
  std::size_t AllocatedBytes() const override {
    return session_->AllocatedBytes();
  }
  bool CanSnapshot() const override { return true; }
  std::size_t SnapshotBytes() const override {
    return session_->SnapshotBytes();
  }
  bool SaveSnapshot(std::span<std::uint8_t> out,
                    std::string* error) const override {
    return session_->SaveSnapshot(out, error);
  }
  bool RestoreSnapshot(std::span<const std::uint8_t> payload,
                       std::string* error) override {
    return session_->RestoreSnapshot(payload, error);
  }

  std::optional<ext::TextDecodeStep> DecodeStep(
      std::size_t max_tokens, sampling::SamplerState& sampler) const {
    if (!use_draft_ || max_tokens == 1 || session_->Position() >= max_context_)
      return std::nullopt;
    if (max_tokens == 0)
      throw std::invalid_argument(
          "Flint decode budget must be at least one token");
    const std::size_t room = max_context_ - session_->Position();
    const std::size_t cap = std::min<std::size_t>(
        {max_tokens, room, static_cast<std::size_t>(max_draft_tokens_) + 1,
         static_cast<std::size_t>(Session::kMaxVerifyRows)});
    if (cap <= 1)
      return std::nullopt;

    sampling::SamplerState working = sampler;
    const std::uint64_t rng_before = working.rng_state();
    const auto logits = session_->Logits();
    if (logits.empty())
      throw std::runtime_error("Flint token selection has no logits");
    const auto is_stop = [&](std::int32_t token) {
      return tokenizer_->IsStopToken(static_cast<tokenization::TokenId>(token));
    };
    const std::int32_t anchor =
        static_cast<std::int32_t>(working.Sample(logits));
    if (is_stop(anchor))
      return ext::TextDecodeStep{.selections = {}, .stop = true};

    const auto base = session_->Position();
    const bool sampled = working.config().uses_random_sampling();
    std::vector<std::int32_t> chain{anchor};
    std::vector<qfn::MtpProposal> proposals;
    bool speculative = false;
    auto* executor = session_->DflashExecutor();
    if (session_->DflashReady() && executor != nullptr) {
      const std::uint32_t want = static_cast<std::uint32_t>(cap - 1);
      const auto selector =
          model_->DflashModel()->GetDFlashConfig().selector_top_k;
      std::uint64_t draft_rng = rng_before;
      std::vector<float> uniforms;
      std::vector<sampling::TokenId> candidate_ids;
      std::vector<float> candidate_probabilities;
      if (sampled) {
        draft_rng = sampling::NextRandom(working.mutable_rng_state());
        uniforms.reserve(want);
        for (std::uint32_t row = 0; row < want; ++row)
          uniforms.push_back(static_cast<float>(sampling::Uniform(&draft_rng)));
      }
      std::vector<tokenization::TokenId> drafted;
      try {
        drafted = executor->ForwardBlock(
            static_cast<tokenization::TokenId>(anchor), base, want,
            sampled ? working.config().temperature : 0.0F, uniforms, nullptr,
            sampled ? &candidate_ids : nullptr,
            sampled ? &candidate_probabilities : nullptr);
      } catch (const std::exception&) {
        drafted.clear();
      }
      bool complete = !drafted.empty() && (!sampled || selector != 0);
      if (complete && sampled) {
        complete = drafted.size() * selector == candidate_ids.size() &&
                   candidate_ids.size() == candidate_probabilities.size();
        for (std::size_t row = 0; complete && row < drafted.size(); ++row) {
          auto proposal = FlintDflashProposal(
              std::span(candidate_ids).subspan(row * selector, selector),
              std::span(candidate_probabilities)
                  .subspan(row * selector, selector),
              static_cast<sampling::TokenId>(drafted[row]));
          complete =
              proposal.size != 0 &&
              proposal.token == static_cast<sampling::TokenId>(drafted[row]);
          if (complete)
            proposals.push_back(proposal);
        }
      }
      if (complete && drafted.size() <= cap - 1) {
        for (const auto token : drafted)
          chain.push_back(static_cast<std::int32_t>(token));
        speculative = true;
      }
    }
    if (!speculative) {
      working.SetRngState(rng_before);
      working.DeferSample(static_cast<sampling::TokenId>(anchor));
      sampler.CopyDrawStateFrom(working);
      std::string error;
      if (!const_cast<FlintSession*>(this)->Append(
              std::span<const std::int32_t>(&anchor, 1), &error))
        throw std::runtime_error("Flint decode failed: " + error);
      return ext::TextDecodeStep{
          .selections = {{.stop = false,
                          .token = static_cast<ext::TextRunnerToken>(anchor),
                          .piece = tokenizer_->DecodeTokenCopy(
                              static_cast<tokenization::TokenId>(anchor))}},
          .stop = false};
    }

    std::string error;
    if (!session_->AppendAll(chain, &error))
      throw std::runtime_error("Flint speculative decode failed: " + error);
    working.Accept(static_cast<sampling::TokenId>(anchor));
    const auto k = static_cast<std::uint32_t>(chain.size());
    std::uint32_t keep = 1;
    std::optional<std::int32_t> correction;
    bool stop = false;
    while (keep < k) {
      const auto row = session_->Logits(keep - 1);
      if (sampled) {
        const auto verified =
            qfn::VerifyMtpProposal(row, proposals[keep - 1], working);
        const auto token = static_cast<std::int32_t>(verified.token);
        if (is_stop(token)) {
          stop = true;
          break;
        }
        if (!verified.accepted) {
          correction = token;
          break;
        }
        working.Accept(verified.token);
        ++keep;
        continue;
      }
      const auto decision =
          qfn::VerifyDraft(row, chain[keep], working, is_stop);
      if (decision != qfn::DraftDecision::kAccept) {
        stop = decision == qfn::DraftDecision::kStop;
        break;
      }
      ++keep;
    }
    if (!session_->CommitDflash(k, keep, &error))
      throw std::runtime_error("Flint DFlash commit failed: " + error);
    if (correction.has_value() && !stop)
      working.DeferSample(static_cast<sampling::TokenId>(*correction));
    sampler.CopyDrawStateFrom(working);

    ext::TextDecodeStep step;
    step.stop = stop;
    step.draft_rounds = 1;
    step.draft_tokens = k - 1;
    step.draft_accepted_tokens = keep - 1;
    step.selections.reserve(keep);
    for (std::uint32_t i = 0; i < keep; ++i) {
      step.selections.push_back(
          {.stop = false,
           .token = static_cast<ext::TextRunnerToken>(chain[i]),
           .piece = tokenizer_->DecodeTokenCopy(
               static_cast<tokenization::TokenId>(chain[i]))});
    }
    return step;
  }

private:
  std::shared_ptr<Model> model_;
  std::shared_ptr<tokenization::QwenTokenizer> tokenizer_;
  std::unique_ptr<Session> session_;
  std::uint32_t max_context_;
  std::uint32_t max_draft_tokens_;
  bool use_draft_;
};

std::vector<ext::TextRunnerToken> Tokenize(
    const std::shared_ptr<tokenization::QwenTokenizer>& tokenizer,
    std::string_view text) {
  const auto tokens = tokenizer->Encode(text);
  return {tokens.begin(), tokens.end()};
}

std::string Decode(
    const std::shared_ptr<tokenization::QwenTokenizer>& tokenizer,
    std::span<const ext::TextRunnerToken> tokens) {
  return tokenizer->Decode(
      std::span<const tokenization::TokenId>(tokens.data(), tokens.size()));
}

std::optional<std::vector<ext::TextRunnerToken>> RenderChatTokens(
    const std::shared_ptr<tokenization::QwenTokenizer>& tokenizer,
    const ext::ChatRequest& request) {
  ChatTemplateOptions options;
  options.enable_thinking = request.reasoning.enabled.value_or(false);
  const auto text = ::gufo::models::flint::RenderChat(request.messages,
                                                      request.tools, options);
  return Tokenize(tokenizer, text);
}

std::shared_ptr<ext::TextModelRunner> CreateRunner(
    const ext::TextRunnerOptions& options, std::string* error) {
  auto created =
      tokenization::QwenTokenizer::CreateFromGguf(*options.reader, error);
  if (!created) {
    return nullptr;
  }
  std::shared_ptr<tokenization::QwenTokenizer> tokenizer = std::move(created);

  gpu::EngineOptions engine_options;
  const bool use_draft =
      options.speculative.backend == ext::TextSpeculativeBackend::kDFlash;
  if (use_draft)
    engine_options.dflash_model_path = options.speculative.draft_model_path;
  auto model = Model::Load(options.model_path, engine_options, error);
  if (!model) {
    return nullptr;
  }
  const auto& config = model->config();
  const std::uint32_t max_context =
      options.max_context != 0 ? options.max_context : config.context_length;
  if (max_context == 0) {
    if (error != nullptr) {
      *error = "Flint context length is unknown";
    }
    return nullptr;
  }
  const std::uint32_t max_draft_tokens = std::min<std::uint32_t>(
      options.speculative.max_draft_tokens, Session::kMaxVerifyRows - 1);
  const bool drafting = use_draft && model->HasDflash();

  qwen4exp_legacy::LegacyRunnerSettings settings;
  settings.model_id = "Flint";
  settings.state_abi = "flint-rocm-session-v1";
  settings.max_context = max_context;
  settings.vocab_size = config.vocab_size;
  settings.prefill_chunk = 8192;
  settings.max_snapshot_bytes = model->SnapshotBytes(max_context);
  settings.multi_token_decode = drafting;
  settings.final_token_advance_required = false;
  settings.per_request_state_bytes =
      model->SessionBytes(max_context) + settings.max_snapshot_bytes;
  settings.compatibility_identity =
      qwen4exp_legacy::LegacyCompatibilityIdentity(
          settings.state_abi, max_context,
          options.disk_cache.model_artifact_fingerprint,
          options.disk_cache.draft_model_artifact_fingerprint, drafting,
          max_draft_tokens);
  settings.make_session = [model, tokenizer, max_context, max_draft_tokens,
                           drafting] {
    return std::make_unique<FlintSession>(model, tokenizer, max_context,
                                          max_draft_tokens, drafting);
  };
  settings.speculative_decode = [](qwen4exp_legacy::LegacySession& session,
                                   std::size_t max_tokens,
                                   sampling::SamplerState& sampler, bool) {
    return static_cast<FlintSession&>(session).DecodeStep(max_tokens, sampler);
  };
  settings.tool_dialect_id = "flint";
  settings.tokenize = [tokenizer](std::string_view text) {
    return Tokenize(tokenizer, text);
  };
  settings.decode = [tokenizer](std::span<const ext::TextRunnerToken> tokens) {
    return Decode(tokenizer, tokens);
  };
  settings.render = [tokenizer](const ext::ChatRequest& request) {
    return RenderChatTokens(tokenizer, request);
  };
  settings.initial_output_state = [](const ext::ChatRequest& request) {
    return request.reasoning.enabled.value_or(false)
               ? ext::InitialOutputState::kReasoning
               : ext::InitialOutputState::kContent;
  };
  const auto stop_tokens = qwen4exp_legacy::StopTokens(*options.reader);
  settings.is_stop = [tokenizer, stop_tokens](ext::TextRunnerToken token) {
    return tokenizer->IsStopToken(token) ||
           std::find(stop_tokens.begin(), stop_tokens.end(),
                     static_cast<std::int32_t>(token)) != stop_tokens.end();
  };
  sampling::TextSamplingValues values;
  values.temperature = 1.0F;
  values.top_k = 20;
  values.top_p = 0.95F;
  settings.sampling_defaults =
      sampling::TextSamplingDefaults{values, values, values};

  return std::make_shared<qwen4exp_legacy::LegacyTextRunner>(
      std::move(settings));
}

}  // namespace
bool ProbeFlintGguf(const core::GgufReader& reader) {
  return reader.GetMetadataString("general.architecture") ==
         std::optional<std::string_view>{"flint"};
}

}  // namespace gufo::models::flint

void flint_provider_register(gufo::ext::Registry& registry) {
  registry.AddProvider(gufo::ext::generated::extension_flint::kProvider_flint);
  registry.AddTextProvider({
      .id = "flint",
      .probe_gguf = &gufo::models::flint::ProbeFlintGguf,
      .create = &gufo::models::flint::CreateRunner,
  });
}
