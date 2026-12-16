#include <gufo/ext/generated/ling32_constants.hpp>
#include <gufo/ext/registry.hpp>
#include <gufo/ext/text.hpp>

#include "src/models/ling32/probe.hpp"

#if defined(ENGINE_ENABLE_HIP)
#include "src/models/ling32/runner.hpp"
#endif

void ling32_provider_register(gufo::ext::Registry& registry) {
  const auto& provider =
      gufo::ext::generated::extension_ling32::kProvider_ling32;
  registry.AddProvider(provider);
#if defined(ENGINE_ENABLE_HIP)
  registry.AddTextProvider({
      .id = provider.id,
      .probe = &gufo::models::ling32::ProbeLing32,
      .probe_gguf = &gufo::models::ling32::ProbeLing32Gguf,
      .create = &gufo::models::ling32::CreateLing32TextRunner,
      .speculative_defaults = {{.backend = "mtp",
                                .max_draft_tokens = 2,
                                .min_draft_tokens = 1}},
  });
#endif
}
