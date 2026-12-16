#include <gufo/ext/generated/inkling_constants.hpp>
#include <gufo/ext/registry.hpp>
#include <gufo/ext/text.hpp>

#include "src/models/inkling/probe.hpp"

#if defined(ENGINE_ENABLE_HIP)
#include "src/models/inkling/runner.hpp"
#endif

void inkling_provider_register(gufo::ext::Registry& registry) {
  const auto& provider =
      gufo::ext::generated::extension_inkling::kProvider_inkling;
  registry.AddProvider(provider);
#if defined(ENGINE_ENABLE_HIP)
  registry.AddTextProvider({
      .id = provider.id,
      .probe = &gufo::models::inkling::ProbeInkling,
      .probe_gguf = &gufo::models::inkling::ProbeInklingGguf,
      .create = &gufo::models::inkling::CreateInklingTextRunner,
      // NVFP4 (ggml type 40) is unsized to core; the extension sizes it.
      .accepts_unsized_tensors = true,
      .speculative_defaults = {{.backend = "dflash2",
                                .max_draft_tokens = 7,
                                .min_draft_tokens = 1}},
  });
#endif
}
