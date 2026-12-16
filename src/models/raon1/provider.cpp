#include <gufo/ext/generated/raon1_constants.hpp>
#include <gufo/ext/registry.hpp>
#include <gufo/ext/text.hpp>

#include "src/models/raon1/probe.hpp"

#if defined(ENGINE_ENABLE_HIP)
#include "src/models/raon1/runner.hpp"
#endif

void raon1_provider_register(gufo::ext::Registry& registry) {
  const auto& provider = gufo::ext::generated::extension_raon1::kProvider_raon1;
  registry.AddProvider(provider);
#if defined(ENGINE_ENABLE_HIP)
  registry.AddTextProvider({
      .id = provider.id,
      .probe = &gufo::models::raon1::ProbeRaon1,
      .probe_gguf = &gufo::models::raon1::ProbeRaon1Gguf,
      .create = &gufo::models::raon1::CreateRaon1TextRunner,
  });
#endif
}
