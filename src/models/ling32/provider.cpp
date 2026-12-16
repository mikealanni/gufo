#include <gufo/ext/generated/ling32_constants.hpp>
#include <gufo/ext/registry.hpp>

#include "src/models/ling32/probe.hpp"

void ling32_provider_register(gufo::ext::Registry& registry) {
  registry.AddProvider(gufo::ext::generated::extension_ling32::kProvider_ling32);
}
