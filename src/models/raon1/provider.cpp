#include <gufo/ext/generated/raon1_constants.hpp>
#include <gufo/ext/registry.hpp>

#include "src/models/raon1/probe.hpp"

void raon1_provider_register(gufo::ext::Registry& registry) {
  registry.AddProvider(gufo::ext::generated::extension_raon1::kProvider_raon1);
}
