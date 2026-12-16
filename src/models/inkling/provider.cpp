#include <gufo/ext/generated/inkling_constants.hpp>
#include <gufo/ext/registry.hpp>

#include "src/models/inkling/probe.hpp"

void inkling_provider_register(gufo::ext::Registry& registry) {
  registry.AddProvider(gufo::ext::generated::extension_inkling::kProvider_inkling);
}
