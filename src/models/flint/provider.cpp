#include <gufo/ext/generated/flint_constants.hpp>
#include <gufo/ext/registry.hpp>

void flint_provider_register(gufo::ext::Registry& registry) {
  registry.AddProvider(
      gufo::ext::generated::extension_flint::kProvider_flint);
}
