#include <gufo/ext/generated/laguna_constants.hpp>
#include <gufo/ext/registry.hpp>

void laguna_provider_register(gufo::ext::Registry& registry) {
  registry.AddProvider(
      gufo::ext::generated::extension_laguna::kProvider_laguna);
}
