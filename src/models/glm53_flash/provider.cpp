#include <gufo/ext/generated/glm53_flash_constants.hpp>
#include <gufo/ext/registry.hpp>

void glm53_flash_provider_register(gufo::ext::Registry& registry) {
  registry.AddProvider(
      gufo::ext::generated::extension_glm53_flash::kProvider_glm53_flash);
}
