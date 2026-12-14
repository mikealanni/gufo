#include <dlfcn.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/socket.h>
#include <unistd.h>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
extern "C" {
#include "embed/loom_text_embed.h"
}
static double Ms(std::chrono::steady_clock::time_point t) {
  return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t).count();
}
#define SYM(name) reinterpret_cast<decltype(&name)>(dlsym(h, #name))
int main(int argc, char** argv) {
  if (argc < 4) return 2;
  void* h = dlopen(argv[1], RTLD_NOW | RTLD_LOCAL);
  if (!h) { std::fprintf(stderr, "dlopen: %s\n", dlerror()); return 3; }
  auto open_ex = SYM(loom_text_embed_open_ex);
  auto layout = SYM(loom_text_embed_image_layout);
  auto begin = SYM(loom_text_embed_row_begin);
  auto prefill = SYM(loom_text_embed_row_prefill);
  auto pin = SYM(loom_text_embed_row_pin);
  auto exp = SYM(loom_text_embed_checkpoint_export);
  auto rel = SYM(loom_text_embed_checkpoint_release);
  auto row_end = SYM(loom_text_embed_row_end);
  auto row_reset = SYM(loom_text_embed_row_reset);
  auto position = SYM(loom_text_embed_row_position);
  loom_text_embed_options_ex_t o{};
  const std::size_t ctx = std::getenv("LOOM_CTX") ? std::strtoul(std::getenv("LOOM_CTX"), nullptr, 10) : 32768;
  o.struct_size = sizeof o;
  o.base.model_path = argv[2];
  o.base.preset = std::getenv("LOOM_PRESET") ? std::getenv("LOOM_PRESET") : "vision-mtp-32k";
  o.base.rows = 1;
  if (std::getenv("LOOM_MEM_BYTES")) o.base.memory_bytes = std::strtoull(std::getenv("LOOM_MEM_BYTES"), nullptr, 10);
  o.base.checkpoints = std::getenv("LOOM_CHECKPOINTS") ? std::strtoul(std::getenv("LOOM_CHECKPOINTS"), nullptr, 10) : 2;
  o.elastic = std::getenv("LOOM_NOELASTIC") ? 0 : 1;
  o.row_context = ctx;
  loom_text_embed_t* e = nullptr;
  char err[512] = {};
  if (open_ex(&o, &e, err, sizeof err)) { std::fprintf(stderr, "open: %s\n", err); return 4; }
  if (!std::strcmp(argv[3], "tokenize")) {
    auto tok = SYM(loom_text_embed_tokenize);
    FILE* f = std::fopen(argv[4], "rb");
    std::vector<char> text(1 << 26);
    const std::size_t len = std::fread(text.data(), 1, text.size(), f);
    std::fclose(f);
    std::vector<std::int32_t> ids(len + 16);
    std::size_t cnt = 0;
    if (tok(e, text.data(), len, 0, ids.data(), ids.size(), &cnt)) return 7;
    f = std::fopen(argv[5], "wb");
    std::fwrite(ids.data(), 4, cnt, f);
    std::fclose(f);
    std::printf("%zu tokens\n", cnt);
    return 0;
  }
  loom_text_embed_image_layout_t lay{};
  layout(e, &lay);
  const std::size_t cap = lay.fixed_bytes + lay.page_bytes * ((ctx + lay.block_size - 1) / lay.block_size);
  const char* shm = std::getenv("LOOM_SHM");
  int fd = open(shm, O_RDWR | O_CREAT | O_TRUNC, 0600);
  if (fd < 0 || ftruncate(fd, static_cast<off_t>(cap))) return 5;
  auto* map = static_cast<std::uint8_t*>(mmap(nullptr, cap, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0));
  if (map == MAP_FAILED) return 6;
  madvise(map, cap < (512ull << 20) ? cap : (512ull << 20), MADV_POPULATE_WRITE);
  std::printf("READY %zu\n", cap);
  std::fflush(stdout);
  char line[1024];
  std::vector<std::int32_t> tokens, resident;
  while (std::fgets(line, sizeof line, stdin)) {
    if (!std::strncmp(line, "QUIT", 4)) break;
    if (!std::strncmp(line, "EXPORT", 6)) {
      auto wexp = reinterpret_cast<int (*)(int*, std::uint64_t*, std::uint64_t*, std::uint64_t*)>(dlsym(h, "loom_text_embed_weights_export"));
      int efd = -1;
      std::uint64_t eoff = 0, elen = 0, etot = 0;
      int eidx = 0;
      std::sscanf(line, "EXPORT %d", &eidx);
      int erc;
      if (eidx == 0) {
        erc = wexp ? wexp(&efd, &eoff, &elen, &etot) : 9;
      } else {
        auto wroot = reinterpret_cast<int (*)(std::size_t, int*, std::uint64_t*, std::uint64_t*, std::uint64_t*)>(dlsym(h, "loom_text_embed_weights_export_root"));
        erc = wroot ? wroot(static_cast<std::size_t>(eidx), &efd, &eoff, &elen, &etot) : 9;
      }
      if (!erc) {
        char c = 0;
        iovec io{&c, 1};
        char buf[CMSG_SPACE(sizeof(int))] = {};
        msghdr m{};
        m.msg_iov = &io;
        m.msg_iovlen = 1;
        m.msg_control = buf;
        m.msg_controllen = sizeof buf;
        cmsghdr* cm = CMSG_FIRSTHDR(&m);
        cm->cmsg_level = SOL_SOCKET;
        cm->cmsg_type = SCM_RIGHTS;
        cm->cmsg_len = CMSG_LEN(sizeof(int));
        std::memcpy(CMSG_DATA(cm), &efd, sizeof(int));
        if (sendmsg(3, &m, 0) < 0) erc = 8;
      }
      std::printf("EXPORT %d %llu %llu %llu\n", erc, (unsigned long long)eoff, (unsigned long long)elen, (unsigned long long)etot);
      if (!erc) {
        auto wmap = reinterpret_cast<int (*)(std::size_t, const char**, std::uint64_t*, std::uint64_t*)>(dlsym(h, "loom_text_embed_weights_map"));
        const char* key = nullptr;
        std::uint64_t moff = 0, mlen = 0;
        for (std::size_t i = 0; eidx == 0 && wmap && !wmap(i, &key, &moff, &mlen); ++i)
          std::printf("T %llu %llu %s\n", (unsigned long long)moff, (unsigned long long)mlen, key);
        std::printf("ENDMAP\n");
      }
      std::fflush(stdout);
      continue;
    }
    char tp[512], ip[512], cmd[16];
    std::size_t n = 0;
    if (std::sscanf(line, "%15s %511s %zu %511s", cmd, tp, &n, ip) != 4 ||
        (std::strcmp(cmd, "PREFILL") && std::strcmp(cmd, "EXTEND"))) { std::printf("OK 1 0 0 0\n"); std::fflush(stdout); continue; }
    const bool extend = !std::strcmp(cmd, "EXTEND");
    if (extend && resident.empty()) { std::printf("OK 3 0 0 0\n"); std::fflush(stdout); continue; }
    tokens.resize(n);
    FILE* f = std::fopen(tp, "rb");
    if (!f || std::fread(tokens.data(), 4, n, f) != n) { if (f) std::fclose(f); std::printf("OK 2 0 0 0\n"); std::fflush(stdout); continue; }
    std::fclose(f);
    const auto t0 = std::chrono::steady_clock::now();
    int rc = 0;
    if (extend) {
      if (position(e, 0) != resident.size()) rc = 3;
      if (!rc) rc = begin(e, 0, nullptr, resident.size() + n, 0);
    } else {
      rc = begin(e, 0, nullptr, n, 1);
    }
    if (!rc) rc = prefill(e, 0, tokens.data(), n);
    if (rc) std::fprintf(stderr, "prefill rc=%d: %s\n", rc, SYM(loom_text_embed_error)(e));
    const double pf = Ms(t0);
    const auto t1 = std::chrono::steady_clock::now();
    std::size_t bytes = 0;
    if (!rc) {
      if (extend) resident.insert(resident.end(), tokens.begin(), tokens.end());
      else resident = tokens;
      loom_text_embed_checkpoint_t* cp = nullptr;
      rc = pin(e, 0, &cp);
      if (!rc) {
        loom_text_embed_checkpoint_info_t info{};
        rc = exp(e, cp, map, cap, &bytes, &info);
        rel(e, cp);
      }
    }
    const double ex = Ms(t1);
    row_end(e, 0);
    if (rc) { row_reset(e, 0); resident.clear(); }
    std::printf("OK %d %.2f %.2f %zu\n", rc, pf, ex, bytes);
    std::fflush(stdout);
  }
  return 0;
}
