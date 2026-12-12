#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <iterator>
#include <string>
#include <vector>

#include "src/core/sampling.hpp"
#include "src/models/qwen38_flash_next/engine.hpp"

namespace qfn = gufo::models::qwen38_flash_next;
namespace sampling = gufo::sampling;

namespace {
double Millis(std::chrono::steady_clock::time_point start) {
  return std::chrono::duration<double, std::milli>(
             std::chrono::steady_clock::now() - start)
      .count();
}
std::vector<std::uint8_t> ReadAll(const std::string& path) {
  std::ifstream f(path, std::ios::binary);
  return {std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>()};
}
}  // namespace

int main(int argc, char** argv) {
  std::string model_path, tokens_path, snap_path, mode, sidecar, loom_lib,
      loom_pkg;
  std::size_t prefix = 0, total = 0, decode = 32, repeat = 1, nll_tokens = 0;
  std::string dump_path;
  for (int i = 1; i + 1 < argc; i += 2) {
    const std::string k = argv[i];
    const std::string v = argv[i + 1];
    if (k == "--model")
      model_path = v;
    else if (k == "--tokens")
      tokens_path = v;
    else if (k == "--snap")
      snap_path = v;
    else if (k == "--sidecar")
      sidecar = v;
    else if (k == "--loom-lib")
      loom_lib = v;
    else if (k == "--loom-pkg")
      loom_pkg = v;
    else if (k == "--mode")
      mode = v;
    else if (k == "--prefix")
      prefix = std::stoul(v);
    else if (k == "--total")
      total = std::stoul(v);
    else if (k == "--decode")
      decode = std::stoul(v);
    else if (k == "--repeat")
      repeat = std::stoul(v);
    else if (k == "--nll")
      nll_tokens = std::stoul(v);
    else if (k == "--dump")
      dump_path = v;
  }
  try {
    std::string error;
    auto model = qfn::Model::Load(model_path, {.max_context = 32768}, &error);
    if (!model) {
      std::cerr << "load: " << error << "\n";
      return 1;
    }
    const auto raw = ReadAll(tokens_path);
    std::vector<std::int32_t> tokens(raw.size() / 4);
    std::memcpy(tokens.data(), raw.data(), tokens.size() * 4);
    auto session = model->CreateSession(
        gufo::core::SessionMode::kAutoregressive, 32768, &error);
    if (!session) {
      std::cerr << "session: " << error << "\n";
      return 1;
    }
    if (mode == "dump") {
      auto t0 = std::chrono::steady_clock::now();
      if (!session->Sync(std::span(tokens).first(prefix), &error)) {
        std::cerr << error << "\n";
        return 1;
      }
      std::printf("prefill %zu tokens %.1f ms\n", prefix, Millis(t0));
      auto snap = session->SaveSnapshot(&error);
      if (!snap) {
        std::cerr << error << "\n";
        return 1;
      }
      std::vector<std::uint8_t> payload(snap->SizeBytes());
      if (!snap->CopyTo(payload)) {
        std::cerr << "copy\n";
        return 1;
      }
      std::ofstream(snap_path, std::ios::binary)
          .write(reinterpret_cast<const char*>(payload.data()), payload.size());
      std::printf("snapshot %zu bytes\n", payload.size());
      return 0;
    }
    if (mode == "dumpimp") {
      const auto image = ReadAll(snap_path + ".img");
      if (!session->ImportLoomImage(image, std::span(tokens).first(prefix),
                                    &error)) {
        std::cerr << "import: " << error << "\n";
        return 1;
      }
      auto snap = session->SaveSnapshot(&error);
      if (!snap) {
        std::cerr << error << "\n";
        return 1;
      }
      std::vector<std::uint8_t> payload(snap->SizeBytes());
      if (!snap->CopyTo(payload)) {
        std::cerr << "copy\n";
        return 1;
      }
      std::ofstream(snap_path, std::ios::binary)
          .write(reinterpret_cast<const char*>(payload.data()), payload.size());
      return 0;
    }
    if (mode == "import" && repeat > 1) {
      const auto payload = ReadAll(snap_path);
      for (std::size_t r = 0; r < repeat; ++r) {
        auto t0 = std::chrono::steady_clock::now();
        if (!session->RestoreSnapshot(std::span<const std::uint8_t>(payload),
                                      &error)) {
          std::cerr << "restore: " << error << "\n";
          return 1;
        }
        const double restore_ms = Millis(t0);
        auto t1 = std::chrono::steady_clock::now();
        if (!session->Sync(std::span(tokens).first(total), &error)) {
          std::cerr << error << "\n";
          return 1;
        }
        std::printf("rep %zu restore %.1f ms tail-sync %.1f ms\n", r,
                    restore_ms, Millis(t1));
      }
      return 0;
    }
    if (mode == "e2e") {
      int to_child[2], from_child[2];
      if (pipe(to_child) || pipe(from_child))
        return 1;
      const pid_t pid = fork();
      if (pid == 0) {
        dup2(to_child[0], 0);
        dup2(from_child[1], 1);
        close(to_child[1]);
        close(from_child[0]);
        execl(sidecar.c_str(), sidecar.c_str(), loom_lib.c_str(),
              loom_pkg.c_str(), "serve", (char*)nullptr);
        _exit(127);
      }
      close(to_child[0]);
      close(from_child[1]);
      FILE* in = fdopen(from_child[0], "r");
      FILE* out = fdopen(to_child[1], "w");
      char line[512];
      if (!fgets(line, sizeof line, in)) {
        std::cerr << "sidecar died\n";
        return 1;
      }
      std::printf("sidecar: %s", line);
      std::size_t shm_cap = 0;
      std::sscanf(line, "READY %zu", &shm_cap);
      const std::string shm_path = "/dev/shm/gufo_loom_image";
      const int shm_fd = open(shm_path.c_str(), O_RDONLY);
      void* shm_map = mmap(nullptr, shm_cap, PROT_READ,
                           MAP_SHARED | MAP_POPULATE, shm_fd, 0);
      close(shm_fd);
      const std::string shm_tok = "/dev/shm/gufo_loom_tokens",
                        shm_img = "/dev/shm/gufo_loom_image";
      for (std::size_t r = 0; r < std::max<std::size_t>(repeat, 1); ++r) {
        auto t0 = std::chrono::steady_clock::now();
        std::ofstream(shm_tok, std::ios::binary)
            .write(reinterpret_cast<const char*>(tokens.data()),
                   static_cast<std::streamsize>(prefix * 4));
        std::fprintf(out, "PREFILL %s %zu %s\n", shm_tok.c_str(), prefix,
                     shm_img.c_str());
        std::fflush(out);
        if (!fgets(line, sizeof line, in)) {
          std::cerr << "sidecar died\n";
          return 1;
        }
        const double loom_ms = Millis(t0);
        auto t1 = std::chrono::steady_clock::now();
        std::size_t isz = 0;
        std::sscanf(line, "OK %*d %*f %*f %zu", &isz);
        std::span<const std::uint8_t> image(
            static_cast<const std::uint8_t*>(shm_map), isz);
        if (!session->ImportLoomImage(image, std::span(tokens).first(prefix),
                                      &error)) {
          std::cerr << "import: " << error << "\n";
          return 1;
        }
        const double import_ms = Millis(t1);
        auto t2 = std::chrono::steady_clock::now();
        if (total - prefix == 1) {
          if (!session->Evaluate(tokens[prefix], &error)) {
            std::cerr << error << "\n";
            return 1;
          }
        } else if (!session->Sync(std::span(tokens).first(total), &error)) {
          std::cerr << error << "\n";
          return 1;
        }
        const double tail_ms = Millis(t2);
        const double wall = Millis(t0);
        std::printf(
            "rep %zu e2e pp%zu: wall %.1f ms (%.0f tok/s) = loom-request %.1f "
            "+ import %.1f + tail %.1f | %s",
            r, total, wall, static_cast<double>(total) / wall * 1000.0, loom_ms,
            import_ms, tail_ms, line);
      }
      std::fprintf(out, "QUIT\n");
      std::fflush(out);
      int status = 0;
      waitpid(pid, &status, 0);
      if (nll_tokens == 0)
        return 0;
    }
    if (mode == "loom") {
      const auto image = ReadAll(snap_path);
      for (std::size_t r = 0; r < std::max<std::size_t>(repeat, 1); ++r) {
        auto t0 = std::chrono::steady_clock::now();
        if (!session->ImportLoomImage(image, std::span(tokens).first(prefix),
                                      &error)) {
          std::cerr << "import: " << error << "\n";
          return 1;
        }
        const double import_ms = Millis(t0);
        auto t1 = std::chrono::steady_clock::now();
        if (!session->Sync(std::span(tokens).first(total), &error)) {
          std::cerr << error << "\n";
          return 1;
        }
        std::printf("rep %zu import %.1f ms tail-sync %.1f ms\n", r, import_ms,
                    Millis(t1));
      }
    }
    if (mode == "import") {
      const auto payload = ReadAll(snap_path);
      auto t0 = std::chrono::steady_clock::now();
      if (!session->RestoreSnapshot(std::span<const std::uint8_t>(payload),
                                    &error)) {
        std::cerr << "restore: " << error << "\n";
        return 1;
      }
      std::printf("restore %.1f ms (position %u)\n", Millis(t0),
                  session->Statistics().cycles ? 0u : 0u);
    }
    auto t1 = std::chrono::steady_clock::now();
    if (!session->Sync(std::span(tokens).first(total), &error)) {
      std::cerr << error << "\n";
      return 1;
    }
    std::printf("sync to %zu: %.1f ms\n", total, Millis(t1));
    if (nll_tokens > 0) {
      std::ofstream dump;
      if (!dump_path.empty())
        dump.open(dump_path, std::ios::binary | std::ios::trunc);
      double sum = 0.0;
      const auto tev = std::chrono::steady_clock::now();
      for (std::size_t t = total; t < total + nll_tokens && t < tokens.size();
           ++t) {
        const auto logits = session->Logits();
        if (dump.is_open())
          dump.write(reinterpret_cast<const char*>(logits.data()),
                     static_cast<std::streamsize>(logits.size_bytes()));
        double mx = logits[0];
        for (float v : logits)
          mx = std::max<double>(mx, v);
        double z = 0.0;
        for (float v : logits)
          z += std::exp(v - mx);
        sum +=
            -(logits[static_cast<std::size_t>(tokens[t])] - mx - std::log(z));
        if (!session->Evaluate(tokens[t], &error)) {
          std::cerr << error << "\n";
          return 1;
        }
      }
      std::printf("evaluate avg %.2f ms\n",
                  Millis(tev) / static_cast<double>(nll_tokens));
      std::printf("nll %zu tokens: %.5f\n", nll_tokens,
                  sum / static_cast<double>(nll_tokens));
      return 0;
    }
    sampling::SamplingConfig config{.temperature = 0.F};
    const auto history = session->Tokens();
    sampling::SamplerState sampler(
        config, std::vector<sampling::TokenId>(history.begin(), history.end()));
    std::vector<std::int32_t> out;
    while (out.size() < decode) {
      qfn::Session::DecodeResult step;
      if (!session->DecodeStep(1, sampler, &step, &error, false)) {
        std::cerr << error << "\n";
        return 1;
      }
      out.insert(out.end(), step.tokens.begin(), step.tokens.end());
    }
    std::printf("ids:");
    for (auto t : out)
      std::printf(" %d", t);
    std::printf("\n");
  } catch (const std::exception& e) {
    std::cerr << "exception: " << e.what() << "\n";
    return 1;
  }
  return 0;
}
