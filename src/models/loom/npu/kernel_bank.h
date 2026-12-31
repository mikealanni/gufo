// Moves the weight operands of the 64-WMMA FP16 loop from v192/v224 to v226
// (another register bank).
static size_t gufo_loop_bank(uint8_t* c, size_t len) {
  enum { kWords = 272, kMac = 64, kW = 226 };
  uint32_t* w = (uint32_t*)c;
  const size_t n = len / 4;
  for (size_t at = 0; at + kWords <= n; ++at) {
    if ((w[at] >> 16) != 0xdbfcu)
      continue;
    const uint32_t wb = w[at + 1] >> 24;
    const bool low = wb != 192;
    if (low && wb != 24 && wb != 184)
      continue;
    uint32_t out[kWords];
    size_t i = 0;
    int mac = 0, load = 0, wait = 0;
    bool ok = true;
    while (ok && i < kWords) {
      uint32_t a = w[at + i];
      if (a == 0xbf89fc07u) {
        out[i++] = a;
        ++wait;
        continue;
      }
      if (i + 1 >= kWords) {
        ok = false;
        break;
      }
      uint32_t b = w[at + i + 1];
      if ((a >> 16) == 0xdbfcu) {
        const int first = mac < 16;
        uint32_t d = b >> 24;
        if (low) {
          if (d > 220 || (d & 3) || (b & 0xffffffu) >= 192) {
            ok = false;
            break;
          }
          const uint32_t from = first ? wb : 216;
          if (d >= from && d < from + 8)
            d += kW - from;
        } else {
          if (d < 192 || d > 228 || (d & 3) || (b & 0xffffffu) >= 192) {
            ok = false;
            break;
          }
          d = first ? (d < 200 ? d + kW - 192 : d - 8)
                    : (d < 224 ? d : d + kW - 224);
        }
        out[i] = a;
        out[i + 1] = (b & 0xffffffu) | d << 24;
        i += 2;
        ++load;
      } else if ((a & 0xffffff00u) == 0xcc404000u) {
        const int first = mac < 16;
        uint32_t x = b & 511, y = b >> 9 & 511;
        if (low) {
          if (y != 256 + (first ? wb : 216) || (x & 7) ||
              x > (first ? 472u : 464u) ||
              (x < 448 && (first || x != 256 + wb)) ||
              (b >> 18 & 511) != 256 + (a & 255)) {
            ok = false;
            break;
          }
          out[i] = a;
          out[i + 1] = (b & ~0x3fe00u) | (256u + kW) << 9;
          i += 2;
          ++mac;
          continue;
        }
        if (y != (first ? 448u : 480u) || (x & 7) ||
            x < (first ? 456u : 448u) || x > (first ? 480u : 472u) ||
            (a & 255) < 64 || (a & 255) > 184 ||
            (b >> 18 & 511) != 256 + (a & 255)) {
          ok = false;
          break;
        }
        out[i] = a;
        out[i + 1] = (b & ~0x3ffffu) | (first ? x - 8 : x) | (256u + kW) << 9;
        i += 2;
        ++mac;
      } else
        ok = false;
    }
    if (!ok || mac != kMac || load != kMac || wait != 16)
      continue;
    uint32_t* kd = NULL;
    int found = 0;
    for (size_t p = 0; p + 64 <= len && p < at * 4; p += 64) {
      int64_t e;
      memcpy(&e, c + p + 16, 8);
      if (e <= 0 || e > (int64_t)(at * 4 - p) || (p + e) % 256 ||
          at * 4 - (p + e) > 8192)
        continue;
      uint32_t* r = (uint32_t*)(c + p + 48);
      if ((*r & 63) == (low ? 27u : 28u) && *(uint32_t*)(c + p) == 55328) {
        kd = r;
        ++found;
      }
    }
    if (found != 1)
      continue;
    memcpy(w + at, out, sizeof out);
    *kd = (*kd & ~63u) | 29;
    return (size_t)((uint8_t*)kd - c) - 48;
  }
  return 0;
}
