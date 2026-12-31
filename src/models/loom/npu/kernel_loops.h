#ifndef GUFO_LOOM_KERNEL_LOOPS_H_
#define GUFO_LOOM_KERNEL_LOOPS_H_

#include "kernel_loops.inc"

// Room behind the image for one appended loop.
enum { GUFO_LOOP_ROOM = 4608 };

static uint64_t gufo_loop_hash(const uint8_t* code, size_t length) {
  uint64_t hash = UINT64_C(0xcbf29ce484222325);
  for (size_t i = 0; i < length; ++i) {
    hash = (hash ^ code[i]) * UINT64_C(0x100000001b3);
  }
  return hash;
}

#include "kernel_bank.h"

// Replaces known matrix kernels by faster ones with bit-identical results.
// `room` is the offset of GUFO_LOOP_ROOM spare bytes behind the image.
static void gufo_loop_apply(iree_hal_amd_gpu_image_t* image, uint8_t* contents,
                            size_t room) {
  enum { kCodeEnd = 0xbf9f0000, kBranch = 0xbfa00000, kAllRegisters = 31 };
  room = (room + 255) & ~(size_t)255;
  for (iree_host_size_t i = 0; i < image->metadata.kernel_count; ++i) {
    const size_t entry = image->kernels[i].entry_offset;
    size_t hashed = 0;
    uint64_t hash = 0;
    for (size_t k = 0; k < IREE_ARRAYSIZE(gufo_loop_table); ++k) {
      const gufo_loop_t* loop = &gufo_loop_table[k];
      if (entry + loop->length > image->byte_length)
        continue;
      if (hashed != loop->length) {
        hashed = loop->length;
        hash = gufo_loop_hash(contents + entry, hashed);
      }
      if (hash != loop->hash)
        continue;
      const uint32_t* words = gufo_loop_words + loop->words;
      const size_t bytes = loop->word_count * sizeof(uint32_t);
      if (!loop->exit) {
        memcpy(contents + entry, words, bytes);
        return;
      }
      uint32_t* tail = (uint32_t*)(contents + room + bytes);
      memcpy(contents + room, words, bytes);
      tail[0] = kBranch | (uint16_t)(((int64_t)(entry + loop->exit) -
                                      (int64_t)(room + bytes + 4)) /
                                     4);
      for (int n = 1; n < 64; ++n)
        tail[n] = kCodeEnd;
      *(uint32_t*)(contents + entry + loop->entry) =
          kBranch |
          (uint16_t)(((int64_t)room - (int64_t)(entry + loop->entry + 4)) / 4);
      *(uint32_t*)(contents + image->kernels[i].descriptor_offset + 48) |=
          kAllRegisters;
      image->kernels[i].compute_pgm_rsrc1 |= kAllRegisters;
      return;
    }
  }
  const size_t descriptor =
      gufo_loop_bank(contents, (size_t)image->byte_length);
  for (iree_host_size_t i = 0; descriptor && i < image->metadata.kernel_count;
       ++i) {
    if (image->kernels[i].descriptor_offset != descriptor)
      continue;
    image->kernels[i].compute_pgm_rsrc1 =
        (image->kernels[i].compute_pgm_rsrc1 & ~UINT32_C(63)) | 29;
  }
}

#endif
