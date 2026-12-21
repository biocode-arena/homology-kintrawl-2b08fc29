// Exhaustive ungapped local alignment of an integer profile against a target.
// Query positions are laid out in Q interleaved segments ("stripes") of 32
// signed bytes, so moving to the next target residue only shifts one register.
// Saturation at -128 is the zero floor of the local score: a cell costs one add
// and one max, and for queries up to 12 stripes all state stays in registers.
#pragma once
#include <immintrin.h>

#include "seqio.h"

namespace kt {

struct ByteProfile {
  static constexpr float kUnitsPerNat = 4.0f;
  int Q = 0;
  std::vector<int8_t> mem;
  int8_t* cell = nullptr;  // [residue][stripe][32]
  std::vector<int8_t> state;

  // logodds: L * kStride natural-log scores
  void build(const float* logodds, int L) {
    Q = (L + 31) / 32;
    mem.assign(size_t(kStride) * Q * 32 + 64, -128);
    cell = (int8_t*)((uintptr_t(mem.data()) + 63) & ~uintptr_t(63));
    for (int i = 0; i < L; i++) {
      const size_t at = size_t(i % Q) * 32 + i / Q;
      for (int a = 0; a <= kUnknown; a++) {
        float v = std::nearbyint(logodds[size_t(i) * kStride + a] * kUnitsPerNat);
        cell[size_t(a) * Q * 32 + at] = int8_t(std::max(-60.f, std::min(60.f, v)));
      }
    }
    state.resize(size_t(Q) * 32 + 32);
  }
};

inline __m256i shift_in_floor(__m256i x, __m256i floor8) {
  return _mm256_alignr_epi8(x, _mm256_permute2x128_si256(x, floor8, 0x02), 15);
}

inline int horizontal_max(__m256i v) {
  __m128i x = _mm_max_epi8(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
  x = _mm_max_epi8(x, _mm_srli_si128(x, 8));
  x = _mm_max_epi8(x, _mm_srli_si128(x, 4));
  x = _mm_max_epi8(x, _mm_srli_si128(x, 2));
  x = _mm_max_epi8(x, _mm_srli_si128(x, 1));
  return int(int8_t(_mm_extract_epi8(x, 0))) + 128;
}

template <int Q>
int ungapped_fixed(const ByteProfile& p, const uint8_t* t, int m) {
  const __m256i floor8 = _mm256_set1_epi8(-128);
  const __m256i* cell = (const __m256i*)p.cell;
  __m256i H[Q], best[3] = {floor8, floor8, floor8};  // independent max chains
#pragma GCC unroll 16
  for (int q = 0; q < Q; q++) H[q] = floor8;
  for (int j = 0; j < m; j++) {
    const __m256i* r = cell + size_t(t[j]) * Q;
    __m256i carry = shift_in_floor(H[Q - 1], floor8);
#pragma GCC unroll 16
    for (int q = Q - 1; q > 0; q--) {
      H[q] = _mm256_adds_epi8(H[q - 1], r[q]);
      best[q % 3] = _mm256_max_epi8(best[q % 3], H[q]);
    }
    H[0] = _mm256_adds_epi8(carry, r[0]);
    best[0] = _mm256_max_epi8(best[0], H[0]);
  }
  return horizontal_max(_mm256_max_epi8(best[0], _mm256_max_epi8(best[1], best[2])));
}

inline int ungapped_long(ByteProfile& p, const uint8_t* t, int m) {
  const int Q = p.Q;
  const __m256i floor8 = _mm256_set1_epi8(-128);
  __m256i* H = (__m256i*)((uintptr_t(p.state.data()) + 31) & ~uintptr_t(31));
  __m256i b0 = floor8, b1 = floor8, b2 = floor8, b3 = floor8;
  for (int q = 0; q < Q; q++) H[q] = floor8;
  for (int j = 0; j < m; j++) {
    const __m256i* r = (const __m256i*)p.cell + size_t(t[j]) * Q;
    __m256i x = shift_in_floor(H[Q - 1], floor8);
    int q = 0;
    for (; q + 4 <= Q; q += 4) {
      __m256i h0 = _mm256_adds_epi8(x, r[q]), h1 = _mm256_adds_epi8(H[q], r[q + 1]);
      __m256i h2 = _mm256_adds_epi8(H[q + 1], r[q + 2]), h3 = _mm256_adds_epi8(H[q + 2], r[q + 3]);
      x = H[q + 3];
      H[q] = h0; H[q + 1] = h1; H[q + 2] = h2; H[q + 3] = h3;
      b0 = _mm256_max_epi8(b0, h0); b1 = _mm256_max_epi8(b1, h1);
      b2 = _mm256_max_epi8(b2, h2); b3 = _mm256_max_epi8(b3, h3);
    }
    for (; q < Q; q++) {
      __m256i h = _mm256_adds_epi8(x, r[q]);
      x = H[q];
      H[q] = h;
      b0 = _mm256_max_epi8(b0, h);
    }
  }
  return horizontal_max(_mm256_max_epi8(_mm256_max_epi8(b0, b1), _mm256_max_epi8(b2, b3)));
}

// Best ungapped segment score in units of 1/kUnitsPerNat, 0..255.
inline int ungapped_score(ByteProfile& p, const uint8_t* t, int m) {
  switch (p.Q) {
    case 1: return ungapped_fixed<1>(p, t, m);
    case 2: return ungapped_fixed<2>(p, t, m);
    case 3: return ungapped_fixed<3>(p, t, m);
    case 4: return ungapped_fixed<4>(p, t, m);
    case 5: return ungapped_fixed<5>(p, t, m);
    case 6: return ungapped_fixed<6>(p, t, m);
    case 7: return ungapped_fixed<7>(p, t, m);
    case 8: return ungapped_fixed<8>(p, t, m);
    case 9: return ungapped_fixed<9>(p, t, m);
    case 10: return ungapped_fixed<10>(p, t, m);
    case 11: return ungapped_fixed<11>(p, t, m);
    case 12: return ungapped_fixed<12>(p, t, m);
    default: return ungapped_long(p, t, m);
  }
}

}  // namespace kt
