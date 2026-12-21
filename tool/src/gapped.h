// Gapped local (Viterbi) score filter: 32 targets side by side in signed bytes.
// As in the ungapped scan, saturation at -128 is the zero floor.
#pragma once
#include <immintrin.h>

#include "seqio.h"

namespace kt {

struct GappedFilter {
  std::vector<int8_t> table;   // per query position: 24 scores padded to 32 bytes
  std::vector<uint8_t> res, state;
  int L = 0;
  int open = 0, extend = 0;

  void build(const float* logodds, int len, float units, float go, float ge) {
    L = len;
    table.assign(size_t(L) * 32, -128);
    for (int i = 0; i < L; i++)
      for (int a = 0; a <= kUnknown; a++)
        table[size_t(i) * 32 + a] = int8_t(std::max(-60.f, std::min(60.f, std::nearbyint(logodds[size_t(i) * kStride + a] * units))));
    open = int(std::nearbyint(-units * std::log(go * (1 - ge))));
    extend = std::max(1, int(std::nearbyint(-units * std::log(ge))));
  }

  // out[k] = best score of target k in 1/units, 0..255.
  void run(const uint8_t* const* seq, const int* len, int n, int* out) {
    int m = 0;
    for (int k = 0; k < n; k++) m = std::max(m, len[k]);
    res.resize(size_t(m) * 32 + 64);
    state.resize(size_t(m) * 64 + 64);
    uint8_t* r = (uint8_t*)((uintptr_t(res.data()) + 31) & ~uintptr_t(31));
    __m256i* S = (__m256i*)((uintptr_t(state.data()) + 31) & ~uintptr_t(31));
    memset(r, kPad, size_t(m) * 32);
    for (int k = 0; k < n; k++)
      for (int j = 0; j < len[k]; j++) r[size_t(j) * 32 + k] = seq[k][j];
    const __m256i floor8 = _mm256_set1_epi8(-128), vo = _mm256_set1_epi8(int8_t(open)), ve = _mm256_set1_epi8(int8_t(extend));
    for (int j = 0; j < 2 * m; j++) S[j] = floor8;
    __m256i best = floor8;
    for (int i = 0; i < L; i++) {
      const __m128i* tp = (const __m128i*)&table[size_t(i) * 32];
      const __m256i lo = _mm256_broadcastsi128_si256(_mm_loadu_si128(tp)), hi = _mm256_broadcastsi128_si256(_mm_loadu_si128(tp + 1));
      __m256i diag = floor8, F = floor8;
      for (int j = 0; j < m; j++) {
        const __m256i c = _mm256_load_si256((const __m256i*)(r + size_t(j) * 32));
        const __m256i s = _mm256_blendv_epi8(_mm256_shuffle_epi8(lo, c), _mm256_shuffle_epi8(hi, c), _mm256_slli_epi16(c, 3));
        const __m256i up = S[2 * j];
        const __m256i E = _mm256_max_epi8(_mm256_subs_epi8(S[2 * j + 1], ve), _mm256_subs_epi8(up, vo));
        __m256i H = _mm256_max_epi8(_mm256_adds_epi8(diag, s), _mm256_max_epi8(E, F));
        best = _mm256_max_epi8(best, H);
        F = _mm256_max_epi8(_mm256_subs_epi8(F, ve), _mm256_subs_epi8(H, vo));
        S[2 * j] = H;
        S[2 * j + 1] = E;
        diag = up;
      }
    }
    alignas(32) int8_t o[32];
    _mm256_store_si256((__m256i*)o, best);
    for (int k = 0; k < n; k++) out[k] = int(o[k]) + 128;
  }
};

}  // namespace kt
