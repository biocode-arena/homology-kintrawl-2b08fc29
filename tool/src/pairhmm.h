// Local pair-HMM (profile against sequence) in float lanes, one target per lane.
// forward() sums over all local alignments; posterior() adds the backward pass
// and returns the sparse match posteriors of every target.
//
// States: M (match), X (profile position without residue), Y (residue without
// profile position). Leaving M(i) for a gap costs go[i] per direction; staying
// in a gap costs ge[i]. Alignments may start and end at any match with odds 1.
// Columns (target residues) are the outer loop. Between columns only two values
// per profile position are kept: D, everything that may enter the next match,
// and Y for the next column.
#pragma once
#include <immintrin.h>

#include "seqio.h"

namespace kt {

struct Profile {
  int L = 0;
  std::vector<float> odds;      // L * kStride emission odds
  std::vector<float> go, ge;    // per-position gap open / extend probabilities
};

struct Cell { int i, j; float p; };

constexpr int kLanes = 16;

struct LaneSet {                // up to kLanes targets processed together
  int n = 0;
  const uint8_t* seq[kLanes];
  int len[kLanes];
  int from[kLanes] = {0};       // column at which the target of a lane starts
  int residue(int k, int j) const { return k < n && unsigned(j - from[k]) < unsigned(len[k]) ? seq[k][j - from[k]] : kPad; }
};

using V = __m256;

struct AlignedBuffer {
  std::vector<float> v;
  float* get(size_t floats) {
    if (v.size() < floats + 16) v.resize(floats + 16);
    return (float*)((uintptr_t(v.data()) + 63) & ~uintptr_t(63));
  }
};

// Profile in the layout of the kernels.
struct HmmTables {
  int L = 0, Lp = 0;            // length, and length padded to a multiple of 8
  AlignedBuffer be, bt;
  float* e = nullptr;           // [residue][Lp] emission odds
  V* t = nullptr;               // per position: go, ge, 1 - 2 go, 1 - ge
  void build(const Profile& P) {
    L = P.L;
    Lp = (L + 7) & ~7;
    e = be.get(size_t(kStride) * Lp);
    memset(e, 0, size_t(kStride) * Lp * sizeof(float));
    for (int i = 0; i < L; i++)
      for (int a = 0; a <= kUnknown; a++) e[size_t(a) * Lp + i] = P.odds[size_t(i) * kStride + a];
    t = (V*)bt.get(size_t(L) * 32);
    for (int i = 0; i < L; i++) {
      t[4 * i] = _mm256_set1_ps(P.go[i]);
      t[4 * i + 1] = _mm256_set1_ps(P.ge[i]);
      t[4 * i + 2] = _mm256_set1_ps(1 - 2 * P.go[i]);
      t[4 * i + 3] = _mm256_set1_ps(1 - P.ge[i]);
    }
  }
};

struct Workspace { AlignedBuffer em, st, fw, sc; };

constexpr float kBig = 1e15f, kSmall = 1e-15f, kLogBig = 34.538776f;

// Emission odds of one column for eight lanes: em[i * G + g] for all positions i.
template <int G>
inline void emissions(const HmmTables& H, const LaneSet& T, int j, V* em) {
  for (int g = 0; g < G; g++) {
    const float* p[8];
    for (int k = 0; k < 8; k++) {
      p[k] = H.e + size_t(T.residue(g * 8 + k, j)) * H.Lp;
    }
    for (int i = 0; i < H.Lp; i += 8) {
      auto half = [&](int a, int o) {
        return _mm256_insertf128_ps(_mm256_castps128_ps256(_mm_load_ps(p[a] + i + o)), _mm_load_ps(p[a + 4] + i + o), 1);
      };
      for (int o = 0; o < 8; o += 4) {
        V a = half(0, o), b = half(1, o), c = half(2, o), d = half(3, o);
        V ab0 = _mm256_unpacklo_ps(a, b), ab1 = _mm256_unpackhi_ps(a, b);
        V cd0 = _mm256_unpacklo_ps(c, d), cd1 = _mm256_unpackhi_ps(c, d);
        V* q = em + size_t(i + o) * G + g;
        q[0] = _mm256_shuffle_ps(ab0, cd0, 0x44);
        q[G] = _mm256_shuffle_ps(ab0, cd0, 0xEE);
        q[2 * G] = _mm256_shuffle_ps(ab1, cd1, 0x44);
        q[3 * G] = _mm256_shuffle_ps(ab1, cd1, 0xEE);
      }
    }
  }
}

template <class X>
struct Aligned32 {  // allocator for vectors of register arrays
  using value_type = X;
  Aligned32() = default;
  template <class Y> Aligned32(const Aligned32<Y>&) {}
  template <class Y> struct rebind { using other = Aligned32<Y>; };
  X* allocate(size_t n) { return (X*)_mm_malloc(n * sizeof(X), 32); }
  void deallocate(X* p, size_t) { _mm_free(p); }
  template <class Y> bool operator==(const Aligned32<Y>&) const { return true; }
  template <class Y> bool operator!=(const Aligned32<Y>&) const { return false; }
};

// Forward recursion state between two columns.
template <int G>
struct Front { V begin[G], Z[G], off[G]; };

template <int G>
inline void start(const HmmTables& H, Front<G>& F, V* S) {
  for (int g = 0; g < G; g++) { F.begin[g] = _mm256_set1_ps(1); F.Z[g] = F.off[g] = _mm256_setzero_ps(); }
  for (int i = 0; i < H.L; i++)
    for (int g = 0; g < G; g++) { S[(2 * i) * G + g] = _mm256_set1_ps(1); S[(2 * i + 1) * G + g] = _mm256_setzero_ps(); }
}

// Runs columns j0..j1-1. S holds D and Y per position. mode & 1 records the
// scale factor and start weight of every column in sc and the last column whose
// alignment ends matter; mode & 2 records the scaled M values from column j0 on.
template <int G, int mode>
inline void forward_pass(const HmmTables& H, const LaneSet& T, int j0, int j1, int m, V* em, V* S, Front<G>& F, V* M, V* sc, int* endcol) {
  const int n = H.L;
  const V zero = _mm256_setzero_ps(), one = _mm256_set1_ps(1), big = _mm256_set1_ps(kBig);
  const V tiny = _mm256_set1_ps(1e-3f / m);
  for (int j = j0; j < j1; j++) {
    emissions<G>(H, T, j, em);
    V* keep = (mode & 2) ? M + size_t(j - j0) * n * G : nullptr;
    V diag[G], x[G], z[G];
    for (int g = 0; g < G; g++) { diag[g] = F.begin[g]; x[g] = zero; z[g] = zero; }
    for (int i = 0; i < n; i++) {
      const V* t = H.t + 4 * size_t(i);
      V* s = S + size_t(i) * 2 * G;
#pragma GCC unroll 2
      for (int g = 0; g < G; g++) {
        V mt = _mm256_mul_ps(em[size_t(i) * G + g], diag[g]);
        V y = s[G + g];
        V o = _mm256_mul_ps(t[0], mt);
        diag[g] = s[g];
        z[g] = _mm256_add_ps(z[g], mt);
        s[g] = _mm256_fmadd_ps(t[2], mt, _mm256_fmadd_ps(t[3], _mm256_add_ps(x[g], y), F.begin[g]));
        s[G + g] = _mm256_fmadd_ps(t[1], y, o);
        x[g] = _mm256_fmadd_ps(t[1], x[g], o);
        if (mode & 2) keep[size_t(i) * G + g] = mt;
      }
    }
    for (int g = 0; g < G; g++) {
      V& Z = F.Z[g];
      Z = _mm256_add_ps(Z, z[g]);
      if ((mode & 1) && _mm256_movemask_ps(_mm256_cmp_ps(z[g], _mm256_mul_ps(Z, tiny), _CMP_GT_OQ))) *endcol = j;
      V ov = _mm256_cmp_ps(Z, big, _CMP_GT_OQ), f = one;
      if (__builtin_expect(_mm256_movemask_ps(ov), 0)) {
        f = _mm256_blendv_ps(one, _mm256_set1_ps(kSmall), ov);
        for (int i = 0; i < 2 * n; i++) S[size_t(i) * G + g] = _mm256_mul_ps(S[size_t(i) * G + g], f);
        if (mode & 2) for (int i = 0; i < n; i++) keep[size_t(i) * G + g] = _mm256_mul_ps(keep[size_t(i) * G + g], f);
        F.begin[g] = _mm256_mul_ps(F.begin[g], f);
        Z = _mm256_mul_ps(Z, f);
        F.off[g] = _mm256_add_ps(F.off[g], _mm256_and_ps(_mm256_set1_ps(kLogBig), ov));
      }
      if (mode & 1) { sc[2 * size_t(j) * G + g] = f; sc[(2 * size_t(j) + 1) * G + g] = F.begin[g]; }
    }
  }
}

inline int longest(const LaneSet& T) {
  int m = 0;
  for (int k = 0; k < T.n; k++) m = std::max(m, T.len[k]);
  return m;
}

template <int G>
inline void log_scores(const LaneSet& T, const V* Z, const V* off, float* out) {
  alignas(32) float z[8 * G], o[8 * G];
  for (int g = 0; g < G; g++) { _mm256_store_ps(z + 8 * g, Z[g]); _mm256_store_ps(o + 8 * g, off[g]); }
  for (int k = 0; k < T.n; k++) out[k] = logf(z[k] + 1e-30f) + o[k];
}

// Scores a list of targets. A lane that finishes a target takes over the next
// one, so that differing lengths cost almost no idle lanes.
template <int G>
void forward_stream(const HmmTables& H, const uint8_t* const* seq, const int* len, int count, Workspace& w, float* out) {
  LaneSet T;
  int id[8 * G], next = 0, active = 0;
  T.n = 8 * G;
  for (int k = 0; k < 8 * G; k++) {
    id[k] = next < count ? next : -1;
    T.seq[k] = id[k] >= 0 ? seq[next] : nullptr;
    T.len[k] = id[k] >= 0 ? len[next] : 0;
    if (id[k] >= 0) { next++; active++; }
  }
  V* em = (V*)w.em.get(size_t(H.Lp) * G * 8);
  V* S = (V*)w.st.get(size_t(H.L) * G * 16);
  Front<G> F;
  start<G>(H, F, S);
  int j = 0;
  while (active) {
    int stop = INT32_MAX;
    for (int k = 0; k < 8 * G; k++) if (id[k] >= 0) stop = std::min(stop, T.from[k] + T.len[k]);
    forward_pass<G, 0>(H, T, j, stop, 1, em, S, F, nullptr, nullptr, nullptr);
    j = stop;
    float score[8 * G];
    log_scores<G>(T, F.Z, F.off, score);
    for (int g = 0; g < G; g++) {
      alignas(32) int32_t done[8] = {0};
      bool any = false;
      for (int k = 0; k < 8; k++) {
        const int l = g * 8 + k;
        if (id[l] < 0 || T.from[l] + T.len[l] != stop) continue;
        out[id[l]] = score[l];
        done[k] = -1;
        any = true;
        if (next < count) {
          id[l] = next;
          T.seq[l] = seq[next];
          T.len[l] = len[next++];
          T.from[l] = stop;
        } else {
          id[l] = -1;
          active--;
        }
      }
      if (!any) continue;
      const V mask = _mm256_castsi256_ps(_mm256_load_si256((const __m256i*)done)), zero = _mm256_setzero_ps(), one = _mm256_set1_ps(1);
      F.begin[g] = _mm256_blendv_ps(F.begin[g], one, mask);
      F.Z[g] = _mm256_blendv_ps(F.Z[g], zero, mask);
      F.off[g] = _mm256_blendv_ps(F.off[g], zero, mask);
      for (int i = 0; i < H.L; i++) {
        V* s = S + size_t(i) * 2 * G + g;
        s[0] = _mm256_blendv_ps(s[0], one, mask);
        s[G] = _mm256_andnot_ps(mask, s[G]);
      }
    }
  }
}

template <int G>
__attribute__((noinline)) void emit(const V* p, const V* iz, unsigned hit, int i, int j, int n, std::vector<Cell>* cells) {
  alignas(32) float pv[8 * G];
  for (int g = 0; g < G; g++) _mm256_store_ps(pv + 8 * g, _mm256_mul_ps(p[g], iz[g]));
  while (hit) {
    int k = __builtin_ctz(hit);
    hit &= hit - 1;
    if (k < n) cells[k].push_back({i, j, std::min(pv[k], 1.f)});
  }
}

template <int G>
void posterior_impl(const HmmTables& H, const LaneSet& T, Workspace& w, float* out, std::vector<Cell>* cells, float minp) {
  const int m = longest(T), n = H.L;
  // M is needed for every cell. When it would not fit the budget, only the
  // state at the start of each block of columns is kept and M is recomputed
  // block by block during the backward pass.
  const double budget = 48e6;
  int block = m;
  if (double(n) * m * G * 32 > budget) block = std::min(m, std::max(int(std::sqrt(2.0 * m)) + 1, int(budget / (double(n) * G * 32))));
  const int blocks = (m + block - 1) / block;
  const size_t state = size_t(n) * 2 * G;
  V* em = (V*)w.em.get(size_t(H.Lp) * G * 8);
  V* S = (V*)w.st.get(size_t(n + 1) * G * 16);
  V* sc = (V*)w.sc.get(size_t(m + 1) * G * 16);
  V* M = (V*)w.fw.get((size_t(n) * block * G + (blocks > 1 ? blocks * state : 0)) * 8);
  V* saved = M + size_t(n) * block * G;
  std::vector<Front<G>, Aligned32<Front<G>>> fronts(blocks);
  Front<G> F;
  int endcol = 0;  // columns behind this one hold a negligible share of the ends
  start<G>(H, F, S);
  if (blocks == 1) {
    forward_pass<G, 3>(H, T, 0, m, m, em, S, F, M, sc, &endcol);
  } else {
    for (int b = 0; b < blocks; b++) {
      fronts[b] = F;
      memcpy((void*)(saved + b * state), (const void*)S, state * sizeof(V));
      forward_pass<G, 1>(H, T, b * block, std::min(m, (b + 1) * block), m, em, S, F, nullptr, sc, &endcol);
    }
  }
  const V* Z = F.Z;
  log_scores<G>(T, F.Z, F.off, out);
  int have = blocks == 1 ? 0 : -1;  // block whose M values are in memory

  // From here S[i] = {backward M, backward Y} of column j+1.
  const V zero = _mm256_setzero_ps(), one = _mm256_set1_ps(1), clip = _mm256_set1_ps(1e30f);
  for (size_t i = 0; i < size_t(n + 1) * 2 * G; i++) S[i] = zero;
  V end[G], started[G], limit[G], iz[G];
  for (int g = 0; g < G; g++) {
    alignas(32) float idle[8];
    for (int k = 0; k < 8; k++) idle[k] = g * 8 + k < T.n ? 0.f : 1.f;
    started[g] = _mm256_load_ps(idle);  // posterior mass whose first match was seen
    end[g] = one;
    for (int j = m - 1; j > endcol; j--) end[g] = _mm256_mul_ps(end[g], sc[2 * size_t(j) * G + g]);
    V z = _mm256_max_ps(Z[g], _mm256_set1_ps(1e-30f));
    iz[g] = _mm256_div_ps(one, z);
    limit[g] = _mm256_mul_ps(z, _mm256_set1_ps(minp));
  }
  for (int i = 0; i < n * G; i++) em[i] = zero;
  for (int j = endcol; j >= 0; j--) {
    if (j / block != have) {
      have = j / block;
      Front<G> R = fronts[have];
      forward_pass<G, 2>(H, T, have * block, std::min(m, (have + 1) * block), m, em, saved + have * state, R, M, nullptr, nullptr);
      if (j == endcol) for (int i = 0; i < n * G; i++) em[i] = zero;
    }
    if (j < endcol) {
      emissions<G>(H, T, j + 1, em);
      for (int g = 0; g < G; g++) {  // rescale column j+1 to the units of column j
        V f = sc[2 * size_t(j + 1) * G + g];
        if (__builtin_expect(_mm256_movemask_ps(_mm256_cmp_ps(f, one, _CMP_NEQ_OQ)), 0)) {
          end[g] = _mm256_mul_ps(end[g], f);
          for (int i = 0; i < 2 * n; i++) S[size_t(i) * G + g] = _mm256_mul_ps(S[size_t(i) * G + g], f);
        }
      }
    }
    // Contributions through M(i+1, j+1); S keeps those values until overwritten.
    V next[G], x[G], first[G];
    for (int g = 0; g < G; g++) next[g] = x[g] = first[g] = zero;
    const V* row = M + size_t(j - have * block) * n * G;
    for (int i = n - 1; i >= 0; i--) {
      const V* t = H.t + 4 * size_t(i);
      V* s = S + size_t(i) * 2 * G;
      V p[G];
#pragma GCC unroll 2
      for (int g = 0; g < G; g++) {
        V in = next[g];
        next[g] = _mm256_mul_ps(em[size_t(i) * G + g], s[g]);
        first[g] = _mm256_add_ps(first[g], next[g]);
        V y = s[G + g], b = _mm256_mul_ps(t[3], in);
        V bm = _mm256_fmadd_ps(t[2], in, _mm256_fmadd_ps(t[0], _mm256_add_ps(x[g], y), end[g]));
        bm = _mm256_min_ps(clip, bm);
        s[g] = bm;
        s[G + g] = _mm256_fmadd_ps(t[1], y, b);
        x[g] = _mm256_fmadd_ps(t[1], x[g], b);
        p[g] = _mm256_mul_ps(row[size_t(i) * G + g], bm);
      }
      unsigned hit = 0;
#pragma GCC unroll 2
      for (int g = 0; g < G; g++) hit |= unsigned(_mm256_movemask_ps(_mm256_cmp_ps(p[g], limit[g], _CMP_GT_OQ))) << (8 * g);
      if (__builtin_expect(hit != 0, 0)) emit<G>(p, iz, hit, i, j, T.n, cells);
    }
    int open = 0;
    for (int g = 0; g < G; g++) {
      started[g] = _mm256_fmadd_ps(_mm256_mul_ps(first[g], iz[g]), sc[(2 * size_t(j) + 1) * G + g], started[g]);
      open |= _mm256_movemask_ps(_mm256_cmp_ps(started[g], _mm256_set1_ps(0.999f), _CMP_LT_OQ));
    }
    if (!open) break;
  }
}

// out[k] = ln of the summed odds of all local alignments with target k. Lengths
// must be positive; descending lengths fill the lanes best.
inline void forward(const HmmTables& H, const uint8_t* const* seq, const int* len, int count, Workspace& w, float* out) {
  if (count > 8) forward_stream<2>(H, seq, len, count, w, out); else forward_stream<1>(H, seq, len, count, w, out);
}

// Sparse posteriors P(profile position i is matched to target residue j), listed
// by descending j, then descending i.
inline void posterior(const HmmTables& H, const LaneSet& T, Workspace& w, float* out, std::vector<Cell>* cells, float minp) {
  if (T.n > 8 && double(H.L) * longest(T) > 4e6) {  // very long pairs: half the lanes, half the memory
    LaneSet A = T, B = T;
    A.n = 8;
    B.n = T.n - 8;
    for (int k = 0; k < B.n; k++) { B.seq[k] = T.seq[8 + k]; B.len[k] = T.len[8 + k]; }
    posterior_impl<1>(H, A, w, out, cells, minp);
    posterior_impl<1>(H, B, w, out + 8, cells + 8, minp);
    return;
  }
  if (T.n > 8) posterior_impl<2>(H, T, w, out, cells, minp); else posterior_impl<1>(H, T, w, out, cells, minp);
}

}  // namespace kt
