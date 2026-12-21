// Construction of position-specific emission odds from posterior alignments.
#pragma once
#include <array>

#include "pairhmm.h"
#include "params.h"

namespace kt {

struct Model {
  float logodds[kAA + 1][kAA + 1];
  float cond[kAA][kAA];  // cond[b][a] = P(a | b)
  Model() {
    int k = 0;
    for (int i = 0; i <= kAA; i++) for (int j = 0; j <= kAA; j++) logodds[i][j] = 0;
    for (int i = 0; i < kAA; i++)
      for (int j = 0; j <= i; j++) logodds[i][j] = logodds[j][i] = kLogOdds[k++];
    for (int b = 0; b < kAA; b++) {
      float z = 0;
      for (int a = 0; a < kAA; a++) z += cond[b][a] = std::exp(logodds[b][a]) * kBackground[a];
      for (int a = 0; a < kAA; a++) cond[b][a] /= z;
    }
  }
};

struct Aligned {               // one included homolog
  float weight;
  const uint8_t* seq;
  const std::vector<Cell>* cells;
};

struct ProfileOptions { float pseudo = 45, gappc = 1; };

inline Profile sequence_profile(const Model& M, const uint8_t* q, int L, float go, float ge) {
  Profile P;
  P.L = L;
  P.odds.assign(size_t(L) * kStride, 0);
  for (int i = 0; i < L; i++)
    for (int a = 0; a <= kUnknown; a++) P.odds[size_t(i) * kStride + a] = std::exp(M.logodds[q[i]][a]);
  P.go.assign(L, go);
  P.ge.assign(L, ge);
  return P;
}

inline Profile build_profile(const Model& M, const uint8_t* q, int L, const std::vector<Aligned>& hits,
                             const ProfileOptions& o, float go, float ge) {
  using Col = std::array<float, kAA>;
  std::vector<Col> tot(L), f(L);
  for (auto& c : tot) c.fill(0);
  for (int i = 0; i < L; i++) if (q[i] < kAA) tot[i][q[i]] += 1;
  for (auto& h : hits)
    for (auto& c : *h.cells) if (h.seq[c.j] < kAA) tot[c.i][h.seq[c.j]] += c.p;
  // Position-based sequence weights averaged over the aligned columns.
  std::vector<float> share(size_t(L) * kAA);
  for (int i = 0; i < L; i++) {
    int k = 0;
    for (int a = 0; a < kAA; a++) k += tot[i][a] > 0.3f;
    for (int a = 0; a < kAA; a++) share[size_t(i) * kAA + a] = 1.f / (std::max(k, 1) * std::max(tot[i][a], 1.f));
  }
  float s = 0, n = 1e-6f;
  for (int i = 0; i < L; i++) if (q[i] < kAA) { s += share[size_t(i) * kAA + q[i]]; n++; }
  const float wq = s / n;
  std::vector<float> w(hits.size());
  for (size_t h = 0; h < hits.size(); h++) {
    s = 0; n = 1e-6f;
    for (auto& c : *hits[h].cells) {
      int a = hits[h].seq[c.j];
      if (a < kAA) { s += c.p * share[size_t(c.i) * kAA + a]; n += c.p; }
    }
    w[h] = hits[h].weight * s / n;
  }
  std::vector<float> sum(L, 1e-9f);
  for (int i = 0; i < L; i++) {
    f[i].fill(0);
    if (q[i] < kAA) f[i][q[i]] += wq;
    else for (int a = 0; a < kAA; a++) f[i][a] += wq * kBackground[a];
    sum[i] += wq;
  }
  for (size_t h = 0; h < hits.size(); h++)
    for (auto& c : *hits[h].cells) {
      int a = hits[h].seq[c.j];
      if (a < kAA) { f[c.i][a] += w[h] * c.p; sum[c.i] += w[h] * c.p; }
    }
  // Position-specific gap opening: posterior mass that leaves position i without
  // continuing on the diagonal, while the alignment still goes on further down.
  std::vector<float> open(L, 0), occ(L, 0);
  if (o.gappc > 0) {
    std::vector<float> mass(L + 1), later(L + 2), joint(L + 1);
    for (size_t h = 0; h < hits.size(); h++) {
      const auto& C = *hits[h].cells;  // descending j, then descending i
      std::fill(mass.begin(), mass.end(), 0.f);
      std::fill(joint.begin(), joint.end(), 0.f);
      size_t up = 0;                   // walks column j+1 while column j is read
      for (auto& c : C) {
        mass[c.i] += c.p;
        while (up < C.size() && (C[up].j > c.j + 1 || (C[up].j == c.j + 1 && C[up].i > c.i + 1))) up++;
        if (up < C.size() && C[up].j == c.j + 1 && C[up].i == c.i + 1) joint[c.i] += std::min(c.p, C[up].p);
      }
      later[L] = later[L + 1] = 0;
      for (int i = L - 1; i >= 0; i--) later[i] = std::max(later[i + 1], mass[i]);
      for (int i = 0; i + 1 < L; i++) {
        occ[i] += w[h] * mass[i];
        open[i] += w[h] * std::max(0.f, std::min(mass[i], later[i + 1]) - joint[i]);
      }
    }
  }
  float wtot = wq;
  for (float x : w) wtot += x;
  double neff = 0;
  for (int i = 0; i < L; i++) {
    double en = 0;
    for (int a = 0; a < kAA; a++) {
      f[i][a] /= sum[i];
      if (f[i][a] > 0) en -= f[i][a] * std::log(f[i][a]);
    }
    neff += std::exp(en);
  }
  neff /= std::max(L, 1);
  float alpha = float(std::max(neff - 1, 0.0)), beta = o.pseudo;
  Profile P;
  P.L = L;
  P.odds.assign(size_t(L) * kStride, 0);
  P.go.assign(L, go);
  P.ge.assign(L, ge);
  if (o.gappc > 0) {
    const float scale = float(neff) / wtot;  // weighted counts to effective sequences
    for (int i = 0; i < L; i++)
      P.go[i] = std::min(0.2f, (o.gappc * go + 0.5f * scale * open[i]) / (o.gappc + scale * occ[i]));
  }
  for (int i = 0; i < L; i++) {
    float g[kAA] = {0}, mix[kAA], z = 0;
    for (int b = 0; b < kAA; b++)
      if (f[i][b] > 0) for (int a = 0; a < kAA; a++) g[a] += f[i][b] * M.cond[b][a];
    for (int a = 0; a < kAA; a++) z += mix[a] = alpha * f[i][a] + beta * g[a];
    float* e = &P.odds[size_t(i) * kStride];
    for (int a = 0; a < kAA; a++) e[a] = mix[a] / (z * kBackground[a]);
    e[kUnknown] = 1;
  }
  return P;
}

}  // namespace kt
