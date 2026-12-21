// Regenerates src/params.h from labelled development sequences. Not part of the
// search: build.sh does not compile it.
//   g++ -std=c++17 -O2 -pthread -o estimate_params fit/estimate_params.cpp
//   ./estimate_params db.faa truth.tsv > src/params.h
// Baum-Welch for a local pair HMM on same-family pairs, starting from a matrix
// that only distinguishes identical from different residues.
#include <array>
#include <fstream>
#include <iostream>
#include <map>
#include <random>
#include <sstream>

#include "../src/seqio.h"

using Seq = std::vector<int>;
constexpr int A = 20, kIterations = 20, kPairsPerFamily = 80, kWorkers = 8;
constexpr double kFamilyWeight = 12, kPseudo = 40;

struct Pair { int a, b; double w; };
struct Counts { double sub[A][A] = {{0}}, open = 0, stay = 0, extend = 0, close = 0; };

static void expect(const Seq& a, const Seq& b, double w, const double odds[A + 1][A + 1], double go, double ge, Counts& c) {
  const int n = int(a.size()), m = int(b.size()), W = m + 2;
  const double start = 1.0 / (double(n) * m), mm = 1 - 2 * go, gm = 1 - ge;
  std::vector<double> M(size_t(n + 2) * W, 0), X(M), Y(M), bM(M), bX(M), bY(M);
  auto at = [&](int i, int j) { return size_t(i) * W + j; };
  double Z = 1;
  for (int i = 1; i <= n; i++)
    for (int j = 1; j <= m; j++) {
      M[at(i, j)] = odds[a[i - 1]][b[j - 1]] * (start + mm * M[at(i - 1, j - 1)] + gm * (X[at(i - 1, j - 1)] + Y[at(i - 1, j - 1)]));
      X[at(i, j)] = go * M[at(i - 1, j)] + ge * X[at(i - 1, j)];
      Y[at(i, j)] = go * M[at(i, j - 1)] + ge * Y[at(i, j - 1)];
      Z += M[at(i, j)];
    }
  for (int i = n; i >= 1; i--)
    for (int j = m; j >= 1; j--) {
      const double next = i < n && j < m ? odds[a[i]][b[j]] * bM[at(i + 1, j + 1)] : 0;
      bM[at(i, j)] = 1 + mm * next + go * (bX[at(i + 1, j)] + bY[at(i, j + 1)]);
      bX[at(i, j)] = gm * next + ge * bX[at(i + 1, j)];
      bY[at(i, j)] = gm * next + ge * bY[at(i, j + 1)];
      const double p = M[at(i, j)] * bM[at(i, j)] / Z * w;
      if (a[i - 1] < A && b[j - 1] < A) { c.sub[a[i - 1]][b[j - 1]] += p / 2; c.sub[b[j - 1]][a[i - 1]] += p / 2; }
      c.open += M[at(i, j)] * go * (bX[at(i + 1, j)] + bY[at(i, j + 1)]) / Z * w;
      c.stay += M[at(i, j)] * mm * next / Z * w;
      c.extend += (X[at(i, j)] * bX[at(i + 1, j)] + Y[at(i, j)] * bY[at(i, j + 1)]) * ge / Z * w;
      c.close += (X[at(i, j)] + Y[at(i, j)]) * gm * next / Z * w;
    }
}

int main(int argc, char** argv) {
  if (argc != 3) { std::cerr << "usage: estimate_params db.faa truth.tsv\n"; return 2; }
  kt::SeqSet db;
  if (!kt::read_fasta(argv[1], db)) return 1;
  std::map<std::string, int> index;
  std::vector<Seq> seq(db.size());
  for (size_t i = 0; i < db.size(); i++) { index[db.id[i]] = int(i); seq[i].assign(db.seq(i), db.seq(i) + db.len(i)); }
  // Curated families, numbered in the order of the truth table.
  std::ifstream truth(argv[2]);
  std::string line;
  std::getline(truth, line);
  std::map<std::string, int> number;
  std::vector<int> family(db.size(), -1);
  std::vector<bool> real(db.size(), false);
  while (std::getline(truth, line)) {
    std::vector<std::string> f;
    std::string x;
    std::istringstream in(line);
    while (std::getline(in, x, '\t')) f.push_back(x);
    if (f.size() < 5 || f[4] != "real" || !index.count(f[0])) continue;
    const int i = index[f[0]];
    real[i] = true;
    const int k = number.emplace(f[1], int(number.size())).first->second;
    if (f[1].size() < 2 || f[1].substr(f[1].size() - 2) != ".0") family[i] = k;
  }
  std::map<int, std::vector<int>> members;
  for (size_t i = 0; i < db.size(); i++) if (family[i] >= 0) members[family[i]].push_back(int(i));
  std::mt19937 rng(1);
  std::vector<Pair> pairs;
  for (auto& f : members) {
    const auto& v = f.second;
    if (v.size() < 2) continue;
    std::vector<Pair> c;
    for (size_t i = 0; i < v.size(); i++) for (size_t j = i + 1; j < v.size(); j++) c.push_back({v[i], v[j], 1});
    std::shuffle(c.begin(), c.end(), rng);
    if (c.size() > kPairsPerFamily) c.resize(kPairsPerFamily);
    for (auto& p : c) { p.w = std::min(double(v.size()) - 1, kFamilyWeight) / c.size(); pairs.push_back(p); }
  }

  double bg[A] = {0}, joint[A][A], total = 0, go = 0.02, ge = 0.6;
  for (size_t i = 0; i < db.size(); i++) if (real[i]) for (int r : seq[i]) if (r < A) { bg[r]++; total++; }
  for (double& x : bg) x /= total;
  for (int i = 0; i < A; i++) for (int j = 0; j < A; j++) joint[i][j] = 0.75 * bg[i] * bg[j] + (i == j ? 0.25 * bg[i] : 0);
  for (int it = 0; it < kIterations; it++) {
    double odds[A + 1][A + 1];
    for (int i = 0; i <= A; i++) for (int j = 0; j <= A; j++) odds[i][j] = i < A && j < A ? joint[i][j] / (bg[i] * bg[j]) : 1;
    std::vector<Counts> part(kWorkers);  // fixed split keeps the sums reproducible
    kt::parallel_for(kWorkers, kWorkers, [&](size_t k, int) {
      for (size_t p = k; p < pairs.size(); p += kWorkers) expect(seq[pairs[p].a], seq[pairs[p].b], pairs[p].w, odds, go, ge, part[k]);
    });
    Counts c;
    for (auto& x : part) {
      for (int i = 0; i < A; i++) for (int j = 0; j < A; j++) c.sub[i][j] += x.sub[i][j];
      c.open += x.open; c.stay += x.stay; c.extend += x.extend; c.close += x.close;
    }
    double sum = 0, row[A] = {0};
    for (int i = 0; i < A; i++) for (int j = 0; j < A; j++) sum += c.sub[i][j];
    for (int i = 0; i < A; i++) for (int j = 0; j < A; j++) row[i] += c.sub[i][j] / sum;
    for (int i = 0; i < A; i++) {
      bg[i] = 0;
      for (int j = 0; j < A; j++) {
        joint[i][j] = (c.sub[i][j] + kPseudo * A * row[i] * row[j]) / (sum + kPseudo * A);
        bg[i] += joint[i][j];
      }
    }
    go = c.open / (c.open + c.stay) / 2;
    ge = c.extend / (c.extend + c.close);
  }

  printf("// Pair-HMM parameters. All values were estimated for this tool by Baum-Welch\n"
         "// (expectation-maximisation over local alignments) on same-family sequence pairs\n"
         "// of the supplied development set, starting from an identity-only matrix.\n"
         "// No published substitution matrix was used. Order: ARNDCQEGHILKMFPSTWYV.\n"
         "// Written by fit/estimate_params.cpp.\n"
         "#pragma once\nnamespace kt {\n");
  printf("constexpr float kGapOpen = %.5ff;    // P(match -> gap), per gap direction\n", go);
  printf("constexpr float kGapExtend = %.5ff;  // P(gap -> gap)\n", ge);
  printf("constexpr float kBackground[20] = {\n    ");
  for (int i = 0; i < A; i++) printf("%.5ff%s", bg[i], i == A - 1 ? "};\n" : i == 9 ? ",\n    " : ", ");
  printf("// Natural-log odds ln(P(a,b) / (p(a) p(b))); symmetric, lower triangle.\nconstexpr float kLogOdds[210] = {\n");
  for (int i = 0; i < A; i++) {
    printf("    ");
    for (int j = 0; j <= i; j++) printf("%.2ff%s", std::log(joint[i][j] / (bg[i] * bg[j])), j == i ? ",\n" : ", ");
  }
  printf("};\n}  // namespace kt\n");
}
