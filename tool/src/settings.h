// Tunable constants. All values were chosen on the supplied development set.
#pragma once
#include <string>
#include <utility>
#include <vector>

namespace kt {

struct Settings {
  // Filters: P-value limits per target, and the constants K of P = K L m exp(-s).
  double pu = 0.2, eu = 1500, pumin = 0.03, ku = 0.3;  // ungapped: clamp(eu / N, pumin, pu)
  double pg = 0.03, eg = 100, kg = 0.3;                // gapped: min(pg, eg / N)
  double minc = 16, maxc = 20000;  // fewest / most targets passing the ungapped filter
  double k = 3;                    // Forward score
  double eout = 1000;              // largest E-value kept in a result row
  // Profiles.
  double einc = 0.2, soft = 0.03;  // inclusion limit; weight 1 / (1 + E / soft)
  double ecorr = 0.5;              // targets below this E-value are decoded
  double pool = 20;                // targets below this E-value are re-aligned in 'r' passes
  double maxinc = 60, maxpool = 30;  // sequences per profile, with and without database scan
  double pseudo = 45, gappc = 1;   // pseudocount weights for residues and gap opening
  double omega = 0.0005;           // prior weight of the composition model
  double pmin = 0.01;              // smallest posterior kept
  // Consensus over neighbours.
  double nb = 30, nbe = 12, e50 = 3;  // most neighbours, their E-value limit, half-weight E-value
  double ns = 1;                   // neighbours that scan the database; the others score a pool
  double npool = 40;               // fewest targets a query puts into that pool
  double effort = 1000;            // neighbours times family size stays below this (at least 5)
  double seeds = 10;               // homologs of the query that seed a neighbour's profile
  double own = 0.1;                // weight of the query relative to all neighbours
  double hi = 80;                  // bits above which a vote grows only slowly
  double tail = 60;                // unaligned neighbour tails longer than this are cut off
  // Scaling.
  double sub = 1;                  // share of the database, by first-scan score, seen by later scans
  double large = 2e13, sublarge = 0.3;  // cells per pass that switch to ns = 0 and this share
  std::string qplan = "SrSr", nplan = "rSr", pplan = "Pr";

  // Development aid: override a constant from the command line (name=value).
  bool set(const std::string& arg) {
    size_t p = arg.find('=');
    if (p == std::string::npos) return false;
    const std::string name = arg.substr(0, p), value = arg.substr(p + 1);
    if (name == "qplan") return qplan = value, true;
    if (name == "nplan") return nplan = value, true;
    if (name == "pplan") return pplan = value, true;
    const std::vector<std::pair<const char*, double*>> all = {
        {"pu", &pu}, {"eu", &eu}, {"pumin", &pumin}, {"ku", &ku}, {"pg", &pg}, {"eg", &eg}, {"kg", &kg},
        {"minc", &minc}, {"maxc", &maxc}, {"k", &k}, {"eout", &eout}, {"einc", &einc}, {"soft", &soft},
        {"ecorr", &ecorr}, {"pool", &pool}, {"maxinc", &maxinc}, {"maxpool", &maxpool}, {"effort", &effort}, {"pseudo", &pseudo}, {"gappc", &gappc},
        {"omega", &omega}, {"pmin", &pmin}, {"nb", &nb}, {"nbe", &nbe}, {"e50", &e50}, {"ns", &ns}, {"sub", &sub}, {"large", &large}, {"sublarge", &sublarge},
        {"npool", &npool}, {"seeds", &seeds}, {"own", &own}, {"hi", &hi}, {"tail", &tail}};
    for (auto& x : all) if (name == x.first) return *x.second = atof(value.c_str()), true;
    return false;
  }
};

}  // namespace kt
