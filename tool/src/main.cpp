// KinTrawl: iterative profile search with family consensus.
// usage: kintrawl queries.faa db.faa out.tsv threads [name=value ...]
#include "consensus.h"

using namespace kt;

int main(int argc, char** argv) {
  if (argc < 5) {
    fprintf(stderr, "usage: kintrawl queries.faa db.faa out.tsv threads\n");
    return 2;
  }
  Engine E;
  for (int i = 5; i < argc; i++)
    if (!E.opt.set(argv[i])) { fprintf(stderr, "kintrawl: bad option %s\n", argv[i]); return 2; }
  const int threads = std::max(1, atoi(argv[4]));

  SeqSet qs, raw;
  if (!read_fasta(argv[1], qs)) { fprintf(stderr, "kintrawl: cannot read %s\n", argv[1]); return 1; }
  if (!read_fasta(argv[2], raw)) { fprintf(stderr, "kintrawl: cannot read %s\n", argv[2]); return 1; }
  std::vector<int> order(raw.size());
  std::iota(order.begin(), order.end(), 0);
  std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return raw.len(a) < raw.len(b); });
  std::unordered_map<std::string, int> index;
  Database& db = E.db;
  db.s.res.reserve(raw.res.size());
  for (int i : order) {
    if (!index.emplace(raw.id[i], int(db.s.id.size())).second) continue;  // repeated identifier
    db.s.id.push_back(raw.id[i]);
    db.s.off.push_back(db.s.res.size());
    db.s.res.insert(db.s.res.end(), raw.seq(i), raw.seq(i) + raw.len(i));
    db.loglen.push_back(std::log(float(std::max(raw.len(i), 1))));
    db.shift.push_back(256 - int(std::ceil(ByteProfile::kUnitsPerNat * db.loglen.back())));
  }
  db.s.off.push_back(db.s.res.size());
  db.N = double(db.s.size());

  std::vector<int> self(qs.size());
  for (size_t q = 0; q < qs.size(); q++) {
    auto it = index.find(qs.id[q]);
    self[q] = it == index.end() ? -1 : it->second;
  }
  Consensus C(E, threads);
  const auto result = C.run(qs, self);

  // The bit score is the family consensus. The E-value never decreases along the
  // ranking, so (E-value, -bit score) reproduces the consensus order.
  std::vector<std::string> text(qs.size());
  parallel_for(qs.size(), threads, [&](size_t q, int) {
    char line[96];
    for (auto& v : result[q]) {
      snprintf(line, sizeof line, "\t%.6g\t%.4f\n", db.N * std::exp2(-double(v.ebits)), v.bits);
      text[q] += qs.id[q];
      text[q] += '\t';
      text[q] += db.s.id[v.t];
      text[q] += line;
    }
  });
  FILE* f = fopen(argv[3], "wb");
  if (!f) { fprintf(stderr, "kintrawl: cannot write %s\n", argv[3]); return 1; }
  for (auto& s : text) fwrite(s.data(), 1, s.size(), f);
  return fclose(f) ? 1 : 0;
}
