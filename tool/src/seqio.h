// Sequence input, residue encoding and small shared utilities.
#pragma once
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

namespace kt {

constexpr int kAA = 20;       // standard amino acids
constexpr int kUnknown = 20;  // X and everything that cannot be resolved
constexpr int kPad = 23;      // padding symbol, always scored as impossible
constexpr int kStride = 24;   // floats per profile row (3 AVX registers)

struct SeqSet {
  std::vector<std::string> id;
  std::vector<uint8_t> res;     // concatenated residues
  std::vector<size_t> off;      // off[i]..off[i+1]
  size_t size() const { return id.size(); }
  int len(size_t i) const { return int(off[i + 1] - off[i]); }
  const uint8_t* seq(size_t i) const { return res.data() + off[i]; }
};

inline void residue_table(uint8_t t[256]) {
  memset(t, 255, 256);
  const char* order = "ARNDCQEGHILKMFPSTWYV";
  for (int c = 'A'; c <= 'Z'; c++) t[c] = t[c + 32] = kUnknown;
  for (int i = 0; i < kAA; i++) t[int(order[i])] = t[order[i] + 32] = uint8_t(i);
  auto alias = [&](char a, char b) { t[int(a)] = t[a + 32] = t[int(b)]; };
  alias('U', 'C'); alias('O', 'K'); alias('B', 'D'); alias('Z', 'E'); alias('J', 'L');
}

inline bool read_fasta(const char* path, SeqSet& s) {
  FILE* f = fopen(path, "rb");
  if (!f) return false;
  std::vector<char> buf;
  size_t cap = 1 << 22, n = 0;
  buf.resize(cap);
  while (size_t k = fread(buf.data() + n, 1, cap - n, f)) {
    n += k;
    if (n == cap) buf.resize(cap *= 2);
  }
  fclose(f);
  uint8_t tab[256];
  residue_table(tab);
  s.res.reserve(n);
  size_t p = 0;
  while (p < n) {
    const char* nl = (const char*)memchr(buf.data() + p, '\n', n - p);
    size_t e = nl ? size_t(nl - buf.data()) : n;
    if (buf[p] == '>') {
      size_t a = p + 1;
      while (a < e && isspace((unsigned char)buf[a])) a++;
      size_t b = a;
      while (b < e && !isspace((unsigned char)buf[b])) b++;
      s.id.emplace_back(buf.data() + a, b - a);
      s.off.push_back(s.res.size());
    } else if (!s.id.empty()) {
      for (size_t i = p; i < e; i++) {
        uint8_t c = tab[(unsigned char)buf[i]];
        if (c != 255) s.res.push_back(c);
      }
    }
    p = e + 1;
  }
  s.off.push_back(s.res.size());
  return true;
}

template <class F>
void parallel_for(size_t n, int threads, F f) {
  std::atomic<size_t> next(0);
  auto work = [&](int t) {
    size_t i;
    while ((i = next++) < n) f(i, t);
  };
  std::vector<std::thread> pool;
  for (int t = 1; t < threads; t++) pool.emplace_back(work, t);
  work(0);
  for (auto& t : pool) t.join();
}

}  // namespace kt
