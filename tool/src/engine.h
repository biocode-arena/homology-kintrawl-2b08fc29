// Iterative profile search of one sequence: filters, Forward scoring, posterior
// decoding and profile updates.
#pragma once
#include "gapped.h"
#include "pairhmm.h"
#include "params.h"
#include "profile.h"
#include "seqio.h"
#include "settings.h"
#include "ungapped.h"

namespace kt {

struct Database {
  SeqSet s;                  // sorted by length
  std::vector<float> loglen;
  std::vector<int> shift;    // length correction of the byte scores, plus 256
  double N = 0;
};

struct Hit {
  int t;
  float s;                   // log-odds minus ln(query length * target length)
  double e;
  int cells;                 // index of the decoded alignment, or -1
  int from, to;              // aligned range on the target, or -1
};

struct Job {
  const uint8_t* seq;
  int len;
  int self;                  // database entry to leave out, or -1
  bool scan;                 // search the database (true) or only the pool
  std::vector<int> seeds;    // likely homologs, aligned first to start the profile
  std::vector<int> pool;     // targets to score if the database is not scanned
};

struct Range { int from, to; };

struct Scratch {             // per-thread memory
  // Per-target state is only cleared where the previous job touched it.
  void reset(size_t n) {
    if (hot.size() != n) {
      hot.assign(n, 0);
      range.assign(n, {-1, -1});
      corr.assign(n, 0.f);
      sum.assign(n, 0.f);
    }
    for (int t : touched) { hot[t] = 0; corr[t] = 0; range[t] = {-1, -1}; }
    marked.clear();
    touched.clear();
    first.clear();
  }

  Workspace ws;
  HmmTables hmm;
  ByteProfile bytes;
  GappedFilter gap;
  std::vector<float> lo, corr, sum;
  std::vector<uint8_t> u, hot;
  std::vector<int> cand, decode, rest, marked, touched;
  std::vector<Range> range;
  std::vector<short> first;  // length-corrected scores of the first scan
  int firstcut = 0;          // second scans skip targets below this score
  std::vector<std::vector<Cell>> cells;
};

class Engine {
 public:
  Settings opt;
  Model model;
  Database db;

  // Runs a plan of passes, each with the profile built from the previous one:
  // 'S' scans the database, 'P' scores the pool of the job, 'r' re-aligns the
  // current significant targets. Hits are sorted by decreasing score.
  void search(const Job& job, const std::string& plan, Scratch& w, std::vector<Hit>& hits) const {
    const int L = job.len;
    hits.clear();
    if (!L) return;
    w.reset(db.s.size());
    ProfileOptions po;
    po.pseudo = float(opt.pseudo);
    po.gappc = float(opt.gappc);
    const size_t most = size_t(job.scan ? opt.maxinc : opt.maxpool);  // sequences per profile
    Profile P = sequence_profile(model, job.seq, L, kGapOpen, kGapExtend);
    bool complete = job.seeds.empty() && job.scan;  // has this profile seen all its targets?
    if (complete) {
      select(P, w, job.self);
    } else {
      w.cand.clear();
      for (int t : job.seeds.empty() ? job.pool : job.seeds) if (t != job.self) w.cand.push_back(t);
    }
    evaluate(P, w, plan.empty(), most, hits);
    std::vector<int> used, ids;
    std::vector<Aligned> inc;
    for (size_t r = 0; r < plan.size(); r++) {
      const bool final = r + 1 == plan.size();
      inc.clear();
      ids.clear();
      for (auto& h : hits) {
        if (h.e >= opt.einc) break;
        if (h.cells < 0) continue;
        inc.push_back({float(1 / (1 + h.e / opt.soft)), db.s.seq(h.t), &w.cells[h.cells]});
        ids.push_back(h.t);
      }
      std::sort(ids.begin(), ids.end());
      const bool same = ids == used;
      if (same && complete) break;
      if (!same) {
        P = build_profile(model, job.seq, L, inc, po, kGapOpen, kGapExtend);
        used = ids;
        complete = false;
      }
      if (plan[r] == 'S') {
        select(P, w, job.self);
        complete = true;
      } else if (plan[r] == 'P') {
        w.cand.clear();
        w.rest.clear();
        for (int t : job.pool) if (t != job.self) (w.hot[t] ? w.cand : w.rest).push_back(t);
        byte_scores(P, w);
        gapped_filter(L, w);
        complete = true;
      } else if (!same) {
        w.cand.clear();
        for (auto& h : hits) if (h.e < opt.pool) w.cand.push_back(h.t);
        std::sort(w.cand.begin(), w.cand.end());
      } else {
        continue;
      }
      evaluate(P, w, final, most, hits);
    }
    locate(w, L, hits);
  }

 private:
  static constexpr float kUnit = ByteProfile::kUnitsPerNat;

  static void byte_scores(const Profile& P, Scratch& w) {
    w.lo.assign(size_t(P.L) * kStride, -100.f);
    for (int i = 0; i < P.L; i++)
      for (int a = 0; a <= kUnknown; a++)
        w.lo[size_t(i) * kStride + a] = std::log(P.odds[size_t(i) * kStride + a] + 1e-9f);
  }

  // Adds the targets of w.rest that reach the gapped threshold to w.cand.
  void gapped_filter(int L, Scratch& w) const {
    if (!w.rest.empty()) {
      w.gap.build(w.lo.data(), L, kUnit, kGapOpen, kGapExtend);
      const double pg = std::min(opt.pg, opt.eg / db.N);
      const int need = 256 + int(kUnit * (std::log(float(L)) + std::log(opt.kg / pg)));
      const uint8_t* seq[32];
      int len[32], score[32];
      for (size_t b = 0; b < w.rest.size(); b += 32) {
        const int c = int(std::min<size_t>(32, w.rest.size() - b));
        for (int k = 0; k < c; k++) { seq[k] = db.s.seq(w.rest[b + k]); len[k] = db.s.len(w.rest[b + k]); }
        w.gap.run(seq, len, c, score);
        for (int k = 0; k < c; k++)
          if (score[k] == 255 || score[k] + db.shift[w.rest[b + k]] >= need) w.cand.push_back(w.rest[b + k]);
      }
    }
    std::sort(w.cand.begin(), w.cand.end());
  }

  // Scans the database; admitted targets go to w.cand in length order.
  void select(const Profile& P, Scratch& w, int self) const {
    const int L = P.L;
    const size_t n = db.s.size();
    byte_scores(P, w);
    w.bytes.build(w.lo.data(), L);
    w.u.resize(n);
    // The P-value limits tighten with database size, because only targets that
    // can reach an interesting E-value are worth aligning.
    const double pu = std::min(opt.pu, std::max(opt.pumin, opt.eu / db.N));
    int hist[512] = {0};
    auto key = [&](size_t t) { return std::max(0, int(w.u[t]) + db.shift[t]); };
    const bool again = w.first.size() == n;
    for (size_t t = 0; t < n; t++) {
      const int m = again && w.first[t] < w.firstcut && !w.hot[t] ? 0 : db.s.len(t);
      w.u[t] = m ? uint8_t(ungapped_score(w.bytes, db.s.seq(t), m)) : 0;
      hist[key(t)]++;
    }
    if (!again && opt.sub < 1) {
      w.first.resize(n);
      for (size_t t = 0; t < n; t++) w.first[t] = short(key(t));
      size_t c = 0;
      w.firstcut = 512;
      while (w.firstcut > 0 && double(c) < opt.sub * double(n)) c += hist[--w.firstcut];
    }
    int cut = std::max(1, std::min(511, int(kUnit * (std::log(float(L)) + std::log(opt.ku / pu)) + 256)));
    size_t pass = 0;
    for (int k = 511; k >= cut; k--) pass += hist[k];
    while (pass < size_t(opt.minc) && cut > 1) pass += hist[--cut];
    while (pass > size_t(opt.maxc) && cut < 511) pass -= hist[cut++];

    // Saturated or previously significant targets go straight to Forward, the
    // others must also reach the gapped threshold.
    w.cand.clear();
    w.rest.clear();
    for (size_t t = 0; t < n; t++) {
      if (int(t) == self || !db.s.len(t)) continue;
      if (w.u[t] == 255 || w.hot[t]) w.cand.push_back(int(t));
      else if (key(t) >= cut) w.rest.push_back(int(t));
    }
    gapped_filter(L, w);
  }

  void load(LaneSet& T, const std::vector<int>& list, size_t b) const {
    T.n = int(std::min<size_t>(kLanes, list.size() - b));
    for (int k = 0; k < T.n; k++) { T.seq[k] = db.s.seq(list[b + k]); T.len[k] = db.s.len(list[b + k]); }
  }

  // Scores w.cand (length-sorted). Targets marked in w.hot were significant in
  // the previous pass and are decoded directly; the others need a Forward score
  // below ecorr first. In the final pass no profile follows, so known targets
  // only get a Forward score and keep their previous composition correction.
  // At most `most` targets are decoded, sampled evenly over the ranked list.
  void evaluate(const Profile& P, Scratch& w, bool final, size_t most, std::vector<Hit>& hits) const {
    const float lk = std::log(float(P.L)), omega = std::log(float(opt.omega));
    const double kN = opt.k * db.N;
    LaneSet T;
    float out[kLanes];
    hits.clear();
    w.hmm.build(P);
    w.decode.clear();
    w.rest.clear();
    for (int t : w.cand) (w.hot[t] == 1 && !final ? w.decode : w.rest).push_back(t);
    std::vector<Hit> fresh;
    if (!w.rest.empty()) {
      std::reverse(w.rest.begin(), w.rest.end());  // longest first
      const size_t n = w.rest.size();
      std::vector<const uint8_t*> seq(n);
      std::vector<int> len(n);
      std::vector<float> score(n);
      for (size_t k = 0; k < n; k++) { seq[k] = db.s.seq(w.rest[k]); len[k] = db.s.len(w.rest[k]); }
      forward(w.hmm, seq.data(), len.data(), int(n), w.ws, score.data());
      for (size_t k = 0; k < n; k++) {
        const int t = w.rest[k];
        const float s = score[k] - db.loglen[t] - lk - (w.hot[t] ? w.corr[t] : 0.f);
        const double e = kN * std::exp(-double(s));
        (e < opt.ecorr && !w.hot[t] ? fresh : hits).push_back({t, s, e, -1, w.range[t].from, w.range[t].to});
      }
    }
    std::sort(fresh.begin(), fresh.end(), better);
    const size_t room = most - std::min(most, w.decode.size());
    for (size_t i = 0; i < fresh.size(); i++) {
      if (sampled(i, fresh.size(), room)) w.decode.push_back(fresh[i].t);
      else hits.push_back(fresh[i]);
    }
    std::sort(w.decode.begin(), w.decode.end());
    if (w.cells.size() < w.decode.size() + kLanes) w.cells.resize(w.decode.size() + kLanes);
    for (size_t b = 0; b < w.decode.size(); b += kLanes) {
      load(T, w.decode, b);
      for (int k = 0; k < T.n; k++) w.cells[b + k].clear();
      posterior(w.hmm, T, w.ws, out, &w.cells[b], float(opt.pmin));
      for (int k = 0; k < T.n; k++) {
        const int t = w.decode[b + k];
        const auto& C = w.cells[b + k];
        const float corr = std::log1p(std::exp(omega + composition_score(P, C, T.seq[k])));
        const float s = out[k] - db.loglen[t] - lk - corr;
        w.corr[t] = corr;  // cleared through w.touched
        w.range[t] = aligned_range(C);
        w.touched.push_back(t);
        hits.push_back({t, s, kN * std::exp(-double(s)), int(b + k), w.range[t].from, w.range[t].to});
      }
    }
    std::sort(hits.begin(), hits.end(), better);
    for (int t : w.marked) w.hot[t] = 0;
    w.marked.clear();
    size_t n = 0;
    while (n < hits.size() && hits[n].e < opt.ecorr) n++;
    for (size_t i = 0; i < n; i++) {
      w.hot[hits[i].t] = sampled(i, n, most) ? 1 : 2;
      w.marked.push_back(hits[i].t);
      w.touched.push_back(hits[i].t);
    }
  }

  static bool better(const Hit& a, const Hit& b) { return a.s != b.s ? a.s > b.s : a.t < b.t; }

  // True for `room` of n ranks, evenly spaced and starting with the best.
  static bool sampled(size_t i, size_t n, size_t room) {
    if (n <= room) return true;
    return room && (i == 0 || i * room / n != (i - 1) * room / n);
  }

  // Expected emission odds of the aligned model positions, scored on the aligned
  // residues: high when both sides merely share a composition.
  static float composition_score(const Profile& P, const std::vector<Cell>& C, const uint8_t* seq) {
    float nu[kStride], mass = 1e-9f, c = 0;
    V n0 = _mm256_setzero_ps(), n1 = n0, n2 = n0;
    for (auto& x : C) {
      const float* e = &P.odds[size_t(x.i) * kStride];
      const V p = _mm256_set1_ps(x.p);
      n0 = _mm256_fmadd_ps(p, _mm256_loadu_ps(e), n0);
      n1 = _mm256_fmadd_ps(p, _mm256_loadu_ps(e + 8), n1);
      n2 = _mm256_fmadd_ps(p, _mm256_loadu_ps(e + 16), n2);
      mass += x.p;
    }
    _mm256_storeu_ps(nu, n0);
    _mm256_storeu_ps(nu + 8, n1);
    _mm256_storeu_ps(nu + 16, n2);
    for (int a = 0; a <= kUnknown; a++) nu[a] = std::log(std::max(1e-3f, nu[a] / mass));
    for (auto& x : C) c += x.p * nu[seq[x.j]];
    return c;
  }

  static Range aligned_range(const std::vector<Cell>& C) {  // cells are sorted by descending j
    size_t a = 0, b = C.size();
    while (a < b && C[a].p < 0.1f) a++;
    while (b > a && C[b - 1].p < 0.1f) b--;
    return a < b ? Range{C[b - 1].j, C[a].j} : Range{-1, -1};
  }

  // Aligned ranges for potential neighbours that were too weak to be decoded but
  // are long enough to carry a second domain.
  void locate(Scratch& w, int L, std::vector<Hit>& hits) const {
    std::vector<int> at;
    for (size_t h = 0; h < hits.size() && h < size_t(opt.nb) && hits[h].e < opt.nbe; h++)
      if (hits[h].from < 0 && db.s.len(hits[h].t) > L + int(opt.tail)) at.push_back(int(h));
    LaneSet T;
    float out[kLanes];
    std::vector<Cell> cells[kLanes];
    for (size_t b = 0; b < at.size(); b += 8) {
      T.n = int(std::min<size_t>(8, at.size() - b));
      for (int k = 0; k < T.n; k++) {
        const int t = hits[at[b + k]].t;
        T.seq[k] = db.s.seq(t); T.len[k] = db.s.len(t);
        cells[k].clear();
      }
      posterior(w.hmm, T, w.ws, out, cells, float(opt.pmin));
      for (int k = 0; k < T.n; k++) {
        const Range r = aligned_range(cells[k]);
        hits[at[b + k]].from = r.from;
        hits[at[b + k]].to = r.to;
      }
    }
  }
};

}  // namespace kt
