// Family consensus: the ranking of a query averages the searches of its
// confident neighbours, so that a target is judged by the whole family.
#pragma once
#include <numeric>
#include <unordered_map>

#include "engine.h"

namespace kt {

struct Vote { int t; float bits; int from, to; };  // bits = -log2(P-value per target)

struct Ranked { int t; float bits, ebits; };  // consensus score, and -log2(E / N)

class Consensus {
 public:
  Consensus(Engine& e, int threads) : E(e), opt(e.opt), nthreads(threads), scratch(threads) {
    log2n = float(std::log2(std::max(1.0, E.db.N)));
    first_job.assign(E.db.s.size(), -1);
  }

  // Rankings for all queries; self[q] is the database entry of query q or -1.
  std::vector<std::vector<Ranked>> run(const SeqSet& qs, const std::vector<int>& self) {
    // Cells of one pass of all queries over the database. Very large searches
    // drop the neighbour scans and shorten the second pass.
    const double work = double(qs.res.size()) * double(E.db.s.res.size());
    if (work > opt.large) { opt.ns = 0; opt.sub = std::min(opt.sub, opt.sublarge); }
    std::vector<int> job_of(qs.size());
    for (size_t q = 0; q < qs.size(); q++) {
      const int s = self[q];
      const bool same = s >= 0 && qs.len(q) == E.db.s.len(s) && !memcmp(qs.seq(q), E.db.s.seq(s), qs.len(q));
      if (same && first_job[s] >= 0) { job_of[q] = first_job[s]; continue; }
      job_of[q] = add_job(qs.seq(q), qs.len(q), s, true);
      if (same) { first_job[s] = job_of[q]; span[job_of[q]] = {0, E.db.s.len(s) - 1}; }
    }
    const int own = int(jobs.size());
    search_jobs([&](int j) { return j < own; }, opt.qplan);

    neighbours.resize(own);
    for (int j = 0; j < own; j++) choose_neighbours(j, own);
    for (size_t j = own; j < jobs.size(); j++) unique(jobs[j].seeds);
    search_jobs([&](int j) { return j >= own && jobs[j].scan; }, opt.nplan);
    if (opt.ns < opt.nb) {
      std::vector<std::vector<int>> pools(own);
      parallel_for(own, nthreads, [&](size_t j, int t) { pools[j] = shared_pool(int(j), own, scratch[t]); });
      for (int j = 0; j < own; j++)
        for (int x : neighbours[j]) if (x >= own && !jobs[x].scan && jobs[x].pool.size() < 2000)
          jobs[x].pool.insert(jobs[x].pool.end(), pools[j].begin(), pools[j].end());
      for (size_t j = own; j < jobs.size(); j++) unique(jobs[j].pool);
      search_jobs([&](int j) { return j >= own && !jobs[j].scan; }, opt.pplan);
    }
    size_t scans = 0;
    for (size_t j = own; j < jobs.size(); j++) scans += jobs[j].scan;
    fprintf(stderr, "kintrawl: %d query searches, %zu neighbour scans, %zu neighbour pools\n", own, scans, jobs.size() - own - scans);

    std::vector<std::vector<Ranked>> result(qs.size());
    parallel_for(qs.size(), nthreads, [&](size_t q, int t) { result[q] = tally(job_of[q], jobs.size(), scratch[t], true); });
    return result;
  }

 private:
  Engine& E;
  Settings& opt;
  int nthreads;
  float log2n;
  std::vector<Scratch> scratch;
  std::vector<Job> jobs;
  std::vector<Range> span;                    // region of the database entry a job covers
  std::vector<int> next_job;                  // further jobs of the same database entry
  std::vector<int> first_job;                 // per database entry
  std::vector<std::vector<Vote>> rows;        // result per job, best first
  std::vector<std::vector<int>> neighbours;   // per query job: neighbour jobs in rank order

  static void unique(std::vector<int>& v) {
    std::sort(v.begin(), v.end());
    v.erase(std::unique(v.begin(), v.end()), v.end());
  }

  int add_job(const uint8_t* seq, int len, int self, bool scan) {
    jobs.push_back({seq, len, self, scan, {}, {}});
    span.push_back({-1, -1});
    next_job.push_back(-1);
    return int(jobs.size()) - 1;
  }

  // The rows vector is sized before the threads start; every job writes its own.
  template <class Pick>
  void search_jobs(Pick pick, const std::string& plan) {
    std::vector<int> order;
    for (size_t j = 0; j < jobs.size(); j++) if (pick(int(j))) order.push_back(int(j));
    std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return jobs[a].len > jobs[b].len; });
    rows.resize(jobs.size());
    const float lk = float(std::log(opt.k));
    parallel_for(order.size(), nthreads, [&](size_t i, int t) {
      std::vector<Hit> hits;
      E.search(jobs[order[i]], plan, scratch[t], hits);
      std::vector<Vote> r;
      for (auto& h : hits) if (h.e <= opt.eout) r.push_back({h.t, (h.s - lk) / float(M_LN2), h.from, h.to});
      rows[order[i]] = std::vector<Vote>(r);
      std::vector<int>().swap(jobs[order[i]].pool);
    });
  }

  // Job for the part of entry t that is aligned to the query. Long unaligned
  // tails are cut, so that a neighbour does not vote through another domain.
  int neighbour_job(const Vote& v) {
    const int m = E.db.s.len(v.t), tail = int(opt.tail), margin = 15;
    Range r{0, m - 1};
    if (v.from >= 0) {
      if (v.from > tail) r.from = v.from - margin;
      if (m - 1 - v.to > tail) r.to = v.to + margin;
    }
    int* link = &first_job[v.t];
    while (*link >= 0) {
      const Range& o = span[*link];
      if (std::abs(o.from - r.from) <= 2 * margin && std::abs(o.to - r.to) <= 2 * margin) return *link;
      link = &next_job[*link];
    }
    const int j = int(jobs.size());
    *link = j;  // before add_job, which may move next_job
    add_job(E.db.s.seq(v.t) + r.from, r.to - r.from + 1, v.t, false);
    span[j] = r;
    return j;
  }

  void choose_neighbours(int j, int own) {
    const auto& r = rows[j];
    const float need = log2n - float(std::log2(opt.nbe)), seed = log2n - float(std::log2(opt.pool));
    size_t family = 0;
    while (family < r.size() && r[family].bits > log2n) family++;
    const size_t most = size_t(std::min(opt.nb, std::max(5.0, opt.effort / double(family + 1))));
    for (size_t k = 0; k < r.size() && k < most && r[k].bits > need; k++) {
      const int x = neighbour_job(r[k]);
      neighbours[j].push_back(x);
      if (x < own) continue;
      if (k < size_t(opt.ns)) jobs[x].scan = true;
      auto& sd = jobs[x].seeds;
      if (sd.size() > 4 * size_t(opt.seeds)) continue;
      for (size_t i = 0; i < r.size() && i < size_t(opt.seeds) && r[i].bits > seed; i++) sd.push_back(r[i].t);
      if (jobs[j].self >= 0) sd.push_back(jobs[j].self);
    }
  }

  // Best targets of query job j according to the searches finished so far.
  std::vector<int> shared_pool(int j, int own, Scratch& w) {
    auto best = tally(j, own, w, false);
    size_t n = 0;
    while (n < best.size() && (n < size_t(opt.npool) || (n < 1000 && best[n].bits > log2n))) n++;
    best.resize(n);
    std::vector<int> p;
    for (auto& v : best) p.push_back(v.t);
    if (jobs[j].self >= 0) p.push_back(jobs[j].self);
    return p;
  }

  // Weighted mean of the votes of the query and its neighbours. Without `all`,
  // only neighbours that scanned the database take part.
  std::vector<Ranked> tally(int j, size_t own, Scratch& w, bool all) {
    const auto& direct = rows[j];
    const float lo = log2n - float(std::log2(opt.eout)), hi = float(opt.hi), mid = log2n - float(std::log2(opt.e50));
    w.reset(E.db.s.size());
    auto& sum = w.sum;
    std::vector<int> seen;
    auto add = [&](int t, float v) { if (sum[t] == 0.f) seen.push_back(t); sum[t] += v; };
    auto vote = [&](const std::vector<Vote>& r, float weight) {
      for (auto& x : r) {
        const float v = (x.bits > hi ? hi + 0.1f * (x.bits - hi) : x.bits) - lo;
        if (v > 0) add(x.t, weight * v);
      }
    };
    float total = 0;
    size_t used = 0;
    for (size_t k = 0; k < neighbours[j].size(); k++) {
      const int x = neighbours[j][k];
      if (!all && x >= int(own) && !jobs[x].scan) continue;
      float b = direct[k].bits;  // evidence for the neighbour from either side
      if (jobs[j].self >= 0)
        for (auto& y : rows[x]) if (y.t == jobs[j].self) { b = std::max(b, y.bits); break; }
      const float weight = 1.f / (1.f + std::exp2(mid - b));
      total += weight;
      vote(rows[x], weight);
      add(direct[k].t, weight * (hi - lo));
      used++;
    }
    const float mine = used ? float(opt.own) * total + 0.5f : 1.f;
    vote(direct, mine);
    total += mine;
    std::vector<Ranked> out;
    for (int t : seen) {
      if (t != jobs[j].self) out.push_back({t, lo + sum[t] / total, lo - 1});
      sum[t] = 0;
    }
    std::sort(out.begin(), out.end(), [](const Ranked& a, const Ranked& b) { return a.bits != b.bits ? a.bits > b.bits : a.t < b.t; });
    if (out.size() > 4000) out.resize(4000);
    if (all) significance(direct, out, sum);
    return out;
  }

  // The consensus decides the order but is too optimistic as a significance
  // estimate. E-values therefore come from the search of the query itself,
  // made monotone along the ranking by isotonic regression.
  static void significance(const std::vector<Vote>& direct, std::vector<Ranked>& out, std::vector<float>& bits) {
    for (auto& v : direct) bits[v.t] = v.bits;
    struct Block { double sum; int n; };
    std::vector<Block> blocks;
    for (auto& r : out) {
      blocks.push_back({bits[r.t] != 0.f ? bits[r.t] : r.ebits, 1});
      while (blocks.size() > 1) {
        const Block b = blocks.back();
        Block& a = blocks[blocks.size() - 2];
        if (a.sum * b.n >= b.sum * a.n) break;
        a.sum += b.sum;
        a.n += b.n;
        blocks.pop_back();
      }
    }
    size_t i = 0;
    for (auto& b : blocks) for (int k = 0; k < b.n; k++) out[i++].ebits = float(b.sum / b.n);
    for (auto& v : direct) bits[v.t] = 0;
  }
};

}  // namespace kt
