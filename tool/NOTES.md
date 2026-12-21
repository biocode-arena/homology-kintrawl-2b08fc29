# KinTrawl 1.0.0

Iterative profile search of protein queries with a family consensus ranking.
CPU only (x86-64 with AVX2 and FMA), protein sequences only.

## Algorithm

KinTrawl searches the database with each query, repeats the search with a
profile built from the hits, and then ranks every target by the average verdict
of the query and its confident relatives.

### 1. Filters

- **Ungapped scan.** Every query is compared with every database sequence. The
  query is a matrix of signed bytes in 32 interleaved segments; saturation at
  -128 acts as the zero floor of the local score, so a cell costs one add and
  one max. There is no k-mer index and no index construction.
- **Gapped filter.** Targets that pass (P < 0.2, tightening to 0.03 for large
  databases) get an 8-bit gapped Viterbi score, 32 targets at a time.
  Targets with P < min(0.03, 100/N) go on, where N is the number of sequences.

### 2. Scoring

- **Forward score.** A local pair hidden Markov model (match and two gap states)
  sums over all alignments of the profile and the target, in 8 or 16 float
  lanes. Per target, P = 3 L m exp(-s) for log-odds s, query length L and target
  length m; E = N P.
- **Posterior decoding.** Targets with E < 0.5 get a backward pass, which gives
  the probability of every residue pair. A small correction removes score that
  the average composition of the aligned profile columns already explains.
- For very long pairs, columns are checkpointed and recomputed to bound memory.

### 3. Profiles

Hits with E < 0.2 enter the profile with weight 1/(1 + E/0.03) times a
position-based sequence weight. Counts are posterior probabilities, not a single
alignment. Pseudocounts come from the substitution model; gap opening is
position specific. A query runs: scan, profile, re-align, scan, re-align.
At most 60 sequences, evenly spaced over the ranked list, build a profile.

### 4. Family consensus

Up to 30 neighbours (E < 12) of a query are searched as well, each starting from
the homologs that the query already found. Queries with more than about 33 hits
at E < 1 use fewer neighbours, down to 5, because their own profile is rich.

- The best neighbour scans the database. The others only score a shared pool
  of candidate targets, so they need no database pass.
- Every database entry is searched once per region and shared between queries.
- A neighbour with an unaligned tail longer than 60 residues is cut to the
  region aligned to the query, so it cannot vote through an unrelated domain.
- The final score of a target is the weighted mean of its scores (in bits) from
  the query and all neighbours. A neighbour has weight 1/(1 + E/3), using the
  better of query-to-neighbour and neighbour-to-query evidence.

### 5. Output columns

The bit score column is the consensus score and defines the order. The E-value
column comes from the search of the query itself, made monotone along that order
by isotonic regression, because the consensus is over-confident as a significance
estimate. E-value ties are therefore common; the bit score resolves them.

### Fitted parameters

`src/params.h` holds a 20 x 20 substitution matrix, background frequencies and two
gap probabilities. They were estimated for this tool by expectation maximisation
(Baum-Welch) over same-family pairs of the supplied development set, starting
from an identity-only matrix. No published matrix, external data or pretrained
model was used. `fit/estimate_params.cpp` is the estimator; it regenerates the file
exactly (commands are in its header) and is not part of the build. The constants in `src/settings.h` were tuned on the same set.

## Workflow

Inputs: query FASTA, database FASTA, output path, thread count.

1. `build.sh` compiles `src/main.cpp` with g++ into `bin/kintrawl`.
2. `run.sh` starts the binary (and builds it first if it is missing).
3. `src/seqio.h` reads both files; `src/main.cpp` sorts the database by length.
4. `src/consensus.h` creates the query searches and runs them in parallel.
5. `src/engine.h` performs one search: `src/ungapped.h` (scan),
   `src/gapped.h` (gapped filter), `src/pairhmm.h` (Forward and posterior),
   `src/profile.h` (profile), using `src/params.h` and `src/settings.h`.
6. `src/consensus.h` selects neighbours, searches them through `src/engine.h`,
   averages the votes and calibrates the E-values.
7. `src/main.cpp` writes the output.

Output: query ID, target ID, E-value, bit score; at most 4,000 hits per query, the
query itself left out. Results do not depend on the thread count.

## References

These publications describe ideas used here. All code was written for this tool;
no code or parameter table was copied.

- Smith TF, Waterman MS (1981) Identification of common molecular subsequences.
- Durbin R, Eddy S, Krogh A, Mitchison G (1998) Biological Sequence Analysis
  (pair HMMs, Forward-Backward, Baum-Welch).
- Henikoff S, Henikoff JG (1994) Position-based sequence weights.
- Altschul SF et al. (1997) Gapped BLAST and PSI-BLAST (iterated profiles,
  data-dependent pseudocounts).
- Park J et al. (1997) Intermediate sequences increase the detection of homology
  between distantly related sequences.
- Farrar M (2007) Striped Smith-Waterman (interleaved query layout).
- Rognes T (2011) Faster Smith-Waterman database searches with inter-sequence
  SIMD parallelisation.
- Eddy SR (2011) Accelerated profile HMM searches (ungapped filter, Forward
  scores, composition correction).

## Development results

Only `dev/mini-v2` was used: 250 queries, 2,700 database sequences (410,792
residues). Machine: shared AMD EPYC 7543 node, 8 threads.

### Main result

```
sh build.sh
./run.sh ../dev/mini-v2/queries.faa ../dev/mini-v2/db.faa hits.tsv 8
```

Scored with `score.score_run(dataset, hits, dataset, None)` from the supplied
`score.py`:

| metric | value |
|---|---|
| auc1_family | 0.7860 |
| auc1_homolog | 0.6833 |
| auc1_superfamily | 0.3877 |
| auc1_fold | 0.0475 |
| auc1_decoy_free_family | 0.8135 |
| cve_auc_epq1 | 0.5600 |

Run time includes parsing and output. CPU time was 4.0 to 4.4 s in every run;
peak memory was 140 MB with 8 threads. Wall time depended on other jobs on the
shared node:

| threads | 1 | 2 | 4 | 8 |
|---|---|---|---|---|
| wall, cores free (s) | 4.01 | 2.04 | 1.02 | 0.54 |
| wall, cores contended (s) | 4.21 | 2.20 | 1.39 | 1.52 |

The first row was measured just before the last parameter refresh, which changed
one matrix entry by 0.01 and no code. Outputs were byte-identical for all thread
counts.

### Ablation

"Official" is auc1_family on the 250 queries. "All" is the same measure over
all 698 eligible real sequences of the database used as queries, in five disjoint
query files; it was the main tuning target because it is less noisy.

| variant (`run.sh ... 8 <options>`) | official | all | CPU time (s) |
|---|---|---|---|
| one pass, no profile (`qplan= nb=0`) | 0.5254 | 0.5769 | 0.6 |
| iterated profile, no consensus (`nb=0`) | 0.6975 | 0.7293 | 1.8 |
| consensus of 10 neighbours (`nb=10`) | 0.7667 | 0.7836 | 3.6 |
| no neighbour scans (`ns=0`) | 0.7821 | 0.7967 | 4.0 |
| settings for very large inputs (`large=1`) | 0.7810 | 0.7943 | 3.7 |
| default | 0.7860 | 0.8003 | 4.4 |

### Is the substitution matrix overfitted?

The folds were split into two halves and the matrix was re-estimated on each
(measured before the parameter refresh mentioned above).

| evaluated on | matrix from the other half | from the same half | from all data |
|---|---|---|---|
| half 0 (366 queries) | 0.7303 | 0.7315 | 0.7486 |
| half 1 (332 queries) | 0.8504 | 0.8487 | 0.8605 |

Held-out folds score like training folds, so there is no sign of overfitting to
particular folds. The full-data matrix is better than both; more training data
is the likely reason, but some optimism cannot be excluded. The other constants
were tuned on all development queries without a held-out set, so the main result
is probably slightly optimistic. Most of them lie on broad plateaus.

Five further matrices, estimated from all data with other pair sets, pair weights
or pseudocounts, scored 0.790 to 0.797 on the "all" measure, against 0.800 for the
chosen one. Changing one matrix entry by 0.01 moved this measure from 0.8018 to
0.8003. Differences of about 0.005 are therefore within the noise.

### Ideas that did not help

- Scoring against shuffled copies of each target (with or without dipeptide
  preservation): no gain in AUC1 at about 1.7 times the run time.
- Mixing the query composition into the background: lower AUC1 at every strength.
- Averaging over the neighbours of the target as well, or votes on a square-root,
  logarithmic or probability scale: no gain.
- Substitution probabilities that depend on neighbouring residues: at most 0.0015
  nats per residue on held-out folds, against 0.53 for the matrix.

### Checks

Address and undefined-behaviour sanitizers reported nothing on 19 development
queries, also with checkpointing forced on and with `large=1`. Small variants of
supplied records were accepted: CRLF line ends, upper case, repeated identifiers,
empty records and queries that are absent from the database.

## Limits

- **AVX2 and FMA are required.** There is no fallback for other processors.
- **Larger databases were not measured**, because only the supplied development
  data may be used. The scan is exhaustive, so time grows with query residues
  times database residues. Above 2e13 such cells the tool switches to cheaper
  settings (`large` in `src/settings.h`); that threshold is an estimate.
- **Multi-domain proteins were not measured.** The development set contains single
  domains. Cutting neighbours to the aligned region is meant for them, but only
  its neutral effect on single domains was checked.
- **No comparison with other tools was run.** The harness performs those.
- The consensus needs relatives in the database. A query without any detectable
  neighbour gets the plain iterated profile result.
- Short cysteine-rich domains remain the weakest group: 0.64 on queries below 45
  residues, against 0.80 on average (the "all" measure). The development decoys
  keep the dipeptide counts of real sequences and can resemble such domains.
- E-values are estimates. On the development set there were 0.95 false positives
  per query at a reported E-value of 0.01, far more than a calibrated E-value
  would give. Use them for ranking, not as strict significance levels.
- Very long sequences (above 629 residues) were not measured.
