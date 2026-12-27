# Joint Transfers for Hard Capacitated Facility Location

Qian Peng and Peiwei Wu · December 28, 2026 · Release 2.0.0

Correspondence goes to Qian Peng at <qianpeng@student.unimelb.edu.au>.

## Guarantees

The preprint treats explicitly listed unit clients, rational metric distances,
nonnegative rational opening costs and nonuniform integer hard capacities.
A deterministic polynomial-time algorithm runs two rounding procedures and
keeps the cheaper solution. Every opened site has one copy. All clients
receive integral assignments with zero capacity violation.

| Run | Factor | Comparison |
| --- | --- | --- |
| Pooled | 383/100 = 3.83 | Aggregate LP, hence the destination-labelled canonical LP and integral OPT |
| Ordinary | 513/125 = 4.104 | Ordinary canonical LP, hence the full An–Singh–Svensson MFN relaxation |

The aggregate LP weakens the destination-labelled LP by allowing a
distance-weighted excess on reverse arcs. A seven-client MFN point can
violate this allowance. The 3.83 guarantee does not extend to full MFN by
this argument. The 4.104 comparison is unconditional.

Each run collects a polynomial-size LP that certifies its lower bound.
A selected block can pass even when another block fails. Exact separation
of the full exponential masters remains open.

## Reproduce the arithmetic and finite checks

From the directory containing this file, use Python 3.9 or later with
assertions enabled. The verifier uses only the standard library. It
generates the examples locally with fixed seeds.

```sh
OMP_NUM_THREADS=1 python3 -IB -W error verify.py
```

A successful run exits 0 and ends with

```text
PASS. Ordinary and MFN 513/125, aggregate and labelled 383/100.
```

| Check | Ordinary | Pooled |
| --- | ---: | ---: |
| Transfer coefficients on closed intervals | 36 | 1,080 |
| Reserve coefficients on closed intervals | 0 | 186 |
| Strictly positive price coefficients | 58 | 899 |
| Budget arithmetic checks | 4,956 | 4,956 |
| End-to-end cases | 131 | 131 |
| Small LP optimizations among these cases | 40 | 40 |
| Projected cuts in the optimizations | 4 | 5 |
| Integral assignments tested against those cuts | 476 | 491 |
| Early opening patterns in the end-to-end cases | 4,160 | 4,160 |
| Additional transfer tests | 80 | 80 |

The 131 cases per run use 90 points derived from assignment mixtures,
40 optimized instances and one example of a selected pass. For these
cases the pooled run uses labelled witnesses. Separate tests exercise
aggregate witnesses and shared site decisions.

## Guide to the proof and verifier

| Manuscript | Routines | Purpose |
| --- | --- | --- |
| Sections 2–4 | `maxcut`, `run`, `transfer` | Select the block, realize path exchanges, test receiver gains and check hard capacities. |
| Sections 5–6 | `block_pieces`, `early_round`, `shared_bits` | Compute clipping on all block paths, allocate reverse arcs and fix repeated site bits. |
| Section 7 | `certify` | Check the rational polynomial coefficients over whole intervals. |
| Section 8 | `fixture_cut`, `optimize_fixture` | Test projected cuts and small reoptimizations. |
| Section 9 | `full_lift`, `seven`, `metric_b` | Check MFN partial assignments, aggregate blocks and the exact threshold in Metric B. |
| Section 10 | `completed_start` | Check a four-client example in which a completed start changes a clipping factor. |
| Appendix A | `price_limit` | Bound the scope of the specific scalar price inequalities. |

The finite tests cover 4,817 internal partial assignments reduced by
symmetry to 539 MFN tests, all 1,234 nontrivial aggregate blocks of the
unsplit Metric A instance and 860,864 feasible integral assignments in
the injection check. In Metric B the outside cost is `3 * eps`. The
specified block passes exactly at and above `eps = 1/9`, with or without
splitting. The four-client check uses all paths to obtain `v_ei = 1/4`
and `k_ei = 4/5`, even though only one start makes an early request.

Path enumeration, rational simplex and subset dynamic programming serve
as small-instance checks. The verifier does not implement the general
ellipsoid algorithm. The manuscript gives the proof for arbitrary
instances and the polynomial bit bounds.

## Build the preprint

The bibliography is embedded in `main.tex`. From this directory, run
Tectonic in a temporary directory to keep build products separate.
The first build may need network access for TeX packages.

```sh
build_dir="$(mktemp -d)"
cp main.tex "$build_dir/"
(cd "$build_dir" && tectonic --keep-logs --keep-intermediates main.tex)
printf '%s\n' "$build_dir/main.pdf"
```

## Citation and release history

Qian Peng and Peiwei Wu. Joint Transfers for Hard Capacitated Facility
Location. Preprint, December 28, 2026. Version 2.0.0.

The [concept DOI](https://doi.org/10.5281/zenodo.25694599) identifies
the preprint across releases. [Zenodo record 25696653](https://doi.org/10.5281/zenodo.25696653)
identifies the earlier release. The preferred citation in `CITATION.cff`
uses the concept identifier. The publication metadata in `.zenodo.json`
leaves the new record DOI to Zenodo.
