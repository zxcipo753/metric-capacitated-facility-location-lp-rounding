# A Deterministic 4.68-Approximation for Hard-Capacitated Metric Facility Location by LP Rounding

[Manuscript](main.pdf) · [LaTeX source](main.tex) · [Exact arithmetic checks](verify.py) · [Repository](https://github.com/zxcipo753/metric-capacitated-facility-location-lp-rounding)

[Qian Peng](https://orcid.org/0009-0009-2486-2485) and [Peiwei Wu](https://orcid.org/0009-0008-3096-1669)  
Correspondence to Qian Peng at [qianpeng@student.unimelb.edu.au](mailto:qianpeng@student.unimelb.edu.au)  
December 28, 2026 · Preprint 1.0.0

## Result

For explicitly listed unit clients, a rational metric, nonnegative rational opening costs and nonuniform integer hard capacities, the deterministic polynomial-time algorithm achieves **117/25 = 4.68** times the optimum of the multicommodity flow network relaxation of [An, Singh and Svensson](https://doi.org/10.1137/151002320). Every client is assigned integrally, each site can open once, and every capacity is respected.

The guarantee improves on the [5-factor local-search benchmark](https://doi.org/10.1007/978-3-642-33090-2_13) and [Kao’s approximately 9.09 LP rounding bound](https://doi.org/10.1137/1.9781611977554.ch40). The general MFN integrality gap lies in **[2, 4.68]**. Its exact value and a polynomial-time extension of this guarantee to binary-encoded client multiplicities remain open. For additive client-to-site distances, the gap is exactly two as a supremum.

## Reading the proof

- Sections 1–2 describe the selected flow test and the comparison with a minimum-cost fill.
- Sections 3–5 certify the capacity reservation for direct and residual service, charge the transfer budget only to sites left closed and construct the final assignment.
- Sections 6–7 certify the expected cost bound, fix the opening decisions by conditional expectation and give the exact budget search.
- Sections 8–9 give the gap examples, two sharp restricted bounds and the scope of the computational checks.

## Reproduction

Check the distributed files before rebuilding the PDF. The manifest covers the six other files, including the hidden Zenodo metadata file.

```sh
shasum -a 256 -c SHA256SUMS.txt
python3 -IB -W error verify.py
```

Use Python 3.9 or newer with the standard library and assertions enabled. The script uses fixed seeds and exact arithmetic. A successful run exits with status zero and ends with

```text
PASS. Exact 117/25 checks, rounding, cuts and gap witnesses.
```

The eight capacity polynomials and fourteen transformed coefficients certify inequalities over the stated intervals. The remaining checks are finite. They include 46,208 fill comparisons, 185 rounding runs, 6,144 opening patterns and 8,460 integral partial assignments for the lower-bound family. The verifier uses small LPs, enumeration and subset dynamic programming. It does not implement the general ellipsoid algorithm or provide a formal verification of the paper.

To build the self-contained manuscript, run `tectonic main.tex`. A locally rebuilt PDF may have a different checksum. The preferred preprint citation is in [CITATION.cff](CITATION.cff).

## Lean 4 companion archive (partial formalization)

Version `1.0.1` adds the Stage-1 Lean 4 companion archive `metric-cfl-468-lean4-v101.tar.gz`, verified across four independent kernel gates without custom axioms (138 audited root declarations; see `SCOPE.md` inside the archive for the exact boundary between formalized and analytic results).
