# IRQA-Benchmark-Audit

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24991825.svg)](https://doi.org/10.5281/zenodo.24991825)
[![License: MIT](https://img.shields.io/badge/code-MIT-blue.svg)](LICENSE)
[![License: CC BY 4.0](https://img.shields.io/badge/data-CC%20BY%204.0-lightgrey.svg)](LICENSE-DATA)

Replication package for a protocol-sensitivity analysis of image-retargeting
quality assessment (IRQA), plus a **reporting standard (R1–R8)** and an
**audit tool** that enforces it.

**Version 1.0.6 (2026-12-21)** · [GitHub repository](https://github.com/wenyang-huang/irqa-audit) · [Concept DOI](https://doi.org/10.5281/zenodo.24991825)

The claim this package supports is not "we propose a better metric". It is:

> On two public IRQA benchmarks, the same objective metric can change sign, and
> only two of the seven distance measures survive Bonferroni correction against
> a random ranking (four pass the uncorrected threshold). Most of this
> instability is invisible because the reporting protocol is not specified.
> We give a protocol that makes it visible, and a tool that checks compliance
> with it.

## What is here

| Path | Contents |
|---|---|
| `code/` | All analysis code (pure Python + numpy/scipy; CPU only, no training) |
| `code/irqa_report.py` | `compute` → standard report; `audit` → R1–R8 + L1–L3 checker |
| `code/make_card.py` | Builds a filled report card from the produced artifacts |
| `derived/` | Derived numeric tables (distances, per-image τ, votes); the three numeric tables are rebuilt by `reproduce.sh` step [6/6] |
| `figs/` | Figure 1 (forest plot + operator-count curve), panel (b) enlarged, the two-library comparison, and the Figure 3 rank bump chart — see `figs/README.md` for which file is which |
| `fetch_data.py` | Downloads and **SHA-256 verifies** the upstream datasets |
| `reproduce.sh` | One command, full chain |
| `NOTICE.md` | Data provenance and why no images are redistributed |

## Quick start

For **byte-identical** reproduction use **Python 3.13.16** and the pinned
dependencies in `requirements-lock.txt`; the run is CPU-only and needs nothing
beyond numpy / scipy / matplotlib. (Pillow arrives as a matplotlib dependency and
decodes the JPEG/PNG files inside the dataset zips.)

```bash
pip install -r requirements-lock.txt
python fetch_data.py --download     # ≈ 590 MB, one-off; skip if data/ is populated
bash reproduce.sh
sha256sum -c SHA256SUMS             # all 60 manifest entries must print OK
```

A Python **3.8+** environment with `requirements.txt` (minimum versions) is
supported for numerical equivalence; figure and JSON bytes can differ from the
release. See "Two levels of reproducibility" below before comparing hashes.

`fetch_data.py --check` only *verifies* an existing `data/` tree and exits
non-zero when anything is missing — deliberately not the first command on a fresh
clone. Every file is checked against a pinned SHA-256 and the scripts refuse to
run on a mismatch, so a reproduction cannot silently use a different version of
the data.

**If the NRID server rejects TLS**, add `--insecure`:

```bash
python fetch_data.py --download --insecure
```

`www.ee.nthu.edu.tw` still serves a certificate without a Subject Key Identifier,
which OpenSSL 3.2+ (the default in Python 3.13) refuses with
`CERTIFICATE_VERIFY_FAILED`. Skipping TLS verification does not weaken the
guarantee here: the downloader hashes every file against a pinned SHA-256 and
refuses to continue on a mismatch, so the bytes are identified exactly either way.
TLS is not the trust anchor in this package — the hash is.

### Windows

`reproduce.sh` is a bash script. Run it from a **Git Bash** terminal, which comes
with Git for Windows. It does **not** work from `cmd` or PowerShell: a normal Git
install only adds `Git\cmd` to `PATH`, and that directory contains `git.exe` but
no `bash.exe`, so `bash` stays not-found even after installing Git.

```bash
# in Git Bash, not cmd
cd /c/path/to/irqa-audit
bash reproduce.sh
```

### Slow PyPI

The three dependencies total ~60 MB. On a slow link:

```bash
pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple
```

## Data is not redistributed, and why

Neither RetargetMe nor NRID ships an explicit licence (no `LICENSE` file inside
the archives; no terms-of-use paragraph on the download pages — see
`NOTICE.md` for the check that was performed). Absent a licence, the safe
reading is *all rights reserved*, so this package **ships no images and no
third-party `.mat` files**. What it ships is:

- our own code (MIT, see `LICENSE`);
- our own **derived measurements** — metric distances computed by us, per-image
  Kendall τ, and transcribed aggregate vote counts (CC BY 4.0, see
  `LICENSE-DATA`), with attribution and a takedown clause;
- a downloader + checksum manifest so the raw data can be re-obtained from the
  original authors' servers.

## What the code reproduces

Every value below is produced by `reproduce.sh` from a clean clone, and the run
is deterministic **down to the byte**: the generated artefacts shipped in
`code/out/`, `figs/` and the three numeric tables in `derived/` are exactly what
a second run regenerates. Two sources of run-to-run variance were removed in
v1.0.4 — JSON/CSV were written with the platform line ending (CRLF on Windows)
and figures embedded a creation timestamp. JSON and CSV are now written with LF
and figures are saved with `metadata={"CreationDate": None}`, so
`sha256sum -c SHA256SUMS` still passes *after* the pipeline has overwritten
those files.

The byte-identical reference stack is **Python 3.13.16** with numpy 2.5.5,
scipy 1.18.1 and matplotlib 3.11.2 (the versions pinned in
`requirements-lock.txt`).

That includes starting from nothing. To check it the hard way:

```bash
rm -f code/out/* figs/*.pdf figs/*.png figs/*.csv \
      derived/retargetme_cl_distances.csv derived/nrid_cl_distances.csv derived/per_image_tau.csv
bash reproduce.sh                                   # rebuild all of them
sha256sum -c SHA256SUMS                             # every line must say OK
```

All eleven generated files under `figs/` come back, not just the last one: step [6/6] runs
`mkfig1b.py` (panel b), `mkfig1_audit.py` (Figure 1), `mkfig1.py` (two-library
comparison) and `mkfig3_bump.py` (Figure 3, rank bump chart), followed by
`export_derived.py` for the three numeric tables in `derived/`. (`figs/README.md`,
`derived/README.md` and `derived/nrid_votes.csv` are documentation or transcribed
input, not regenerated artefacts, so they are left alone by the command above.)
If any input those scripts need is missing, the step that produces it runs earlier —
`reproduce.sh` is the only supported entry point and it covers the whole chain.

### Two levels of reproducibility

`sha256sum -c SHA256SUMS` answers "are the bytes identical?", which is the right
question only when the dependency versions match. Both levels below are defensible,
and they are not the same claim:

| Level | What it asserts | Check with | Holds when |
|---|---|---|---|
| **Byte-identical** | every generated artefact is bit-for-bit what `reproduce.sh` regenerates, and all 60 manifest entries match | `sha256sum -c SHA256SUMS` | installed versions match `requirements-lock.txt` (with Python 3.13.16) |
| **Numeric-equivalent** | every *reported* quantity matches; only the EH diagnostic block and figure bytes move | `python check_reproduction.py` | any Python 3.8+ with numpy ≥ 1.24, scipy ≥ 1.10, matplotlib ≥ 3.7 |

`check_reproduction.py` has a third outcome, **FAIL** (exit code 1): a manifest
file is missing, or any reported CL quantity falls outside the 0.010 tolerance.

The 60 manifest entries comprise 18 regenerated artefacts (4 in `code/out/`,
11 in `figs/`, 3 in `derived/`) and 42 static files (scripts, documentation,
lock files and the transcribed votes).

Measured on **Python 3.8.1 + numpy 1.24.4 / scipy 1.10.1 / matplotlib 3.7.5**:
the pipeline runs to `R 8 / 8 | L 2 / 2` and all five reported CL quantities agree
with the release to **≤ 5 × 10⁻⁴** (they print identically at the three decimals
used in the paper), while **10 of the 60 hashes differ** — eight figures (the PDF/PNG
embed the matplotlib and font versions) and two JSON files (float summation order in
the bootstrap means, plus EH's direction labels flipping where two edge strengths tie
inside float noise; EH is excluded by the audit and its numbers enter no conclusion).
`check_reproduction.py` calls that `NUMERIC-EQUIVALENT`, not a failure:

```
$ python check_reproduction.py
SHA256SUMS: 60 entries
  byte-identical : 50
  differing bytes : 10
  ...
VERDICT: NUMERIC-EQUIVALENT  (reproduction valid; stack differs from the release)
```

If you need the byte level — for archiving, or to check that nothing was edited
by hand — install the pinned stack first:

```bash
pip install -r requirements-lock.txt
```

| Quantity | Value | Reference |
|---|---|---|
| CL pooled pairwise agreement (vs. published distances) | **0.894** (0.894–0.913 across 3 distance formulations) | `objData_CL` |
| CL mean per-image Kendall τ | **0.788** | `objData_CL` |
| CL vs. subjective, mean τ / sd | **−0.095 / 0.291** | paper Table 6(a): −0.068 / 0.301 |
| Max deviation from the published value | **0.027** (tolerance 0.10 ≈ 2 s.e.) | — |
| Within-image dynamic range, ours / reference | **1.37** (reference 1.53) | `objData_CL` |

Three different CL numbers appear in this package. They are **not**
interchangeable, and each is labelled by where it comes from:

| Value | What it measures | Produced by |
|---|---|---|
| **−0.064** | CL *as published*, i.e. scored from the benchmark's own `objData_CL` distance matrix | analysis of `objData_CL` (paper §1.3) |
| **−0.095** | CL *re-implemented here* (MPEG-7 CL descriptor), scored against the same votes | `reproduce.sh` step [4/6] |
| **−0.068** | the literature anchor — Rubinstein 2010 Table 6(a) | cited only, never computed in this package |

All three are negative: on RetargetMe, CL does not order retargeted images the way
the human votes do, whichever distance matrix is used. The 0.031 spread between
−0.064 and −0.095 is implementation and quantisation, not a difference between
libraries.

EH (edge histogram) is **not** reproduced. Its pooled agreement stays at
0.61–0.62 across 23 implementation variants, and the reference EH has a
within-image dynamic range of only 0.435 — it has almost no discriminative
power to begin with. The exclusion is recorded with a reason in the report card
and is checked by the audit tool, so it cannot be quietly dropped.

## Reporting standard R1–R8

| ID | Requirement |
|---|---|
| R1 | Declare the aggregation scheme; report at least two (per-image mean τ, pooled agreement, pooled τ) |
| R2 | Report bootstrap CIs resampled **by image**, not by operator pair |
| R3 | Report a random-ranking baseline and test significance against it |
| R4 | Report the subjective protocol: reference visibility, raters, votes per pair, tie handling |
| R5 | For cross-library claims, state whether the two designs are commensurable |
| R6 | Give code URL, data URL, and random seed |
| R7 | Report subjective reliability (split-half + Spearman-Brown) and the resulting correlation ceiling |
| R8 | Report the number of items n, and describe its effect via a standardised effect size — not via CI width |

## Implementation validation L1–L3

R1–R8 check *how you report*. L1–L3 check *whether the metric implementation is
right* — a perfectly reported number can come from a broken implementation.

| Level | Check | Pass criterion |
|---|---|---|
| L1 | Rank agreement with the reference implementation | pooled agreement ≥ 0.80 over ≥ 100 pairs |
| L2 | Reproduction of a published value | max abs deviation ≤ stated tolerance ≤ 0.10 — the 2 s.e. band. A bit-exact tolerance (0.010) is printed next to it as a precision statement, not as the verdict |
| L3 | Within-image dynamic range vs. reference | ratio in [0.6, 1.6]; otherwise the metric must be excluded with a written reason |

Try it on the included card:

```bash
cd code && python irqa_report.py audit --card out/report_card_irqa.json
```

```
R 8 / 8  |  L 2 / 2  |  1 metric(s) used

  All items present: the report satisfies R1-R8 and every metric used
  passes L1-L3. Reproducible and comparable.
```

Exit code is 0 on pass and 1 on any missing item, so the checker can gate CI:

```bash
cd code && python irqa_report.py audit --card out/report_card_irqa.json || exit 1
```

It is not a rubber stamp — delete one field and it names the gap and exits 1:

```bash
$ python -c "import json; d=json.load(open('out/report_card_irqa.json')); d.pop('R2_uncertainty'); json.dump(d, open('broken.json','w'))"
$ python irqa_report.py audit --card broken.json
  R1_  declares the aggregation scheme, at least two PASS
  R2_  bootstrap CI resampled by image        missing
  ...
  R 7 / 8  |  L 2 / 2  |  1 metric(s) used

  Missing items prevent independent verification; not submittable as is.
$ echo $?
1
```

A metric that is used must pass all three levels; a metric that is *not* used
must carry a non-empty `excluded_reason`. Omitting the field is a failure, which
is the point: the tool exists to stop "silently drop the metric that disagreed".

## Known limitations

- Only one metric survives L1–L3 (CL). BDS/BDW, SIFTflow, EMD are **not**
  reimplemented; that is stated as a limitation rather than papered over with
  look-alike implementations.
- The library effect and the implementation effect (same operator name,
  different implementation across the two datasets) cannot be separated on this
  data.
- NRID's per-rater votes are unavailable, so its reliability is estimated by a
  binomial split of each image's 300 votes (exchangeable-vote assumption, likely
  an overestimate); a questionnaire-level split-half is computed for RetargetMe
  only.

## Citing

The DOI below is the *concept* DOI: it always resolves to the latest archived
version, so it is safe to cite without pinning a version number.

> Huang, Wenyang. *IRQA-Benchmark-Audit: protocol-sensitive evaluation of
> image-retargeting quality metrics*. Zenodo, 2026.
> https://doi.org/10.5281/zenodo.24991825

A machine-readable entry is in `CITATION.cff`; the Zenodo deposit metadata is in
`.zenodo.json`. The concept DOI above always resolves to the latest archived
version; each archived release also receives a version-specific DOI.

```bibtex
@software{huang2026irqa,
  author  = {Huang, Wenyang},
  title   = {{IRQA-Benchmark-Audit: protocol-sensitive evaluation of image-retargeting quality metrics}},
  version = "1.0.6",
  year    = {2026},
  doi     = "10.5281/zenodo.24991825",
  url     = "https://github.com/wenyang-huang/irqa-audit"
}
```

## Release notes (1.0.6)

- Added the **Figure 3** rank bump chart and its generator `code/mkfig3_bump.py`:
  `figs/fig3_bump.pdf`, `figs/fig3_bump.png` and `figs/fig3_ranks.csv` are now
  part of the regenerated artefacts.
- Step [6/6] now runs `code/export_derived.py`, which regenerates
  `derived/per_image_tau.csv`, `derived/retargetme_cl_distances.csv` and
  `derived/nrid_cl_distances.csv` from the feature caches and shipped inputs;
  `derived/nrid_votes.csv` remains a static transcribed input.
- `figs/fig3_ranks.csv` is written with LF line endings on every platform.
- The release package contains 61 files: `SHA256SUMS` lists the other 60 entries
  (18 regenerated artefacts and 42 static files). Deleting all generated outputs
  and rerunning `reproduce.sh` under the pinned stack restores all 60 entries
  byte-identically.
- `code/make_card.py` now imports `SEED` from `irqa_report.py` (`SEED = 0`) so the report card stores the same seed as the analysis code; `code/out/report_card_irqa.json` was regenerated and the package was rebuilt and re-verified byte-identically after this change.
- Reported quantities and conclusions are unchanged from v1.0.5.

## Licence

Code: MIT (`LICENSE`). Derived data: CC BY 4.0 (`LICENSE-DATA`).
Upstream datasets: see `NOTICE.md`; original images and third-party `.mat` files
are not redistributed.

## Data and code availability

- Code: this repository (GitHub, `https://github.com/wenyang-huang/irqa-audit`) and the Zenodo archive
  (`https://doi.org/10.5281/zenodo.24991825`).
- Derived numeric tables: `derived/` (CC BY 4.0), regenerated from the pinned
  inputs by `reproduce.sh`.
- Raw datasets: not redistributed; use `fetch_data.py --download` to obtain them
  from the original authors' servers with SHA-256 verification.
