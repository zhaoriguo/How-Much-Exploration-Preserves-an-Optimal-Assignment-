# Minimax Experimental Design with Worker Reassignment

[Read the paper (PDF)](PaperC_JMLR.pdf) · [LaTeX source](main.tex) · [Reproduction scripts](reproduction/)

This repository contains the JMLR-format research draft, the data for its figures and tables, and the scripts used to reproduce the results.

## Build

On Overleaf, use `main.tex` as the main document with pdfLaTeX. To build locally, run the command below from the repository root. A full TeX distribution or Tectonic with an accessible bundle is required. The tested version was Tectonic 0.17.0. The included jmlr2e.sty is the unmodified [JMLR template](https://github.com/JmlrOrg/jmlr-style-file), using its preprint and abbreviated bibliography options. The shipped plot allows compilation without Python.

    tectonic --keep-logs main.tex

An alternative is pdflatex, bibtex on main, and two more runs of pdflatex. Page breaks can vary between engines. The research draft does not supply author details or declarations. The authors must complete metadata.tex and check journal requirements before submission.

## Reproduce

Use a fresh environment with Python 3.10 and the pinned packages. We ran Python 3.10.0 on Windows, with OPENBLAS_NUM_THREADS and OMP_NUM_THREADS set to 1. Use one BLAS thread when comparing floating-point results. The scripts overwrite only their corresponding result files or plot in this package.

    python -m pip install -r requirements.txt
    python reproduction/design.py
    python reproduction/audit.py
    python reproduction/plots.py
    python reproduction/workers.py

The first three commands after installation regenerate Table 1, the simulated comparisons, the analytical and permutation checks and Figure 1. The final command runs the six-process experiment for Table 2 and writes every run. It uses scikit-learn's bundled Digits and breast cancer data, with no external training data download. Launch as a script to support multiprocessing spawn. No GPUs are needed.

## Map of outputs

| Output under reproduction/results | Meaning |
|---|---|
| design.json | Five settings, 51 points each. The three simulated caps are entries 0, 25, 50. Arrays mean and se are in work, excess movement, squared error order. |
| audit.json | Branch checks, closed forms, comparison against 243 old values, numerical tolerances, constant-schedule lower bound and the old axial-direction counterexample. |
| workers.json | Summary per data set, codec, retention and role assignment. The suffix diff means a paired change against unchanged roles. |
| worker_runs.json | Ground-level records, including every round. The seven columns of steps are named by fields in workers.json. |

The five labels prescribed, varying, switch, constant and variable correspond to the five rows of Table 1 in that order. The array p is indexed from the first transition, which enters round two. The branch selected with probability prob is the higher-loss one. At a single-plan solution both records may agree. In a finite bracket, residual compares feasible work with the upper price endpoint's dual value. Floating-point roundoff can give a tiny negative residual. The solver addresses finite menus only. Its design.py price routine implements the block construction with no absolute cutoff on positive links. A strict zero cap uses the terminal price before any tolerance comparison.

The audit baseline in audit/reference_243.json is a compact export of three archived curves. Its sha256 is the hash of the historical parent JSON, not a required file dependency. The independent two-round calculation and direct physical enumeration do not call the previous solver. The latter evaluates the proposed designs and does not prove global optimality. The bits of eigenspaces at ties, Monte Carlo paths, zlib sizes and numerical summaries may differ across platforms. The negative control in design.py intentionally violates the conditional mean assumption. The separate workers.py compares movement and payloads outside the linear model.

Checksums in SHA256SUMS.txt cover all packaged inputs and saved results except the checksum list itself. Verify them before rerunning the scripts. Package sources include data-set citations and article references in references.bib.
