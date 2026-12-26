# KAEL | Active Ensemble Learning for Knowledge Graph Error Detection

KAEL combines multiple detectors' suspicious triples with a fixed annotation budget. This research baseline runs locally. It uses precomputed rankings or can learn a shared TransE representation and generate new rankings.

- **Paper** — Junnan Dong, Qinggang Zhang, Xiao Huang, Qiaoyu Tan, Daochen Zha and Zihao Zhao. [Active Ensemble Learning for Knowledge Graph Error Detection](https://doi.org/10.1145/3539597.3570368), WSDM 2023.
- **Source** — Adapted from [DEEP-PolyU/KAEL_WSDM23 at d93bcb0](https://github.com/DEEP-PolyU/KAEL_WSDM23/tree/d93bcb05ee2a9fc2c287e16e575e19a67a87c7d5). Please cite the paper when using KAEL. No upstream license file was present at this revision.
- **Project resources** — [Project page](https://www4.comp.polyu.edu.hk/~xiaohuang/knowledge-graph-learning.html#method-kael) · [Code ZIP](https://www4.comp.polyu.edu.hk/~xiaohuang/codes/KAEL.zip) · [Dataset guide](https://www4.comp.polyu.edu.hk/~xiaohuang/knowledge-graph-datasets.html#kael)

## Quick start

Open the extracted `KAEL/` folder. Detector names must be unique even when case is ignored. The default device is CPU. For CUDA, install a matching PyTorch build and add `--device cuda` to training and evaluation commands.

All six packages can share one Python 3.14 environment. If you installed the [shared requirements](https://www4.comp.polyu.edu.hk/~xiaohuang/codes/requirements.txt), activate that environment and run `python smoke_test.py` here. To install this package alone, follow the steps below.

```sh
python3.14 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python smoke_test.py
```

The smoke test uses synthetic inputs with no network access. The ZIP contains no datasets or model weights. To evaluate the four published UMLS detector rankings, obtain the authors' benchmark inputs under their applicable terms. The following explicit download verifies SHA-256 for each file against a fixed upstream commit.

```sh
python fetch_umls.py
python main.py --data UMLSdata --top-k 65 --budget 32 --output results/umls65
```

For manual setup, download `dictionary.csv`, `complex.txt`, `transe.txt`, `ckrl.txt` and `kgttm.txt` from the [authors' UMLSdata folder](https://github.com/DEEP-PolyU/KAEL_WSDM23/tree/d93bcb05ee2a9fc2c287e16e575e19a67a87c7d5/UMLSdata) into `UMLSdata/`. Each detector has 326 ranked rows. K values of 65, 195 and 326 follow the upstream UMLS convention. The default budget is floor(K/2). For this pinned UMLS release, each dictionary data row corresponds to the same 1-based line in `raw/UMLS-raw.txt`, available with `python fetch_umls.py --include-raw`.

## Inputs and outputs

`main.py` expects the following files in `--data`.

| File | Format |
| --- | --- |
| `dictionary.csv` | Header `label,v,...,v`. Each data row starts with `anomaly` (1) or `nominal` (0), followed by a shared numeric triple vector. |
| `<detector>.txt` | No header. One comma-separated vector per line, most suspicious first. Use exactly the same coordinates and precision as the dictionary. |

Pass detector names without suffixes in `--detectors`. Each detector must have at least K rows. Duplicate vectors refer to one candidate. A missing vector or conflicting label raises an error. For arbitrary rankings, ensure there are enough distinct candidates to fill K after excluding negative training queries.

The output directory contains `metrics.json`, `queries.csv` and `selected.csv`. The console also prints the metrics as JSON. `dictionary_row` indexes dictionary data rows starting at 1, excluding the header. The first occurrence identifies repeated vectors. `queries.csv` tracks feedback. Application predictions in `selected.csv` have no query label. The summary reports `precision_at_k`, the fraction of the K selections that are labeled errors (TNR in the paper, Eq. 12). For comparison, `base_error_fraction_at_k` measures each detector on its original K rows before deduplication. `repeated_rows_at_k` flags repeated vectors in those inputs.

## Generate fresh rankings

To train the included TransE and ComplEx detectors on the authors' [labeled graph](https://github.com/DEEP-PolyU/KAEL_WSDM23/blob/d93bcb05ee2a9fc2c287e16e575e19a67a87c7d5/raw/UMLS-raw.txt), run the following commands.

```sh
python fetch_umls.py --include-raw
python prepare.py --raw raw/UMLS-raw.txt --output prepared --epochs 10 --top-k 326
python main.py --data prepared --detectors transe complex --top-k 65 --budget 32 --output results/fresh
```

The raw input is whitespace-separated `head relation tail error_flag`, with no header. Flags must be 0 or 1. Training uses the noisy triples without inspecting their flags. The flags simulate annotation and permit final evaluation. Duplicate triples with agreeing labels are collapsed. The generated `triples.tsv` is aligned with the rows of `dictionary.csv`.

- The default detector pair is TransE and ComplEx. To add DistMult, pass `--detectors transe complex distmult` to both commands. The shared encoder always uses TransE.
- To include an external detector, pass e.g. `--scores ckrl=ckrl.csv` to `prepare.py` and add `ckrl` to the detector list for `main.py`. Use a headerless CSV of `head,relation,tail,suspicion`, with higher values indicating more suspicious triples. Repeat the flag for additional detectors.
- CKRL and KGTtm training code is outside the public release. The published UMLS experiment inputs include their rankings. To use WN18RR or FB15K-237, supply corresponding labeled noisy graphs or prepared rankings. The original clean benchmark alone does not provide the error labels or the four paper rankings.

## Algorithm and implementation notes

1. **Initialize** with the intersection of all top-K lists. Query each shared candidate once, in first-detector order, up to the budget. Retain all queried overlaps as in §3.3.1. With no intersection, the default is a ridge prior. The upstream first-two-detector fallback is available with `--pair-fallback`.
2. **Train** by choosing the largest candidate-specific upper confidence bound across detectors. Update only the selected arm from its feedback, exclude each queried ID from all arms and retain the confirmed training errors.
3. **Apply** the frozen policy to fill K unique slots. Ground-truth labels for these predictions are used only for evaluation. For a custom oracle, call `model.select` with a callback accepting a candidate ID and returning 0 or 1.

The port reconstructs the three stages from the public implementation and the paper. It fixes missing entry-point arguments, shared arm state, stale maxima, duplicate queries, and the original fallback that awarded a positive label to an unmatched vector. Ridge regression uses a rank-one update and vector-specific confidence terms (Eqs. 7–10). The default exploration coefficient is 100 as in the repository. Override it with `--alpha`. Each arm selects a penalty by ten-fold cross-validation on already queried observations at stage boundaries, with a fallback of 1 below ten labels. `--ridge 1` instead fixes the penalty and skips cross-validation.

The auxiliary detector pipeline replaces missing upstream batch helpers, filters sampled corruptions against observed triples and ranks observed triples after training. Detector settings, overlap handling and the choice of regularization can affect the results.

## Validation

Checked on macOS arm64 with CPU, CPython 3.14, NumPy 2.5.5 and PyTorch 2.15.0. The offline tests cover detector names, data validation and output safety. The published UMLS inputs also ran at all three K values, and the fresh TransE and ComplEx workflow ran for ten epochs. CUDA was not tested.

| K | Budget | This port, default settings | Paper, Table 2 |
| ---: | ---: | ---: | ---: |
| 65 | 32 | 46/65 (0.708) | 0.847 |
| 195 | 97 | 144/195 (0.738) | 0.716 |
| 326 | 163 | 210/326 (0.644) | 0.669 |

These checks use the authors’ four UMLS rankings. The input detector fractions are within 0.001 of the paper’s values. The new KAEL scores differ from the paper, so cite the configuration used in your comparison.
