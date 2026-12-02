# Fixed-ranking capacity frontiers

Research extension to Technology screening and capacity analysis software v1.2.0. Companion to *Information–Capacity Substitution under Composition Constraints: Exact Certificates and Disconnected Feasibility Frontiers*. Standalone implementation; the original software and its published release remain unchanged.

Version 1.0.0. Creator: Antonio Clim (ORCID 0000-0003-4745-0431). The repository contains code and mathematical documentation only, not survey data, record-level predictions or new empirical output tables. See `LICENSING.md` for component-specific licences and data-provider terms.

## Reproduction

Tested on Linux, Python 3.13.5, with the versions in `requirements.txt`. Native Windows execution has not been verified. In an isolated environment, run from the extracted repository directory:

```sh
python -m pip install -r requirements.txt
python -B verify_bundle.py
python -B code/validate_frontier.py
```

The synthetic program produces `VALIDATION.json` in the current directory. For the empirical route obtain the exact published software ZIP from https://doi.org/10.5281/zenodo.24607471 and the research-materials ZIP from https://doi.org/10.5281/zenodo.24620357. Keep the authorised FAT input private; dataset https://doi.org/10.48529/assd-3j65, catalog https://microdata.worldbank.org/catalog/8209. Use the actual paths, with quoted strings where necessary. Do not copy FAT into this repository.

```sh
python -B prepare_inputs.py --software-zip "technology-screening-software.zip" --research-materials-zip "technology-screening-research-materials.zip" --out local_inputs
python -B code/run_empirical.py --repo local_inputs/software_v120 --fat "/path/to/authorised/FAT.zip" --out replay/empirical
python -B code/check_empirical.py --repo local_inputs/software_v120 --software-zip "technology-screening-software.zip" --fat "/path/to/authorised/FAT.zip" --results replay/empirical --historical local_inputs/country_policy_results.csv
```

Use a new output directory for each run. Outputs contain source-level aggregates and exact rational representations of computed endpoints; the data provider's conditions still apply. Keep all output private unless redistribution is authorised. The independent checker shares the curve construction; LP is numerical corroboration, not formal proof. This targeted experiment does not rerun every historical H7–H9 analysis. No external validation is claimed. No GitHub Actions are included.
