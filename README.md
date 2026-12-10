# shadeMPPT

Code and research data for *When does searching for another power peak increase photovoltaic string energy under changing shade?* by Kyungdoe Han.

## Reproduce the results

Run these commands from the repository root. Once Docker has built the image, the summary and figures run offline.

~~~sh
docker compose build research
docker compose run --rm research python summarize.py
docker compose run --rm research python render_figures.py
~~~

The summary reads the annual energies of 60 roofs from case C092. Trigger-only operation loses 0.6236% of pooled reference energy. Full scans every 15 minutes reduce that loss to 0.0306%. Twenty-one roofs gain energy and 39 lose energy. The terminal-measurement controller gains 0.020 percentage points against six-minute scans with current-based stopping. The stored paired roof-bootstrap interval is 0.019 to 0.021 percentage points.

## Find a calculation

| Location | Contents |
| --- | --- |
| `model/` | Electrical models, shading, tracker behavior and energy accounting |
| `analysis/` | Study calculations and their shared routines |
| `results/C*/run.json` | Recorded inputs, outputs, parameters and checks for the cases underlying the paper |
| `results/C072/` through `results/C085/` | Selected histories, traces and frozen controller parameters used by downstream analyses and plots |
| [Model parameters](references/parameter_evidence.md) | Device specifications and assumptions used in the sensitivity calculations |
| `data/input_register.json` | Measurement periods, weather and device inputs, file hashes and selection criteria |
| `data/enphase_source_inventory.csv` | Residential archive identifiers and the study's selection of sites and modules |

C048 contains the calibrated group-model results. C092 compares the cell and group models on 60 roofs. C098 gives the gain or loss on each roof from fifteen-minute scans. C101 tests how the controller responds to errors in estimated unshaded output. Each run record names the analysis script under `code.script`. Its hashes identify the files used at the time of the run.

The short C092 test runs three two-day simulations with the stored controller parameters.

~~~sh
docker compose run --rm research python -m analysis.c092_cells_comparison_roofs smoke
~~~

## Measurement and weather inputs

- The unchanged files `IV_SPM045P.mat` and `IV_TSM72.mat` come from Jieming Ma, *I-V characteristic data of photovoltaic systems operating under partial shading conditions*, version 1 (2021), licensed under CC BY 4.0. [Dataset](https://doi.org/10.17632/yy288mjcn2.1) · [License](https://creativecommons.org/licenses/by/4.0/)
- The three hourly weather files in `data/raw/tmy/` are PVGIS-ERA5 typical meteorological years for Phoenix, Denver and Seattle. [European Commission Joint Research Centre, PVGIS](https://re.jrc.ec.europa.eu/pvg_tools/en/)
- The electrical model uses the March 5, 2019 CEC module library distributed with pvlib 0.11.1. [System Advisor Model CEC module library](https://github.com/pvlib/pvlib-python/blob/v0.11.1/pvlib/data/sam-library-cec-modules-2019-03-05.csv)
- For cases using measured irradiance, run `docker compose run --rm research python tools/fetch_midc_bms.py 2021` to prepare the 2021 Golden, Colorado, Baseline Measurement System series. The input register records the checksum of the series used in the study. [SRRL BMS dataset](https://doi.org/10.7799/1052221)
- For the PVDAQ field calculations, run `docker compose run --rm research python tools/fetch_pvdaq.py`. It retrieves 37 string-current series plus the irradiance and combiner-voltage series for system 9069 and verifies each file against its archived SHA-256 checksum. [PVDAQ collection](https://doi.org/10.25984/1846021) · [System metadata](https://oedi-data-lake.s3.amazonaws.com/pvdaq/2023-solar-data-prize/9069_OEDI/metadata/9069_system_metadata.json)
- For a fresh analysis of the residential records, obtain the 2015 city archives from the DuraMAT Enphase Micro-Inverter project. Provider access may require registration. The source inventory lists the archive and member names. Mount the city directories under `/duramat` and run `python tools/enphase_extract.py 2015` inside the research container. The extractor writes the cache read by C043. [DuraMAT project](https://hero.nlr.gov/data-repo/api/v1/production-duramatdh-app/project/6448b09a-f253-4e5c-9a97-e9e88b628df5)
