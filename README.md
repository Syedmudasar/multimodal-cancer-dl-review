# Multimodal deep learning for cancer diagnosis and prognosis: code and data for the review

Code and data that reproduce every figure of the review

> *Multimodal deep learning for cancer diagnosis and prognosis: A methodological review of architectures,
> fusion strategies, and foundation models* (submitted to *Neurocomputing*).

The review charts 50 published models (32 models of the six architecture tables, 10 landmark multimodal
fusion models, and 8 pathology foundation models). Every count in the statistics figures is computed
from `data/models_coded.csv`, so a figure can be checked or updated by editing that file and re-running
the scripts.

## Repository structure

```
data/
  models_coded.csv        one row per charted model: family, year, clinical task, data types, data source
  code_availability.csv   public code / weights of the 18 landmark and foundation models (checked 17 Nov 2026)
  public_datasets.csv     public datasets, links, and the data types each provides
figures/
  style.py                shared style: print-size fonts, fixed colour per data type, greyscale-safe palettes
  fig_*.py                one script per figure (see table below)
scripts/
  run_all.sh              regenerate all figures into output/ and the numbered submission TIFFs
  check_fonts.py          report the printed size of the smallest text in each figure
hpc/
  setup_hpc.sh            one-time setup on a SLURM cluster (folder, clone, conda environment)
  run_figures.slurm       SLURM job that regenerates all figures
```

## Figures

| Fig. | Script | Content |
|---|---|---|
| 1 | `fig_process.py` | Overview of the review process (planning, conducting, reporting) |
| 2 | `fig_sources.py` | Reviewed sources per year and per publisher |
| 3 | `fig_datasets.py` | Data types in each public dataset; validation design of the landmark fusion models |
| 4 | `fig2_overview.py` | Scope of the review: data types, encoder families, fusion mechanisms, clinical tasks |
| 5 | `fig3_architectures.py` | The six architecture families |
| 6 | `fig_foundation_models.py` | Pretraining scale and evaluation breadth of pathology foundation models |
| 7 | `fig4_hexafuse.py` | Proposed model (HexaFuse) |
| 8 | `fig_tasks.py` | Clinical tasks of the 42 task-specific models |
| 9 | `fig_task_family.py` | Clinical tasks per architecture family |
| 10 | `fig_arch_pie.py` | Models per architecture type |
| 11 | `fig_arch_year.py` | Models per year, overall and per architecture family |
| 12 | `fig_modality_family.py` | Data types used per architecture family |
| 13 | `fig_landmark_repro.py` | Reproducibility and validation indicators of the landmark fusion models |
| 14 | `fig_challenges.py` | Challenges, opportunities, and future prospects |

Colours are fixed per data type in every figure: histopathology red, genomics and other omics blue,
radiology yellow, clinical variables and text green. Bars also carry hatching, so all figures remain
readable when printed in black and white.

## Quickest way: one file

`make_all_figures.py` contains everything (style, data, and all 14 figures) in one file:

```bash
pip install matplotlib numpy pillow
python make_all_figures.py          # writes figures_out/: <name>.pdf, .png, .tiff and Fig1.tif ... Fig14.tif
```

Upload the `.pdf` files to the Overleaf project; their names match the `\includegraphics` commands.

## Running locally (separate scripts)

```bash
python -m venv .venv && source .venv/bin/activate      # or: conda env create -f environment.yml
pip install -r requirements.txt
bash scripts/run_all.sh                                # figures -> output/, TIFFs -> output/submission/
python scripts/check_fonts.py                          # optional: printed font sizes
```

Each script writes a vector PDF (used in the LaTeX manuscript), a 600-dpi PNG, and a 600-dpi TIFF.
Set `FIG_OUT=/some/folder` to write the figures elsewhere.

## Running on a SLURM cluster

```bash
bash hpc/setup_hpc.sh          # creates ~/review_figures, clones the repository, builds the conda env
cd ~/review_figures/multimodal-cancer-dl-review
sbatch hpc/run_figures.slurm   # CPU-only job, about one minute
```

Edit the `#SBATCH` lines (partition, QoS, account) to match your cluster.

## Data notes

* `models_coded.csv` codes each model from the description in the review's tables; `year` is the
  publication year of the cited source. Data-type columns are 1 when the model uses that data type.
* The review-process figure (`fig_process.py`) summarises the planning, conducting, and reporting stages; record-level counts were not kept at the
  identification and screening stages. If the search is re-run, set `N_IDENTIFIED`, `N_AFTER_DEDUP`,
* Values in `fig_foundation_models.py` and `fig_sources.py` are typed in the scripts, with their sources
  given in each script's docstring.

## Licence

Code: MIT (see `LICENSE`). The coded data in `data/` may be reused with citation of the review.
