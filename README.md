# mep-voting-blocs

Do MEPs in the European Parliament vote with their country or with their party?
Final project for DTU 02807 Computational Tools for Data Science.

## What's in the repo

- `analysis.ipynb` - the full analysis, in the same order as the report
- `src/` - the code the notebook uses
  - `data_sources/` - downloads and prepares the voting data
  - `algorithms/` - our own signed Louvain, A-priori and PCY, and the SVD
  - `analysis/` - the analysis steps
  - `config.py` - all settings in one place
- `tests/` - tests for our own algorithms
- `results/final/` - the tables and figures used in the report

## How to run

Run everything from the repo root.

1. Install the requirements:

   ```bash
   pip install -r requirements.txt
   ```

2. Download the VoteWatch Europe data (2004-2019) from
   https://cadmus.eui.eu/handle/1814/74918 and put it in
   `data/raw/VoteWatch-EP-voting-data_2004-2022/`.

3. Download and prepare the rest of the data (takes about 30 minutes the first time):

   ```bash
   python src/prepare_data.py download build group-history merged verify
   ```

4. Open `analysis.ipynb` and run all cells (about 25 minutes, needs about 6 GB RAM).
   The results are saved in `results/final/`.

To run the tests:

```bash
python tests/test_signed_louvain.py
python tests/test_frequent_items.py
python tests/test_factions.py
```
