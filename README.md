# Kaggle Playground S6E9: predicting electric vehicle purchases

![Who will buy an electric car?](docs/cover.png)

[Русская версия](README.ru.md)

## Problem

Kaggle Playground Series, Season 6, Episode 9. Given a synthetic table about potential car buyers (income, daily commute, charging stations near home and work, subsidy, range anxiety, environmental concern, current car type, city type and so on), predict the probability that a person will buy an electric vehicle (`Will_Buy_EV`). The metric is ROC-AUC, so the ranking of rows matters, not calibrated probabilities.

Business reading: a ranked list of people to show an EV advert to. `01_eda_baseline.ipynb` has an illustration of profit versus threshold under assumed numbers (a contact costs 5, a buyer brings 100). These are placeholders, not real data; replace them with real values before drawing any conclusion.

## Data

668,665 training rows, 286,571 test rows, 17.46% positives (from the checks in the notebooks). The data are synthetic, generated from a small original dataset. I do not publish the data (Kaggle rules). To get them:

```bash
pip install kaggle                      # and put your API token in ~/.kaggle/kaggle.json
kaggle competitions download -c playground-series-s6e9 -p data
unzip data/playground-series-s6e9.zip -d data
```

(The competition slug `playground-series-s6e9` was confirmed with the Kaggle API. You must accept the rules on the Kaggle site first.)

## Pipeline

```mermaid
flowchart LR
    A["train.csv, test.csv<br/>(Kaggle)"] --> B["EDA and checks"]
    B --> C["Features: generator formula,<br/>income and commute hierarchy"]
    C --> D["10-fold CV,<br/>fold-safe target encoding"]
    D --> E["LightGBM, XGBoost, LightGBM without<br/>encodings, CatBoost, TabM<br/>(TabCutMix on the train part)"]
    E --> F["Rank blend,<br/>weights chosen on OOF halves"]
    F --> G["submission.csv"]
```

## Approach

Out of about 40 notebooks I kept two. The rest were experiments and duplicates.

- `notebooks/01_eda_baseline.ipynb`: data inspection, EDA, features, LightGBM, XGBoost and CatBoost on shared 5 folds, rank blend, error analysis, profit-versus-threshold illustration under assumed numbers.
- `notebooks/02_final_pipeline.ipynb`: the final pipeline, with a comment after each step stating what was measured. Both notebooks are in English and follow the same structure: Goal, Data, EDA, Method, Results, Conclusions, References.

What mattered, according to the comments in the notebooks:

1. The generator formula can be reconstructed from the data. Used as one feature it gives 0.93769 AUC alone.
2. Most of the signal above that is in exact values of income. Per-income purchase rates computed on two random halves of the training set correlate at 0.797, so the data keep a "vocabulary" of income values. Fold-safe target encoding over 14 granularity levels with different smoothing for fine and coarse keys captures it.
3. Small measured gains: 10 folds instead of 5 (+0.00028 OOF AUC), TabCutMix augmentation (+0.00027), a LightGBM without encodings as a diverse blend member (+0.00050).
4. Tried and rejected: class weights (-0.00249), leave-one-out encoding (-0.03027), interaction encodings, Gaussian-noise augmentation (0.00000), several neural nets except TabM, which adds little.
5. Rank blend of LightGBM, XGBoost, LightGBM without encodings, CatBoost (and TabM), with weights found on one half of the OOF predictions and checked on the other half.

## Results

The notebooks have **no saved outputs** (they ran on Kaggle GPUs and were not exported with outputs), so I can't show the cell logs. The CV and public LB scores below come from the logs of my Kaggle runs and from the notebooks' text; the final leaderboard result comes from the Kaggle API.

| What | Value | Where it is stated |
|---|---|---|
| Baseline, notebook 01 (CatBoost + XGBoost blend) | OOF AUC about 0.9456, public LB about 0.9457 | `01_eda_baseline.ipynb`, first and last cells |
| Four-model rank blend, earlier run of the pipeline | OOF 0.94592, public LB 0.94591 | quoted in my notes on TabM, repeated in the conclusions of notebook 02 |
| Final leaderboard | public 0.94591 / private 0.94504 (v4 rank blend); final rank 1236 of 3575 teams (top 35%) | Kaggle API, `kaggle competitions submissions` and `competitions list`, checked 2026-10-15 |

The gaps between these scores are well inside the noise of the public leaderboard (about 57,300 rows, standard error of AUC near 0.0016), so the OOF estimates are the ones to trust, bearing in mind that they are slightly optimistic (see Limitations).

## How to reproduce

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt        # versions are pinned, see the note in the file
pip install -r requirements-tabm.txt   # for TabM in notebook 02 (or set RUN_TABM = False)
# download the data as shown above, then
export DATA_DIR=data OUT_DIR=outputs
jupyter lab notebooks/
```

On Kaggle the notebooks find the data in `/kaggle/input` automatically; use a GPU (T4) for notebook 02. A full run of notebook 02 takes a few hours with 10 folds; set `AUGMENT = False` and `RUN_TABM = False` to make it much shorter. Seed is fixed (`SEED = 42`). Submission files and OOF arrays are written to `OUT_DIR` and are git-ignored.

## Structure

```
notebooks/01_eda_baseline.ipynb
notebooks/02_final_pipeline.ipynb
data/            empty, put the competition files here
requirements.txt
```

## Limitations

- No saved outputs: the scores in Results come from run logs and the Kaggle API (the final leaderboard result was taken from the API on 2026-10-15), not from cells in the notebooks.
- The OOF scores are slightly optimistic. Early stopping (and the epoch choice in TabM) uses the validation fold of each split. In notebook 01 the blend weights and the F1 threshold are also chosen on the same OOF predictions; notebook 02 checks the blend weights on a held-out half of the OOF. The size of the effect was not measured.
- The profit calculation in notebook 01 uses assumed numbers (cost 5 per contact, profit 100 per buyer). It illustrates the method and does not show a real gain.
- The notebooks were not re-run on the full competition data for this repository (no GPU here). I only fixed the paths and checked that the code compiles. Saved notebooks have no outputs; the scores above come from the Kaggle run logs.
- After the review I fixed a bug in notebook 01: the `density` feature for CatBoost was counted separately on train and on test, so the test values were on a different scale. Now it is counted on train+test, as for the other models. The baseline scores in the table were obtained before this fix and were not re-measured.
- Environment: Python 3.14; versions are pinned in `requirements.txt`, TabM extras in `requirements-tabm.txt`.
- The solution leans on artefacts of how the synthetic data were generated (exact income values). It says little about real EV buyers.
- Notebook 01 uses an older 5-fold setup; notebook 02 is the better reference.

License: MIT.
