# Machine learning and systems projects

[Regression service](#regression-service) · [Metro and MRI notebooks](#experiment-results) · [Numerical integration](#area-between-three-curves) · [Unix shell](#unix-command-interpreter)

## Experiment results

Three experiments compare how models handle station announcements, MRI images and home sales. Each notebook includes the training code and recorded results. The evaluation split matters: the first two scores come from checkpoint selection, while the housing comparison uses a separate test set.

| Experiment | Evaluation set | Result |
| --- | --- | --- |
| [Station recognition](01_metro.ipynb) | 368 validation announcements | 0.9934 exact-match micro-F1 |
| [Five-class MRI classification](02_mri.ipynb) | 298 validation images | 94.97% accuracy (283 correct) |
| [Home prices: random forest](03_housing.ipynb) | 3,237 held-out sales | $116,780 RMSE |
| [Home prices: gradient boosting](03_housing.ipynb) | Same 3,237 sales | $110,662 RMSE |

## Findings

- **Metro:** RuBERT-tiny2 identified 602 of 604 station mentions, with six false positives. A match requires both the correct character span and the correct role: closed station or suggested alternative. The split excludes identical texts across sets, but similar announcement templates may recur.
- **MRI:** With the same seed and training budget, augmentation raised peak validation accuracy from 89.26% to 94.97%. This is a single-run comparison at the image level. No patient-level split was verified.
- **Housing:** Gradient boosting reduced test RMSE by 5.24% relative to the random forest. All sales of a given property stay in one split. The comparison measures performance on unseen properties, not future market conditions.

## Reproduce the runs

The notebooks were developed on CPU with Python 3.9.6. Use a separate environment and select its kernel in Jupyter or VS Code.

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m ipykernel install --user --name applied-ml
```

Run each training notebook from the repository root. They are independent. The housing notebook uses public data; the other two require access to the original course datasets.

| Notebook | Local inputs |
| --- | --- |
| 01 | Place the metro files `train.jsonl`, `test.jsonl` and `sample_submission.jsonl` in `data/`. The notebook downloads the pinned [RuBERT-tiny2 checkpoint](https://huggingface.co/cointegrated/rubert-tiny2) if absent. |
| 02 | Extract the MRI dataset to `data/mri_classification_dataset/` with the original `train/`, `val/`, `test/` and `sample_submission.csv`. |
| 03 | Save [House Sales in King County](https://www.kaggle.com/datasets/harlfoxem/housesalesprediction) as `data/king.zip` with `kc_house_data.csv` at the archive root. |

After all three runs, [verify the metrics](00_check.ipynb) against the saved predictions. The check writes `results/metrics.csv`. Re-running a notebook replaces its local outputs. Training data, weights, row-level predictions and competition submissions are excluded from version control.

## Regression service

[Model code](models.py) · [FastAPI endpoints](api.py) · [Streamlit dashboard](ui.py) · [Housing report](report.pdf)

The forest draws a bootstrap sample for each tree and averages predictions. Boosting fits the next tree to the current residuals. Both use scikit-learn for individual decision trees, not for ensemble training. The dashboard and client follow the [MMP practicum template](https://github.com/mmp-practicum-team/mmp_practicum_fall_2025/tree/main/Tasks/Task-03/template).

Run `docker compose up --build` from the repository root. Open the [dashboard](http://localhost:8501) or the [API docs](http://localhost:8000/docs). Alternatively, install the service separately from the notebooks:

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r service-requirements.txt
python -m unittest -v test_service
python -m uvicorn api:app
```

In a second terminal run `.venv/bin/streamlit run ui.py`.

1. Choose a new experiment, give it a unique name and select the estimator. Upload a CSV with a header and select the numeric target (for King County, `price`). Use 5 to 100,000 training rows, at most 150 columns and a file no larger than 16 MiB. Fill missing numeric values first.
2. Register the experiment, refresh the page and select its name. Train it and compare the RMSE curves with another run. The API also accepts a feature list and early stopping patience.
3. Upload a second CSV with the same feature names. Download the predictions in input order.

The dashboard uses numeric columns except the target and `id`. It holds out roughly 20% of distinct IDs (or rows without an ID column), using seed 42. For the three-way split and date feature in the report, use the housing notebook instead.

Run one API worker on a trusted machine. The service saves training arrays, models and metrics in `results/models` or the Compose volume. It loads local joblib files, so do not import model directories from other users.

## C and assembly

Build with a C11 compiler, Make and NASM. The tests use the Python standard library. Run `make check` to build both programs and check the numerical results, exit statuses, redirection, parsing and concurrent pipes. Run `make clean` to remove the binaries.

### Area between three curves

[Integrator](integrate.c) · [Functions and derivatives](curves.asm) · [Derivation and error check](integration.pdf) · [Assignment](https://github.com/msu-cmc-sqi/roots-integrals-lab-6/blob/main/task.md)

For curve set 2, `build/integrate --roots --iterations` finds three intersections by bisection and evaluates the area with composite Simpson quadrature. The result is 5.0877667010. The test compares it with exact roots and antiderivatives. The second binary, `build/chord`, uses safeguarded interpolation.

The default build targets x86-64 Linux or macOS (Rosetta on Apple silicon). For 32-bit Linux cdecl use `make BITS=32 BUILD=build32 check` with multilib and SSE2. Use a separate build directory for each target.

### Unix command interpreter

[Source](shell.c) · [Tests](test_systems.py) · [Practicum, p. 8](https://al.cs.msu.ru/files/kuzina_prac.pdf#page=8)

Run `make shell` and start `build/minish`. For example:

```sh
(printf 'red\n'; printf 'blue\n') | sort > colors.txt
cat < colors.txt | wc -l && printf 'done\n'
```

Each line is parsed before execution. Pipelines return the final stage's status. The shell supports quotes, escapes, grouping, redirection, `&&`, `||`, `;` and background execution with `&`. Use Ctrl-D to exit. There is no expansion, built-in command set or job-control interface.
