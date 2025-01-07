# Examples

Runnable, self-contained scripts. None of them need a dataset or network access
— mixtures are synthesised on the fly — so you can run them straight after
`pip install promptsep`.

| Script | What it shows |
| --- | --- |
| [`quickstart.py`](quickstart.py) | Build a tone+noise mixture and pull each source back out. |
| [`inspect_profile.py`](inspect_profile.py) | How different queries compile into acoustic profiles. |
| [`evaluate_synthetic.py`](evaluate_synthetic.py) | A small SI-SDR benchmark over several synthetic mixtures. |

Run any of them with:

```bash
python examples/quickstart.py
python examples/inspect_profile.py
python examples/evaluate_synthetic.py
```

Each prints its results to stdout. `quickstart.py` and `evaluate_synthetic.py`
report SI-SDR improvement in decibels; `inspect_profile.py` prints the acoustic
profile behind each query.
