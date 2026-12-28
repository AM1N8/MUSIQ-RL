# Contributing

```bash
make setup   # needs uv and Node 22 or later
make dev     # API on :8000, web app with hot reload on :5173
make test
make lint
```

**Adding an agent.** Subclass `Agent` and implement `score(sessions) -> (batch, candidates)`, higher is better.
Register it in `agents/registry.py` and describe it in `serving/service.py`; evaluation, simulations and
the app pick it up from there. If it learns, subclass `NeuralAgent` and add a training loop in
`training/trainer.py`.

**Changing the simulator, the features or an agent** invalidates `models/` and `results/`. Rerun
`make benchmark` and commit the output with the change. To rerun part of it:
`uv run musiq benchmark --only ppo --only ppo_myopic`.

**Tuning** uses the validation listeners, for baselines as much as for learned agents. The test listeners are
for reported numbers only.
