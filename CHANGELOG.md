# Changelog

## 1.0.0

A rebuild of the project around the same idea, algorithms and papers. The earlier version is in the
git history.

**Fixed**

- The environment put the listener's true taste vector in the observation, so a nearest-neighbour
  lookup solved it. Taste is now hidden, and a test checks that it stays hidden.
- Training and evaluation could not start: `MusicEnv` received `data_path` twice, and loading interactions
  read an attribute before it existed.
- N-step returns ran on into the next session.
- Prioritised replay crashed on its first update.
- The "attention" encoder attended over a sequence of length one. The transformer option now attends
  over the last eight tracks.
- SAC's critic was trained on points in embedding space rather than on the tracks that were played.
- CQL collected fresh data as it learned. It now learns from a fixed log.
- Part of the CQL configuration was silently ignored. Unknown keys are now errors.
- The interactive mode asked for a reaction and then did not use it.

**Changed**

- Networks score (session, track) pairs instead of having one output per song.
- Listeners get bored, get frustrated, and leave.
- A public catalog with titles and artists ships with the repository. The previous dataset's format still loads.
- One set of evaluation listeners for every agent, held out from training.
- The Python package is `musiq`, installed with `uv`; dependencies went down to the ten that are used.

**Added**

- PPO, the Bayesian bandit specified in `docs/papers/bandit.pdf`, four rule-based baselines and an oracle.
- The web app: listening, comparison, live training, results and history.
- A benchmark command that regenerates every number and bundled model, ablations included.
- Tests for the environment, replay, every algorithm, the API and the command line; CI; Docker.
