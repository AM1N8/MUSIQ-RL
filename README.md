# MUSIQ

**A music recommender that learns by reinforcement, and shows you how.** React to tracks and watch the
agent change its mind, put two agents in front of the same listener, or train a new one in your browser and
then listen to it.

[![CI](https://github.com/AM1N8/MUSIQ-RL/actions/workflows/ci.yml/badge.svg)](https://github.com/AM1N8/MUSIQ-RL/actions/workflows/ci.yml)

![A listening session: after each reaction the map of what the agent expects you to like is redrawn](docs/images/demo.gif)

## Quick start

With [uv](https://docs.astral.sh/uv/) and Node 22 or later:

```bash
git clone https://github.com/AM1N8/MUSIQ-RL.git && cd MUSIQ-RL
make setup
make run        # http://localhost:8000
```

Or with Docker: `docker compose up`, then open <http://localhost:8000>.

Trained models and a 4,080-track catalog are included. No accounts, API keys or GPU are needed. Hearing the music
uses Spotify's embedded player, which loads only when you open it.

## What you can do

**Listen.** Five reactions, from *Love it* to *Not for me*, steer what comes next. The map shows what the agent
expects you to think of every track in the catalog, and the bars show why it chose this one, computed from the
network itself. Dials and genre switches let you overrule it.

**Compare.** Give a simulated listener a secret taste and see how each recommender copes, then repeat it with 400
listeners to find out whether that was luck.

![Three recommenders playing to the same simulated listener](docs/images/versus.png)

**Train.** Pick an algorithm, set its foresight and curiosity, and follow the learning curve live. It takes about
half a minute.

![A training run in progress](docs/images/lab.png)

## Does the learning pay off?

<!-- results -->

## How it works

```mermaid
flowchart LR
  A["Your reactions,<br>taste and time of day"] --> B["Retriever<br>4,080 tracks → a slate"]
  B --> C["Agent<br>scores each candidate"]
  C --> D["Track"] --> E["Reaction = reward"] --> A
```

The recommender never sees your taste. It has to work it out from reactions while keeping you listening, which
makes this a partially observable, sequential problem. Agents practise on simulated listeners who have several
hidden tastes, get bored of music that sounds alike, and leave.

| | |
|---|---|
| **Agents** | PPO, A2C, double/dueling DQN, discrete CQL (offline), SAC in embedding space, Bayes-UCB bandit |
| **State** | Bayesian belief about taste, faded likes and dislikes, last 8 tracks, hour, stated genres |
| **Action** | One of 32 candidates, scored by a network that takes the track as *input* |
| **Reward** | From −1 (disliked) to +1 (loved), summed until the listener leaves |
| **Stack** | PyTorch, NumPy, Gymnasium, FastAPI, SQLite; React, TypeScript, hand-written SVG and canvas |

- [Methodology](docs/METHODOLOGY.md): the listener model, features, agents and evaluation protocol
- [Architecture](docs/ARCHITECTURE.md): code layout, data flow, API and design decisions
- [Changelog](CHANGELOG.md): what the rebuild fixed

## Command line

```bash
uv run musiq listen --genre "Jazz & Blues"        # a session in the terminal
uv run musiq train configs/ppo.yaml -s agent.gamma=0.8
uv run musiq evaluate ppo bandit runs/ppo-seed0/model.pt
uv run musiq benchmark                            # regenerate every model and number
```

`make test` runs the tests and `make lint` the static checks. See [CONTRIBUTING](CONTRIBUTING.md) to add an agent.

## Limits

- **Listeners are simulated** by hand-written rules, not fitted to data. The results say which algorithm copes best
  with those rules. They do not show that people would enjoy the recommendations.
- **Learned agents do not keep training on you.** They adapt within a session through their state. The bandit does
  learn from you directly, but starts over each session.
- **Tracks are described by published audio features**, not by listening to audio.

## Credits

The formulation follows two notes in [`docs/papers`](docs/papers): *Deep Reinforcement Learning for Music
Recommendation* and *A Contextual Bandit Approach to Interactive Music Recommendation*. Track metadata comes from the
[Spotify Tracks Dataset](https://huggingface.co/datasets/maharshipandya/spotify-tracks-dataset); see
[`data/README.md`](data/README.md). This project is not affiliated with Spotify.

[MIT licence](LICENSE)
