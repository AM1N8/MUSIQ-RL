# MUSIQ

**A music recommender that learns by reinforcement, and shows you how.** React to tracks and watch the
agent change its mind, put two agents in front of the same listener, or train a new one in your browser and
then listen to it.

[![CI](https://github.com/AM1N8/MUSIQ-RL/actions/workflows/ci.yml/badge.svg)](https://github.com/AM1N8/MUSIQ-RL/actions/workflows/ci.yml)

![A listening session. After each reaction the agent picks a new track, redraws its map of what the listener might enjoy, and updates its reasons](docs/images/demo.gif)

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

### Listen, and see why

Five reactions, from *Love it* to *Not for me*, steer what comes next. The map lights up the parts of the catalog the
agent expects you to enjoy. The bars on the right show what spoke for and against this track, computed from the
network that picked it. Dials and genre switches let you overrule it.

![The Listen page in its black finish: cover, map of the catalog, ranked candidates, reasons for the pick, dials and genre switches](docs/images/listen-black.png)

### Put agents in front of the same listener

Give a simulated listener a secret taste and see how each recommender copes. Point at any track to see what the
listener really thought of it.

![PPO, the bandit and a similarity recommender playing to the same listener, with every reaction and the reward collected so far](docs/images/versus.png)

One listener is mostly luck, so repeat it with 400.

![The same three recommenders compared over 400 listeners, with a table and the spread of session rewards](docs/images/versus-400.png)

### Train one yourself

Pick an algorithm, set its foresight and curiosity, and follow the learning curve live. The run below took 24 seconds on
a laptop CPU. Then listen to what you trained.

![The Lab after a PPO run: reward rises from below random play to above the best hand-written rule](docs/images/lab.png)

### Look back

Every reaction is kept on your machine: what you played, why it was picked, and what you thought of it. It all works on
a phone too.

<table>
<tr>
<td width="73%"><img src="docs/images/history.png" alt="The History page: totals per reaction, average reward by genre, and every track of a session with the reason it was picked"></td>
<td width="27%"><img src="docs/images/phone.png" alt="The Listen page on a phone"></td>
</tr>
</table>

## Does the learning pay off?

Yes, against simulated listeners. The best agents earn 21 to 30% more reward per session than a well-tuned bandit, and
61 to 72% more than the best hand-written rule.

![Reward per session of every recommender with 95% intervals: oracle 6.70, A2C 2.83, PPO 2.74, DQN 2.65, bandit 2.18, CQL 2.17, SAC 1.65, similarity plus freshness 1.64, random 0.62, similarity 0.34, popularity 0.07](docs/images/benchmark.png)

| | Reward per session | Tracks heard | Skipped | Loved |
|---|---:|---:|---:|---:|
| **A2C** | **2.83** (2.72 to 2.93) | 10.1 | 14% | 16% |
| **PPO** (the app's default) | **2.74** (2.63 to 2.85) | 9.9 | 14% | 15% |
| **DQN** | **2.65** (2.54 to 2.75) | 9.5 | 14% | 16% |
| Bayes-UCB bandit | 2.18 (2.11 to 2.25) | 9.5 | 17% | 13% |
| **CQL**, offline | 2.17 (2.01 to 2.34) | 8.9 | 17% | 14% |
| **SAC** | 1.65 (1.56 to 1.73) | 8.0 | 20% | 13% |
| Similarity + freshness | 1.64 (1.58 to 1.70) | 8.3 | 20% | 12% |
| Random | 0.62 (0.58 to 0.66) | 6.8 | 28% | 8% |

All agents meet the same 5,000 listeners, whom none of them trained on. Trained agents (bold) are averaged over five
runs. Baselines were tuned with the same care.

What the ablations showed, including where the idea did not hold up:

- **Planning ahead helps a little, and only when it should.** It adds about 5% when monotony slowly drives listeners away,
  and nothing when it does not. Most of the gain comes from reading the listener better.
- **Learning from a poor system's logs works.** The logged recommender earns 0.54; an agent trained only on its log
  earns 2.2. CQL's safety penalty did not help, and a strong one hurt.
- **There is a long way to go.** An oracle that reads the listener's mind earns 6.70.

[Methodology](docs/METHODOLOGY.md#6-what-the-ablations-say) has the full tables.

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
