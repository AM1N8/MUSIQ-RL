# Architecture

One Python package trains the agents and serves them; one React app talks to it over HTTP. The same
state, features, retriever and policies run in training, evaluation and the live app, so what is
measured is what you listen to.

```mermaid
flowchart LR
  catalog[("catalog.csv.gz<br>4,080 tracks")] --> retriever

  subgraph core["Shared by training and serving"]
    state["Session state<br>taste, history, hour"] --> retriever["Retriever<br>4,080 → slate"]
    retriever --> features["Featurizer"] --> policy["Agent<br>scores the slate"]
  end

  policy -->|track| who{"Who listens?"}
  who -->|training, evaluation| simulated["Simulated listeners"]
  who -->|the app| person["You"]
  simulated -->|reaction| state
  person -->|reaction| state
  simulated -->|reward| learner["Replay or rollout<br>→ update"] --> policy
```

## Layout

| Path | Responsibility |
|---|---|
| `src/musiq/data/` | Loads and validates the catalog; `build.py` recreates it from the public dataset |
| `src/musiq/envs/` | Session state, retriever, simulated listeners, vectorised and Gymnasium environments |
| `src/musiq/agents/` | Features, networks, the five learning agents, the baselines, checkpoints |
| `src/musiq/training/` | Replay buffer and the training loops (off-policy, on-policy, offline) |
| `src/musiq/evaluation/` | Metrics, paired evaluation, and the benchmark that produces every reported number |
| `src/musiq/serving/` | Live sessions, explanations, simulations, training jobs, SQLite, the HTTP API |
| `src/musiq/config.py` | All settings, validated; an unknown key is an error |
| `src/musiq/cli.py` | The `musiq` command |
| `web/src/` | The app: `pages/`, `components/`, and `lib/` for logic without UI |
| `configs/` | One YAML file per algorithm, holding only what differs from the defaults |
| `models/`, `results/` | Bundled checkpoints and benchmark output, written by `musiq benchmark` |

## A reaction, end to end

1. The browser posts the reaction **and the track it is for**. If that is not the current track (a
   double click, a second tab), the server answers `409` rather than counting it twice.
2. `LiveSession` records it, and the store writes it to SQLite.
3. The retriever proposes up to 240 tracks that pass the filters: muted genres, explicit lyrics,
   already played.
4. The agent scores them. Sliders add a visible bonus on top; the **Discovery** knob sets how far
   down the ranking a pick may come from.
5. `explain.py` works out why the pick scored what it did, and the agent scores all 4,080 tracks once
   for the map.

After a restart a session is rebuilt from its stored reactions.

## Explanations

They are computed from the model that made the pick:

- **DQN, CQL, PPO, A2C**: occlusion. One group of the track's features is replaced with the slate's
  average, the network scores the track again, and the change is the contribution. Groups interact
  inside the network, so contributions need not add up to the score.
- **Bandit**: the score is a sum, so the bars are its exact terms.
- **SAC and the rules**: no bars. The app shows the most similar past tracks instead.

## Decisions

| Decision | Instead of | Because |
|---|---|---|
| Score (session, track) pairs | One network output per song | Generalises across songs, and survives a changed catalog |
| Vectorised NumPy simulator | One Gymnasium environment per listener | Hundreds of listeners step at once; a Gymnasium wrapper is there for other libraries |
| Agents behind one `score()` method | A separate action API per agent | Evaluation, simulation and serving are written once |
| Replay buffer stored as time × environment | A flat list of transitions | n-step returns cannot run from one session into the next |
| Server-sent events for training progress | WebSockets | One direction, and browsers reconnect on their own |
| SQLite | A database server | One user on one machine |
| Hand-drawn SVG and canvas | A charting library | The whole script is about 84 kB gzipped |
| CPU build of PyTorch on Linux | The CUDA build | The networks are small, and it is a far smaller download |

## HTTP API

Interactive documentation is at `/api/docs` while the app runs.

| Endpoint | Purpose |
|---|---|
| `GET /api/health`, `/api/catalog`, `/api/agents` | Start-up data |
| `POST /api/sessions`, `GET` or `PATCH /api/sessions/{id}` | Open, resume, steer or switch agent |
| `POST /api/sessions/{id}/reactions` | React, and get the next track |
| `GET` or `DELETE /api/history` | Read or clear the listening history |
| `POST /api/simulations`, `/api/comparisons` | Same simulated listener, or many, for several agents |
| `POST` or `DELETE /api/training`, `GET /api/training/{id}/events` | Start, stop and follow training |
| `GET /api/results/{name}` | Benchmark, ablations, learning curves |

The server has no accounts and listens on `127.0.0.1` by default. Put authentication in front of it
before exposing it to a network.
