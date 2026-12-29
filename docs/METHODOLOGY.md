# Methodology

How the simulated listeners work, how the agents learn, and how the numbers in the README were
measured. File references point at the code that implements each part.

## 1. The problem

A session is a sequence of up to 30 tracks. At each step the recommender sees what has happened so
far and picks one track from a short slate. The listener reacts in one of five ways, which sets
the reward:

| Reaction | Disliked | Skipped | Heard part | Finished | Loved |
|---|---|---|---|---|---|
| Reward | −1 | −0.4 | 0 | +0.4 | +1 |

The session ends when the listener leaves. The objective is the expected total reward of a session:
be good *now*, and keep the listener around for more.

This is a partially observable problem. The listener's taste is never shown to the agent; it has to
be inferred from reactions. That matters: in the original version of this project the true user
vector was part of the observation, so the best strategy was a nearest-neighbour lookup and there
was nothing left to learn. `tests/test_envs.py::test_the_agent_never_sees_hidden_taste` guards
against it coming back.

## 2. Simulated listeners

*Code: [`envs/listeners.py`](../src/musiq/envs/listeners.py)*

There is no public dataset that says how a person *would have* reacted to a track they were never
played, so sequential recommenders are commonly developed on simulators. This one is written by
hand. **It encodes assumptions about people; it is not fitted to them.** Results show which
algorithms cope with these assumptions, not how anyone would rate the app.

Each listener has:

- **Three distinct tastes** (`anchors`), points near random tracks. Someone can love metal and
  piano without liking the average of the two.
- **A pull toward or away from hits**, and an **energy preference that follows the clock**.
- **Quirks**: a taste component built on random track factors that no feature reveals. No agent can
  be perfect.

About 60% of listeners state a noisy, partial version of their taste up front. The rest say nothing.

How much track *a* appeals to listener *u*, heard fresh:

```
appeal(u, a) = −0.9 + max_k (3.2 · cos(a, anchor_k) + log-strength_k)
             + 0.5 · mainstream_u · (popularity_a − 0.5)
             + 0.5 · rhythm_u · daylight(hour) · energy_a
             + 0.35 · quirk(u, a)
```

**Boredom** is subtracted from it. Similar recent tracks add up, and fade with a factor of 0.8 per
track:

```
boredom(a) = 1.0 · Σ_i 0.8^(age_i − 1) · max(0, (cos(a, a_i) − 0.4) / 0.6)
```

This extends the novelty term of [`papers/bandit.pdf`](papers/bandit.pdf) from exact repeats to
anything that sounds alike. The reaction is then drawn from an ordered logit on
`appeal − boredom`, so the same track can get different reactions.

**Leaving** has two causes besides chance (1.5% per track):

- *Frustration* builds up from skips and dislikes. The reward already punishes those.
- *Weariness* builds up from boredom, **and does not show up in the reward.** A recommender that
  only maximises the next reaction gets no signal that monotony is driving people away. This is
  what makes looking ahead worth something, and section 6 tests whether agents pick up on it.

## 3. State, candidates, features

*Code: [`envs/retrieval.py`](../src/musiq/envs/retrieval.py),
[`agents/features.py`](../src/musiq/agents/features.py)*

**Two stages**, as in production systems. A retriever proposes 32 distinct tracks out of 4,080:
neighbours of liked tracks (35%), the stated taste (25%), hits (10%), and uniform draws from the
whole catalog (30%). The last source keeps every track reachable. The agent ranks the slate.

**The state** follows section 1.2 of [`papers/DeepRl.pdf`](papers/DeepRl.pdf): stated taste, fading
averages of liked and disliked tracks, the last 8 tracks with their rewards, the hour, and running
statistics such as the current skip streak.

**Each candidate** is described by its 16-dimensional embedding (9 audio features and 7 genre
dimensions) and twelve features relating it to the session, such as its similarity to the nearest
liked track or to the last few tracks.

**A belief about the hidden taste.** Two of those twelve come from
[`agents/belief.py`](../src/musiq/agents/belief.py), the Bayesian linear regression of
[`papers/bandit.pdf`](papers/bandit.pdf): the reward it expects from the track given all reactions so far, and how
unsure it is. The bandit acts on that posterior directly; the learning agents get it as an input. The idea
was that they would not have to relearn inference. In the ablation it made no difference to PPO's score
(section 6), so the other features evidently carry the same information. It stays because it is cheap and makes
the explanations clearer.

**Tracks are inputs, not outputs.** The original networks had one output per song, so nothing
learned about one song carried over to the next. Here one network scores any (session, track) pair,
and the catalog can change without retraining.

## 4. Agents

| Agent | Idea | Worth knowing |
|---|---|---|
| **DQN** | Learn the long-run value of each candidate | Double and dueling; optional n-step returns and prioritised replay |
| **CQL** | DQN on a fixed log, penalised for trusting actions the log does not contain | Never plays a track to a simulated listener while learning |
| **A2C** | Learn a policy directly, with a value baseline and GAE | A session cut off by the 30-track limit still bootstraps; one the listener left does not |
| **PPO** | A2C with clipped, repeated updates | |
| **SAC** | Output a point in the embedding space, play the nearest candidate | The critic is trained on the track that was *played*, not on the point |
| **Bandit** | Bayesian linear regression per listener, Bayes-UCB, novelty | No training at all; [`papers/bandit.pdf`](papers/bandit.pdf) |
| **Rules** | Random, popularity, similarity, similarity minus recent similarity | The last is the strongest rule |
| **Oracle** | Reads the listener's mind, plays the best track for right now | Greedy, so a reference point and not an upper bound |

*Code: [`agents/`](../src/musiq/agents), [`training/`](../src/musiq/training)*

## 5. How results are measured

*Code: [`evaluation/`](../src/musiq/evaluation)*

- **Three separate streams of listeners.** Agents train on one, checkpoints and hyper-parameters are
  chosen on a second (validation), and the reported numbers come from a third (test).
- **Baselines were tuned too**, on the same validation listeners. An untuned baseline makes any
  method look good.
- **Paired.** All agents meet the same 5,000 test listeners.
- **Several training runs** per learned agent. The 95% interval combines the variation between runs
  (Student's t) with the sampling error over listeners. For agents that do not train it is a
  bootstrap over listeners.
- **The bundled models** are the runs that did best on validation.

**Offline learning gets no peeking.** For CQL the last checkpoint is reported, not the best one: choosing
between checkpoints takes live listeners, which an offline learner does not have. Its penalty weight
and number of updates were still tuned on the simulator, so its result is somewhat optimistic.

**Metrics.** *Reward* is the total per session. *Tracks heard* is the session length. *Variety* is the mean
distance between the tracks of a session. *Catalog used* is the share of the catalog played at least
once across all test sessions. *NDCG@10* compares the agent's ranking of the slate with the
listener's true expected reaction. It is myopic by definition, so an agent that plans can score
lower on it and still do better.

## 6. What the ablations say

Three training runs per variant, 5,000 test listeners. Rewards are per session, with the 95% interval in brackets.

![The ablations as interval plots](images/ablations.png)

| Question | Variant | Reward |
|---|---|---|
| **Does looking ahead help** when monotony drives listeners away? | γ = 0.95 | 2.74 (2.53 to 2.95) |
| | γ = 0 | 2.61 (2.52 to 2.70) |
| **And when it does not?** (`leave_weariness=0`) | γ = 0.95 | 3.27 (3.15 to 3.39) |
| | γ = 0 | 3.32 (3.21 to 3.44) |
| **Does the belief input help?** | With | 2.74 (2.53 to 2.95) |
| | Without | 2.73 (2.64 to 2.83) |
| **Does attention over the history help?** | Flattened (MLP) | 2.74 (2.53 to 2.95) |
| | Transformer | 2.83 (2.74 to 2.92) |
| **Learning from logs alone** | CQL, penalty 0.02 | 2.22 (2.01 to 2.42) |
| | CQL, penalty 0.3 | 0.96 (0.92 to 1.00) |
| | DQN on the same log | 2.22 (2.06 to 2.38) |
| | The system that wrote the log | 0.54 (0.51 to 0.58) |

- **Foresight is worth a little, and only where there is something to foresee.** All three far-sighted runs beat all
  three myopic ones when monotony drives people away, by about 5%, but the intervals overlap. Where monotony is
  harmless the advantage is gone. Most of the gain over the simple rules therefore comes from reading the
  listener better, not from planning.
- **Conservatism hurt.** CQL's penalty keeps a policy close to the logged one, and here the logged one is poor.
  Because tracks are described by features, plain Q-learning already generalises to tracks the log
  rarely shows. A log with no random plays at all did not change that in early tests.
- **The transformer may be slightly better** and takes about twice as long to train. The simpler encoder is the default.

What these agents leave on the table is large: the oracle, which reads minds, earns 6.70.
