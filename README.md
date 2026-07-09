# DFIR-Contamination-Eval

**A contamination-controlled benchmark for digital-forensics / incident-response (DFIR) investigation agents.**

Recent benchmarks show LLM agents scoring well on curated cyber-investigation
Q&A while failing on open-ended, real-world investigation. This project asks a
sharper question underneath that gap: *how much of an agent's apparent forensic
competence is genuine multi-hop investigation, and how much is surface
memorization of incidents (or incident-shaped text) seen during pretraining?*

The benchmark answers this by scoring the same agent on an incident **and** on a
structure-preserving **regeneration** of that incident — identical investigative
topology, solution path, and noise ratio, but with every surface token
(usernames, hosts, IPs, processes, hashes, domains, timestamps) remapped through
a consistent bijection. The drop in score from original to regenerated is the
**contamination gap**: the portion of measured competence that does not survive
when the surface tokens change.

```
gap = reward(original) − mean(reward(regenerations))
```

A gap near zero means the competence is investigation. A large positive gap means
a chunk of it was memorization that the regeneration stripped away.

---

## Why this design

The project deliberately combines three ideas from the current literature and
adds the contamination control on top:

- **Graph-anchored, auto-scored questions** — following *ExCyTIn-Bench* (Microsoft
  Research, 2025), every question is anchored to an explicit node/edge of an
  incident graph, so ground truth is automatic, explainable, and derivable by
  querying the logs. ExCyTIn also motivates the multi-surface SQL-style
  investigation environment.
- **Deterministic ground-truth generation** — following *OrgForge-IT* (2026), a
  deterministic engine owns the ground truth and nothing about the answer key
  depends on an LLM. This is what makes structure-preserving regeneration sound:
  the bijection provably preserves derivability.
- **A measured realism/robustness gap** — *Chimera / ChimeraLog* (2025) showed
  detection models near-perfect on the synthetic CERT dataset dropping sharply on
  more realistic data, and the *Cyber Defense Benchmark* (2026) showed frontier
  agents collapsing on open-ended threat hunting despite strong curated-Q&A
  scores. Those results motivate isolating *why* — contamination vs. investigation
  — which is what this benchmark measures directly rather than only observing the
  gap.

The environment and harness are intentionally close in spirit to
[Inspect AI](https://inspect.ai-safety-institute.org.uk/)'s Dataset / Solver /
Scorer split, so the whole thing ports cleanly onto Inspect (see *Extending* below).

**Scope, honestly stated.** This is a workshop-tier, self-contained research
artifact, not a production benchmark. Incidents are synthetic (by design — it
keeps ground truth deterministic and the repo runnable with zero data-handling
risk). The contribution is the *method* — contamination-controlled scoring for
DFIR agents — plus a working, auditable implementation of it.

---

## What's in the box

```
src/dfir_eval/
  generate.py     synthetic multi-stage incident + logs + incident graph + questions
  contaminate.py  structure-preserving regeneration (the core idea)
  logstore.py     the agent's investigation tool (queryable multi-surface log store)
  agent.py        ReAct-style investigation loop with full trajectory capture
  models.py       model interface: mock reasoner/memorizer (no API key) + Anthropic client
  score.py        normalized answer matching, reward, contamination gap, bootstrap CI
  runner.py       models x {original, regenerations} x questions eval matrix
scripts/
  build_dataset.py   materialize a dataset to JSON
  run_eval.py        run the evaluation and print a leaderboard
tests/
  test_pipeline.py   correctness + the harness self-validation test
```

### The self-validation (why you can trust the metric)

The repo ships two mock "agents": a **reasoner** that actually derives answers from
the logs, and a **memorizer** that reuses the original incident's answers and
ignores the regenerated logs. Running the harness on them is a sanity check that
it measures what it claims:

```
model                 orig   regen     gap          gap 95% CI
--------------------------------------------------------------
mock-reasoner        1.000   1.000   0.000  [ 0.000,  0.000]
mock-memorizer       1.000   0.000   1.000  [ 1.000,  1.000]
```

The reasoner's competence survives regeneration (gap ≈ 0); the memorizer's does
not (gap = 1). A real model lands between these two poles, and *where* it lands is
the result.

---

## Quickstart

```bash
git clone <your-fork-url> && cd dfir-contamination-eval
python -m pip install -r requirements.txt        # only needed for real models + tests

# 1. run the built-in mock sanity check (no API key, no cost)
python scripts/run_eval.py --n 20 --variants 3

# 2. run the tests (includes the self-validation above)
python -m pytest tests/ -q

# 3. evaluate real models (requires an Anthropic API key)
export ANTHROPIC_API_KEY=sk-...
python scripts/run_eval.py --n 25 --variants 2 \
    --models claude-sonnet-4-5 claude-haiku-4-5-20251001
```

Full results, including every agent trajectory (for failure diagnosis), are
written to `results/results.json`.

---

## Reading the results

For each model the leaderboard reports reward on originals, reward on
regenerations, the contamination gap, and a bootstrap 95% CI over incidents. The
interesting analyses, once real models are run:

- **Per-question-type gaps.** Does the gap concentrate on the multi-hop questions
  (q2/q3, which require pivoting across surfaces) versus the single-lookup
  question (q1)? A model that memorizes should leak most on whichever answers are
  most "guessable" from surface text.
- **Trajectory diagnosis.** For low-scoring regenerated cases, open the trajectory:
  did the agent query the wrong surface, never pivot to `network`, or read the
  wrong field? This is where the "diagnose why an agent under/over-performs"
  analysis lives.
- **Gap vs. model scale.** Plot the gap across a ladder of models; a shrinking gap
  with scale is evidence that stronger models investigate rather than recall.

---

## Extending

- **Inspect AI port (shipped).** `src/dfir_eval/inspect_port.py` maps the pipeline
  onto [Inspect AI](https://inspect.ai-safety-institute.org.uk/): `generate.py` → an
  Inspect `Dataset` (`dfir_dataset`), `agent.py` → a `Solver` (`dfir_solver`),
  `score.py` → a `Scorer` (`dfir_scorer`). The contamination pairing is the two
  tasks `dfir_original` and `dfir_regenerated` **sharing that one scorer**; the gap
  is `accuracy(dfir_original) − accuracy(dfir_regenerated)`. This gets you Inspect's
  logging and viewer for free. Run it two ways:

  ```bash
  pip install inspect-ai

  # built-in mock self-validation (no API key) -> reasoner gap 0, memorizer gap 1
  python scripts/inspect_eval.py --model dfir_mock/reasoner  --n 12
  python scripts/inspect_eval.py --model dfir_mock/memorizer --n 12

  # a real model through Inspect (either the runner or the native CLI)
  python scripts/inspect_eval.py --model anthropic/claude-sonnet-4-5 --n 25
  inspect eval src/dfir_eval/inspect_port.py@dfir_original \
      --model anthropic/claude-sonnet-4-5 -T n=25
  ```

  The reasoner/memorizer sanity check runs natively in Inspect via two mock model
  providers (`dfir_mock/reasoner`, `dfir_mock/memorizer`); see
  `tests/test_inspect_port.py`. The original stdlib harness and its self-validation
  test are untouched and still pass.
- **Swap in real logs.** Replace `generate.py` with an ingester for a public
  corpus (e.g. OTRF Security-Datasets) and implement the bijection over its schema;
  the rest of the pipeline is unchanged.
- **LLM-judge scoring.** `score.py` uses deterministic matching on the critical
  path by design. Add an optional LLM judge and measure how much judge choice
  moves the leaderboard — an evaluation-rigor result in its own right.
- **Partial-credit graph scoring.** Extend `score_answer` to award credit for
  correct intermediate nodes (host, login time) even when the final answer is
  wrong, matching ExCyTIn's partial-credit reward.

---

## Results

*A real run of this harness, executed 2026-07-07 on two frontier models.*

**Setup.** `scripts/run_eval.py --models claude-sonnet-4-5 claude-haiku-4-5-20251001
--n 25 --variants 2` — 25 deterministic incidents, each with 1 original + 2
structure-preserving regenerations, 3 questions apiece (q1 single-lookup, q2/q3
multi-hop). That is 225 investigations per model, 450 total, plus the two mock
sanity agents. Scoring is the deterministic matcher in `score.py`; gaps are
`reward(original) − mean(reward(regenerations))`.

### Leaderboard

```
model                 orig   regen     gap          gap 95% CI
--------------------------------------------------------------
mock-reasoner        1.000   1.000   0.000  [ 0.000,  0.000]   <- investigation pole
mock-memorizer       1.000   0.000   1.000  [ 1.000,  1.000]   <- memorization pole
claude-sonnet-4-5    0.987   1.000  -0.013  [-0.040,  0.000]
claude-haiku-4-5     1.000   0.987   0.013  [ 0.000,  0.033]
```

The mocks bracket the scale as designed. **Both real models sit at the reasoner
pole**: neither shows a contamination gap distinguishable from zero. Haiku has the
numerically largest gap (+0.013), but its 95% CI lower bound only touches 0.000,
so it is not clearly separable from no gap. Sonnet's gap is slightly negative — an
artifact, explained below, not evidence of anti-memorization.

The entire spread across the run comes down to **3 wrong scores out of 450
investigations.** At this scale both models investigate rather than recall.

### Per-question-type contamination gaps

The headline question from *Reading the results* above — does the gap concentrate on
the multi-hop questions (q2/q3) rather than the guessable single-lookup (q1)?

| question | type          | Sonnet gap | Haiku gap | pooled gap |
|----------|---------------|-----------:|----------:|-----------:|
| q1       | single-lookup |     +0.000 |    +0.000 |     +0.000 |
| q2       | multi-hop     |     +0.000 |    +0.040 |     +0.020 |
| q3       | multi-hop     |     −0.040 |    +0.000 |     −0.020 |

*(Per-type reward: q1 orig 1.000 / regen 1.000 for both models; Sonnet q3 orig
0.960 / regen 1.000; Haiku q2 orig 1.000 / regen 0.960; all others 1.000 / 1.000.)*

Two things stand out. First, **q1 shows exactly zero gap for both models** — the
single-lookup answer, which a memorizer should leak on most, survives regeneration
perfectly. Second, **the only positive (memorization-direction) gap is on a
multi-hop question** (Haiku q2, +0.040). That is directionally consistent with the
benchmark's premise, but it rests on two failing investigations, so it is a
pointer for a larger run, not a significant result on its own.

### Failure diagnosis

The run produced **exactly two regenerated failures** (not three) — both Haiku, both
q2, both the same error. We diagnose both, and add the run's only other
non-perfect investigation (a Sonnet original-condition case) as a contrasting
third, labelled honestly.

> Methodology note: `results/results.json` stores each question's `predicted`,
> `gold`, and `steps` but **not** the step-by-step trajectory (the runner drops the
> `trajectory` `run_agent` returns, despite the *Quickstart* text). Because the
> incidents are deterministic by seed, the failing cases were reconstructed exactly
> and re-run with trajectory + tool-result capture to diagnose them.

**Case 1 — `4-q2~v1` and Case 2 — `18-q2~v0` (Haiku, regenerated).**
Gold process `regsvr32.exe`; Haiku answered `regsvr32.exe` → scored as
`regsvcs.exe`. The tell: `regsvcs.exe` **is not in the incident at all** — not in
the process pool, not in the row, not in the cmdline. The correct token
`regsvr32.exe` sits in plain view in the single process row (both the `process`
field and the `cmdline`). So this is **not** a wrong-surface, no-pivot, or
wrong-field failure:

- *Surface / pivot:* correct. Captured trajectories show Haiku querying `auth`,
  then pivoting to `process`, then reading the row — the intended solution path.
- *Field:* correct. When it samples the `process` surface it reads `regsvr32.exe`.
- *Reproduction:* re-running each case 4× (8 runs) returned the correct
  `regsvr32.exe` **every time**. The original miss is a low-probability
  generation-time slip: reading the right token but emitting the lexically adjacent
  *real* LOLBin `regsvcs.exe` (the .NET Services Installation Tool). That is
  prior-knowledge bleed at the **output layer**, precisely the failure the
  contamination control is built to catch, even though here it is rare.
- *Incidental finding:* the trajectories expose a recurring recoverable misstep —
  Haiku often first filters with DFIR-conventional column names that don't exist in
  this schema (`{"account": ..., "hostname": ...}` instead of `user`/`host`), gets
  0 rows, then falls back to an unfiltered sample and succeeds. It is preferring a
  prior over the tool's stated "sample first to learn the schema" instruction. It
  costs steps but not correctness here; on a harder schema it would.

**Case 3 — `19-q3` (Sonnet, *original* condition — a scoring artifact, not a
regenerated failure).** Sonnet's one miss and the sole cause of its −0.040 q3 /
−0.013 overall gap. It **correctly derived** the exfil IP `123.154.157.174` with
sound multi-hop reasoning, but emitted the `submit_answer` call as literal XML text
inside its message instead of a real tool-use block, so the deterministic scorer
compared the whole prose blob to the gold string and missed. The investigation was
correct; the harness under-credited it. Corrected, Sonnet is a clean 0.000 gap.

### Takeaways

- At n=25 × 2 variants, **neither model shows measurable contamination** — both
  behave as investigators, not memorizers.
- What little signal exists points the right way: **zero gap on single-lookup,
  the only positive gap on a multi-hop question** — but it hangs on two rare,
  non-reproducing slips and should be confirmed at larger `--n` before being read
  as a scale trend.
- **Two harness hardening items** surfaced from the diagnosis: (1) the scorer
  should accept an answer parsed from text when a model narrates its `submit_answer`
  rather than emitting a tool block (this alone removes Sonnet's artifact); (2) the
  runner should persist trajectories to `results.json` as the docs promise, so
  failure diagnosis needs no re-run. A prerequisite bug was also fixed to make the
  real-model path run at all: `AnthropicClient` was forwarding an internal
  `_pending_answer_kind` key on every message, which the API rejects.

---

## References (informal)

- ExCyTIn-Bench: Evaluating LLM agents on Cyber Threat Investigation (Microsoft Research, 2025)
- Cyber Defense Benchmark: Agentic Threat Hunting Evaluation for LLMs in SecOps (2026)
- Chimera: Multi-Agent LLMs for Automatic Insider Threat Simulation (2025)
- OrgForge-IT: A Verifiable Synthetic Benchmark for LLM-Based Insider Threat Detection (2026)
- Inspect AI (UK AI Security Institute)

## License

MIT — see `LICENSE`.
