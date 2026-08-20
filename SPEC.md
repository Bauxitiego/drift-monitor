# drift-monitor

## What this is

A production-style MLOps pipeline on real streaming data with documented drift: serve a
model, detect when it's going stale using two different kinds of drift detection (not one),
automatically retrain when triggered, and only promote the retrained model if it's actually
better. Then answer the question the whole pipeline exists to answer: does drift-triggered
retraining actually beat the two honest baselines - never retraining, and retraining on a
fixed schedule regardless of what's happening to the model?

## Why this exists

Fills a different gap than the quantum-computing thread or [[uplift-modeling]]'s causal
inference thread: MLOps system design, chapter 20 of the Applied Scientist Handbook, and the
one area of the portfolio that's about production ML operations rather than a single trained
model. Chosen over a trendier LLM-routing idea specifically because it's the less flashy,
more durably-valued competency - drift monitoring is table stakes for any team running ML in
production, not a hype-cycle topic.

## Honest novelty ceiling

Population Stability Index, the Kolmogorov-Smirnov test, and ADWIN (Bifet & Gavaldà 2007)
are all established techniques. ADWIN is used via the `river` library, not reimplemented -
adaptive windowing with statistical change-point detection is a real algorithmic subtlety
worth trusting to a maintained streaming-ML library.

What's mine: a genuine working pipeline, not a notebook - real serving, real logging, a real
retrain-and-promote decision with an evaluation gate, on real chronological data with
documented drift, and an honest empirical comparison of whether the added complexity of
drift-triggered retraining earns its keep against two much simpler alternatives.

## Data

`electricity` (ELEC2), OpenML dataset id 151. 45,312 real half-hourly records, Australian
New South Wales electricity market, May 1996 - Dec 1998 (Harries, 1999). Binary label: will
price move up or down relative to a moving average. Verified live (20 Aug 2026): loads via
the `openml` package, exact schema match (nswprice, nswdemand, vicprice, vicdemand,
transfer, date/day/period, class), 57.5%/42.5% class balance. Real, documented reason for
drift: the market was structurally expanded to include adjacent regions during the recording
period, not a synthetic perturbation.

## Method

1. Split chronologically, not randomly - train on the earliest slice, "deploy" the rest as
   a simulated live stream in real date order. A random split would hide the exact thing
   this project is about.
2. Serving layer (FastAPI): accepts a feature vector, returns a prediction, logs every
   request. This is the layer standing in for a real production system.
3. Two drift detectors, not one, because they catch different things:
   - **Data drift**: PSI and KS-test on each feature, live window vs. training baseline.
     Standard thresholds (PSI > 0.2 flagged, > 0.25 triggers action) verified against
     current industry practice, not invented.
   - **Concept drift**: ADWIN on the model's live accuracy. PSI cannot catch this by
     construction - it only sees input distributions, not whether the input-output
     relationship changed, which is exactly the failure mode a market restructuring causes.
4. Retrain trigger with an evaluation gate: when either detector fires, retrain on the most
   recent labeled window, then only promote the new model if it actually beats the current
   one on a held-out recent slice. A retrained model is not assumed better than what it's
   replacing.
5. Three-way comparison run over the same chronological stream: static (never retrained),
   periodic (retrain every N samples regardless of drift signal), drift-triggered (this
   pipeline). Same evaluation windows for all three, so the comparison is direct.

## What has to be true before trusting each piece

- The premise is real: a single fixed model evaluated chronologically over the full stream
  shows genuine, measurable accuracy instability over time. If it doesn't, there's no drift
  to detect and the rest of the project has nothing to test against. **Confirmed** - see
  `notes/01-confirm-drift.md`.
- Serving and logging works end to end: a request in, a logged prediction out, nothing
  lost. **Confirmed** - see `notes/02-serving-layer.md`.
- The PSI/KS drift detector is verified correct: near-zero on two draws from the same
  distribution, clearly elevated on two different ones, checked directly rather than
  assumed. **Confirmed**, including a real bug found and fixed on real data - see
  `notes/03-data-drift-detector.md`.
- The ADWIN concept-drift detector is verified correct: fires on a synthetic accuracy
  series with a real change point, stays quiet on a stable one.
- The retrain-and-promote pipeline runs end to end over the real stream, and its
  evaluation check actually blocks a worse retrained model at least once (or that check
  isn't being tested, just assumed to work).
- The real result: static vs. periodic vs. drift-triggered, reported honestly whichever
  way it goes, family/segment-level if a single pooled number would mislead.

## What "done" looks like

Repo public on GitHub, one blog post, honest report on whether drift-triggered retraining
earned its complexity on this data. Same publication shape as the other projects: real data,
stated novelty ceiling, and the result reported straight regardless of which direction it
points.
