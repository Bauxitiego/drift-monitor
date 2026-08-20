# The real result: static beats both retraining strategies

20 Aug 2026. Same chronological stream, same 500-row chunks, same evaluation for all three
policies (`scripts/05_run_comparison.py`).

## Headline numbers

| policy | overall accuracy | retrain attempts | promoted | rejected |
|---|---|---|---|---|
| static (never retrained) | **0.7079** | 0 | - | - |
| periodic (every 4 chunks) | 0.6627 | 18 | 9 | 9 |
| drift-triggered | 0.6667 | 36 | 17 | 19 |

Static wins outright. Both retraining strategies underperform doing nothing, and
drift-triggered - the actual point of this project - only narrowly beats naive periodic
retraining, not the thing it was built to beat.

## This is not "retraining is pointless." It's more specific than that.

Segmented by thirds of the stream, matching the dip-then-recovery shape confirmed in
`notes/01-confirm-drift.md`:

| segment | static | periodic | drift-triggered |
|---|---|---|---|
| first third | 0.7239 | 0.7239 | 0.7171 |
| mid third (the dip) | 0.6418 | 0.6413 | 0.6492 |
| last third (recovery) | **0.7582** | 0.6230 | 0.6338 |

All three are statistically tied during the actual dip - retraining doesn't even help track
the regime change while it's happening. The entire gap is in the recovery segment: static
*improves* on its own first-third number, while both retraining strategies get *worse* than
they were during the dip they were reacting to.

The mechanism: both retraining policies fit new models on recent windows during the dip,
which means they adapt toward the anomalous middle-period relationship between features and
price movement. When the market partially reverts toward its earlier pattern in the last
third, those adapted models are now calibrated to a regime that's already passed, while the
static model - never pulled away from the original pattern - turns out to still be
well-suited to where the market ends up. Retraining tracked a regime that didn't stay
tracked.

## The evaluation check is doing real work, not rubber-stamping

Both retraining policies reject a substantial fraction of their own retrain attempts -
periodic rejects 9 of 18 (50%), drift-triggered rejects 19 of 36 (53%). The check is a real
constraint, not a formality that always promotes. It just isn't sufficient to fix the
underlying problem: even the *promoted* candidates, which did beat the outgoing model on
their own held-out slice, still end up hurting overall performance once the stream moves on,
because "better than the outgoing model on a recent holdout" and "well-suited to where the
data is heading" are different questions, and the evaluation check can only ever answer the
first one.

## What this actually says about drift-triggered retraining

Not that drift detection is wrong - Gates 2 and 3 (now `03-` and `04-`) both confirmed the
detectors correctly identify real drift when it happens. The finding is narrower and more
useful: automatically retraining in response to detected drift is the right move when drift
is persistent or directional, and actively counterproductive when drift is transient or
mean-reverting, because a model that chases the most recent regime has no mechanism to
notice when that regime has already ended. A production system built on this data would want
drift detection to trigger a review, not an automatic retrain-and-promote - the detectors
earn their keep as an alerting signal even where the automatic response doesn't.
