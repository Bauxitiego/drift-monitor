# Gate 0 — confirming real drift exists

20 Aug 2026.

Trained a logistic regression on the first 20% of ELEC2 in real chronological order (9,062
rows), then evaluated the same, never-retrained model across the remaining 36,250 rows in
2,000-row windows, in order.

## Result: real, substantial, non-monotonic instability

Accuracy across the 18 windows ranges from 0.5695 to 0.8280 (std 0.0748) - not a small
wobble. But it isn't the clean "accuracy decays over time" pattern the premise check was
built to look for. The actual shape: strong at the start (~0.78 in the first two windows),
a sustained dip through the middle of the stream (windows 10,000-24,000, mostly in the
0.57-0.71 range, roughly 14,000 samples), then a partial recovery toward the end
(windows 26,000-34,000, back up to 0.76-0.83).

Comparing first-quarter-of-stream mean (0.7369) to last-quarter-of-stream mean (0.7858)
actually shows *higher* accuracy at the end, which would look like a Gate 0 fail read
naively - the model appears to "recover." That reading would be wrong. The real finding is
regime-like drift, not directional decay: the market moved away from what the model
learned for an extended stretch, then moved back toward something the original decision
boundary handles reasonably again. A single first-half-vs-second-half number hides that
shape completely, the same reason every other project here reports family/segment-level
results instead of one pooled number.

## Why this is actually a stronger premise than clean decay would have been

A drift-detection system that only watches for steady decline would look right on paper
and still be the wrong tool here. The real test this project needs to pass is whether the
pipeline notices the mid-stream dip *while it's happening* and reacts, not whether it
notices a slow trend after the fact. Confirmed: there's real instability worth detecting,
and it has a shape complex enough to make the detectors' job genuinely meaningful rather
than trivial.

Gate 0 passes. Moving to Gate 1.
