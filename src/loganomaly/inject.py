"""Inject known anomalies so the detector can be scored.

There is no labelled incident set, so evaluation means planting things whose
location is known and asking whether they come back. Three kinds, because they
are visible to different parts of the feature vector and a detector can easily
catch one while missing the others:

- `novel`   lines that never appear in training, e.g. a new stack trace
