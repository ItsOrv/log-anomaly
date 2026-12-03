# log-anomaly

Unsupervised anomaly detection over log templates, and an honest look at
whether the model earns its place.

I run a box with a few dozen containers on it. Seven days of journald is
146,282 lines, which is more than anyone reads. The question was whether an
autoencoder over log-template counts could pick out the windows worth looking
at.

## What the logs collapse to

```
$ loganomaly templates /var/log/journal.log
146,282 lines
8,836 distinct templates
500 kept, covering 92.1% of lines

  29,469  <TS> httpx INFO HTTP Request: POST <URL> "HTTP/<NUM> <NUM> OK"
  16,362  [UFW BLOCK] IN=enp0s3 OUT= MAC=<MAC> SRC=<IP> DST=<IP> LEN=<NUM> ...
   8,955  info: guest-ping called
   4,088  pam_unix(cron:session): session opened for user root(uid=<NUM>) ...
```

Masking is not only about grouping. The very first line of that journal
contained a Telegram bot token inside a URL. Templates keep the shape of a line
and drop the values, which is what makes it safe to share log statistics at
all — and why this repo ships no logs.

## Evaluation

There is no labelled incident set, so faults are planted and their locations
recorded. Three kinds, because a detector can catch one and miss the others:

- **novel** — lines that never appear in training, like a new stack trace
- **burst** — a familiar template firing far more than usual, like a retry storm
- **silence** — a normally constant template stopping, like a dead heartbeat

Silence is the one most log detectors miss, because they only look for things
appearing.

## Results

Fit on the first 60% of the week, score the rest with six planted faults:

```
loganomaly evaluate journal.log --seed 0
```

| | average precision | ROC-AUC |
|---|---|---|
| base rate | 0.031 | |
| autoencoder | 0.069 | 0.725 |
| **just "how many lines are new"** | **0.075** | **0.765** |

| planted fault | caught |
|---|---|
| burst | 2/2 |
| novel | 1/2 |
| silence | 1/2 |

**The autoencoder does not beat one number.** The last column of the feature
vector is the share of lines in the window whose template was never seen during
training. On its own it ranks anomalous windows better than the reconstruction
error of a model trained on all 417 columns.

That is worth knowing before deploying anything. A single counter, which needs
no training, no retraining as logs drift, and no GPU, is the thing to ship. The
autoencoder is the part to delete.

The detector is weak in absolute terms either way: ROC-AUC 0.765 with an average
precision of 0.075 against a 0.031 base rate is a ranking signal, not an alarm.

## The threshold does not transfer

Taking the 99th percentile of reconstruction error on the training period and
applying it to the scoring period flags 15.6% of clean windows. The traffic mix
three days later is simply different — a deploy, a quieter weekend — and an
absolute threshold learned on one period does not survive the next.

If this were deployed, it would have to be rank-based: review the top N windows
per day, not everything above a fixed line.

## Layout

```
src/loganomaly/templates.py  masking and template mining
src/loganomaly/windows.py    fixed-line windows to count vectors
src/loganomaly/model.py      Keras autoencoder, reconstruction error as score
src/loganomaly/inject.py     planted faults and their labels
src/loganomaly/cli.py        loganomaly templates | evaluate
```

Windows are a fixed number of lines, not a fixed span of time. Log volume swings
by orders of magnitude between a quiet night and a deploy, and time windows make
the model spend its capacity learning that instead of learning which events go
together.

## Running it

```bash
pip install -e ".[dev]"

journalctl --since "7 days ago" -o cat > journal.log
loganomaly templates journal.log
loganomaly evaluate journal.log

pytest
```

Point it at any line-oriented log. 18 tests cover the masks (including that a
bot token does not survive one), window normalisation, the unknown-template
column, injection labelling, and that the autoencoder reconstructs what it
trained on better than what it did not.

## Licence

MIT.
