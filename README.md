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

