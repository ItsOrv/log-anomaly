"""Turn log lines into templates by masking the parts that vary.

`Connected to 149.154.167.51:443` and `Connected to 149.154.175.53:443` are the
same event. Counting them separately means every new IP looks like something
new, which is the fastest way to a detector that fires constantly.

Masking is also what makes the output shareable. The first line of the journal
