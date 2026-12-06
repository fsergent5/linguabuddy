## Full test set (6268 sentences)
| System | P | R | F0.5 | P (words) | R (words) | F0.5 (words) |
|---|---|---|---|---|---|---|
| no_op | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| rules | 0.557 | 0.017 | 0.074 | 0.557 | 0.018 | 0.079 |
| lexicon | 0.568 | 0.047 | 0.176 | 0.573 | 0.050 | 0.186 |
| learned | 0.361 | 0.114 | 0.252 | 0.366 | 0.106 | 0.245 |

F0.5 95% bootstrap CIs (1000 resamples of sentences): no_op [0.000, 0.000]; rules [0.063, 0.086]; lexicon [0.161, 0.192]; learned [0.239, 0.265]

## Fixed random subset (500 sentences; shared with the LLM baseline)
| System | P | R | F0.5 | P (words) | R (words) | F0.5 (words) |
|---|---|---|---|---|---|---|
| no_op | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| rules | 0.750 | 0.018 | 0.080 | 0.750 | 0.019 | 0.085 |
| lexicon | 0.638 | 0.054 | 0.201 | 0.649 | 0.058 | 0.213 |
| learned | 0.363 | 0.124 | 0.262 | 0.361 | 0.115 | 0.253 |
