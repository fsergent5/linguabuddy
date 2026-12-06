## Full test set (6268 sentences)
| System | P | R | F0.5 | P (words) | R (words) | F0.5 (words) |
|---|---|---|---|---|---|---|
| no_op | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| rules | 0.557 | 0.017 | 0.074 | 0.557 | 0.018 | 0.079 |
| lexicon | 0.513 | 0.085 | 0.255 | 0.515 | 0.090 | 0.266 |
| learned | 0.398 | 0.136 | 0.287 | 0.410 | 0.128 | 0.285 |

F0.5 95% bootstrap CIs (1000 resamples of sentences): no_op [0.000, 0.000]; rules [0.063, 0.086]; lexicon [0.240, 0.270]; learned [0.275, 0.300]

## Fixed random subset (500 sentences; shared with the LLM baseline)
| System | P | R | F0.5 | P (words) | R (words) | F0.5 (words) |
|---|---|---|---|---|---|---|
| no_op | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| rules | 0.750 | 0.018 | 0.080 | 0.750 | 0.019 | 0.085 |
| lexicon | 0.544 | 0.090 | 0.271 | 0.549 | 0.097 | 0.283 |
| learned | 0.447 | 0.147 | 0.317 | 0.450 | 0.139 | 0.310 |
