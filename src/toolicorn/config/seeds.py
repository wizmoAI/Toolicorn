"""The seeding scheme, in one place.

Candidate rows for evaluation are drawn per request with a generator seeded by protocol.seed + offset and a hash
of the request text (toolicorn.data.candidates.request_seed), so a request's candidates depend only on the protocol
seed, the row set and the request itself, not on its position:

    TEST_ROWS          0   test split (`toolicorn validate`) and extra sets
    VALIDATION_ROWS    1   validation rows (best epoch, calibration)

Training randomness uses TrainConfig.seed: the model start values (transformers.set_seed), the order of the
training queries and their candidates. Samples of training queries use seed + offset:

    SINGLE_SAMPLE      2   max_queries: the sample of training queries
    VAL_HOLDOUT        3   training without val: the training requests held out for validation

Which tools are held out as unseen (DataConfig.unseen_tool_share) depends only on DataConfig.unseen_seed.
"""

from typing import Final

TEST_ROWS: Final = 0
VALIDATION_ROWS: Final = 1

SINGLE_SAMPLE: Final = 2
VAL_HOLDOUT: Final = 3
