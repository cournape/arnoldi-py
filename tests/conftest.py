import os

import hypothesis

# Hypothesis profiles, following numpy/scipy's conventions:
#
# - deterministic (default, used in CI): derandomized, so that a run is
#   reproducible, and with no example database, so that a run does not depend
#   on previous ones.
# - nondeterministic: random, with more examples, to look for new failures
#   locally. Failures are saved in the example database, and replayed first on
#   the next runs.
#
# Select a profile with the ARNOLDI_HYPOTHESIS_PROFILE environment variable,
# or pytest's --hypothesis-profile=NAME option.
hypothesis.settings.register_profile(
    name="deterministic",
    deadline=None, print_blob=True, database=None, derandomize=True,
)
hypothesis.settings.register_profile(
    name="nondeterministic",
    deadline=None, print_blob=True, max_examples=500,
)

hypothesis.settings.load_profile(
    os.environ.get("ARNOLDI_HYPOTHESIS_PROFILE") or "deterministic"
)
