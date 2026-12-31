"""Depth limit of the block-sum multigrid.

Kept apart from the solver, which marches with it, because a block sizes what it keeps
for the coarse levels from it.
"""

# A block has room for at most this many multigrid levels. Solver configuration is
# validated against it (ember.solver._validate_mg), so a run cannot ask for more.
MAX_LEVELS = 3
