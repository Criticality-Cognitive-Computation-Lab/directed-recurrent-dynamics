# Deferred two-trajectory experiment

This experiment is a design note only. It has not been implemented or run, and
the current paper does not establish multi-trajectory capacity.

Use two spatially separated, non-overlapping trajectories and train both paths in
the same network. Test each with its own partial cue and quantify on-path
completion, decoded position accuracy, directionality, and activity leaking onto
the other path (cross-talk). Pair initialization and replay seeds across all
conditions. Include single-path dose controls receiving 75 presentations of one
path, alongside the original 150-repeat single-path condition; the two-path group
receives 75 presentations per path. Predefine presentation interleaving, path
geometry, cue prefixes, masks, decoder validity, and all comparisons before runs.
