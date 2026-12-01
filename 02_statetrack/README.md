# StateTrack

`StateTrackHead` maintains Future, Active, and Done probabilities for each semantic instruction token. The transition follows that order and keeps Done absorbing. The head filters its previous belief using current visual context and token relevance, then converts the posterior and its confidence into a retention weight. LSCCR uses this weight for the additional relevance contribution to the grid read.

The evaluation adapter resets the belief to a uniform distribution at episode start and uses the full lifecycle strength for inference. See [R2R evaluation](../03_r2r_evaluation/README.md).
