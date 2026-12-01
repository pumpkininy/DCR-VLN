# LSCCR

LSCCR predicts instruction-token relevance for the current navigation decision and uses it to adjust the GridMM cell read. `LSCCRRelevanceHead` scores semantic tokens using the current panoramic summary and navigation state. `lsccr_dynamic_cell_read` computes a bounded relevance correction over the cell's visual instances and mixes the resulting read with the original GridMM read. Its optional lifecycle weights come from StateTrack. The token mask uses the encoded instruction.

For the combined V1-FB evaluation, use the instructions in [R2R evaluation](../03_r2r_evaluation/README.md).
