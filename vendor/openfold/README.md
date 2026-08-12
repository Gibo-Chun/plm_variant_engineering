# Vendored OpenFold Utilities

This repository keeps only the OpenFold utility modules needed to parse a
user-submitted PDB/CIF file and convert its backbone geometry into the DPLM-2
structure-token input. It intentionally does not ship the OpenFold/AlphaFold
structure-prediction model, kernels, or decoder.

`attention_core.py` and the OpenFold model directory are not present in the
GitHub version.
