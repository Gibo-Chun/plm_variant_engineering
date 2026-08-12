# Models

Download the frozen pretrained PLM checkpoints before extracting embeddings:

- `SaProt_650M_AF2` from `westlake-repl/SaProt_650M_AF2`
- `airkingbd/dplm2_650m` and `airkingbd/struct_tokenizer` via Hugging Face
- Biohub `ESMC-600M`, `ESMC-6B`, and `ESMC-6B-sae-k64-codebook16384` via Hugging Face

Set `PLM_SAPROT_MODEL_DIR` to the local SaProt checkpoint directory. DPLM2 and
ESMC checkpoints are resolved from `PLM_HF_HUB_ROOT` automatically when using
the default Hugging Face cache layout.

`models/mini_tem1_temperature/` contains committed downstream Ridge heads
trained on the complete original TEM1 temperature training manifests. They are
tiny and can be evaluated on the mini TEM1 temperature fixture without the
base PLMs:

```bash
python scripts/evaluate_mini_tem1_temperature.py
```
