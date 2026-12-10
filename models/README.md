# Models

Download the frozen pretrained PLM checkpoints before extracting embeddings:

- `SaProt_650M_AF2` from `westlake-repl/SaProt_650M_AF2`
- `airkingbd/dplm2_650m` and `airkingbd/struct_tokenizer` via Hugging Face
- Biohub `ESMC-600M` via Hugging Face

Set `PLM_SAPROT_MODEL_DIR` to the local SaProt checkpoint directory. The DPLM-2
and ESMC snapshots are resolved from `PLM_HF_HUB_ROOT` when the default Hugging
Face cache layout is used, or can be pointed at explicitly with
`PLM_ESMC600_SNAPSHOT`.

`models/mini_tem1_temperature/` contains committed ridge heads trained on the
complete TEM-1 temperature manifests. They are tiny and can be evaluated on the
mini fixture without the base PLMs:

```bash
python scripts/evaluate_mini_tem1_temperature.py
```
