# Neural Textual Entailment on Legal Text (COLIEE)

Team project at Otto-von-Guericke University Magdeburg (supervised by Sabine Wehnert) implementing recurrent neural architectures and custom Attention mechanisms for legal Recognizing Textual Entailment (RTE) on English-translated COLIEE data.

## Model Variants

- **Baseline LSTM / BiLSTM:** `src/training_baseline.py`
- **POS-tag augmented model:** `src/training_POS_nltk.py`
- **Similarity & negation feature model:** `src/training_sim_neg.py`
- **Attention-enhanced model + visualization:** `src/training_attention.py` and `src/attention/`

## Workflow

1. **Preprocess raw XML dataset:** Configure `RAW_TRAIN_DATA` and run `src/preprocessing/preprocessing_sabines_dataset.py` (run once to produce local JSON).
2. **Train:** Run any of `training_baseline.py`, `training_POS_nltk.py`, `training_sim_neg.py`, or `training_attention.py`. Models, states, and TensorBoard logs are written to relative directories.
3. **Evaluate:** Configure `RAW_TEST_DATA`, `LABELS_FILE`, and `MODEL_FILE` in `src/testing.py`, ensure the first line of `models/checkpoint` matches `MODEL_FILE`, and run evaluation.

See `Code Flow.txt` for the original run notes and `tensorboard_instructions.txt` for visualization commands.

## Repository Layout

```text
src/
  preprocessing/    Dataset preprocessing and word-change logs
  data_parser/      Batch/feature parsers for baseline, POS, and negation runs
  similarity/       Word vector download and negation similarity helpers
  attention/        Attention weight extraction and text attention visualization
  training_*.py     Model training scripts
  testing.py        Evaluation entrypoint
attention_visuals/  Saved attention weight visualizations
models/, logs/      Checkpoints and training logs
```

## Companion Repositories

- [Attention-Classification](https://github.com/VenkateshDas/Attention-Classification) — Technical write-up explaining the soft attention mechanism used here
- [nli_artefacts_detection](https://github.com/VenkateshDas/nli_artefacts_detection) — Follow-up MSc thesis on language artifacts in COLIEE legal NLI
- [legal_text_retrieval_coliee](https://github.com/VenkateshDas/legal_text_retrieval_coliee) — Legal statute retrieval on the Japanese Civil Code

## License

MIT — see [LICENSE](LICENSE).
