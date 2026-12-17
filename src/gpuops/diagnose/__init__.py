"""The diagnostician: turns a run's recent history into a structured diagnosis.

- schema: the input the model sees and the JSON it must return.
- window: builds that input from a run's config, metrics, logs and detector flags.
- targets: the training target for a labelled window, built from the injector's label.
- rules: a deterministic diagnoser, used as a fallback and as an eval baseline.
- ollama: the fine-tuned model served by Ollama.
- dataset: fault-injected runs -> labelled windows -> SFT files.
- batch, teacher, evals: paid Claude API steps, run with your own credentials.
"""
