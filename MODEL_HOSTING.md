# SmishSentinel model hosting

The final RoBERTa V2 model is approximately 475.51 MB. Keep the trained weights outside the normal Git repository so the source repository remains lightweight.

## Files required for inference

Upload these files from the local `models/final_roberta_v2/` directory to a dedicated model repository:

- `config.json`
- `model.safetensors`
- `tokenizer.json`
- `tokenizer_config.json`

`training_args.bin` is training metadata and is not needed for ordinary inference. Do not upload optimizer checkpoints, training datasets, or message-level predictions.

## Create a model repository

1. Create a model repository on Hugging Face, for example `SmishSentinel-RoBERTa-V2`.
2. Review the base-model and dataset terms before redistributing the fine-tuned weights.
3. Upload the four inference files listed above.
4. Add a model card describing the model as an experimental English SMS smishing classifier, its binary label mapping (`0 = legitimate`, `1 = smishing`), its evaluation scope, limitations, and intended use.
5. Keep the model repository public only if you have the right to redistribute the weights and are comfortable making them accessible.

## Configure SmishSentinel

Set the environment variable `SMISHSENTINEL_MODEL_ID` to the repository ID, for example:

```powershell
$env:SMISHSENTINEL_MODEL_ID = "YOUR_HF_USERNAME/SmishSentinel-RoBERTa-V2"
```

Or on Linux/macOS:

```bash
export SMISHSENTINEL_MODEL_ID="YOUR_HF_USERNAME/SmishSentinel-RoBERTa-V2"
```

The application will pass that ID to the Hugging Face Transformers `from_pretrained` loaders. If `SMISHSENTINEL_MODEL_ID` is not set, the application checks the local directory `models/final_roberta_v2`. You can override that local directory with `SMISHSENTINEL_MODEL_PATH`.

For a private model repository, authenticate using the Hugging Face CLI or a secure environment secret. Never place a token in source code, README files, screenshots, or committed configuration.
