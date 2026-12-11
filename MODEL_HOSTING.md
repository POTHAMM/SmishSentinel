# SmishSentinel model hosting

The fine-tuned RoBERTa V2 inference model is hosted separately from the GitHub source repository.

**Hugging Face model ID:** [`POTHAMMMM/SmishSentinel-RoBERTa-V2`](https://huggingface.co/POTHAMMMM/SmishSentinel-RoBERTa-V2)

The model repository is currently **private** pending review of training-dataset provenance and redistribution permissions. Do not change its visibility until that review is complete.

## Inference files

The Hugging Face repository contains these five files:

- `config.json`
- `model.safetensors`
- `tokenizer.json`
- `tokenizer_config.json`
- `README.md` (model card)

`training_args.bin` is training metadata and is not required for ordinary inference. Optimizer checkpoints, training datasets, and message-level predictions are not part of the model repository.

## Runtime configuration

Set the model ID:

**Windows PowerShell**

```powershell
$env:SMISHSENTINEL_MODEL_ID = "POTHAMMMM/SmishSentinel-RoBERTa-V2"
```

**Linux/macOS**

```bash
export SMISHSENTINEL_MODEL_ID="POTHAMMMM/SmishSentinel-RoBERTa-V2"
```

Because this model repository is private, the application also needs an `HF_TOKEN` environment secret.

### Create a separate read-only token

Do not use the write token used to upload the model for normal application inference.

1. Open [Hugging Face access tokens](https://huggingface.co/settings/tokens).
2. Create a **fine-grained** token.
3. Under repository permissions, select only the model repository `POTHAMMMM/SmishSentinel-RoBERTa-V2`.
4. Grant **Read contents of selected repos** only.
5. Leave unrelated user, organization, inference, billing, webhook, and other permissions disabled.
6. Store the resulting token in the deployment platform's secret/environment-variable settings under the name `HF_TOKEN`.

Never put tokens in source code, README files, committed `.env` files, screenshots, or public logs. Do not commit secrets to GitHub.

For a local Windows PowerShell session, you can enter the read token without echoing it or putting its literal value in command history:

```powershell
$secure = Read-Host "Hugging Face read token" -AsSecureString
$ptr = [Runtime.InteropServices.Marshal]::SecureStringToBSTR($secure)
try {
    $env:HF_TOKEN = [Runtime.InteropServices.Marshal]::PtrToStringBSTR($ptr)
}
finally {
    [Runtime.InteropServices.Marshal]::ZeroFreeBSTR($ptr)
}
$env:SMISHSENTINEL_MODEL_ID = "POTHAMMMM/SmishSentinel-RoBERTa-V2"
```

Start Streamlit from the same PowerShell session so the process inherits these environment variables.

## Local model alternative

If the model files are available locally, set `SMISHSENTINEL_MODEL_PATH` to the model directory and leave `SMISHSENTINEL_MODEL_ID` unset. By default, the application checks `models/final_roberta_v2`.

## Model and data licensing

The repository currently has no standalone license declaration. Dataset-level provenance and redistribution permissions remain under review. Keep the model private until the right to redistribute the fine-tuned weights has been confirmed. Also review the base checkpoint terms at [FacebookAI/roberta-base](https://huggingface.co/FacebookAI/roberta-base).

## Verification

After configuring the model ID and a read-only `HF_TOKEN`, run the app and submit a harmless test message. The first inference downloads and caches the model files. Successful model loading alone is not evidence of real-world detection effectiveness.
