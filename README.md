# SmishSentinel

**An Explainable Multi-Layer AI Framework for Context-Aware Smishing Detection**

SmishSentinel is a cybersecurity research prototype for analyzing suspicious SMS messages using a transformer-based text classifier and supporting contextual security signals. It is designed to assess both link-based smishing and social-engineering messages that may contain no URL.

> **Research-use notice:** SmishSentinel is an experimental prototype, not a certified security product. Reported metrics describe the project's constructed evaluation distributions and should not be interpreted as expected real-world detection rates.

## What it does

- **Security-aware text normalization** for defanged URLs, zero-width characters, and leetspeak-style obfuscation.
- **RoBERTa V2 text classification** as the primary binary message classifier.
- **Social-engineering analysis** for contextual patterns such as urgency, impersonation, and requests for action.
- **Heuristic URL analysis** for suspicious structural characteristics.
- **Weighted risk fusion** to produce `SAFE`, `SUSPICIOUS`, or `SMISHING` assessments.
- **Streamlit interface** for message analysis, contextual indicators, technical evidence, and recommendations.

The text classifier is the primary binary classifier. Auxiliary detectors provide supporting signals. The fused three-way verdict has not been independently benchmarked.

## Application Screenshots

The following captures show the Streamlit interface and representative research views from the project.

### Overview

The overview presents the held-out RoBERTa V2 evaluation metrics and summarizes the multi-layer detection workflow.

![SmishSentinel overview dashboard](screenshots/overview.webp)

### Live SMS analysis

This demonstration uses a synthetic bank-verification message. It shows the fused verdict alongside the contributing RoBERTa, social-engineering, URL, and obfuscation signals.

![SmishSentinel live SMS analysis](screenshots/message-analysis.webp)

### Held-out confusion matrix

The research dashboard displays the normalized confusion matrix and raw test-set counts for the 4,455-message constructed held-out evaluation.

![RoBERTa V2 held-out confusion matrix](screenshots/held-out-confusion-matrix.webp)

### Model diagnostics

The diagnostics view shows the held-out ROC curve, precision-recall curve, and prediction probability distribution.

![RoBERTa V2 model diagnostics](screenshots/model-diagnostics.webp)

## Detection architecture

The pipeline preserves the original message while normalizing text for analysis. The primary RoBERTa score is combined with contextual, URL, and obfuscation signals by a transparent weighted fusion layer. The explanation module reports the evidence and recommendations after the verdict has been calculated.

```mermaid
flowchart TD
    A["SMS message"] --> B["Security-aware normalization"]
    B --> C["RoBERTa V2 text classifier"]
    B --> D["Social-engineering detector"]
    B --> E["URL extraction and structural analysis"]
    B --> F["Obfuscation indicators"]
    C --> G["Weighted risk fusion"]
    D --> G
    E --> G
    F --> G
    G --> H{"Final risk score"}
    H --> I["SAFE"]
    H --> J["SUSPICIOUS"]
    H --> K["SMISHING"]
    I --> L["Evidence, explanation and recommendation"]
    J --> L
    K --> L
```

### Fusion configuration

| Signal | Weight |
|---|---:|
| RoBERTa text score | 60% |
| Social-engineering score | 20% |
| URL risk score | 15% |
| Obfuscation indicator | 5% |

The fusion engine also includes a primary-model confidence safeguard and contextual escalation for strong social-engineering or URL evidence. These rules are transparent heuristics, not separately validated probability calibration.

### Application modules

- **Overview:** project summary and current analysis status.
- **Message Analyzer:** single-message analysis with detector evidence and recommendations.
- **Conversation Analyzer:** analyzes individual messages in a supplied conversation; it does not use a sequence-level conversation model.
- **Threat Intelligence:** focused inspection of contextual and URL-related signals.
- **Research Dashboard:** aggregate evaluation metrics, confusion matrix, and research plots.
- **About:** project and methodological information.

## Evaluation snapshot

### Held-out evaluation

| Metric | RoBERTa V2 |
|---|---:|
| Test messages | 4,455 |
| Accuracy | 99.4164% |
| Precision | 99.8413% |
| Recall | 99.4729% |
| F1-score | 99.6567% |
| Specificity | 99.0923% |
| ROC-AUC | 0.999383 |
| Average precision | 0.999899 |
| TN / FP / FN / TP | 655 / 6 / 20 / 3,774 |

The held-out test set contains 661 legitimate and 3,794 smishing messages. It is a constructed benchmark distribution, not a representative sample of live mobile traffic.

### Challenge evaluations

| Evaluation | Size | RoBERTa V2 result |
|---|---:|---:|
| Targeted challenge | 45 messages | 93.33% accuracy (42/45) |
| Contrastive-intent challenge | 30 messages, 15 matched pairs | 96.67% accuracy (29/30); 14/15 pairs classified consistently |

Counterexample augmentation improved V1-to-V2 results on both challenge sets. A subsequent V3 augmentation iteration was evaluated and rejected after held-out performance degraded relative to V2.

### Baseline comparison on the common held-out test set

| Model | Accuracy | Precision | Recall | F1-score | Specificity | FP | FN |
|---|---:|---:|---:|---:|---:|---:|---:|
| **RoBERTa V2** | **99.4164%** | **99.8413%** | 99.4729% | **99.6567%** | 99.0923% | **6** | 20 |
| DistilBERT | 99.3042% | 99.6569% | **99.5256%** | 99.5912% | 98.6384% | 13 | **18** |
| TF-IDF + Linear SVM | 98.2716% | 99.4150% | 98.5503% | 98.9808% | 98.6384% | 22 | 55 |

All three rows use the same 4,455-message test set. The available project evidence does not establish training-data parity for every baseline, so this is an indicative comparison on a common test set, not a fully controlled experiment.

### Aggregate evaluation figures

The following figures are committed aggregate outputs from the research workflow. They do not expose message-level examples or raw dataset records.

![Model comparison metrics](results/figures/model_comparison_metrics.png)

![RoBERTa V2 held-out ROC curve](results/figures/roberta_v2_final_test_roc_curve.png)

![RoBERTa V2 held-out precision-recall curve](results/figures/roberta_v2_final_test_pr_curve.png)

![RoBERTa V2 prediction probability distribution](results/figures/roberta_v2_probability_distribution.png)

### Dataset and split summary

The combined canonical corpus contained 29,812 messages: 4,516 legitimate and 25,296 smishing. The final template-aware split contained 20,898 training, 4,459 validation, and 4,455 test messages. The project audit reported zero exact-message and zero template overlap across these partitions. Raw datasets and message-level records are not included in this repository.

## RoBERTa V2 configuration

| Parameter | Value |
|---|---:|
| Checkpoint / tokenizer | `roberta-base` |
| Maximum sequence length | 128 |
| Learning rate | `2e-5` |
| Training batch size | 8 |
| Evaluation batch size | 16 |
| Epochs | 2 |
| Weight decay | 0.01 |
| Random seed | 42 |

The optimizer, explicit loss implementation, class-weighting configuration, and a separate numeric binary threshold were not verified in the reviewed project artifacts. They are intentionally not specified here.

## Baselines and comparison caveat

RoBERTa V2, DistilBERT, and TF-IDF + Linear SVM were evaluated on the same 4,455-message held-out set. The available evidence does **not** establish that the baselines were trained on the same augmented training data as V2. Their comparison should therefore be read as indicative on a common test set, not as a fully controlled training-data-parity experiment.

## Limitations

- Held-out predictions informed development and augmentation decisions, so final held-out estimates may be optimistic.
- The challenge sets are small and should be interpreted with that limitation in mind.
- Challenge-set authorship and detailed provenance are not fully documented in the available project record.
- The fused three-way verdict and individual contributions of normalization, social-engineering analysis, URL analysis, and fusion were not evaluated in a formal component-level ablation.
- URL analysis is heuristic and was not independently benchmarked as a standalone URL classifier.
- Generated explanations were not evaluated in a human study.
- The evaluated text-classification benchmark is English-language; multilingual performance is not established.
- The Conversation Analyzer scores messages independently. It does not perform sequence-level machine learning over an entire conversation.

## Repository structure

```text
SmishSentinel/
├── app/
│   ├── analyzer.py
│   ├── detectors/
│   ├── explanation/
│   ├── fusion/
│   └── preprocessing/
├── experiments/              # scripts; datasets are not bundled
├── tests/
├── results/
│   ├── figures/               # selected aggregate evaluation plots
│   └── metrics/               # aggregate metrics only
├── streamlit_app.py
├── requirements.txt
├── requirements-experiments.txt
├── MODEL_HOSTING.md
├── .gitignore
└── README.md
```

The public release excludes raw message datasets, row-level prediction/error exports, local training checkpoints, model weights, and virtual environments. Only selected aggregate metrics and plots are included.

## Installation and running

Python 3.11 is the recommended runtime.

### 1. Create an environment

Windows PowerShell:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Linux/macOS:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 2. Configure the trained model

The 475 MB trained model is intentionally hosted separately from the GitHub source repository. Follow [MODEL_HOSTING.md](MODEL_HOSTING.md), then configure one of these options.

**Hosted Hugging Face model repository** (recommended):

Windows PowerShell:

```powershell
$env:SMISHSENTINEL_MODEL_ID = "POTHAMMMM/SmishSentinel-RoBERTa-V2"
```

The model repository is currently private. Configure `HF_TOKEN` as a secure environment secret using a **fine-grained read-only token** scoped to this model repository. Do not use the upload/write token for application runtime access. See [MODEL_HOSTING.md](MODEL_HOSTING.md) for details.

Linux/macOS:

```bash
export SMISHSENTINEL_MODEL_ID="POTHAMMMM/SmishSentinel-RoBERTa-V2"
```

The model repository is currently private. Configure `HF_TOKEN` as a secure environment secret using a **fine-grained read-only token** scoped to this model repository. Do not use the upload/write token for application runtime access. See [MODEL_HOSTING.md](MODEL_HOSTING.md) for details.

**Local model directory:** place the model files in `models/final_roberta_v2`, or set `SMISHSENTINEL_MODEL_PATH` to another local directory.

### 3. Launch the application

```bash
streamlit run streamlit_app.py
```

The first hosted-model run downloads the model files from the configured model repository. A private model repository requires Hugging Face authentication. Never commit access tokens or credentials.

## Experiments and tests

Install the optional experiment dependencies:

```bash
pip install -r requirements-experiments.txt
```

The experiment scripts are included for code transparency. Their original datasets and generated message-level outputs are not included. Re-running them requires separately obtaining the source datasets and arranging them in the paths expected by each script. Review dataset licenses and privacy requirements before use.

Run the unit tests with:

```bash
pytest
```

Tests that exercise the trained text classifier require the model to be configured and available. The current source bundle has been syntax-checked; a clean-environment end-to-end installation and model inference test remains a release verification step.

## Model and data handling

- Model weights are not stored in this Git repository. See [MODEL_HOSTING.md](MODEL_HOSTING.md).
- Raw datasets and message-level predictions are excluded.
- Do not submit real personal, financial, authentication, or other sensitive SMS content to an experimental deployment.
- Treat model outputs as decision support, not definitive proof that a message is safe or malicious.

## Made By
Prathamkumar Kalidas Solanki (@POTHAMM)
Vineet Shinde (@SilentS13)

## License

No open-source license has been selected for this release. Add a license only after all project contributors agree on the terms. Public visibility on GitHub does not itself grant permission to reuse the code.
