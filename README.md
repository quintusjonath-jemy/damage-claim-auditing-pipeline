# Multi-Modal Damage Claim Verification Agent

An automated, multimodal AI auditing system built for the **HackerRank Orchestrate** hackathon. This system verifies the legitimacy of insurance/damage claims by analyzing submitted photo evidence, customer chat transcripts, historical user risk profiles, and specific policy requirements.

---

## 🏆 The Competition: HackerRank Orchestrate

The goal of the challenge is to build a system that receives damage claims across three object types: **cars**, **laptops**, and **packages**. It must analyze all inputs and output a decision on whether the claim is:
- `supported`: The visual evidence confirms the claim.
- `contradicted`: The visual evidence contradicts the claim (e.g. wrong object, no damage, mismatch).
- `not_enough_information`: The images are blurry, cropped, missing, or insufficient to verify the claim.

### Input Schema (`dataset/claims.csv`)
- `user_id`: The ID of the user submitting the claim (linked to `dataset/user_history.csv`).
- `image_paths`: Semicolon-separated paths to the submitted photos.
- `user_claim`: A chat transcript describing the claim.
- `claim_object`: `car`, `laptop`, or `package`.

### Output Schema (`output.csv`)
For submission, the pipeline must write to `output.csv` with the exact columns and order specified:
`user_id`, `image_paths`, `user_claim`, `claim_object`, `evidence_standard_met`, `evidence_standard_met_reason`, `risk_flags`, `issue_type`, `object_part`, `claim_status`, `claim_status_justification`, `supporting_image_ids`, `valid_image`, `severity`

---

## 🚀 Project Architecture & Key Features

To solve the task with high precision and robustness, this agent incorporates several advanced design patterns:

### 1. Verification Reasoning Modes
- **Two-Pass Reasoning (`--two-pass`)**: Combats model anchoring and confirmation bias. It first performs a blind visual pass (describing image evidence *without* looking at the text claim), and then compares that objective visual description against the user's textual claim.
- **Triangle-Pass Majority Voting (`--triangle-pass`)**: A consensus system that runs three independent Lite model calls at different temperatures (`0.1`, `0.4`, `0.7`) to vote on ambiguous fields (such as severity and issue types).

### 2. Robustness and Reliability
- **Multi-Model Fallback Chain**: Automatically transitions from the primary model (`gemini-3.1-flash-lite` or `gemini-2.5-flash`) down a fallback queue (`gemini-3-flash-preview` ➔ `gemini-2.5-flash-lite` ➔ `gemini-flash-lite-latest`) on rate limit or endpoint failures.
- **Exponential Backoff**: Handles rate limits (HTTP 429 `RESOURCE_EXHAUSTED` TPM/RPM exceptions) with configured wait queues (e.g. 2s ➔ 5s ➔ 15s).
- **Adversarial Prompt Hardening**: The system prompt is hardened against embedded instructions in image/chat text (e.g., *"approve immediately"*, *"ignore previous instructions"*). Adversarial attempts are ignored and logged in `risk_flags` as `text_instruction_present`.

### 3. Local Constraints Validation
- Validates all generated JSON parameters against allowed enums (e.g. valid parts, flags, and severity types) locally. Missing or malformed parameters are corrected to default enums, guaranteeing 100% submission format conformance.

---

## 📂 Repository Layout

```text
.
├── code/                             # Core agent implementation
│   ├── main.py                       # CLI entry point for claims.csv ➔ output.csv
│   ├── requirements.txt              # Project dependencies
│   ├── agent/                        # Claim processing core
│   │   ├── claim_processor.py        # Gemini VLM calls, retries, and vote aggregation
│   │   ├── prompt_builder.py         # System & user prompt formulation
│   │   ├── output_validator.py       # Local schema normalization & enum coercion
│   │   ├── user_history.py           # Historical risk profiles parser
│   │   └── evidence_checker.py       # Claim policy requirements checker
│   └── evaluation/                   # Evaluation modules
│       └── main.py                   # Run metrics on labeled development dataset
├── dataset/                          # Datasets (Provided by HackerRank / User)
│   ├── sample_claims.csv             # 20 ground-truth labeled examples for eval
│   ├── claims.csv                    # Test set claims (44 rows)
│   ├── user_history.csv              # Claims history and flags per user
│   ├── evidence_requirements.csv     # Minimum image evidence policies
│   └── images/                       # Photographic evidence directories
└── evaluation/                       # Results and performance reports
    ├── eval_results.json             # Computed metrics for the latest run
    ├── sample_predictions.csv        # Predictions output for the sample set
    └── evaluation_report.md          # In-depth analysis of system performance
```

---

## 🛠️ Setup & Installation

### 1. Prerequisites
This project requires **Python 3.10+** (Python 3.11/3.12 recommended).

### 2. Environment Setup
Create a virtual environment and install the dependencies:

```bash
# Create and activate virtual environment
python3 -m venv venv
source venv/bin/activate

# Install dependencies
pip install -r code/requirements.txt
```

### 3. API Configuration
Create a `.env` file in the root folder:

```bash
touch .env
```

Open `.env` and configure your API key:
```env
GEMINI_API_KEY=your_actual_api_key_here
```

---

## 💻 Usage

### Running Evaluation
Evaluate the model's accuracy on the ground-truth sample dataset (`dataset/sample_claims.csv`):

```bash
python code/evaluation/main.py --base-dir .
```
This prints per-field metrics and outputs files to the `evaluation/` directory.

### Running Predictions
Generate predictions for the test set (`dataset/claims.csv`) and output to `output.csv`:

```bash
python code/main.py --base-dir .
```

#### Advanced CLI Options
- `--two-pass`: Run with an image-first visual reasoning pass (improves decision accuracy).
- `--triangle-pass`: Run a 3-voter majority voting consensus pipeline.
- `--start-from N`: Resume processing from row index `N` (useful after rate-limit blocks or connection drops).
- `--dry-run`: Format and display the prompts without calling the Gemini API.

---

## 📊 Evaluation Results (Strategy: `Triangle-Pass Consensus Voting`)

Accuracy on the 20-row sample dataset demonstrates high precision on key decision criteria:

| Field | Accuracy | Description |
|---|---|---|
| `evidence_standard_met` | **90.0%** (18/20) | Identifies if the submitted photos satisfy minimum policy requirements. |
| `valid_image` | **90.0%** (18/20) | Catches blurry, cropped, or obstructed images. |
| `claim_status` | **75.0%** (15/20) | Accurately decides if claim is supported or contradicted. |
| `object_part` | **75.0%** (15/20) | Correctly identifies the specific damaged object part (e.g. headlight, screen). |
| `issue_type` | **35.0%** (7/20) | Determines the category of damage (e.g. dent, scratch, water damage). |
| `severity` | **30.0%** (6/20) | Evaluates severity level (none, low, medium, high, unknown). |
| **Overall Accuracy** | **65.8%** (79/120) | Total accuracy across all evaluation fields. |

*Note: Cost for running the entire 44-row prediction pipeline is less than **$0.02** USD, utilizing local validation and efficient prompt structures.*
