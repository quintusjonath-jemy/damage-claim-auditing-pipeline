# Damage Claim Verification Agent

A multi-modal AI system that verifies insurance/damage claims by analyzing submitted images against claim conversations, user history, and evidence requirements.

## Setup

```bash
cd hackerrank-orchestrate-june26-main
pip install -r code/requirements.txt

# Set your API key
cp .env.example .env
# Edit .env and add your GEMINI_API_KEY
```

## Run Evaluation (sample_claims.csv)

```bash
python code/evaluation/main.py --base-dir .
```

Output: `evaluation/eval_results.json`, `evaluation/sample_predictions.csv`

## Run Full Prediction (claims.csv → output.csv)

```bash
python code/main.py --base-dir .
```

Output: `output.csv`

## Options

```
python code/main.py [--input dataset/claims.csv] [--output output.csv]
                    [--base-dir .] [--start-from N] [--dry-run]
```

- `--start-from N`: Resume from row N (0-indexed) after interruption
- `--dry-run`: Print prompts without calling the API

## Architecture

```
code/
├── main.py                  # CLI entrypoint for claims.csv → output.csv
├── requirements.txt
├── agent/
│   ├── claim_processor.py   # Gemini VLM calls + retry/fallback logic
│   ├── prompt_builder.py    # Structured prompt construction
│   ├── output_validator.py  # Enum coercion and validation
│   ├── user_history.py      # User history CSV loader
│   └── evidence_checker.py  # Evidence requirements loader
└── evaluation/
    └── main.py              # Evaluation on sample_claims.csv
```

## Design Decisions

- **Gemini 2.0 Flash** as primary model (fast, cheap, multi-image vision)
- **Gemini 1.5 Flash** as fallback on rate-limit/failure
- **Images first** in the prompt content list (Gemini handles multi-image natively)
- **Prompt injection hardening**: system prompt explicitly instructs model to ignore embedded instructions in claim text or images
- **Row-by-row crash-safe writing**: each row written immediately, resume with `--start-from`
- **User history**: merged into `risk_flags` as context, never overrides visual evidence

## Environment Variables

| Variable | Description |
|---|---|
| `GEMINI_API_KEY` | Google Gemini API key (preferred) |
| `GOOGLE_API_KEY` | Alternative Google API key name |
