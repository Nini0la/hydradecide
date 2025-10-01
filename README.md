# HydraDecide (OpenAI Chat Completions)

A small CLI that compares a single-shot answer vs. a multi-head “HydraDecide” synthesis using OpenAI's Chat Completions API.

## Setup

- Python 3.9+
- Install deps: `pip install -r requirements.txt`
- Set API key (either):
  - Export: `export OPENAI_API_KEY=sk-...`
  - Or create a `.env` file in the project root:
    - `.env` contents: `OPENAI_API_KEY=sk-...`
    - The CLI auto-loads `.env` if present.

## Usage

Basic run:

```
python hydradecide_openai.py --prompt "How should we design a scalable feature flag system?"
```

Options:

- `--model` (default `gpt-4o`)
- `--heads` number of heads to use (default 3, max 5)
- `--max-tokens` per generation (default 400)
- `--temp-head` temperature for heads and initial (default 0.7)
- `--temp-merge` temperature for merge (default 0.3)
- `--verbose` print a per-head trace to stderr (does not change the two-section stdout)
- `--trace-json` write a JSON trace file capturing each head's critique/revision and the final selection

The script prints exactly two sections:

- `=== INITIAL LLM RESPONSE ===`
- `=== HYDRADECIDE RESPONSE ===`

To debug the cascade and see how the final was reached, use:

```
python hydradecide_openai.py \
  --prompt "How should we design a scalable feature flag system?" \
  --heads 3 \
  --verbose \
  --trace-json outputs/run_trace.json
```

This emits a human-readable trace to stderr and a structured JSON artifact at `outputs/run_trace.json`.

## Notes

- Uses OpenAI Python SDK 1.99.9 with the Chat Completions API.
- If a request fails, a simple retry with backoff is applied.
