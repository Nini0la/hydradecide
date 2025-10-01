import os
import time
import argparse
import sys
import json
from typing import List, Optional, Tuple
from openai import OpenAI
try:
    from dotenv import load_dotenv  # type: ignore
except Exception:
    load_dotenv = None  # optional dependency
from dataclasses import dataclass

# ------------ Config ------------

DEFAULT_MODEL = "gpt-4o"
DEFAULT_HEADS = 3
DEFAULT_MAX_TOKENS = 400
DEFAULT_TEMP_HEAD = 0.7
DEFAULT_TEMP_MERGE = 0.3
REQUEST_TIMEOUT = 60

DIRECT_SYSTEM = (
    "You are Head 1 (Direct Answer). Provide the best possible answer to the user's question. "
    "Be concise, precise, satisfy all stated constraints, and avoid fluff. Output only the answer."
)

CRITIC_REVISE_SYSTEM_TEMPLATE = (
    "You are Head {k} (Critic→Revise). You receive the original question and the previous head's answer.\n"
    "Your task:\n"
    "1) Critique: List concrete flaws, missing data/constraints, contradictions, and risky assumptions (max 6 bullets).\n"
    "2) Revised Answer: Produce an improved answer that incorporates your critique and fully satisfies the question.\n"
    "Output exactly two sections only in this order and with these headers:\n"
    "Critique:\n"
    "Revised Answer:\n"
    "Be precise."
)

# ------------ Client & helpers ------------

_client: Optional[OpenAI] = None

@dataclass
class GenSpec:
    model: str
    max_tokens: int
    temperature: float
    timeout: int = REQUEST_TIMEOUT

def call_openai(user_text: str, system_text: Optional[str], spec: GenSpec, retries: int = 4, backoff: float = 1.5) -> str:
    """
    Unified call using Chat Completions with simple retry/backoff.
    """
    global _client
    if _client is None:
        _client = OpenAI()
    last_err = None
    for attempt in range(retries):
        try:
            resp = _client.chat.completions.create(
                model=spec.model,
                messages=[
                    {"role": "system", "content": system_text or ""},
                    {"role": "user", "content": user_text},
                ],
                max_tokens=spec.max_tokens,
                temperature=spec.temperature,
                timeout=spec.timeout,
            )
            # Extract first choice text
            return (resp.choices[0].message.content or "").strip()
        except Exception as e:
            last_err = e
            if attempt < retries - 1:
                time.sleep(backoff ** attempt)
            else:
                raise
    raise last_err  # just in case

# ------------ Core paths ------------

def single_shot_direct_head(prompt: str, model: str, max_tokens: int, temperature: float) -> str:
    spec = GenSpec(model=model, max_tokens=max_tokens, temperature=temperature)
    return call_openai(prompt, DIRECT_SYSTEM, spec)

def _extract_revised_answer(text: str) -> str:
    """Extract the Revised Answer section from a critic→revise head output.
    If not found, fall back to the entire text.
    """
    lower = text.lower()
    marker = "revised answer:"
    if marker in lower:
        idx = lower.index(marker)
        return text[idx + len("Revised Answer:"):].strip()
    # Try alternative header variants
    for alt in ["revised:", "answer:"]:
        if alt in lower:
            idx = lower.index(alt)
            return text[idx + len(alt):].strip()
    return text.strip()

def _split_critique_and_revised(text: str) -> Tuple[Optional[str], str]:
    """Return (critique, revised_answer). If parsing fails, critique=None and revised=text.
    Case-insensitive detection of 'Critique:' and 'Revised Answer:' headers.
    """
    lower = text.lower()
    crit_hdr = "critique:"
    rev_hdr = "revised answer:"
    crit_start = lower.find(crit_hdr)
    rev_start = lower.find(rev_hdr)

    if rev_start != -1:
        revised = text[rev_start + len("Revised Answer:"):].strip()
    else:
        # fallbacks
        for alt in ["revised:", "answer:"]:
            idx = lower.find(alt)
            if idx != -1:
                revised = text[idx + len(alt):].strip()
                break
        else:
            revised = text.strip()

    critique: Optional[str] = None
    if crit_start != -1:
        if rev_start != -1 and crit_start < rev_start:
            critique = text[crit_start + len("Critique:"):rev_start].strip()
        else:
            critique = text[crit_start + len("Critique:"):].strip()
    return critique, revised

def cascade_heads(prompt: str, n_heads: int, model: str, max_tokens: int, temperature: float) -> List[str]:
    """Run Head 1 (direct) then Heads 2..N as critic→revise cascade. Returns list of head outputs.
    Head 1 returns only an answer; Heads >=2 return two sections (Critique + Revised Answer).
    """
    spec = GenSpec(model=model, max_tokens=max_tokens, temperature=temperature)
    outputs: List[str] = []
    # Head 1
    head1 = call_openai(prompt, DIRECT_SYSTEM, spec)
    outputs.append(head1)
    prev_answer = head1
    # Heads 2..N
    for k in range(2, n_heads + 1):
        system_text = CRITIC_REVISE_SYSTEM_TEMPLATE.format(k=k)
        user_text = (
            f"Original Question:\n{prompt}\n\n"
            f"Previous Answer:\n{prev_answer}\n\n"
            "Respond with exactly two sections only: 'Critique:' then 'Revised Answer:'."
        )
        out = call_openai(user_text, system_text, spec)
        outputs.append(out)
        prev_answer = _extract_revised_answer(out)
    return outputs

# Merge/self-critique path removed for cascade; keeping temps and settings unchanged.

# ------------ CLI ------------

def parse_args():
    ap = argparse.ArgumentParser(description="HydraDecide (OpenAI API) — prints Initial vs HydraDecide responses.")
    ap.add_argument("--prompt", type=str, required=True, help="User prompt/question.")
    ap.add_argument("--model", type=str, default=DEFAULT_MODEL, help=f"OpenAI model (default: {DEFAULT_MODEL})")
    ap.add_argument("--heads", type=int, default=DEFAULT_HEADS, help=f"Number of heads (default: {DEFAULT_HEADS})")
    ap.add_argument("--max-tokens", type=int, default=DEFAULT_MAX_TOKENS, help=f"Max tokens per generation (default: {DEFAULT_MAX_TOKENS})")
    ap.add_argument("--temp-head", type=float, default=DEFAULT_TEMP_HEAD, help=f"Temperature for heads (default: {DEFAULT_TEMP_HEAD})")
    ap.add_argument("--temp-merge", type=float, default=DEFAULT_TEMP_MERGE, help=f"Temperature for merge (default: {DEFAULT_TEMP_MERGE})")
    ap.add_argument("--verbose", action="store_true", help="Print per-head trace to stderr (does not affect final two-section stdout).")
    ap.add_argument("--trace-json", type=str, default=None, help="Write a JSON trace of all heads to the given file path.")
    return ap.parse_args()

def main():
    # Parse first so `--help` works without API key
    args = parse_args()
    # Load .env if available
    if load_dotenv:
        load_dotenv()
    if not os.getenv("OPENAI_API_KEY"):
        raise RuntimeError("OPENAI_API_KEY is not set in environment.")

    # Number of heads (cascade). Keep temperatures and other settings unchanged.
    n_heads = max(1, args.heads)

    # 1) Cascade: Head 1 direct; Heads 2..N critic→revise
    outputs = cascade_heads(
        prompt=args.prompt,
        n_heads=n_heads,
        model=args.model,
        max_tokens=args.max_tokens,
        temperature=args.temp_head,
    )
    head1_output = outputs[0]
    final_head_output = outputs[-1]

    # Build trace structure from outputs
    trace = []
    # Head 1 (direct)
    trace.append({
        "head": 1,
        "type": "direct",
        "critique": None,
        "revised": head1_output.strip(),
        "raw": head1_output.strip(),
    })
    # Heads 2..N (critic→revise)
    for k, out in enumerate(outputs[1:], start=2):
        critique, revised = _split_critique_and_revised(out)
        trace.append({
            "head": k,
            "type": "critic_revise",
            "critique": (critique.strip() if critique is not None else None),
            "revised": revised.strip(),
            "raw": out.strip(),
        })

    # Optional verbose trace to stderr (preserve stdout contract)
    if args.verbose:
        print("=== TRACE: HEAD 1 (Direct) — Answer ===", file=sys.stderr)
        print(trace[0]["revised"], file=sys.stderr)
        for item in trace[1:]:
            print(f"\n=== TRACE: HEAD {item['head']} (Critique→Revise) — Critique ===", file=sys.stderr)
            if item["critique"]:
                print(item["critique"], file=sys.stderr)
            else:
                print("<no critique parsed>", file=sys.stderr)
            print(f"\n=== TRACE: HEAD {item['head']} — Revised Answer ===", file=sys.stderr)
            print(item["revised"], file=sys.stderr)

    # Optional JSON trace file
    if args.trace_json:
        payload = {
            "prompt": args.prompt,
            "config": {
                "model": args.model,
                "heads": n_heads,
                "max_tokens": args.max_tokens,
                "temp_head": args.temp_head,
                "temp_merge": args.temp_merge,
            },
            "trace": trace,
            "final_head": trace[-1],
        }
        try:
            with open(args.trace_json, "w", encoding="utf-8") as f:
                json.dump(payload, f, ensure_ascii=False, indent=2)
        except Exception as e:
            print(f"[warn] failed to write trace JSON to {args.trace_json}: {e}", file=sys.stderr)

    # Output EXACTLY two labeled sections
    print("=== INITIAL LLM RESPONSE ===")
    print(head1_output.strip())
    print()
    print("=== HYDRADECIDE RESPONSE ===")
    print(final_head_output.strip())

if __name__ == "__main__":
    main()
