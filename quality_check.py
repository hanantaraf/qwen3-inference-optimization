#!/usr/bin/env python3
"""
Quality check for quantization — prove quality survived before trusting speed.
Two tests against any OpenAI-compatible server:
  1. 20-question quiz (factual / math / reasoning, auto-graded by keywords)
  2. Fixed-sample pseudo-perplexity (same public-domain text every run;
     comparable across configs, not an absolute wikitext PPL)

Usage: python3 quality_check.py --url http://localhost:8000 --model Qwen/Qwen3-8B --tag fp16
Saves: quality_<tag>.json
"""
import argparse, json, math, time
import httpx

QUIZ = [
    {"q": "What is the capital of Japan?", "keys": ["tokyo"]},
    {"q": "What is 17 * 23? Answer with just the number.", "keys": ["391"]},
    {"q": "Which planet is known as the Red Planet?", "keys": ["mars"]},
    {"q": "What is the chemical symbol for gold?", "keys": ["au"]},
    {"q": "If a train travels 60 km/h for 2.5 hours, how far does it go? Just the number of km.", "keys": ["150"]},
    {"q": "Who wrote the play 'Romeo and Juliet'?", "keys": ["shakespeare"]},
    {"q": "What is the largest ocean on Earth?", "keys": ["pacific"]},
    {"q": "What is 15% of 200? Just the number.", "keys": ["30"]},
    {"q": "In computing, what does 'RAM' stand for?", "keys": ["random access"]},
    {"q": "What year did the Apollo 11 mission land humans on the Moon?", "keys": ["1969"]},
    {"q": "What is the square root of 144? Just the number.", "keys": ["12"]},
    {"q": "Which language has the most native speakers in the world?", "keys": ["mandarin", "chinese"]},
    {"q": "What is the powerhouse of the cell?", "keys": ["mitochondria"]},
    {"q": "If all Bloops are Razzies and all Razzies are Lazzies, are all Bloops Lazzies? Answer yes or no.", "keys": ["yes"]},
    {"q": "What is the currency of Switzerland?", "keys": ["franc"]},
    {"q": "A bat and a ball cost $1.10 total. The bat costs $1 more than the ball. How many cents does the ball cost? Just the number.", "keys": ["5"]},
    {"q": "What gas do plants absorb from the atmosphere for photosynthesis?", "keys": ["carbon dioxide", "co2"]},
    {"q": "How many sides does a hexagon have? Just the number.", "keys": ["6"]},
    {"q": "Which data structure uses FIFO (first in, first out) order?", "keys": ["queue"]},
    {"q": "Tom is taller than Jim. Jim is taller than Sam. Who is the shortest?", "keys": ["sam"]},
]

# Fixed eval text (public domain: Pride and Prejudice, ch.1 excerpt).
EVAL_TEXT = (
    "It is a truth universally acknowledged, that a single man in possession of "
    "a good fortune, must be in want of a wife. However little known the feelings "
    "or views of such a man may be on his first entering a neighbourhood, this "
    "truth is so well fixed in the minds of the surrounding families, that he is "
    "considered the rightful property of some one or other of their daughters. "
    "\"My dear Mr. Bennet,\" said his lady to him one day, \"have you heard that "
    "Netherfield Park is let at last?\" Mr. Bennet replied that he had not. "
    "\"But it is,\" returned she; \"for Mrs. Long has just been here, and she "
    "told me all about it.\" Mr. Bennet made no answer. \"Do you not want to know "
    "who has taken it?\" cried his wife impatiently. \"You want to tell me, and "
    "I have no objection to hearing it.\" This was invitation enough."
)


def quiz(client, url, model):
    results = []
    for item in QUIZ:
        r = client.post(f"{url}/v1/chat/completions", json={
            "model": model,
            "messages": [{"role": "user", "content": item["q"]}],
            "max_tokens": 512, "temperature": 0,
            "chat_template_kwargs": {"enable_thinking": False},
        }, timeout=120).json()
        answer = r["choices"][0]["message"]["content"] or ""
        low = answer.lower()
        ok = any(k in low for k in item["keys"])
        results.append({"q": item["q"], "answer": answer[:300], "correct": ok})
    score = sum(1 for r in results if r["correct"])
    return score, results


def pseudo_perplexity(client, url, model):
    r = client.post(f"{url}/v1/completions", json={
        "model": model, "prompt": EVAL_TEXT, "max_tokens": 1,
        "prompt_logprobs": 0, "echo": False,
    }, timeout=120).json()
    lps = r["choices"][0].get("prompt_logprobs") or []
    vals = []
    for pos in lps:
        if not pos:
            continue  # first token has no conditional logprob
        entry = next(iter(pos.values()))
        vals.append(entry["logprob"] if isinstance(entry, dict) else entry)
    mean_nll = -sum(vals) / len(vals)
    return round(math.exp(mean_nll), 3), len(vals)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://localhost:8000")
    ap.add_argument("--model", required=True)
    ap.add_argument("--tag", required=True)
    args = ap.parse_args()

    client = httpx.Client()
    t0 = time.time()
    ppl, n_tok = pseudo_perplexity(client, args.url, args.model)
    score, details = quiz(client, args.url, args.model)
    out = {"model": args.model, "tag": args.tag,
           "pseudo_ppl": ppl, "ppl_tokens": n_tok,
           "quiz_score": f"{score}/{len(QUIZ)}", "quiz_pct": round(100 * score / len(QUIZ), 1),
           "elapsed_s": round(time.time() - t0, 1), "details": details}
    path = f"/root/quality_{args.tag}.json"
    with open(path, "w") as f:
        json.dump(out, f, indent=2)
    print(json.dumps({k: v for k, v in out.items() if k != "details"}, indent=2))
    print("saved:", path)


if __name__ == "__main__":
    main()
