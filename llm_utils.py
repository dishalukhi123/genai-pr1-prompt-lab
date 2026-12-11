"""llm_utils.py - shared helpers for the Prompt Lab (notebook + Streamlit app).

Nothing in here ever prints or logs the API key.
"""
import os
import re
import json
import time
import random
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()

LABELS = ["positive", "neutral", "negative"]
FEEDBACK_FILE = Path("feedback.csv")
FEEDBACK_COLUMNS = ["timestamp", "rater", "technique", "tweet", "prediction",
                    "rating", "comment", "prompt"]


# ----------------------------------------------------------------------------
# Gemini client
# ----------------------------------------------------------------------------
def get_model_id() -> str:
    return os.getenv("MODEL_ID", "gemini-2.5-flash")


def get_client() -> genai.Client:
    key = os.getenv("GEMINI_API_KEY")
    if not key:
        raise RuntimeError("GEMINI_API_KEY missing. Put it in .env (see .env.example).")
    return genai.Client(api_key=key)


_client = None


def generate(prompt, system=None, temperature=None, top_p=None, top_k=None,
             max_tokens=None, stop=None, seed=None, json_mode=False,
             retries=3, model=None):
    """Call Gemini once. Never raises: errors are returned in the dict.

    Returns dict: text, latency_s, prompt_tokens, output_tokens, total_tokens, error
    A rejected parameter (e.g. top_k not allowed) comes back in `error` - that is a
    valid finding for Task 5, so copy the message into your notes.
    """
    global _client
    if _client is None:
        _client = get_client()
    cfg = dict(system_instruction=system, temperature=temperature, top_p=top_p,
               top_k=top_k, max_output_tokens=max_tokens, seed=seed)
    cfg = {k: v for k, v in cfg.items() if v is not None}
    if stop:
        cfg["stop_sequences"] = stop if isinstance(stop, list) else [stop]
    if json_mode:
        cfg["response_mime_type"] = "application/json"
    out = dict(text="", latency_s=None, prompt_tokens=None, output_tokens=None,
               total_tokens=None, error=None)
    for attempt in range(retries):
        t0 = time.time()
        try:
            resp = _client.models.generate_content(
                model=model or get_model_id(), contents=prompt,
                config=types.GenerateContentConfig(**cfg))
            out["latency_s"] = round(time.time() - t0, 3)
            out["text"] = (resp.text or "").strip()
            u = resp.usage_metadata
            if u:
                out["prompt_tokens"] = u.prompt_token_count
                out["output_tokens"] = u.candidates_token_count
                out["total_tokens"] = u.total_token_count
            out["error"] = None
            return out
        except Exception as e:  # noqa
            msg = str(e)
            out["latency_s"] = round(time.time() - t0, 3)
            out["error"] = msg[:500]
            # free tier rate limit -> wait and retry; anything else -> stop
            if "429" in msg or "RESOURCE_EXHAUSTED" in msg or "503" in msg:
                time.sleep(8 * (attempt + 1))
                continue
            return out
    return out


def count_tokens(text):
    global _client
    if _client is None:
        _client = get_client()
    try:
        return _client.models.count_tokens(model=get_model_id(), contents=text).total_tokens
    except Exception:
        return None


# ----------------------------------------------------------------------------
# Data: Kaggle "Twitter US Airline Sentiment" (crowdflower) -> Tweets.csv
# ----------------------------------------------------------------------------
def load_tweets(path="data/Tweets.csv"):
    df = pd.read_csv(path)
    df = df[["text", "airline_sentiment"]].dropna().reset_index()  # keep original idx
    return df


def get_test_set(df):
    """30 held-out tweets, 10 per class, exactly as the brief says."""
    return df.groupby("airline_sentiment").sample(10, random_state=42).reset_index(drop=True)


def get_few_shot_pool(df, test_df, per_class=2, seed=7):
    """Examples drawn from OUTSIDE the 30 held-out tweets."""
    pool = df[~df["index"].isin(test_df["index"])]
    return pool.groupby("airline_sentiment").sample(per_class, random_state=seed)


# ----------------------------------------------------------------------------
# Prompt techniques (Task 4)
# ----------------------------------------------------------------------------
INSTR = ("Classify the sentiment of the airline tweet as exactly one of: "
         "positive, neutral, negative.")


def _fmt_examples(ex_df):
    return "\n\n".join(f'Tweet: {r.text}\nSentiment: {r.airline_sentiment}'
                       for r in ex_df.itertuples())


def build_prompt(technique, tweet, examples=None):
    """Return (prompt, system_instruction, json_mode) for a technique name."""
    if technique == "zero_shot":
        return f"{INSTR} Reply with only the label.\n\nTweet: {tweet}\nSentiment:", None, False
    if technique == "one_shot":
        ex = examples.iloc[:1]
        return (f"{INSTR} Reply with only the label.\n\n{_fmt_examples(ex)}\n\n"
                f"Tweet: {tweet}\nSentiment:"), None, False
    if technique == "few_shot":
        ex = examples.sample(frac=1, random_state=1).iloc[:6]  # 6 examples, mixed order
        return (f"{INSTR} Reply with only the label.\n\n{_fmt_examples(ex)}\n\n"
                f"Tweet: {tweet}\nSentiment:"), None, False
    if technique == "role_json":
        sys = ("You are a senior customer-experience analyst at an airline. "
               "You label customer tweets accurately and consistently.")
        return (f'{INSTR}\nReturn ONLY JSON like {{"label": "negative"}}.\n\n'
                f"Tweet: {tweet}"), sys, True
    if technique == "chain_of_thought":
        return (f"{INSTR}\nThink step by step briefly (2-3 sentences), then finish with a "
                f"final line exactly in the form 'FINAL: <label>'.\n\nTweet: {tweet}"), None, False
    raise ValueError(technique)


TECHNIQUES = ["zero_shot", "one_shot", "few_shot", "role_json", "chain_of_thought"]


def parse_label(text):
    """Extract a valid label from model output. Returns None if invalid."""
    if not text:
        return None
    t = text.strip()
    # JSON
    try:
        obj = json.loads(t)
        if isinstance(obj, dict) and "label" in obj:
            t = str(obj["label"])
    except Exception:
        pass
    m = re.findall(r"FINAL:\s*(positive|neutral|negative)", t, flags=re.I)
    if m:
        return m[-1].lower()
    t = t.lower().strip(" .\"'\n")
    if t in LABELS:
        return t
    return None


def classify(tweet, technique, examples=None, **gen_kwargs):
    prompt, sys, js = build_prompt(technique, tweet, examples)
    r = generate(prompt, system=sys, json_mode=js, **gen_kwargs)
    r["label"] = parse_label(r["text"])
    r["prompt"] = (f"[SYSTEM] {sys}\n\n" if sys else "") + prompt
    return r


def evaluate_technique(test_df, technique, examples=None, pause=4.0, **gen_kwargs):
    """Run one technique over the held-out set -> per-tweet DataFrame."""
    rows = []
    for r in test_df.itertuples():
        res = classify(r.text, technique, examples, **gen_kwargs)
        rows.append(dict(technique=technique, tweet=r.text, true=r.airline_sentiment,
                         pred=res["label"], raw=res["text"], error=res["error"],
                         latency_s=res["latency_s"], tokens=res["total_tokens"]))
        time.sleep(pause)  # stay under free-tier rate limits
    return pd.DataFrame(rows)


def summarize(results_df):
    """accuracy, macro-F1, invalid %, avg tokens, avg latency per technique."""
    from sklearn.metrics import f1_score
    out = []
    for tech, g in results_df.groupby("technique", sort=False):
        valid = g.dropna(subset=["pred"])
        acc = (g["pred"] == g["true"]).mean()  # invalid counts as wrong
        f1 = f1_score(valid["true"], valid["pred"], average="macro", labels=LABELS,
                      zero_division=0) if len(valid) else 0.0
        out.append(dict(technique=tech, accuracy=round(acc, 3), macro_f1=round(f1, 3),
                        invalid_pct=round(100 * g["pred"].isna().mean(), 1),
                        avg_tokens=round(g["tokens"].mean(), 1),
                        avg_latency_s=round(g["latency_s"].mean(), 2)))
    return pd.DataFrame(out)


# ----------------------------------------------------------------------------
# Parameter experiments (Task 5)
# ----------------------------------------------------------------------------
def jaccard(a: str, b: str) -> float:
    A, B = set(a.lower().split()), set(b.lower().split())
    return len(A & B) / len(A | B) if (A | B) else 1.0


def diversity(outputs):
    """unique outputs + mean pairwise Jaccard similarity (1 = identical)."""
    outs = [o for o in outputs if o]
    if len(outs) < 2:
        return dict(unique=len(set(outs)), mean_jaccard=None)
    pairs = [(i, j) for i in range(len(outs)) for j in range(i + 1, len(outs))]
    return dict(unique=len(set(outs)),
                mean_jaccard=round(sum(jaccard(outs[i], outs[j]) for i, j in pairs) / len(pairs), 3))


def sweep(prompt, param, values, runs=5, **fixed):
    """Run `prompt` `runs` times for each value of one parameter."""
    rows = []
    for v in values:
        outs, errs = [], []
        for _ in range(runs):
            r = generate(prompt, **{param: v}, **fixed)
            if r["error"]:
                errs.append(r["error"])
            else:
                outs.append(r["text"])
            time.sleep(3)
        d = diversity(outs)
        rows.append(dict(param=param, value=v, n_ok=len(outs), n_err=len(errs),
                         unique=d["unique"], mean_jaccard=d["mean_jaccard"],
                         first_error=errs[0] if errs else None, sample=outs[0][:120] if outs else None))
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------
# Feedback loop (Task 7)
# ----------------------------------------------------------------------------
def save_feedback(rater, technique, tweet, prediction, rating, comment, prompt):
    row = pd.DataFrame([dict(timestamp=pd.Timestamp.now().isoformat(timespec="seconds"),
                             rater=rater, technique=technique, tweet=tweet,
                             prediction=prediction, rating=rating,
                             comment=comment, prompt=prompt)])
    row.to_csv(FEEDBACK_FILE, mode="a", header=not FEEDBACK_FILE.exists(), index=False)


def load_feedback():
    if FEEDBACK_FILE.exists():
        return pd.read_csv(FEEDBACK_FILE)
    return pd.DataFrame(columns=FEEDBACK_COLUMNS)
