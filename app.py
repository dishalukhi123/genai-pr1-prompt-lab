"""Prompt Lab - Streamlit app. Run:  streamlit run app.py"""
import time
import pandas as pd
import streamlit as st

import llm_utils as lu

st.set_page_config(page_title="Prompt Lab", page_icon="🧪", layout="wide")
st.title("🧪 Prompt Lab")
st.caption(f"Model: `{lu.get_model_id()}`  |  Gemini-powered prompting playground with a feedback loop")

# ---- session_state: remember the last classification so the rating survives reruns
for k, v in {"last": None, "n_calls": 0}.items():
    st.session_state.setdefault(k, v)

# data (optional: only needed for few-shot examples in the classifier tab)
@st.cache_data
def _examples():
    try:
        df = lu.load_tweets()
        test = lu.get_test_set(df)
        return lu.get_few_shot_pool(df, test)
    except Exception:
        return None

EX = _examples()

tab1, tab2, tab3, tab4 = st.tabs(["🎛️ Playground", "🐦 Tweet Classifier",
                                  "📊 Feedback Dashboard", "ℹ️ About"])

# ------------------------------------------------------------------ Playground
with tab1:
    st.subheader("Playground")
    technique = st.selectbox("Prompting technique",
                             ["Plain prompt", "Role prompt", "Step-by-step (CoT)", "JSON output"])
    prompt = st.text_area("Your prompt", "Explain what a token is in 2 sentences.", height=120)
    c1, c2, c3, c4 = st.columns(4)
    temperature = c1.slider("temperature", 0.0, 2.0, 1.0, 0.1)
    top_p = c2.slider("top_p", 0.0, 1.0, 0.95, 0.05)
    top_k = c3.slider("top_k (0 = off)", 0, 100, 0)
    max_tokens = c4.slider("max output tokens", 16, 2048, 512, 16)

    if st.button("Run", type="primary", key="run_pg"):
        if not prompt.strip():
            st.warning("Please type a prompt first.")
        else:
            system = {"Role prompt": "You are an expert teacher who explains clearly.",
                      "Step-by-step (CoT)": "Think step by step, then give the final answer.",
                      "JSON output": "Reply only with valid JSON."}.get(technique)
            with st.spinner("Calling Gemini..."):
                r = lu.generate(prompt, system=system, temperature=temperature, top_p=top_p,
                                top_k=top_k or None, max_tokens=max_tokens,
                                json_mode=(technique == "JSON output"))
            st.session_state.n_calls += 1
            if r["error"]:
                st.error(f"API error (this can be a valid finding for Task 5): {r['error']}")
            else:
                st.write(r["text"])
                m1, m2, m3 = st.columns(3)
                m1.metric("Latency (s)", r["latency_s"])
                m2.metric("Prompt tokens", r["prompt_tokens"])
                m3.metric("Output tokens", r["output_tokens"])

# ------------------------------------------------------------ Tweet Classifier
with tab2:
    st.subheader("Tweet Classifier")
    tech = st.selectbox("Technique", lu.TECHNIQUES, index=2)
    tweet = st.text_area("Paste an airline tweet (no personal data!)",
                         "@united my flight was delayed 3 hours and nobody told us anything", height=100)
    if tech in ("one_shot", "few_shot") and EX is None:
        st.info("Put Kaggle's Tweets.csv in data/ to enable few-shot examples. "
                "Falling back to zero-shot.")
    if st.button("Classify", type="primary", key="run_cls"):
        if not tweet.strip():
            st.warning("Empty input - please type a tweet.")
        elif len(tweet) > 2000:
            st.warning("Tweet too long (max 2000 characters).")
        else:
            t_use = tech if (EX is not None or tech not in ("one_shot", "few_shot")) else "zero_shot"
            with st.spinner("Classifying..."):
                res = lu.classify(tweet, t_use, EX, temperature=0.0)
            st.session_state.n_calls += 1
            if res["error"]:
                st.error(f"API error: {res['error']}")
            else:
                st.session_state.last = dict(technique=t_use, tweet=tweet,
                                             pred=res["label"] or "INVALID", prompt=res["prompt"],
                                             raw=res["text"])
    last = st.session_state.last
    if last:
        icon = {"positive": "🟢", "neutral": "🟡", "negative": "🔴"}.get(last["pred"], "⚠️")
        st.markdown(f"### {icon} {last['pred']}")
        with st.expander("Show the prompt that was sent"):
            st.code(last["prompt"])
            st.caption(f"Raw model output: {last['raw']}")
        st.markdown("**Rate this answer** (feeds the dashboard)")
        with st.form("fb_form", clear_on_submit=True):
            rater = st.text_input("Your name (or 'classmate1')", "me")
            rating = st.radio("Rating", [1, 2, 3, 4, 5], index=3, horizontal=True)
            comment = st.text_input("Comment (optional, no personal data)")
            if st.form_submit_button("Save feedback"):
                lu.save_feedback(rater, last["technique"], last["tweet"], last["pred"],
                                 rating, comment, last["prompt"])
                st.success("Saved to feedback.csv ✅")

# ------------------------------------------------------------------- Dashboard
with tab3:
    st.subheader("Feedback Dashboard")
    fb = lu.load_feedback()
    if fb.empty:
        st.info("No feedback yet. Classify a tweet and rate it.")
    else:
        fb["positive"] = fb["rating"] >= 4
        a, b, c = st.columns(3)
        a.metric("Ratings", len(fb))
        b.metric("Average rating", round(fb["rating"].mean(), 2))
        c.metric("Raters", fb["rater"].nunique())
        by_tech = (fb.groupby("technique")
                     .agg(n=("rating", "size"), avg_rating=("rating", "mean"),
                          positive_rate=("positive", "mean")).round(2))
        st.markdown("**Positive rate by technique** (rating >= 4)")
        st.bar_chart(by_tech["positive_rate"])
        st.dataframe(by_tech)
        st.markdown("**Lowest-rated prompts** (revise these - Task 7 feedback loop)")
        st.dataframe(fb.sort_values("rating").head(5)[["technique", "tweet", "prediction",
                                                      "rating", "comment"]])
        st.download_button("⬇️ Download feedback.csv", fb.drop(columns="positive").to_csv(index=False),
                           file_name="feedback.csv", mime="text/csv")

# ----------------------------------------------------------------------- About
with tab4:
    st.subheader("About")
    st.markdown(f"""
**Prompt Lab** compares prompting techniques (zero-shot, one-shot, few-shot, role+JSON,
chain-of-thought) and sampling parameters on airline tweets, using Gemini (`{lu.get_model_id()}`).

**Feedback loop:** classify -> rate -> dashboard shows weak techniques -> revise the prompt -> re-test.

*Built for Red & White Skill Education, Generative AI PR 1.*
AI-use declaration: see README.md. Your API key stays in `.env` and is never shown.
""")
    st.caption(f"Calls this session: {st.session_state.n_calls}")
