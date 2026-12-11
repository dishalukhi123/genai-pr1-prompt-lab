# Generative AI - PR 1: Prompt Lab
Red & White Skill Education | Name: _your name_ | Date: _date_

A Gemini-powered Streamlit app (Prompt Lab) with a feedback loop, plus experiments comparing prompting
techniques, sampling parameters and AI tools.

**Video demo:** _paste Drive / YouTube (unlisted) link here_ (file: `GenAI_PR1_YourName_GRID.mp4`)

## Setup
```bash
python -m venv venv
venv\Scripts\activate          # Windows   (Mac/Linux: source venv/bin/activate)
pip install -r requirements.txt
copy .env.example .env         # Mac/Linux: cp .env.example .env  -> then add your key
```
Get a free key at https://aistudio.google.com/apikey and put it **only** in `.env` (it is in `.gitignore`).
Download Kaggle "Twitter US Airline Sentiment" -> `data/Tweets.csv`.

Run: `jupyter notebook GenAI_PR1.ipynb` and `streamlit run app.py`

## Model
- `MODEL_ID` = `____` (checked on ____ 2026). Model names change; this is the one I used.

## Results
### Prompting techniques (30 held-out tweets, 10 per class)
_Paste table from `results/prompting_summary.csv`._ Caveat: one tweet = 3.3 points, so small differences are noise.

### Parameter experiments
_Paste summary of `results/param_sweeps.csv` + settings table + any rejected-parameter error._

### Tool summary
_Assistant comparison scores (3+ assistants, 4 prompts) and 4 mini-lab outcomes._

### Custom GPT Blueprint & Gem/skill outcome
_Blueprint tested as AI Studio system instruction: result. Gem/skill: 5 tests, how many passed._

### Feedback loop
_Lowest-rated prompt, revision, before vs after._

## Screenshots
`screenshots/` - AI Studio (annotated), 6 app screenshots (all tabs, dashboard with ratings, ...).

## AI-use declaration
I used AI tools (Claude/Gemini) for: ____ (e.g. starter code scaffolding, debugging). All explanations in the
notebook and video are in my own words. No personal data was sent to the Gemini free tier.

## Files
`GenAI_PR1.ipynb` `app.py` `llm_utils.py` `robustness_tests.py` `requirements.txt` `.env.example`
`results/*.csv` `feedback.csv` `screenshots/`
