# MindCare AI — Streamlit Deployment Package

A self-contained Python/Streamlit mental wellness chatbot grounded in Pamela Smith (2014) MHGuidebook records and the IHME Global Burden of Disease prevalence dataset (1990–2019).

## Zero-API Mode (Works Out of the Box)
This app runs completely locally with **no API key required**:
- **RAG Retrieval**: TF-IDF + cosine similarity (`scikit-learn`) over all 22 curated MHGuidebook records with English, Hindi, and Hinglish synonym expansion.
- **Emotion Detection**: Multilingual detection for `sadness`, `anxiety`, `stress`, `anger`, `happiness`, `fear`, and `calm`.
- **Crisis Detection**: Immediate deterministic safety screening prioritizing **India's Tele-MANAS (14416 / 1-800-891-4416)** and **Emergency (112)**.
- **Prevalence Analytics**: Interactive Plotly charts directly from the bundled CSV dataset.

## Optional: Enable Gemini AI Replies
If you want richer conversational replies in addition to local RAG:
1. In **Streamlit Community Cloud → App Settings → Secrets**, add:
   ```toml
   GEMINI_API_KEY = "your_gemini_api_key_here"
   ```
2. MindCare automatically switches to Gemini (`gemini-helium`) grounded in the retrieved MHGuidebook excerpts. If the key is absent or unreachable, it seamlessly falls back to local MHGuidebook RAG mode.

## Deploy on Streamlit Community Cloud
1. Unzip this folder and push its contents to a GitHub repository.
2. Visit [share.streamlit.io](https://share.streamlit.io) and click **New app**.
3. Select your repository, set **Main file path** to `app.py`, and click **Deploy**.

## Run Locally
```bash
pip install -r requirements.txt
streamlit run app.py
```

*Disclaimer: MindCare AI provides supportive conversation and education only. It cannot diagnose mental disorders or prescribe/change medication. In India, call Tele-MANAS at **14416** (24×7, toll-free) or Emergency **112** for immediate help.*
