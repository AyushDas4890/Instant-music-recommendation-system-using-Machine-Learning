# Instant Music Recommendation System

Music recommendations powered by TF-IDF similarity on the Spotify Top 100 streaming dataset. The app is built with Streamlit for instant, interactive suggestions directly in the browser.

## Features
- Search across the 100 most-streamed tracks and pick a seed song.
- Get five similar recommendations using TF-IDF + cosine similarity.
- Rich UI: banner image, themed buttons, responsive table layout.
- Lightweight—no database required, just the included CSV.

## Dataset
The app expects `Top 100 most Streamed - Sheet1.csv` in the project root. Columns such as `title`, `artist`, `top genre`, `year`, and `popularity` are automatically normalized inside `main.py`. If you swap in a different sheet, keep the same column names or adjust the `column_map` in `load_data()`.

## Getting Started
1. **Install dependencies (Python 3.11+)**
   ```bash
   pip install streamlit pandas scikit-learn
   ```
2. **Run the app**
   ```bash
   streamlit run main.py
   ```
3. Open the URL Streamlit prints (defaults to `http://localhost:8501`). Select a track to view recommendations.

## Deployment Notes
- Streamlit caching (`@st.cache_data`) keeps the TF-IDF matrix warm between interactions.
- To extend recommendations, adjust `top_n` in `recommend()` or enrich the `content` field with more metadata from the CSV.

## Repository Structure
```
├── main.py                        # Streamlit application
├── Top 100 most Streamed - Sheet1.csv  # Dataset (not tracked in git by default)
└── README.md
```

## Contributing
Fork the repo, create a feature branch, and open a pull request. Issues and feature ideas are welcome!*** End Patch

