import streamlit as st
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Set page config with title and icon
st.set_page_config(page_title="Music Recommender", page_icon=":musical_note:", layout="wide")

# Show centered, smaller banner image at the top
st.markdown(
    '''
    <div style="text-align:center;">
        <img src="https://images.unsplash.com/photo-1511671782779-c97d3d27a1d4?auto=format&fit=crop&w=1350&q=80" width="700" style="border-radius:15px">
    </div>
    ''',
    unsafe_allow_html=True
)

# Additional CSS for UI styling
st.markdown('''
<style>
h1 {
    font-family: 'Trebuchet MS', sans-serif;
    font-weight: bold;
    text-shadow: 2px 2px 4px #000000;
}
.stButton>button {
    background-color: #1DB954;
    color: white;
    font-weight: bold;
    border-radius: 12px;
    padding: 12px 24px;
    transition: background-color 0.3s ease;
    margin-top: 10px;
}
.stButton>button:hover {
    background-color: #1ed760;
    color: #000000;
}
.stSelectbox>div>div>select {
    background-color: #121212;
    color: white;
    padding: 5px;
    border-radius: 5px;
}
</style>
''', unsafe_allow_html=True)

# Load and preprocess dataset
@st.cache_data
def load_data():
    df = pd.read_csv("Top 100 most Streamed - Sheet1.csv")
    column_map = {
        'title': 'track_name',
        'artist': 'artist',
        'top genre': 'genre',
        'year': 'release_year'
    }
    df = df.rename(columns=column_map)
    if 'genre' in df.columns:
        df['album'] = df.get('album', df['genre']).fillna('')
    else:
        df['album'] = df.get('album', '').fillna('')

    release_series = df['release_date'] if 'release_date' in df.columns else pd.Series([''] * len(df))
    release_series = release_series.astype(str)
    release_year_series = df['release_year'].astype(str) if 'release_year' in df.columns else pd.Series([''] * len(df))
    df['release_date'] = release_series.where(release_series.str.strip().ne(''), release_year_series)

    textual_features = ['track_name', 'artist', 'album', 'genre', 'release_date']
    required_cols = textual_features + ['popularity']
    for col in required_cols:
        if col not in df.columns:
            df[col] = ''
    df['content'] = df[textual_features].fillna('').astype(str).agg(' '.join, axis=1)
    return df

df = load_data()

# Create TF-IDF matrix and cosine similarity
tfidf = TfidfVectorizer(stop_words='english')
tfidf_matrix = tfidf.fit_transform(df['content'])
cosine_sim = cosine_similarity(tfidf_matrix, tfidf_matrix)

# Recommendation function
def recommend(song_title, top_n=5):
    if song_title not in df['track_name'].values:
        return pd.DataFrame()
    idx = df[df['track_name'] == song_title].index[0]
    sim_scores = list(enumerate(cosine_sim[idx]))
    sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)
    sim_scores = sim_scores[1:top_n+1]  # Exclude the selected song itself
    song_indices = [i[0] for i in sim_scores]
    display_columns = [col for col in ['track_name', 'artist', 'album', 'popularity'] if col in df.columns]
    recommended = df.iloc[song_indices][display_columns]
    return recommended.reset_index(drop=True)

# Streamlit UI
st.title("🎵 Instant Music Recommendation System 🎵")
st.markdown("### Pick a song from the list below to get instant recommendations!")

song_options = sorted(df['track_name'].dropna().unique().tolist())
selected_song = st.selectbox(
    "Select a seed track",
    song_options,
    label_visibility="visible"
)

if st.button("Show Recommendations"):
    recommendations = recommend(selected_song)
    if recommendations.empty:
        st.warning("Song not found in the dataset.")
    else:
        st.write(f"Top 5 songs similar to **{selected_song}**:")
        st.dataframe(recommendations, width='stretch')