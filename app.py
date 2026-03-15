import streamlit as st
import pandas as pd  # <--- ADD THIS LINE
import os
import sys

# Ensure the src folder is in the path so we can import our custom module
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), 'src')))
from recommender import VibeRecommender

# --- Page Config ---
st.set_page_config(page_title="VibeBook | Semantic Recommender", page_icon="📚", layout="centered")

# --- Initialize Engine ---
# We use @st.cache_resource so the model and large vector file only load once per session
@st.cache_resource
def load_recommender():
    data_path = os.path.join('data', 'book_with_embeddings.pkl')
    return VibeRecommender(data_path)

try:
    recommender = load_recommender()
except Exception as e:
    st.error(f"Failed to load the recommendation engine. Did you run `embedder.py` first?\nError: {e}")
    st.stop()

# --- UI Layout ---
st.title("📚 VibeBook")
st.markdown("**Tell me your current vibe. I'll find the perfect book for you.**")
st.markdown("*A semantic recommendation engine powered by NLP.*")

# Input area
user_vibe = st.text_area(
    "How are you feeling?", 
    placeholder="e.g., I just went through a tough breakup and need a story about resilience and finding hope again..."
)

# Quick Chips
st.write("Or try a quick vibe:")
col1, col2, col3, col4 = st.columns(4)
if col1.button("Heartbroken"): user_vibe = "Heartbroken, crying, and needing emotional healing."
if col2.button("Lost in Life"): user_vibe = "Feeling lost in my career and 20s, looking for direction."
if col3.button("Cozy Escape"): user_vibe = "A cozy, warm mystery set in a small village with tea."
if col4.button("Mind-Bending"): user_vibe = "A crazy sci-fi thriller that will mess with my head."

# Submit Button
if st.button("Find My Books", type="primary"):
    if user_vibe:
        with st.spinner("Analyzing semantic vibe match..."):
            results = recommender.get_recommendations(user_vibe, top_k=5)
            
            if results:
                st.success("Found your perfect matches!")
                st.markdown("---")
                
                for book in results:
                    c1, c2 = st.columns([1, 3])
                    with c1:
                        # Fallback image if URL is missing or broken
                        cover_url = book['cover_url'] if pd.notna(book['cover_url']) else "https://via.placeholder.com/150x220.png?text=No+Cover"
                        st.image(cover_url, use_container_width=True)
                    with c2:
                        st.subheader(book['title'])
                        st.write(f"**Author:** {book['author']}")
                        
                        # Dynamic progress bar color based on match score
                        progress_color = "green" if book['match_score'] > 50 else "blue"
                        st.progress(book['match_score'] / 100, text=f"Vibe Match: {book['match_score']}%")
                        
                        st.write(book['description'][:300] + "...")
                        st.markdown("[Find on Goodreads](https://www.goodreads.com/search?q=" + book['title'].replace(" ", "+") + ")")
                    st.markdown("---")
    else:
        st.warning("Please type a vibe or click a quick chip!")