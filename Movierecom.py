"""
Movie Recommendation System
Uses collaborative filtering and content-based filtering
Install dependencies: pip install pandas numpy scikit-learn
"""

import pandas as pd
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.feature_extraction.text import TfidfVectorizer

# ─────────────────────────────────────────
# SAMPLE DATASET (no download needed)
# ─────────────────────────────────────────

movies_data = {
    'movie_id': [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
    'title': [
        'The Dark Knight', 'Inception', 'Interstellar', 'The Matrix',
        'Avengers: Endgame', 'Forrest Gump', 'The Godfather',
        'Pulp Fiction', 'The Shawshank Redemption', 'Goodfellas'
    ],
    'genres': [
        'Action Crime Drama', 'Action Sci-Fi Thriller', 'Sci-Fi Drama Adventure',
        'Action Sci-Fi', 'Action Adventure Sci-Fi', 'Drama Romance',
        'Crime Drama', 'Crime Drama Thriller', 'Drama', 'Crime Drama'
    ],
    'rating': [9.0, 8.8, 8.6, 8.7, 8.4, 8.8, 9.2, 8.9, 9.3, 8.7]
}

ratings_data = {
    'user_id': [1,1,1,1,2,2,2,2,3,3,3,3,4,4,4,4,5,5,5,5],
    'movie_id': [1,2,3,5,1,3,4,6,2,5,7,8,1,6,9,10,2,4,7,9],
    'rating':   [5,4,5,3,4,5,4,2,5,4,5,4,3,5,5,4,4,5,5,5]
}

movies_df = pd.DataFrame(movies_data)
ratings_df = pd.DataFrame(ratings_data)


# ─────────────────────────────────────────
# 1. CONTENT-BASED FILTERING
# ─────────────────────────────────────────

def content_based_recommendations(movie_title, top_n=5):
    """Recommend movies similar to the given movie based on genre."""
    tfidf = TfidfVectorizer(stop_words='english')
    tfidf_matrix = tfidf.fit_transform(movies_df['genres'])
    cosine_sim = cosine_similarity(tfidf_matrix, tfidf_matrix)

    # Find movie index
    indices = pd.Series(movies_df.index, index=movies_df['title']).drop_duplicates()

    if movie_title not in indices:
        print(f"Movie '{movie_title}' not found in database.")
        return []

    idx = indices[movie_title]
    sim_scores = list(enumerate(cosine_sim[idx]))
    sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)
    sim_scores = [s for s in sim_scores if s[0] != idx][:top_n]

    movie_indices = [s[0] for s in sim_scores]
    recommended = movies_df.iloc[movie_indices][['title', 'genres', 'rating']].copy()
    recommended['similarity_score'] = [round(s[1], 2) for s in sim_scores]
    return recommended


# ─────────────────────────────────────────
# 2. COLLABORATIVE FILTERING
# ─────────────────────────────────────────

def collaborative_recommendations(user_id, top_n=5):
    """Recommend movies based on what similar users liked."""
    # Build user-movie matrix
    user_movie_matrix = ratings_df.pivot_table(
        index='user_id', columns='movie_id', values='rating'
    ).fillna(0)

    if user_id not in user_movie_matrix.index:
        print(f"User {user_id} not found.")
        return []

    # Compute user similarity
    user_similarity = cosine_similarity(user_movie_matrix)
    user_sim_df = pd.DataFrame(
        user_similarity,
        index=user_movie_matrix.index,
        columns=user_movie_matrix.index
    )

    # Get similar users
    similar_users = user_sim_df[user_id].drop(user_id).sort_values(ascending=False)

    # Movies already rated by the user
    rated_movies = ratings_df[ratings_df['user_id'] == user_id]['movie_id'].tolist()

    # Weighted ratings from similar users
    weighted_scores = {}
    for other_user, similarity in similar_users.items():
        other_ratings = ratings_df[
            (ratings_df['user_id'] == other_user) &
            (~ratings_df['movie_id'].isin(rated_movies))
        ]
        for _, row in other_ratings.iterrows():
            mid = row['movie_id']
            weighted_scores[mid] = weighted_scores.get(mid, 0) + row['rating'] * similarity

    if not weighted_scores:
        print("Not enough data for collaborative recommendations.")
        return []

    recommended_ids = sorted(weighted_scores, key=weighted_scores.get, reverse=True)[:top_n]
    recommended = movies_df[movies_df['movie_id'].isin(recommended_ids)][['title', 'genres', 'rating']]
    return recommended


# ─────────────────────────────────────────
# 3. HYBRID RECOMMENDATION
# ─────────────────────────────────────────

def hybrid_recommendations(user_id, movie_title, top_n=5):
    """Combine both approaches."""
    print(f"\n{'='*50}")
    print(f"Hybrid Recommendations for User {user_id} based on '{movie_title}'")
    print('='*50)

    content = content_based_recommendations(movie_title, top_n)
    collab  = collaborative_recommendations(user_id, top_n)

    if isinstance(content, pd.DataFrame) and not content.empty:
        print("\n📽️  Content-Based Recommendations (similar genre):")
        print(content.to_string(index=False))

    if isinstance(collab, pd.DataFrame) and not collab.empty:
        print("\n👥  Collaborative Recommendations (users like you watched):")
        print(collab.to_string(index=False))


# ─────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────

if __name__ == "__main__":
    print("🎬 Movie Recommendation System")
    print("="*50)

    # Content-based
    print("\n1️⃣  Content-Based Filtering")
    result = content_based_recommendations('Inception', top_n=4)
    if isinstance(result, pd.DataFrame):
        print(result.to_string(index=False))

    # Collaborative
    print("\n2️⃣  Collaborative Filtering")
    result2 = collaborative_recommendations(user_id=1, top_n=4)
    if isinstance(result2, pd.DataFrame):
        print(result2.to_string(index=False))

    # Hybrid
    hybrid_recommendations(user_id=2, movie_title='The Dark Knight', top_n=4)
