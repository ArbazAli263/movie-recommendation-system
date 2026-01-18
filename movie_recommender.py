import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Step 1: Load dataset
df = pd.read_csv("movies.csv")
print("Dataset:")
print(df)

# Step 2: Convert genre text into numbers
vectorizer = CountVectorizer()
genre_matrix = vectorizer.fit_transform(df["genre"])

# Step 3: Calculate similarity between movies
similarity = cosine_similarity(genre_matrix)

# Step 4: Function to recommend movies
def recommend(movie_name):
    if movie_name not in df["title"].values:
        print("Movie not found in database")
        return

    movie_index = df[df["title"] == movie_name].index[0]

    similarity_scores = list(enumerate(similarity[movie_index]))
    similarity_scores = sorted(similarity_scores, key=lambda x: x[1], reverse=True)

    print(f"\nMovies similar to {movie_name}:")
    for i in similarity_scores[1:6]:
        print(df.iloc[i[0]]["title"])

# Step 5: Test recommendation
recommend("Avengers")
