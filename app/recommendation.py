import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


job_df = pd.read_csv("dataset/jobs.csv")


vectorizer = TfidfVectorizer()

job_vectors = vectorizer.fit_transform(job_df['Skills'])

def recommend_job(resume_text):

    resume_vector = vectorizer.transform([resume_text])

    similarity = cosine_similarity(resume_vector, job_vectors)

    best_match = similarity.argmax()

    job_role = job_df.iloc[best_match]['Job Role']

    skills = job_df.iloc[best_match]['Skills']

    match_percentage = similarity[0][best_match] * 100

    return {
        'job_role': job_role,
        'skills': skills,
        'match_percentage': round(match_percentage, 2)
    }