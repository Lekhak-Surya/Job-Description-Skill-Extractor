import pandas, numpy, sklearn, sentence_transformers
import streamlit as st
import pandas as pd
import re
import time

# Define core functions
def preprocess_text(text):
    if pd.isna(text): return ""
    text = text.lower()
    text = re.sub(r'[^\w\s]', '', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

def extract_skills(text, skill_list):
    processed_text = preprocess_text(text)
    return [skill for skill in skill_list if re.search(r'\b' + re.escape(skill.lower()) + r'\b', processed_text)]

def compute_similarity(job_skills, resume_skills):
    if not job_skills or not resume_skills:
        return 0.0
    intersection = len(set(job_skills) & set(resume_skills))
    union = len(set(job_skills) | set(resume_skills))
    return intersection / union if union > 0 else 0.0

# Skill list (core skills for efficiency)
skill_list = ["Python", "SQL", "machine learning", "Java", "communication", "data analysis",
              "data visualization", "Tableau", "R", "data science"]

# Load and preprocess dataset with caching
@st.cache_data  # Cache to avoid reloading on each run
def load_data():
    start_time = time.time()
    df = pd.read_csv("job_dataset.csv")
    if len(df) > 1000:  # Sample for performance
        df = df.sample(n=1000, random_state=42)
    df['processed_summary'] = df['job_summary'].apply(preprocess_text)
    df['extracted_skills'] = df['processed_summary'].apply(lambda x: extract_skills(x, skill_list))
    st.write(f"Dataset processed in {time.time() - start_time:.2f} seconds with {len(df)} jobs.")
    return df

df = load_data()

# Streamlit web interface
st.title("Job Skill Extractor")
st.write("Enter your resume to find matching jobs based on extracted skills.")

resume_input = st.text_area("Paste your resume here:", "Experienced Data Scientist proficient in Python, SQL, machine learning, and Tableau.")
if st.button("Find Matches"):
    your_resume_skills = extract_skills(resume_input, skill_list)
    st.write(f"**Your Resume Skills:** {your_resume_skills}")
    
    start_time = time.time()
    df['similarity_score'] = df['extracted_skills'].apply(lambda job_skills: compute_similarity(job_skills, your_resume_skills))
    ranked_df = df[df['similarity_score'] > 0].sort_values(by='similarity_score', ascending=False).head(10)
    
    st.write(f"**Top 10 Matching Jobs (computed in {time.time() - start_time:.2f} seconds):**")
    if not ranked_df.empty:
        for idx, row in ranked_df.iterrows():
            st.write(f"**Rank {idx + 1}:** Job Title: {row['job_title']}, Similarity: {row['similarity_score']:.3f}")
    else:
        st.write("No matching jobs found.")