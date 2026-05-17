import streamlit as st
import os

from pdf_parser import extract_text_from_pdf
from prediction import predict_category
from recommendation import recommend_job
from skill_extractor import extract_skills


st.set_page_config(
    page_title="AI Resume Screening System",
    layout="wide"
)


st.title("AI Resume Screening & Job Recommendation System")

st.write("Upload your resume PDF")


uploaded_file = st.file_uploader(
    "Choose Resume PDF",
    type=['pdf']
)

if uploaded_file is not None:

    os.makedirs("uploads", exist_ok=True)

    file_path = os.path.join("uploads", uploaded_file.name)


    with open(file_path, "wb") as f:
        f.write(uploaded_file.getbuffer())


    st.success("Resume Uploaded Successfully")


    resume_text = extract_text_from_pdf(file_path)


    st.subheader("Extracted Resume Text")

    st.text_area(
        "Resume Content",
        resume_text,
        height=250
    )

    category = predict_category(resume_text)

    st.subheader("Predicted Job Category")

    st.success(category)


    skills = extract_skills(resume_text)

    st.subheader("Detected Skills")

    st.write(skills)


    recommendation = recommend_job(resume_text)


    st.subheader("Recommended Job")

    st.info(recommendation['job_role'])


    st.subheader("Required Skills")

    st.write(recommendation['skills'])


    st.subheader("Match Percentage")

    st.progress(int(recommendation['match_percentage']))

    st.write(f"{recommendation['match_percentage']}% Match")