import os

import requests
import streamlit as st

st.set_page_config(page_title="Neuro3D-Agent", layout="wide")
st.title("🧠 Neuro3D-Agent: Medical Copilot")
st.caption(
    "Agentic Orchestration & 3D Segmentation Transformers for Volumetric Analysis"
)

# Setup layout columns
col1, col2 = st.columns([1, 2])

with col1:
    st.header("1. Upload 3D Volume")
    uploaded_file = st.file_uploader(
        "Upload NIfTI scan (.nii, .nii.gz)", type=["nii", "gz"]
    )

    if uploaded_file:
        st.success(f"Loaded: {uploaded_file.name}")
        # Save placeholder file locally for frontend session visibility
        with open(uploaded_file.name, "wb") as f:
            f.write(uploaded_file.getvalue())

with col2:
    st.header("2. AI Radiologist Agent Chat")

    # User Input Query
    user_query = st.text_area(
        "Ask the Agent something about the scan:",
        value="Segment this brain MRI, extract the tumor metrics, and compare it to a historical baseline of 25.0 cc.",
    )

    if st.button("Run Agent Diagnostics"):
        if not uploaded_file:
            st.error("Please upload a 3D scan first.")
        else:
            with st.spinner(
                "Agent routing queries and running 3D SwinUNETR pipeline..."
            ):
                # Send multipart form request to FastAPI backend
                files = {"file": (uploaded_file.name, open(uploaded_file.name, "rb"))}
                data = {"query": user_query}

                try:
                    res = requests.post(
                        "http://127.0.0.1:8000/analyze", data=data, files=files
                    )
                    output = res.json().get("response")
                    st.subheader("Agent Executive Summary")
                    st.write(output)
                except Exception as e:
                    st.error(f"Failed to connect to backend: {e}")
