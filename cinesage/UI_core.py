import streamlit as st
import json

from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI

load_dotenv()

# Initialize Gemini Model
model = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash-lite"
)

# Streamlit Page Configuration
st.set_page_config(
    page_title="Information Extraction",
    page_icon="📄",
    layout="wide"
)

# Application Title
st.title("📄 Information Extraction App")
st.write("Extract useful information from unstructured text using Gemini AI.")

# Create Prompt Template
prompt = PromptTemplate(
    template="""
You are an expert Information Extraction Assistant.

Extract useful information from the given text.

Instructions:
1. Extract only information available in the text.
2. Do not make up any information.
3. If information is missing, write "Not Available".
4. Return valid JSON only.

Extract the following:
- Company Name
- Location
- Founders
- Establishment Year
- Total Employees
- Job Position
- Required Skills
- Qualification
- Salary
- Experience
- Work Mode
- Selection Process
- Application Deadline

Text:
{text}
""",
    input_variables=["text"]
)

# User Input
st.subheader("Enter Your Text")

user_text = st.text_area(
    "Paste your text here:",
    height=250,
    placeholder="Enter company details, job descriptions, or any other text..."
)

# Extract Button
if st.button("🔍 Extract Information", use_container_width=True):

    if user_text.strip():

        with st.spinner("Gemini is extracting information..."):

            try:
                # Format Prompt
                formatted_prompt = prompt.format(
                    text=user_text
                )

                # Invoke Gemini
                response = model.invoke(formatted_prompt)

                # Extract Response Text
                if isinstance(response.content, str):
                    answer = response.content
                else:
                    answer = "".join(
                        block["text"]
                        for block in response.content
                        if isinstance(block, dict)
                        and block.get("type") == "text"
                    )

                # Display Result
                st.success("Information extracted successfully!")

                st.subheader("📊 Extracted Information")

                try:
                    data = json.loads(answer)
                    st.json(data)

                except json.JSONDecodeError:
                    st.text_area(
                        "Extracted Output",
                        value=answer,
                        height=350
                    )

            except Exception as e:
                st.error(f"Error: {e}")

    else:
        st.warning("Please enter some text first.")

# Footer
st.divider()
st.caption("Powered by Gemini AI | Built with LangChain and Streamlit")