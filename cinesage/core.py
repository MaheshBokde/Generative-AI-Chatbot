from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI

load_dotenv()

# Initialize Gemini model
model = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash-lite"
)

# Create Prompt Template
prompt = PromptTemplate(
    template="""
You are an expert Information Extraction Assistant.

Extract useful information from the given text.

Instructions:
1. Extract only information available in the text.
2. Do not make up any information.
3. If information is missing, write "Not Available".
4. Return the output in structured JSON format.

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

# Get input from user
user_text = input("Enter text for information extraction: ")

# Format prompt
formatted_prompt = prompt.format(text=user_text)

# Invoke Gemini
response = model.invoke(formatted_prompt)

# Extract only text
answer = "".join(
    block["text"]
    for block in response.content
    if isinstance(block, dict) and block.get("type") == "text"
)

print("\n========== Extracted Information ==========")
print(answer)