from dotenv import load_dotenv
load_dotenv()

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import AIMessage,SystemMessage,HumanMessage

model = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash-lite"
)
message=[
    SystemMessage(content="You are generative AI Agents")

]

print("________ Welcome! Type 0 to exit the application ________")

while True:
    prompt = input("You: ")
    message.append(HumanMessage(content="prompt"))

    if prompt == "0":
        print("Bot: Goodbye!")
        break

    response = model.invoke(message)

    if isinstance(response.content, list):
        for block in response.content:
            if block.get("type") == "text":
                print("Bot:", block["text"])
    else:
        print("Bot:", response.content)
        message.append(AIMessage(content=response.content))



