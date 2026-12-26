from dotenv import load_dotenv
load_dotenv()

import streamlit as st
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import AIMessage, SystemMessage, HumanMessage

model = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash-lite"
)

st.title("Welcome!")
st.caption("Type 0 to exit the application")

# Streamlit reruns the script on every input, so keep the history in session_state
if "message" not in st.session_state:
    st.session_state.message = [
        SystemMessage(content="You are generative AI Agents")
    ]
    st.session_state.exited = False

# Show the chat so far (the system message stays hidden)
for msg in st.session_state.message:
    if isinstance(msg, HumanMessage):
        with st.chat_message("user"):
            st.markdown(msg.content)
    elif isinstance(msg, AIMessage):
        with st.chat_message("assistant"):
            st.markdown(msg.content)

prompt = st.chat_input("You:", disabled=st.session_state.exited)

if prompt:
    st.session_state.message.append(HumanMessage(content=prompt))

    with st.chat_message("user"):
        st.markdown(prompt)

    if prompt == "0":
        st.session_state.message.append(AIMessage(content="Goodbye!"))
        st.session_state.exited = True
        st.rerun()

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            response = model.invoke(st.session_state.message)

        if isinstance(response.content, list):
            text = "\n\n".join(
                block["text"]
                for block in response.content
                if isinstance(block, dict) and block.get("type") == "text"
            )
        else:
            text = response.content

        st.markdown(text)

    st.session_state.message.append(AIMessage(content=text))