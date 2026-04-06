import os
from dotenv import load_dotenv
import streamlit as st
from huggingface_hub import InferenceClient

load_dotenv()

api_key = os.getenv("HUGGINGFACE_API_KEY")

if not api_key:
    st.error("Hugging Face API key not found. Please add it to your .env file.")
    st.stop()

client = InferenceClient(token=api_key)

st.set_page_config(page_title="GenAI Chatbot", page_icon="🤖")
st.title("🤖 GenAI Chatbot")
st.write("A simple chatbot built with Python and Streamlit.")

if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

user_input = st.chat_input("Type your message here...")

if user_input:
    st.session_state.messages.append({"role": "user", "content": user_input})

    with st.chat_message("user"):
        st.markdown(user_input)

    recent_messages = st.session_state.messages[-6:]

    try:
        with st.spinner("Thinking..."):
            response = client.chat_completion(
                model="meta-llama/Llama-3.1-8B-Instruct",
                messages=[
                    {
                        "role": "system",
                        "content": "You are a helpful AI assistant. Give clear and accurate answers."
                    },
                    *recent_messages
                ],
                max_tokens=500,
                temperature=0.7
            )

        bot_reply = response.choices[0].message.content

        st.session_state.messages.append(
            {"role": "assistant", "content": bot_reply}
        )

        with st.chat_message("assistant"):
            st.markdown(bot_reply)

    except Exception as e:
        st.error(f"Error: {e}")