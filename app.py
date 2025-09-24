import streamlit as st
import os
from huggingface_hub import InferenceClient

# Access token
HF_TOKEN = os.getenv("HF_TOKEN")

# Set up the Inference Client
client = InferenceClient(api_key=HF_TOKEN)

# Streamlit UI
st.title("🧠 Question Answering with Hugging Face")
st.markdown(
    "Ask a question based on the context you provide using "
    "[deepset/roberta-base-squad2](https://huggingface.co/deepset/roberta-base-squad2)."
)

# Input context
context = st.text_area(
    "📄 Enter the context:",
    height=200,
    value="My name is Clara and I live in Berkeley.",
)

# Input question
question = st.text_input(
    "❓ Enter your question:",
    value="What is my name?"
)

# Button to trigger inference
if st.button("Get Answer"):
    if not context.strip() or not question.strip():
        st.warning("⚠️ Please enter both a context and a question.")
    else:
        with st.spinner("Thinking... 🤔"):
            try:
                # Run Hugging Face inference
                result = client.question_answering(
                    question=question,
                    context=context,
                    model="deepset/roberta-base-squad2",
                )

                # Extract only the answer text
                st.success("✅ Answer:")
                st.markdown(f"**{result['answer']}**")

                # (Optional) Show confidence score
                st.caption(f"Confidence: {result['score']:.2f}")

            except Exception as e:
                st.error(f"❌ An error occurred: {str(e)}")
