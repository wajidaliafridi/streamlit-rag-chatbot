import streamlit as st
from backend import rag
import tempfile

st.set_page_config(page_title="Simple RAG APP", layout="centered")
st.title("Chat with your Document")


if "messages" not in st.session_state:
    st.session_state.messages = []

if "vector_db" not in st.session_state:
    st.session_state.vector_db = None


uploaded_file = st.file_uploader("Uploaded you PDF", type=["pdf"])

chat_disabled = st.session_state.vector_db is None

if uploaded_file:
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tempfile:
        tempfile.write(uploaded_file.read())
        temp_pdf_file = tempfile.name


    with st.spinner("Processing Document..."):
            docs = rag.load_pdf_file(temp_pdf_file)
            docs = rag.split_pdf_file(docs)
            st.session_state.vector_db = rag.vector_store(docs)

    st.success("Document Processed Successfully!")


for msg in st.session_state.messages:
    with st.chat_message(msg['role']):
        st.markdown(msg["content"])


if prompt := st.chat_input("Ask a question about the document", disabled=st.session_state.vector_db is None):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    if st.session_state.vector_db is None:
        response = "Please upload a document first."
    else:
        response = rag.chat_with_docs(prompt, st.session_state.vector_db) 
    
    st.session_state.messages.append({"role": "assistant", "content": response})
    with st.chat_message("assistant"):
        st.markdown(response)

