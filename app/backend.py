from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from chat import chat


class RAG:
    def __init__(self):
        self.text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=0)
        self.huggingface_embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

    def load_pdf_file(self, pdf_path: str):
        loader = PyPDFLoader(pdf_path)
        return loader.load()
    

    def split_pdf_file(self, documents):
        return self.text_splitter.split_documents(documents)
    

    def vector_store(self, split_docs):
        return FAISS.from_documents(split_docs, self.huggingface_embeddings)
    

    def chat_with_docs(self, question: str, vector_db):
        retriever = vector_db.similarity_search(question, k=3)
        context = "\n".join([doc.page_content for doc in retriever])
        prompt_str = chat.messages.format(context=context, question=question)
        response = chat.get_response(prompt_str)
        return response
    

rag = RAG()