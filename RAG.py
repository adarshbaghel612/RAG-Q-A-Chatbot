import streamlit as st
from PyPDF2 import PdfReader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.chains import RetrievalQA
from langchain.prompts import PromptTemplate
from dotenv import load_dotenv
from langchain.docstore.document import Document
import wikipedia
import os

# Load environment variables
load_dotenv()
os.environ["USER_AGENT"] = "my-web-scraper/1.0"
os.environ["GOOGLE_API_KEY"] = "YOUR_GOOGLE_API_KEY"

# Streamlit setup
st.set_page_config(page_title="RAG PDF & Wikipedia QA", layout="wide")
st.title("🔎 RAG App – PDF + Wikipedia + Chat History")

# Sidebar inputs
st.sidebar.header("📥 Upload Content")
topics = st.sidebar.text_input("Wikipedia Topics (comma-separated)", "Large language model")
pdf_files = st.sidebar.file_uploader("Upload PDF files", accept_multiple_files=True)
load_button = st.sidebar.button("📦 Load Documents")

# Session state for chat history
if "history" not in st.session_state:
    st.session_state.history = []

if load_button:
    documents = []

    with st.spinner("🔎 Loading Wikipedia content..."):
        topic_list = [t.strip() for t in topics.split(",") if t.strip()]
        for topic in topic_list:
            try:
                page = wikipedia.page(topic)
                documents.append(Document(page.content, metadata={"source": page.title}))
            except wikipedia.exceptions.DisambiguationError as e:
                st.warning(f"Disambiguation error for '{topic}': {e.options[:3]}")
            except wikipedia.exceptions.PageError:
                st.warning(f"Page not found: {topic}")

    with st.spinner("📄 Reading PDFs..."):
        for pdf in pdf_files:
            reader = PdfReader(pdf)
            text = ""
            for page in reader.pages:
                text += page.extract_text() or ""
            documents.append(Document(page_content=text, metadata={"source": pdf.name}))

    if not documents:
        st.error("❌ No valid documents loaded!")
        st.stop()

    with st.spinner("🔧 Splitting & Embedding..."):
        splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
        chunks = []
        for doc in documents:
            splits = splitter.split_documents([doc])
            chunks.extend(splits)

        embeddings = GoogleGenerativeAIEmbeddings(model="models/embedding-001")
        vectorstore = Chroma.from_documents(chunks, embedding=embeddings)

        template = """Answer the following question using only the provided context. Be detailed and concise.

Context:
{context}

Question: {question}
Answer:"""
        prompt = PromptTemplate.from_template(template)

        retriever = vectorstore.as_retriever()
        st.session_state.qa_chain = RetrievalQA.from_chain_type(
            llm=ChatGoogleGenerativeAI(
                model="gemini-1.5-pro", google_api_key=os.environ["GOOGLE_API_KEY"]
            ),
            retriever=retriever,
            chain_type_kwargs={"prompt": prompt},
            return_source_documents=True,
        )

        st.success("✅ Documents Loaded and Indexed!")

# Main QA section
if "qa_chain" in st.session_state:
    query = st.text_input("💬 Ask a question based on your documents")

    if query:
        with st.spinner("🤖 Generating answer..."):
            result = st.session_state.qa_chain({"query": query})
            answer = result["result"]

            st.session_state.history.append({"query": query, "answer": answer})

            st.markdown("### ✅ Answer")
            st.write(answer)

# Chat History
if st.session_state.history:
    st.markdown("## 🕘 Chat History")
    for i, entry in enumerate(reversed(st.session_state.history), 1):
        with st.expander(f"{i}. ❓ {entry['query']}"):
            st.write(f"🟢 {entry['answer']}")

    if st.button("🗑️ Clear Chat History"):
        st.session_state.history = []
        st.rerun()
