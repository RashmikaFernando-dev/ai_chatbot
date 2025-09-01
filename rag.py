from llama_index.llms.groq import Groq
import streamlit as st
import os
from dotenv import load_dotenv
from llama_index.core import SimpleDirectoryReader, VectorStoreIndex, StorageContext, load_index_from_storage
from llama_index.core.node_parser import SentenceSplitter
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.core import Settings
import tempfile

# Load environment variables
load_dotenv()

# Page configuration
st.set_page_config(
    page_title="📚 RAG Document Chat",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        background: linear-gradient(90deg, #FF6B6B 0%, #4ECDC4 100%);
        padding: 2rem;
        border-radius: 10px;
        margin-bottom: 2rem;
        text-align: center;
        color: white;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
    }
    
    .upload-section {
        background: #f8f9fa;
        padding: 1.5rem;
        border-radius: 10px;
        border: 2px dashed #ddd;
        margin: 1rem 0;
    }
</style>
""", unsafe_allow_html=True)

def initialize_rag_system():
    """Initialize the RAG system with settings"""
    api_key = os.getenv("GROQ_API_KEY", "your-groq-api-key-here")
    
    if api_key == "your-groq-api-key-here":
        st.error("⚠️ Please set your GROQ_API_KEY environment variable!")
        return None
    
    # Configure settings
    Settings.llm = Groq(model="llama3-8b-8192", api_key=api_key, temperature=0.7)
    Settings.embed_model = HuggingFaceEmbedding("BAAI/bge-small-en-v1.5")
    Settings.num_output = 512
    Settings.node_parser = SentenceSplitter(chunk_size=512, chunk_overlap=20)
    
    return True

def load_documents_and_create_index(use_uploaded=False, uploaded_files=None):
    """Load documents and create/load index"""
    try:
        if use_uploaded and uploaded_files:
            # Process uploaded files
            documents = []
            for uploaded_file in uploaded_files:
                # Save uploaded file temporarily
                with tempfile.NamedTemporaryFile(delete=False, suffix=f".{uploaded_file.name.split('.')[-1]}") as tmp_file:
                    tmp_file.write(uploaded_file.getvalue())
                    tmp_file_path = tmp_file.name
                
                # Load document
                reader = SimpleDirectoryReader(input_files=[tmp_file_path])
                docs = reader.load_data()
                documents.extend(docs)
                
                # Clean up
                os.unlink(tmp_file_path)
            
            # Create index from uploaded documents
            index = VectorStoreIndex.from_documents(documents)
            return index, len(documents)
            
        else:
            # Check if storage exists
            if os.path.exists("./storage"):
                try:
                    # Load existing index
                    storage_context = StorageContext.from_defaults(persist_dir="./storage")
                    index = load_index_from_storage(storage_context)
                    return index, "existing"
                except:
                    pass
            
            # Load documents from data directory
            if os.path.exists("./data") and os.listdir("./data"):
                documents = SimpleDirectoryReader("./data/").load_data()
                index = VectorStoreIndex.from_documents(documents)
                index.storage_context.persist(persist_dir="./storage")
                return index, len(documents)
            else:
                return None, 0
                
    except Exception as e:
        st.error(f"Error loading documents: {str(e)}")
        return None, 0

def chat_with_documents(index, prompt):
    """Query the document index"""
    try:
        query_engine = index.as_query_engine()
        response = query_engine.query(prompt)
        return str(response)
    except Exception as e:
        return f"Error querying documents: {str(e)}"

# Main app
def main():
    # Header
    st.markdown("""
    <div class="main-header">
        <h1>📚 RAG Document Chat</h1>
        <p>Chat with your documents using AI • Powered by Groq & LlamaIndex</p>
    </div>
    """, unsafe_allow_html=True)

    # Initialize RAG system
    if not initialize_rag_system():
        st.stop()

    # Sidebar
    with st.sidebar:
        st.header("📋 Document Management")
        
        doc_source = st.radio(
            "Choose document source:",
            ["📁 Use files in /data folder", "📤 Upload new files"],
            key="doc_source"
        )
        
        if doc_source == "📤 Upload new files":
            st.markdown('<div class="upload-section">', unsafe_allow_html=True)
            uploaded_files = st.file_uploader(
                "Upload your documents",
                type=['txt', 'pdf', 'docx', 'md'],
                accept_multiple_files=True,
                help="Supported formats: TXT, PDF, DOCX, MD"
            )
            st.markdown('</div>', unsafe_allow_html=True)
            
            if uploaded_files:
                st.success(f"📄 {len(uploaded_files)} files uploaded!")
                for file in uploaded_files:
                    st.write(f"• {file.name}")
        
        st.divider()
        
        # Document stats
        st.subheader("📊 Document Info")
        
        if doc_source == "📁 Use files in /data folder":
            data_dir = "./data"
            if os.path.exists(data_dir):
                files = [f for f in os.listdir(data_dir) if f.endswith(('.txt', '.pdf', '.docx', '.md'))]
                st.metric("Files in /data", len(files))
                if files:
                    for file in files:
                        st.write(f"• {file}")
            else:
                st.warning("📁 /data folder not found")

    # Main chat interface
    col1, col2, col3 = st.columns([1, 6, 1])
    
    with col2:
        # Load documents and create index
        if doc_source == "📤 Upload new files":
            if 'uploaded_files' in locals() and uploaded_files:
                with st.spinner("🔄 Processing uploaded documents..."):
                    index, doc_count = load_documents_and_create_index(use_uploaded=True, uploaded_files=uploaded_files)
                
                if index:
                    st.success(f"✅ Successfully processed {doc_count} documents!")
                else:
                    st.error("❌ Failed to process documents")
                    st.stop()
            else:
                st.info("👆 Please upload some documents to get started!")
                st.stop()
        else:
            with st.spinner("📚 Loading documents from /data folder..."):
                index, doc_count = load_documents_and_create_index(use_uploaded=False)
            
            if index:
                if doc_count == "existing":
                    st.success("✅ Using existing document index!")
                else:
                    st.success(f"✅ Loaded {doc_count} documents from /data folder!")
            else:
                st.warning("📁 No documents found in /data folder. Please add some documents or upload files.")
                st.info("💡 Add .txt, .pdf, .docx, or .md files to the /data folder")
                st.stop()

        # Initialize chat history
        if "rag_messages" not in st.session_state:
            st.session_state.rag_messages = []

        # Display chat history
        for message in st.session_state.rag_messages:
            with st.chat_message(message["role"]):
                st.markdown(message["content"])

        # Chat input
        if prompt := st.chat_input("💬 Ask anything about your documents..."):
            # Display user message
            with st.chat_message("user"):
                st.markdown(prompt)
            
            # Add user message to history
            st.session_state.rag_messages.append({"role": "user", "content": prompt})
            
            # Generate and display response
            with st.chat_message("assistant"):
                with st.spinner("🔍 Searching through documents..."):
                    response = chat_with_documents(index, prompt)
                    st.markdown(response)
            
            # Add response to history
            st.session_state.rag_messages.append({"role": "assistant", "content": response})

    # Footer
    st.markdown("---")
    col1, col2, col3 = st.columns([1, 2, 1])
    with col2:
        st.markdown("""
        <div style="text-align: center; color: #666;">
            <p>🚀 Built with Streamlit • 🧠 Powered by Groq • 📚 Enhanced with RAG</p>
        </div>
        """, unsafe_allow_html=True)

if __name__ == "__main__":
    main()