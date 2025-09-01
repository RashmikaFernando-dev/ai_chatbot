from llama_index.llms.groq import Groq
import streamlit as st
import os
from dotenv import load_dotenv
from llama_index.core import SimpleDirectoryReader, VectorStoreIndex, StorageContext, load_index_from_storage
from llama_index.core.node_parser import SentenceSplitter
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.core import Settings
from llama_index.core.agent import ReActAgent
from llama_index.core.tools import FunctionTool, QueryEngineTool
import json
import requests
from datetime import datetime
import math

# Load environment variables
load_dotenv()

# Configuration
MODEL_NAME = "llama3-8b-8192"
TEMPERATURE = 0.7
EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"
CHUNK_SIZE = 512
CHUNK_OVERLAP = 20
NUM_OUTPUT = 512
DATA_DIR = "./budget_data/"
PERSIST_DIR = "./storage/"

# Page configuration
st.set_page_config(
    page_title="🤖 AI Agent Pro",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
        padding: 2rem;
        border-radius: 10px;
        margin-bottom: 2rem;
        text-align: center;
        color: white;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
    }
    
    .tool-card {
        background: #f8f9fa;
        padding: 1rem;
        border-radius: 8px;
        border-left: 4px solid #667eea;
        margin: 0.5rem 0;
    }
    
    .agent-response {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        padding: 15px;
        border-radius: 10px;
        margin: 10px 0;
    }
</style>
""", unsafe_allow_html=True)

def initialize_agent_system():
    """Initialize the agent system with LLM settings"""
    api_key = os.getenv("GROQ_API_KEY", "your-groq-api-key-here")
    
    if api_key == "your-groq-api-key-here":
        st.error("⚠️ Please set your GROQ_API_KEY environment variable!")
        return None
    
    # Configure settings
    Settings.llm = Groq(model=MODEL_NAME, api_key=api_key, temperature=TEMPERATURE)
    Settings.embed_model = HuggingFaceEmbedding(EMBEDDING_MODEL)
    Settings.num_output = NUM_OUTPUT
    Settings.node_parser = SentenceSplitter(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)
    
    return Settings.llm

def create_calculator_tool():
    """Create a calculator tool for mathematical operations"""
    def calculate(expression: str) -> str:
        """
        Perform mathematical calculations.
        Args:
            expression (str): Mathematical expression to evaluate (e.g., "2 + 3 * 4")
        Returns:
            str: The result of the calculation
        """
        try:
            # Safe evaluation of mathematical expressions
            allowed_operators = {
                '+': lambda x, y: x + y,
                '-': lambda x, y: x - y,
                '*': lambda x, y: x * y,
                '/': lambda x, y: x / y if y != 0 else "Division by zero",
                '**': lambda x, y: x ** y,
                'sqrt': lambda x: math.sqrt(x),
                'sin': lambda x: math.sin(x),
                'cos': lambda x: math.cos(x),
                'tan': lambda x: math.tan(x),
                'log': lambda x: math.log(x),
            }
            
            # For simple expressions, use eval with restrictions
            result = eval(expression, {"__builtins__": {}}, {
                "math": math,
                "sqrt": math.sqrt,
                "sin": math.sin,
                "cos": math.cos,
                "tan": math.tan,
                "log": math.log,
                "pi": math.pi,
                "e": math.e
            })
            return f"Result: {result}"
        except Exception as e:
            return f"Error in calculation: {str(e)}"
    
    return FunctionTool.from_defaults(fn=calculate, name="calculator")

def create_weather_tool():
    """Create a weather information tool"""
    def get_weather(city: str) -> str:
        """
        Get current weather information for a city.
        Args:
            city (str): Name of the city
        Returns:
            str: Weather information
        """
        try:
            # This is a mock weather function since we don't have a real API key
            # In production, you would use a real weather API like OpenWeatherMap
            mock_weather = {
                "temperature": "22°C",
                "condition": "Partly cloudy",
                "humidity": "65%",
                "wind": "10 km/h"
            }
            return f"Weather in {city}: {mock_weather['temperature']}, {mock_weather['condition']}, Humidity: {mock_weather['humidity']}, Wind: {mock_weather['wind']}"
        except Exception as e:
            return f"Error getting weather: {str(e)}"
    
    return FunctionTool.from_defaults(fn=get_weather, name="weather")

def create_document_query_tool():
    """Create a document query tool"""
    def query_documents(question: str) -> str:
        """
        Query documents in the data directory.
        Args:
            question (str): Question to ask about the documents
        Returns:
            str: Answer based on document content
        """
        try:
            # Check if documents exist
            if not os.path.exists(DATA_DIR) or not os.listdir(DATA_DIR):
                return "No documents found in the data directory. Please add some documents first."
            
            # Load or create index
            if os.path.exists(PERSIST_DIR):
                try:
                    storage_context = StorageContext.from_defaults(persist_dir=PERSIST_DIR)
                    index = load_index_from_storage(storage_context)
                except:
                    documents = SimpleDirectoryReader(DATA_DIR).load_data()
                    index = VectorStoreIndex.from_documents(documents)
                    index.storage_context.persist(persist_dir=PERSIST_DIR)
            else:
                documents = SimpleDirectoryReader(DATA_DIR).load_data()
                index = VectorStoreIndex.from_documents(documents)
                index.storage_context.persist(persist_dir=PERSIST_DIR)
            
            # Query the index
            query_engine = index.as_query_engine()
            response = query_engine.query(question)
            return str(response)
        except Exception as e:
            return f"Error querying documents: {str(e)}"
    
    return FunctionTool.from_defaults(fn=query_documents, name="document_query")

def create_file_manager_tool():
    """Create a file management tool"""
    def manage_files(action: str, filename: str = "", content: str = "") -> str:
        """
        Manage files in the data directory.
        Args:
            action (str): Action to perform ('list', 'read', 'create', 'delete')
            filename (str): Name of the file (for read, create, delete actions)
            content (str): Content to write (for create action)
        Returns:
            str: Result of the file operation
        """
        try:
            if not os.path.exists(DATA_DIR):
                os.makedirs(DATA_DIR)
            
            if action == "list":
                files = os.listdir(DATA_DIR)
                return f"Files in {DATA_DIR}: {', '.join(files) if files else 'No files found'}"
            
            elif action == "read":
                file_path = os.path.join(DATA_DIR, filename)
                if os.path.exists(file_path):
                    with open(file_path, 'r', encoding='utf-8') as f:
                        content = f.read()
                    return f"Content of {filename}:\n{content}"
                else:
                    return f"File {filename} not found"
            
            elif action == "create":
                file_path = os.path.join(DATA_DIR, filename)
                with open(file_path, 'w', encoding='utf-8') as f:
                    f.write(content)
                return f"File {filename} created successfully"
            
            elif action == "delete":
                file_path = os.path.join(DATA_DIR, filename)
                if os.path.exists(file_path):
                    os.remove(file_path)
                    return f"File {filename} deleted successfully"
                else:
                    return f"File {filename} not found"
            
            else:
                return "Invalid action. Use: list, read, create, or delete"
        
        except Exception as e:
            return f"Error managing files: {str(e)}"
    
    return FunctionTool.from_defaults(fn=manage_files, name="file_manager")

def create_agent_with_tools():
    """Create a ReAct agent with various tools"""
    try:
        llm = initialize_agent_system()
        if not llm:
            return None
        
        # Create tools
        tools = [
            create_calculator_tool(),
            create_weather_tool(),
            create_document_query_tool(),
            create_file_manager_tool()
        ]
        
        # Create agent
        agent = ReActAgent.from_tools(tools, llm=llm, verbose=True)
        
        return agent, tools
    except Exception as e:
        st.error(f"Error creating agent: {str(e)}")
        return None, []

def main():
    # Header
    st.markdown("""
    <div class="main-header">
        <h1>🤖 AI Agent Pro</h1>
        <p>Intelligent AI Agent with Multiple Tools • Powered by Groq & LlamaIndex</p>
    </div>
    """, unsafe_allow_html=True)

    # Create agent
    agent_result = create_agent_with_tools()
    if not agent_result or agent_result[0] is None:
        st.stop()
    
    agent, tools = agent_result

    # Sidebar
    with st.sidebar:
        st.header("🛠️ Available Tools")
        
        st.markdown("""
        <div class="tool-card">
            <h4>🧮 Calculator</h4>
            <p>Perform mathematical calculations</p>
        </div>
        """, unsafe_allow_html=True)
        
        st.markdown("""
        <div class="tool-card">
            <h4>🌤️ Weather</h4>
            <p>Get weather information for any city</p>
        </div>
        """, unsafe_allow_html=True)
        
        st.markdown("""
        <div class="tool-card">
            <h4>📚 Document Query</h4>
            <p>Search and query your documents</p>
        </div>
        """, unsafe_allow_html=True)
        
        st.markdown("""
        <div class="tool-card">
            <h4>📁 File Manager</h4>
            <p>Manage files in data directory</p>
        </div>
        """, unsafe_allow_html=True)
        
        st.divider()
        
        st.subheader("💡 Example Commands")
        st.code("Calculate 15 * 8 + 32")
        st.code("What's the weather in Tokyo?")
        st.code("List all files in the data directory")
        st.code("Search documents for information about AI")
        
        # Data directory info
        st.divider()
        st.subheader("📊 Data Directory")
        if os.path.exists(DATA_DIR):
            files = os.listdir(DATA_DIR)
            st.metric("Files", len(files))
        else:
            st.warning("Data directory not found")

    # Main chat interface
    col1, col2, col3 = st.columns([1, 6, 1])
    
    with col2:
        # Initialize chat history
        if "agent_messages" not in st.session_state:
            st.session_state.agent_messages = []

        # Display chat history
        for message in st.session_state.agent_messages:
            with st.chat_message(message["role"]):
                if message["role"] == "assistant":
                    st.markdown(f'<div class="agent-response">{message["content"]}</div>', unsafe_allow_html=True)
                else:
                    st.markdown(message["content"])

        # Chat input
        if prompt := st.chat_input("💬 Ask me anything! I can calculate, check weather, manage files, and query documents..."):
            # Display user message
            with st.chat_message("user"):
                st.markdown(prompt)
            
            # Add user message to history
            st.session_state.agent_messages.append({"role": "user", "content": prompt})
            
            # Generate and display response
            with st.chat_message("assistant"):
                with st.spinner("🤖 Agent is thinking and using tools..."):
                    try:
                        response = agent.chat(prompt)
                        response_text = str(response)
                        st.markdown(f'<div class="agent-response">{response_text}</div>', unsafe_allow_html=True)
                    except Exception as e:
                        response_text = f"I encountered an error: {str(e)}"
                        st.error(response_text)
            
            # Add response to history
            st.session_state.agent_messages.append({"role": "assistant", "content": response_text})

    # Footer
    st.markdown("---")
    col1, col2, col3 = st.columns([1, 2, 1])
    with col2:
        st.markdown("""
        <div style="text-align: center; color: #666;">
            <p>🚀 Built with Streamlit • 🧠 Powered by Groq • 🤖 Enhanced with ReAct Agent</p>
            <p><small>AI Agent that can use tools to help you with various tasks!</small></p>
        </div>
        """, unsafe_allow_html=True)

if __name__ == "__main__":
    main()
