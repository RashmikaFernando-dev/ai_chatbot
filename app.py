from llama_index.llms.groq import Groq
import streamlit as st
import json
import time
import os
from datetime import datetime
import base64
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

# Page configuration
st.set_page_config(
    page_title="AI Assistant Pro",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for advanced styling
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
    
    .chat-container {
        background: #f8f9fa;
        border-radius: 10px;
        padding: 1rem;
        margin: 1rem 0;
    }
    
    .user-message {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        padding: 10px 15px;
        border-radius: 15px 15px 5px 15px;
        margin: 5px 0;
        max-width: 80%;
        margin-left: auto;
    }
    
    .assistant-message {
        background: linear-gradient(135deg, #f093fb 0%, #f5576c 100%);
        color: white;
        padding: 10px 15px;
        border-radius: 15px 15px 15px 5px;
        margin: 5px 0;
        max-width: 80%;
    }
    
    .stats-card {
        background: white;
        padding: 1rem;
        border-radius: 10px;
        border-left: 4px solid #667eea;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
        margin: 0.5rem 0;
    }
    
    .model-info {
        background: linear-gradient(45deg, #FF6B6B, #4ECDC4);
        color: white;
        padding: 10px;
        border-radius: 5px;
        text-align: center;
        margin: 10px 0;
    }
</style>
""", unsafe_allow_html=True)

# Available models
MODELS = {
    "llama3-8b-8192": "Llama 3 8B (Fast & Efficient)",
    "llama3-70b-8192": "Llama 3 70B (Most Capable)",
    "mixtral-8x7b-32768": "Mixtral 8x7B (Balanced)",
    "gemma-7b-it": "Gemma 7B (Google's Model)"
}

def get_groq_response(prompt, model, temperature, max_tokens, system_prompt=""):
    """Enhanced chat function with configurable parameters"""
    try:
        # Get API key from environment variable or use default for demo
        api_key = os.getenv("GROQ_API_KEY", "your-groq-api-key-here")
        
        if api_key == "your-groq-api-key-here":
            st.error("⚠️ Please set your GROQ_API_KEY environment variable!")
            return "Error: GROQ_API_KEY not configured. Please set your API key in environment variables."
        
        llm = Groq(
            model=model, 
            api_key=api_key, 
            temperature=temperature,
            max_tokens=max_tokens
        )
        
        if system_prompt:
            full_prompt = f"System: {system_prompt}\n\nHuman: {prompt}"
        else:
            full_prompt = prompt
            
        response = llm.complete(full_prompt)
        return str(response)
    except Exception as e:
        return f"Error: {str(e)}"

def export_chat_history():
    """Export chat history as JSON"""
    if st.session_state.messages:
        chat_data = {
            "export_date": datetime.now().isoformat(),
            "model_used": st.session_state.get("current_model", "llama3-8b-8192"),
            "total_messages": len(st.session_state.messages),
            "messages": st.session_state.messages
        }
        return json.dumps(chat_data, indent=2)
    return None

def get_download_link(data, filename):
    """Generate download link for chat export"""
    b64 = base64.b64encode(data.encode()).decode()
    href = f'<a href="data:application/json;base64,{b64}" download="{filename}">📥 Download Chat History</a>'
    return href

# Initialize session state
if "messages" not in st.session_state:
    st.session_state.messages = []
if "total_tokens_used" not in st.session_state:
    st.session_state.total_tokens_used = 0
if "conversation_count" not in st.session_state:
    st.session_state.conversation_count = 0
if "current_model" not in st.session_state:
    st.session_state.current_model = "llama3-8b-8192"

# Main header
st.markdown("""
<div class="main-header">
    <h1>🤖 AI Assistant Pro</h1>
    <p>Powered by Groq & LlamaIndex | Advanced AI Chatbot</p>
</div>
""", unsafe_allow_html=True)

# Sidebar for settings
with st.sidebar:
    st.header("⚙️ Configuration")
    
    # Model selection
    selected_model = st.selectbox(
        "Choose AI Model:",
        options=list(MODELS.keys()),
        format_func=lambda x: MODELS[x],
        index=0
    )
    st.session_state.current_model = selected_model
    
    # Advanced parameters
    st.subheader("🎛️ Parameters")
    temperature = st.slider("Temperature (Creativity)", 0.0, 2.0, 0.7, 0.1)
    max_tokens = st.slider("Max Response Length", 100, 4000, 1000, 100)
    
    # System prompt
    st.subheader("📝 System Prompt")
    system_prompt = st.text_area(
        "Set AI personality/behavior:",
        placeholder="You are a helpful assistant...",
        height=100
    )
    
    # Conversation templates
    st.subheader("📋 Quick Templates")
    templates = {
        "General Assistant": "You are a helpful, harmless, and honest assistant.",
        "Code Helper": "You are an expert programmer. Provide clear, efficient code solutions.",
        "Creative Writer": "You are a creative writer. Write engaging, imaginative content.",
        "Tutor": "You are a patient tutor. Explain concepts clearly with examples.",
        "Analyst": "You are a data analyst. Provide insights and logical reasoning."
    }
    
    selected_template = st.selectbox("Choose template:", ["Custom"] + list(templates.keys()))
    if selected_template != "Custom":
        system_prompt = templates[selected_template]
    
    st.divider()
    
    # Statistics
    st.subheader("📊 Session Stats")
    col1, col2 = st.columns(2)
    with col1:
        st.metric("Messages", len(st.session_state.messages))
    with col2:
        st.metric("Conversations", st.session_state.conversation_count)
    
    # Model info
    st.markdown(f"""
    <div class="model-info">
        <strong>Current Model:</strong><br>
        {MODELS[selected_model]}
    </div>
    """, unsafe_allow_html=True)
    
    st.divider()
    
    # Chat management
    st.subheader("💾 Chat Management")
    
    col1, col2 = st.columns(2)
    with col1:
        if st.button("🗑️ Clear Chat", type="secondary"):
            st.session_state.messages = []
            st.session_state.conversation_count = 0
            st.rerun()
    
    with col2:
        if st.button("📥 Export Chat"):
            chat_export = export_chat_history()
            if chat_export:
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                st.download_button(
                    label="💾 Download JSON",
                    data=chat_export,
                    file_name=f"chat_history_{timestamp}.json",
                    mime="application/json"
                )
            else:
                st.warning("No chat history to export!")

# Main chat interface
col1, col2, col3 = st.columns([1, 6, 1])

with col2:
    # Display chat history
    for i, message in enumerate(st.session_state.messages):
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            
            # Add timestamp for messages
            if "timestamp" in message:
                st.caption(f"⏰ {message['timestamp']}")

    # Chat input
    if prompt := st.chat_input("💬 Ask me anything..."):
        # Add timestamp
        timestamp = datetime.now().strftime("%H:%M:%S")
        
        # Display user message
        with st.chat_message("user"):
            st.markdown(prompt)
        
        # Add user message to history
        st.session_state.messages.append({
            "role": "user", 
            "content": prompt,
            "timestamp": timestamp
        })
        
        # Generate and display response
        with st.chat_message("assistant"):
            with st.spinner("🤔 Thinking..."):
                response = get_groq_response(
                    prompt, 
                    selected_model, 
                    temperature, 
                    max_tokens, 
                    system_prompt
                )
                st.markdown(response)
        
        # Add response to history
        response_timestamp = datetime.now().strftime("%H:%M:%S")
        st.session_state.messages.append({
            "role": "assistant", 
            "content": response,
            "timestamp": response_timestamp,
            "model": selected_model
        })
        
        # Update conversation count
        st.session_state.conversation_count += 1

# Footer
st.markdown("---")
col1, col2, col3 = st.columns([1, 2, 1])
with col2:
    st.markdown("""
    <div style="text-align: center; color: #666;">
        <p>🚀 Built with Streamlit • 🧠 Powered by Groq • ⚡ Enhanced with LlamaIndex</p>
        <p><small>Made with ❤️ for advanced AI conversations</small></p>
    </div>
    """, unsafe_allow_html=True)