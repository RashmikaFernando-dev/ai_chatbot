# 🤖 AI Assistant Pro

An advanced AI chatbot application built with Streamlit, powered by Groq's LLM API and LlamaIndex.

![AI Assistant Pro](https://img.shields.io/badge/AI-Assistant-blue) ![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?logo=streamlit&logoColor=white) ![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)

## ✨ Features

### 🎨 **Advanced UI/UX**
- **Modern Design**: Gradient backgrounds, rounded corners, shadow effects
- **Responsive Layout**: Wide layout with sidebar configuration
- **Custom CSS**: Beautiful chat bubbles and styled components
- **Professional Header**: Gradient header with branding

### 🧠 **Multiple AI Models**
- **Llama 3 8B**: Fast and efficient for quick responses
- **Llama 3 70B**: Most capable model for complex tasks
- **Mixtral 8x7B**: Balanced performance
- **Gemma 7B**: Google's specialized model

### ⚙️ **Advanced Configuration**
- **Temperature Control**: Adjust creativity (0.0 - 2.0)
- **Max Tokens**: Control response length (100 - 4000)
- **System Prompts**: Customize AI personality and behavior
- **Quick Templates**: Pre-built assistant personalities

### 💾 **Chat Management**
- **Persistent History**: Messages saved during session
- **Timestamps**: Track conversation timing
- **Export Feature**: Download chat history as JSON
- **Clear Function**: Reset conversations
- **Session Statistics**: Message and conversation counts

## 🚀 Quick Start

### 1. **Setup API Key**
```bash
# Copy the example environment file
cp .env.example .env

# Edit .env and add your Groq API key
GROQ_API_KEY=your-actual-groq-api-key-here
```

### 2. **Install Dependencies**
```bash
pip install -r requirements.txt
```

### 3. **Run the Application**
```bash
# Set your API key (Windows)
set GROQ_API_KEY=your-groq-api-key-here

# Run the app
streamlit run app.py

# Or use the batch file
run_streamlit.bat
```

## 🔑 Getting Your Groq API Key

1. Go to [Groq Console](https://console.groq.com/)
2. Sign up or log in
3. Navigate to API Keys section
4. Create a new API key
5. Copy and set it in your environment

**Made with ❤️ using Streamlit, Groq, and LlamaIndex**# simple-ai-chatbot
