from llama_index.llms.groq import Groq
import os

def chat(prompt):
    # Get API key from environment variable
    api_key = os.getenv("GROQ_API_KEY", "your-groq-api-key-here")
    
    if api_key == "your-groq-api-key-here":
        return "Error: GROQ_API_KEY not configured. Please set your API key in environment variables."
    
    llm = Groq(model="llama3-8b-8192", api_key=api_key, temperature=0.7)
    response = llm.complete(prompt)
    return str(response)

if __name__ == "__main__":
    # Simple command line interface
    print("=== Groq AI Chatbot (Command Line) ===")
    print("Type 'quit' or 'exit' to stop\n")
    
    while True:
        user_input = input("You: ")
        if user_input.lower() in ['quit', 'exit']:
            print("Goodbye!")
            break
        
        try:
            response = chat(user_input)
            print(f"AI: {response}\n")
        except Exception as e:
            print(f"Error: {e}\n")
