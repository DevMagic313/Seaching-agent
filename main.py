import os
import json
from typing import Dict, Any, List
from dotenv import load_dotenv
from tavily import TavilyClient
from groq import Groq

# Load environment variables
load_dotenv()

# Constants
MEMORY_FILE = "memory.json"

def load_memory() -> Dict[str, Any]:
    """Load the memory file if it exists, otherwise return an empty dictionary."""
    if not os.path.exists(MEMORY_FILE):
        return {}
    try:
        with open(MEMORY_FILE, 'r', encoding='utf-8') as f:
            return json.load(f)
    except Exception as e:
        print(f"Error loading memory: {e}")
        return {}

def save_memory(memory: Dict[str, Any]) -> None:
    """Save the memory dictionary to the memory file."""
    try:
        with open(MEMORY_FILE, 'w', encoding='utf-8') as f:
            json.dump(memory, f, indent=4)
    except Exception as e:
        print(f"Error saving memory: {e}")

def search_web(topic: str) -> List[Dict[str, str]]:
    """Search the web for the topic using Tavily API and return top 5 results."""
    tavily_api_key = os.getenv("TAVILY_API_KEY")
    if not tavily_api_key:
        print("Error: TAVILY_API_KEY is missing from environment variables.")
        return []
    
    try:
        client = TavilyClient(api_key=tavily_api_key)
        response = client.search(query=topic, max_results=5)
        return response.get('results', [])
    except Exception as e:
        print(f"Error searching web: {e}")
        return []

def generate_response(topic: str, search_results: List[Dict[str, str]]) -> str:
    """Generate a summarized response and follow-up questions using Groq LLM."""
    groq_api_key = os.getenv("GROQ_API_KEY")
    if not groq_api_key:
        print("Error: GROQ_API_KEY is missing from environment variables.")
        return ""
    
    try:
        client = Groq(api_key=groq_api_key)
        
        # Format search results for context
        context_str = ""
        for idx, res in enumerate(search_results, 1):
            context_str += f"{idx}. {res.get('title', 'No Title')}\nURL: {res.get('url', 'No URL')}\nContent: {res.get('content', '')}\n\n"
            
        prompt = f"""
You are an AI assistant. I will provide you with a topic and some recent web search results about it.
Your task is to summarize the topic based on the search results in 3-4 concise bullet points, and then generate 2 follow-up questions.

Topic: {topic}

Search Results:
{context_str}

Please format your output EXACTLY as follows (do not include any other text or explanations):

Summary:
- [Point 1]
- [Point 2]
- [Point 3]
- [Point 4] (optional)

Follow-up Questions:
1. [Question 1]
2. [Question 2]
"""
        
        chat_completion = client.chat.completions.create(
            messages=[
                {
                    "role": "system",
                    "content": "You are a helpful and concise AI assistant that strictly follows formatting rules."
                },
                {
                    "role": "user",
                    "content": prompt,
                }
            ],
            model="llama-3.3-70b-versatile",
            temperature=0.5,
        )
        return chat_completion.choices[0].message.content.strip()
    except Exception as e:
        print(f"Error generating response: {e}")
        return ""

def run_agent() -> None:
    """Main loop for the terminal AI agent."""
    print("===================================")
    print("    Welcome to the AI Agent!       ")
    print("===================================")
    print("Type 'exit' or 'quit' to stop the agent.\n")
    
    while True:
        try:
            topic = input("\nEnter a topic: ").strip()
            
            if not topic:
                print("Input cannot be empty. Please enter a valid topic.")
                continue
                
            if topic.lower() in ['exit', 'quit']:
                print("Exiting agent. Goodbye!")
                break
                
            # 1. Check memory
            memory = load_memory()
            if topic in memory:
                print("\n[INFO] Topic found in local memory (memory.json). Returning cached result...\n")
                print(memory[topic])
                continue
                
            print("\n[INFO] Topic not found in memory. Searching web for recent information...")
            # 2. Search web
            search_results = search_web(topic)
            if not search_results:
                print("[WARNING] No search results found or an error occurred. Proceeding without specific recent context...")
                
            print("[INFO] Generating response via Groq LLM...")
            # 3. Generate response
            response = generate_response(topic, search_results)
            
            if response:
                # 4. Save to memory
                memory[topic] = response
                save_memory(memory)
                print("[INFO] Response saved to memory.json.\n")
                
                # 5. Print result
                print(response)
            else:
                print("[ERROR] Failed to generate a response.")
                
        except KeyboardInterrupt:
            print("\n\nExiting agent. Goodbye!")
            break
        except Exception as e:
            print(f"\n[ERROR] An unexpected error occurred: {e}")

if __name__ == "__main__":
    run_agent()
