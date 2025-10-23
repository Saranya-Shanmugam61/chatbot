from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.chains import ConversationChain
from langchain.memory import ConversationBufferMemory
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

# 1. Configuration
# Use the Gemini 2.5 Flash model
MODEL_NAME = "gemini-2.0-flash" 
# Use the API key provided in the prompt (REPLACE WITH YOUR ACTUAL KEY)
GEMINI_API_KEY = "AIzaSyBRdQA3R13twOpvqnxksab4N7zUpYX-aN0" 

# 2. Initialize the Chat Model
# The api_key is passed directly to the constructor
llm = ChatGoogleGenerativeAI(
    model=MODEL_NAME, 
    api_key=GEMINI_API_KEY,
    temperature=0.5 # For a more creative and less deterministic chat
)

# 3. Define the Memory for Conversation History
# This will store previous messages to maintain context
memory = ConversationBufferMemory(memory_key="history", return_messages=True)

# 4. Define the Prompt Template
# The MessagesPlaceholder is crucial for including the chat history
prompt = ChatPromptTemplate.from_messages([
    ("system", "you want to acts as a saranya from AIML at KSRCT student"),
    MessagesPlaceholder(variable_name="history"),
    ("human", "{input}")
])

# 5. Create the Conversation Chain
# The chain links the LLM, the prompt, and the memory
# Using LangChain Expression Language (LCEL) for a robust chain structure:
# input | prompt | model
chain = prompt | llm

# We'll use a simple loop to manage the conversation, simulating a chatbot session
print("--- Gemini Chatbot Initialized ---")
print("Model: {}".format(MODEL_NAME))
print("Start chatting (type 'exit' or 'quit' to end):")
print("-" * 35) 

while True:
    try:
        user_input = input("You: ")
        
        if user_input.lower() in ["quit", "exit"]:
            print("Chatbot: Goodbye!")
            break
        
        # 6. Invoke the Chain and Get the Response
        # The chain expects 'input' and 'history' (provided by the memory implicitly in this simple loop setup)
        # We need to manually update the memory since we're using a simple chain | llm structure
        
        # 6a. Get current history from memory
        history = memory.load_memory_variables({})["history"]
        
        # 6b. Define the input with the current history and user message
        input_data = {"input": user_input, "history": history}
        
        # 6c. Invoke the chain
        response = chain.invoke(input_data)
        
        ai_response = response.content
        print(f"Chatbot: {ai_response}")
        
        # 6d. Save the current user message and AI response to memory for the next turn
        memory.save_context(
            {"input": user_input}, 
            {"output": ai_response}
        )

    except Exception as e:
        print(f"An error occurred: {e}")
        break
  