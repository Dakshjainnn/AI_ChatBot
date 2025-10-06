# interface.py (updated version)

from model_loader import load_chatbot_pipeline
from chat_memory import ChatMemory

def run_chatbot():
    """
    The main function to run the command-line chatbot.
    
    It loads the model, initializes memory, and enters a loop to chat with the user.
    """
    # 1. Load the model and tokenizer via the pipeline
    chatbot_pipeline = load_chatbot_pipeline()
    eos_token = chatbot_pipeline.tokenizer.eos_token

    # 2. Initialize conversation memory
    memory = ChatMemory(window_size=3)

    print("\nChatbot is ready! Type '/exit' to end the session.")
    print("-" * 50)

    # 3. Start the main chat loop
    while True:
        user_input = input("User: ")

        if user_input.lower() == "/exit":
            print("Bot: Exiting chatbot. Goodbye! 👋")
            break
        
        # Get historical context
        context = memory.get_context(eos_token)
        
        # ✨ PROMPT ENGINEERING: Add an instruction for a concise answer
        instruction = "Provide a direct, one-sentence answer. "
        full_prompt = instruction + context + user_input + eos_token

        # Generate a response from the model
        response = chatbot_pipeline(
            full_prompt,
            # ✨ FIX: Use max_new_tokens for better control and add truncation=True
            max_new_tokens=256,  
            truncation=True,
            pad_token_id=chatbot_pipeline.tokenizer.eos_token_id
        )

        # Extract only the new response from the bot
        generated_text = response[0]['generated_text']
        bot_response = generated_text[len(full_prompt):].strip()

        if not bot_response:
            bot_response = "I'm not sure how to respond to that."

        print(f"Bot: {bot_response}")

        # 4. Update the conversation memory
        memory.add_message(user_input, bot_response)

if __name__ == "__main__":
    run_chatbot()