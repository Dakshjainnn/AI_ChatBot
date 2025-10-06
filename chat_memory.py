# chat_memory.py

class ChatMemory:
    """
    Manages the short-term memory of the conversation using a sliding window.
    """
    def __init__(self, window_size=3):
        """
        Initializes the chat memory.

        Args:
            window_size (int): The number of conversation turns (user + bot) to remember.
        """
        self.window_size = window_size
        self.history = [] # Stores the conversation turns

    def add_message(self, user_input, bot_response):
        """
        Adds a user message and the bot's response to the history.
        Enforces the sliding window by removing the oldest turn if the
        history exceeds the window size.
        """
        # Each "turn" consists of a user input and a bot response
        self.history.append({"user": user_input, "bot": bot_response})
        
        # If the history is too long, remove the oldest turn
        if len(self.history) > self.window_size:
            self.history.pop(0)

    def get_context(self, tokenizer_eos_token):
        """
        Constructs the conversational context from the history.
        
        The context is a single string with turns separated by the tokenizer's
        end-of-string token, which is how DialoGPT expects input.

        Args:
            tokenizer_eos_token (str): The end-of-string token from the model's tokenizer.

        Returns:
            str: A formatted string representing the conversation history.
        """
        if not self.history:
            return ""
        
        context = ""
        for turn in self.history:
            # Format: "User question<|endoftext|>Bot answer<|endoftext|>"
            context += turn['user'] + tokenizer_eos_token + turn['bot'] + tokenizer_eos_token
            
        return context