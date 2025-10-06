# model_loader.py

from transformers import pipeline
import torch

def load_chatbot_pipeline():
    """
    Loads and returns a Hugging Face text-generation pipeline.

    This function initializes a conversational chatbot model ('DialoGPT-small').
    It's configured for text generation and is ready to be used for inference.

    Returns:
        transformers.Pipeline: The initialized text-generation pipeline.
    """
    print("Loading chatbot model...")
    # Using the pipeline for easy text generation
    # 'microsoft/DialoGPT-small' is a good choice for a lightweight conversational model
    chatbot_pipeline = pipeline(
        "text-generation",
        model="google/gemma-2b-it",
        dtype=torch.bfloat16)
    print("Model loaded successfully!")
    return chatbot_pipeline

if __name__ == '__main__':
    # A simple test to ensure the loader works
    chatbot = load_chatbot_pipeline()
    # The pipeline object contains the model and tokenizer
    print(chatbot("Hello, how are you?"))