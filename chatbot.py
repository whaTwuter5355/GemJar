# chat.py

import torch
import re
from model import LanguageModel # Import our model class

# --- Configuration ---
MODEL_PATH = "trainbot_from_scratch.pth"
VOCAB_PATH = "trainbot_vocab.pth"

# These must match the parameters used during training
D_MODEL = 256
NHEAD = 4
NUM_LAYERS = 3
FEEDFORWARD_DIM = 512

def generate_response(model, vocab, inv_vocab, prompt, max_len=50):
    """Generates a text response from a given prompt."""
    device = next(model.parameters()).device
    model.eval() # Set the model to evaluation mode

    # Tokenize the prompt
    words = re.findall(r'\w+|[^\w\s]', prompt.lower())
    tokens = [vocab.get(word, vocab['<unk>']) for word in words]
    
    # Add <bos> (beginning of sequence) token
    input_tensor = torch.tensor([vocab['<bos>']] + tokens, dtype=torch.long).unsqueeze(1).to(device)

    with torch.no_grad():
        for _ in range(max_len):
            output = model(input_tensor)
            # Get the logits for the last token in the sequence
            next_token_logits = output[-1, 0, :]
            # Get the most likely next token (you can use sampling for more creative results)
            next_token = torch.argmax(next_token_logits).item()
            
            # Stop if we generate the <eos> (end of sequence) token
            if next_token == vocab['<eos>']:
                break
                
            # Append the predicted token to the input and continue
            input_tensor = torch.cat([input_tensor, torch.tensor([[next_token]], device=device)], dim=0)

    # Decode the generated token IDs back to words
    generated_tokens = input_tensor.squeeze().tolist()
    # Remove the initial prompt tokens from the output
    response_tokens = generated_tokens[len(tokens)+1:]
    
    response = ' '.join([inv_vocab[token] for token in response_tokens])
    return response.replace(' ,', ',').replace(' .', '.')

def main():
    """Main chat loop."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Loading model and vocab on {device}...")

    # Load vocabulary
    vocab = torch.load(VOCAB_PATH)
    inv_vocab = {i: w for w, i in vocab.items()} # For decoding
    actual_vocab_size = len(vocab)
    
    # Load model architecture
    model = LanguageModel(
        vocab_size=actual_vocab_size,
        d_model=D_MODEL,
        nhead=NHEAD,
        num_encoder_layers=NUM_LAYERS,
        dim_feedforward=FEEDFORWARD_DIM
    ).to(device)
    
    # Load trained weights
    model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
    
    print("\n--- TrainBot (From Scratch) ---")
    print("Model loaded. Type your question or 'quit' to exit.")
    
    while True:
        prompt = input("You: ")
        if prompt.lower() == 'quit':
            break
        
        response = generate_response(model, vocab, inv_vocab, prompt)
        print(f"TrainBot: {response}")

if __name__ == "__main__":
    main()
