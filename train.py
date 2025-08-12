# train.py

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from collections import Counter
import re
from model import LanguageModel # Import our model from model.py
import time

# --- Configuration ---
DATA_FILE = "trains_corpus.txt" # Your text file with training data
MODEL_SAVE_PATH = "trainbot_from_scratch.pth"
VOCAB_SAVE_PATH = "trainbot_vocab.pth"

# Model Hyperparameters
VOCAB_SIZE = 5000    # Size of our vocabulary
D_MODEL = 256        # Embedding dimension
NHEAD = 4            # Number of attention heads
NUM_LAYERS = 3       # Number of Transformer blocks
FEEDFORWARD_DIM = 512 # Hidden dimension in the feed-forward networks

# Training Hyperparameters
BATCH_SIZE = 16
LEARNING_RATE = 0.001
EPOCHS = 10          # Increase for better results, but longer training
SEQUENCE_LENGTH = 50 # How many words the model sees at a time

# --- Data Preparation ---

def build_vocab(text, vocab_size):
    """Builds a vocabulary from the text."""
    # Simple tokenizer: split by space and punctuation
    words = re.findall(r'\w+|[^\w\s]', text.lower())
    word_counts = Counter(words)
    # Get the most common words, reserving spots for special tokens
    most_common_words = word_counts.most_common(vocab_size - 4)
    
    # Create the vocabulary mapping words to integers
    # Special tokens:
    # <pad>: Padding token for shorter sentences
    # <unk>: Unknown words not in our vocab
    # <bos>: Beginning of Sequence
    # <eos>: End of Sequence
    vocab = {
        '<pad>': 0, '<unk>': 1, '<bos>': 2, '<eos>': 3
    }
    for i, (word, _) in enumerate(most_common_words):
        vocab[word] = i + 4
        
    return vocab

def text_to_sequences(text, vocab):
    """Converts text to a sequence of integer tokens."""
    words = re.findall(r'\w+|[^\w\s]', text.lower())
    return [vocab.get(word, vocab['<unk>']) for word in words]

class TextDataset(Dataset):
    """PyTorch Dataset for our language model."""
    def __init__(self, sequences, seq_length):
        self.sequences = sequences
        self.seq_length = seq_length

    def __len__(self):
        # We can create a sequence starting from any token, up to the point
        # where there are not enough tokens left for a full sequence.
        return len(self.sequences) - self.seq_length

    def __getitem__(self, idx):
        # The input is a sequence of length `seq_length`
        chunk = self.sequences[idx : idx + self.seq_length + 1]
        
        # The target is the same sequence, shifted by one
        # The model must predict the next word at each position
        src = torch.tensor(chunk[:-1], dtype=torch.long)
        tgt = torch.tensor(chunk[1:], dtype=torch.long)
        return src, tgt


# --- Main Training Logic ---

def train():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # 1. Load and process data
    print("Loading and processing data...")
    with open(DATA_FILE, 'r', encoding='utf-8') as f:
        text_data = f.read()
    
    vocab = build_vocab(text_data, VOCAB_SIZE)
    sequences = text_to_sequences(text_data, vocab)
    
    dataset = TextDataset(sequences, SEQUENCE_LENGTH)
    dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)
    
    actual_vocab_size = len(vocab)
    print(f"Vocabulary size: {actual_vocab_size}")

    # 2. Initialize Model, Loss, and Optimizer
    print("Initializing model...")
    model = LanguageModel(
        vocab_size=actual_vocab_size,
        d_model=D_MODEL,
        nhead=NHEAD,
        num_encoder_layers=NUM_LAYERS,
        dim_feedforward=FEEDFORWARD_DIM
    ).to(device)

    loss_function = nn.CrossEntropyLoss(ignore_index=vocab['<pad>'])
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

    # 3. Training Loop
    print("Starting training...")
    for epoch in range(EPOCHS):
        start_time = time.time()
        total_loss = 0
        
        for batch_num, (src, tgt) in enumerate(dataloader):
            # Move data to the selected device (GPU or CPU)
            # and reshape for the model: (seq_len, batch_size)
            src = src.to(device).transpose(0, 1)
            tgt = tgt.to(device).transpose(0, 1)

            optimizer.zero_grad()
            
            # Forward pass
            output = model(src) # The mask is generated inside the model
            
            # Reshape output for loss calculation
            # output: (seq_len, batch_size, vocab_size) -> (seq_len * batch_size, vocab_size)
            # tgt: (seq_len, batch_size) -> (seq_len * batch_size)
            loss = loss_function(output.view(-1, actual_vocab_size), tgt.reshape(-1))
            
            # Backward pass and optimization
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5) # Helps prevent exploding gradients
            optimizer.step()
            
            total_loss += loss.item()

            if batch_num % 100 == 0 and batch_num > 0:
                print(f"Epoch {epoch+1}/{EPOCHS} | Batch {batch_num}/{len(dataloader)} | Loss: {loss.item():.4f}")

        epoch_loss = total_loss / len(dataloader)
        elapsed_time = time.time() - start_time
        print(f"-"*50)
        print(f"End of Epoch {epoch+1} | Time: {elapsed_time:.2f}s | Average Loss: {epoch_loss:.4f}")
        print(f"-"*50)

    # 4. Save the trained model and vocabulary
    print("Training finished. Saving model and vocab...")
    torch.save(model.state_dict(), MODEL_SAVE_PATH)
    torch.save(vocab, VOCAB_SAVE_PATH)
    print("Done!")

if __name__ == "__main__":
    train()
