# model.py

import torch
import torch.nn as nn
import math

class PositionalEncoding(nn.Module):
    """
    Injects positional information into the input embeddings.
    Since the model itself doesn't see the order of words, we add a
    unique "positional vector" to each word's embedding vector.
    """
    def __init__(self, d_model, max_len=5000):
        super(PositionalEncoding, self).__init__()
        # Create a long-enough positional encoding matrix
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        
        # Calculate sine for even indices and cosine for odd indices
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        
        # Add a batch dimension and register it as a buffer (not a model parameter)
        pe = pe.unsqueeze(0).transpose(0, 1)
        self.register_buffer('pe', pe)

    def forward(self, x):
        # x shape: (seq_len, batch_size, d_model)
        x = x + self.pe[:x.size(0), :]
        return x

class LanguageModel(nn.Module):
    """
    A complete Transformer-based language model.
    """
    def __init__(self, vocab_size, d_model=256, nhead=4, num_encoder_layers=3, dim_feedforward=512):
        """
        Args:
            vocab_size (int): The size of the vocabulary (number of unique words).
            d_model (int): The dimensionality of the model's embeddings. Must be divisible by nhead.
            nhead (int): The number of attention heads.
            num_encoder_layers (int): The number of stacked Transformer blocks.
            dim_feedforward (int): The dimensionality of the feed-forward network.
        """
        super(LanguageModel, self).__init__()
        self.d_model = d_model
        
        # 1. Token Embedding Layer
        # Converts input word indices into dense vectors of size d_model.
        self.embedding = nn.Embedding(vocab_size, d_model)
        
        # 2. Positional Encoding
        # Injects information about the position of each word.
        self.pos_encoder = PositionalEncoding(d_model)
        
        # 3. Transformer Encoder Block
        # We use PyTorch's built-in TransformerEncoderLayer for simplicity here,
        # as implementing it from scratch is very verbose. It contains the
        # Multi-Head Attention and Feed-Forward Network.
        encoder_layers = nn.TransformerEncoderLayer(d_model, nhead, dim_feedforward, dropout=0.1)
        self.transformer_encoder = nn.TransformerEncoder(encoder_layers, num_encoder_layers)
        
        # 4. Final Output Layer (Linear Layer)
        # Maps the Transformer's output back to the vocabulary size to get
        # probabilities for the next word.
        self.decoder = nn.Linear(d_model, vocab_size)

        self.init_weights()

    def init_weights(self):
        # Initialize weights for better training stability
        initrange = 0.1
        self.embedding.weight.data.uniform_(-initrange, initrange)
        self.decoder.bias.data.zero_()
        self.decoder.weight.data.uniform_(-initrange, initrange)
        
    def _generate_square_subsequent_mask(self, sz):
        """
        Generates a mask to prevent the model from looking at future words
        during training. For a sequence of length N, the i-th word should
        only see words from 0 to i.
        """
        mask = (torch.triu(torch.ones(sz, sz)) == 1).transpose(0, 1)
        mask = mask.float().masked_fill(mask == 0, float('-inf')).masked_fill(mask == 1, float(0.0))
        return mask

    def forward(self, src, src_mask=None):
        """
        The forward pass of the model.
        
        Args:
            src (Tensor): The input sequence of token IDs. Shape: (seq_len, batch_size)
            src_mask (Tensor): The attention mask.
        
        Returns:
            Tensor: The model's output logits. Shape: (seq_len, batch_size, vocab_size)
        """
        # If no mask is provided, create a default one for autoregressive decoding
        if src_mask is None:
            src_mask = self._generate_square_subsequent_mask(len(src))

        # 1. Embed the input tokens
        # src shape: (seq_len, batch_size) -> (seq_len, batch_size, d_model)
        src = self.embedding(src) * math.sqrt(self.d_model)
        
        # 2. Add positional encoding
        # src shape: (seq_len, batch_size, d_model)
        src = self.pos_encoder(src)
        
        # 3. Pass through the Transformer blocks
        # output shape: (seq_len, batch_size, d_model)
        output = self.transformer_encoder(src, src_mask)
        
        # 4. Decode to vocabulary space
        # output shape: (seq_len, batch_size, vocab_size)
        output = self.decoder(output)
        
        return output
