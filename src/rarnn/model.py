import torch
import torch.nn as nn

# Index of the EOS token, which also starts decoding
EOS_INDEX = 0

# The most sub-phrases to predict for one phrase
MAX_CHILDREN = 10


class Encoder(nn.Module):
    def __init__(self, input_size, hidden_size):
        super().__init__()
        self.embedding = nn.Linear(input_size, hidden_size)
        self.gru = nn.GRU(hidden_size, hidden_size, bidirectional=True)

    def forward(self, word_vectors):
        outputs, hidden = self.gru(self.embedding(word_vectors))
        # Sum the two directions
        forward, backward = outputs.chunk(2, dim=1)
        return forward + backward, hidden.sum(0, keepdim=True)


class Attention(nn.Module):
    """Dot product attention with a sigmoid in place of the usual softmax.

    Each word is chosen independently, so attention can cover a whole phrase.
    """

    def forward(self, hidden, encoder_outputs):
        return torch.sigmoid(encoder_outputs @ hidden)


class Decoder(nn.Module):
    def __init__(self, hidden_size, output_size):
        super().__init__()
        self.embedding = nn.Embedding(output_size, hidden_size)
        self.gru = nn.GRU(hidden_size * 2, hidden_size)
        self.attention = Attention()
        self.out = nn.Linear(hidden_size * 2, output_size)

    def forward(self, context, last_token, hidden, encoder_outputs):
        """Run one step. `context` is the embedded type of the phrase being parsed."""
        rnn_input = torch.cat([context, self.embedding(last_token)])
        rnn_output, hidden = self.gru(rnn_input.unsqueeze(0), hidden)
        rnn_output = rnn_output.squeeze(0)

        attention = self.attention(rnn_output, encoder_outputs)
        attended = attention @ encoder_outputs

        logits = self.out(torch.cat([rnn_output, attended]))
        return logits, hidden, attention


class RARNN(nn.Module):
    """Predicts the parts of one phrase, and which words belong to each."""

    def __init__(self, input_size, output_size, hidden_size=100):
        super().__init__()
        self.embedding = nn.Embedding(output_size, hidden_size)
        self.encoder = Encoder(input_size, hidden_size)
        self.decoder = Decoder(hidden_size, output_size)

    def forward(self, context, word_vectors, targets=None):
        """Decode until EOS, or along `targets` (ending in EOS) when training.

        Returns `(logits, attention)` with a row for each step.
        """
        context = self.embedding(context)
        encoder_outputs, hidden = self.encoder(word_vectors)

        token = torch.tensor(EOS_INDEX, device=word_vectors.device)
        n_steps = MAX_CHILDREN if targets is None else len(targets)
        all_logits, all_attention = [], []

        for i in range(n_steps):
            logits, hidden, attention = self.decoder(context, token, hidden, encoder_outputs)
            all_logits.append(logits)
            all_attention.append(attention)

            token = logits.argmax() if targets is None else targets[i]
            if targets is None and token == EOS_INDEX:
                break

        return torch.stack(all_logits), torch.stack(all_attention)
