import torch
import torch.nn as nn

device = 'cuda' if torch.cuda.is_available() else 'cpu'

class Encoder(nn.Module):
    def __init__(self, ipSize, hiddenSize, Tx):
        super().__init__()
        self.lstm = nn.LSTM(input_size = ipSize, hidden_size = hiddenSize, num_layers = 4, dropout = 0.2, batch_first = True)

    def forward(self, emb):
        encoded, tup = self.lstm(emb)
        return encoded, tup

class AttentionModule(nn.Module):
    def __init__(self, batchSize, hiddenDim, Tx):
        super().__init__()
        self.encLayer = nn.Linear(in_features = hiddenDim, out_features = hiddenDim)
        self.decLayer = nn.Linear(in_features = hiddenDim, out_features = hiddenDim)
        self.v = nn.Linear(in_features = hiddenDim, out_features = 1)
        self.softmax = nn.Softmax(dim = -1)

    def forward(self, encHiddenStates, decHiddenStates : torch.Tensor):
        B, Tx, H = encHiddenStates.shape
        decHiddenStates = decHiddenStates.unsqueeze(dim = 1).repeat(1, Tx, 1)

        energies = self.v(torch.tanh(self.encLayer(encHiddenStates) + self.decLayer(decHiddenStates)))
        alpha = self.softmax(energies)

        context = torch.sum(alpha * encHiddenStates, dim = 1)
        return context

class Decoder(nn.Module):
    def __init__(self, embDim, hiddenDim, Tx, Ty):
        super().__init__()
        self.lstm = nn.LSTM(input_size = embDim + hiddenDim, hidden_size = hiddenDim, num_layers = 4, dropout = 0.2, batch_first = True)
        self.attention = AttentionModule(32, hiddenDim, Tx).to(device)
        self.Tx = Tx
        self.Ty = Ty

    def forward(self,
                encoderHiddenStates : torch.Tensor, #The hidden states of last layer of LSTM (encoder)
                encFinal : torch.Tensor, #The final hidden states of each layer of LSTM (encoder)
                encCellFinal : torch.Tensor, #The final cell states of each layer of LSTM (encoder)
                X : torch.Tensor #The input Sequences to LSTM (decoder) during training -> Teacher Forcing
                ):
    #Shape of encoderHiddenStates will be [32, 15, 128] since in Encoder i have kept the 'batch_first'
    #variable as true and we have 32 batches each with sequence length 15 and 128 hidden units

        outputSeq = []
        d_h_0 = encFinal        #[num_layers, batch_size, H_out] ([4, 32, 128])
        d_c_0 = encCellFinal    #[num_layers, batch_size, H_out] ([4, 32, 128])
        contextVector = self.attention(encoderHiddenStates, d_h_0[-1])
        x = torch.cat(tensors = (X[:, 0, :], contextVector), dim = -1).unsqueeze(1)
        output, (d_h_n, d_c_n) = self.lstm(x, (d_h_0, d_c_0))
        outputSeq.append(output)

        for i in range(1, self.Tx):
            contextVector = self.attention(encoderHiddenStates, d_h_n[-1])
            x = torch.cat(tensors = (X[:, i, :], contextVector), dim = -1).unsqueeze(1)
            output, (d_h_n, d_c_n) = self.lstm(x, (d_h_n, d_c_n))
            outputSeq.append(output)

        return torch.cat(outputSeq, dim = 1)

# The Wrapper Module will Wrap the Decoder and encoder along with Attention
class WrapperModule(nn.Module):
    def __init__(self, embeddingMatrix : torch.Tensor,
                embDim : int,
                hiddenDim : int,
                Tx : int, Ty : int,
                totalVocabSize : int
                ):
        super().__init__()
        if not isinstance(embeddingMatrix, torch.Tensor):
            embeddingMatrix = torch.from_numpy(embeddingMatrix).type(torch.float32)
        print(f"dtype of embeddingMatrix is {embeddingMatrix.dtype}")

        self.embeddingMatrix = nn.Embedding.from_pretrained(embeddingMatrix.to(device), freeze = False).to(device)
        self.encoderNetwork = Encoder(embDim, hiddenDim, Tx).to(device)
        self.decoderNetwork = Decoder(embDim, hiddenDim, Tx, Ty).to(device)
        self.outLayer = nn.Linear(in_features = hiddenDim, out_features = totalVocabSize)
        self.relu = nn.ReLU()

    def forward(self, X : torch.Tensor, y : torch.Tensor):

        X = self.embeddingMatrix(X)
        y = self.embeddingMatrix(y)

        encoderOut, (e_h_n, e_c_n) = self.encoderNetwork(X)

        logits = self.decoderNetwork(encoderOut, e_h_n, e_c_n, y)

        logits = (self.outLayer(logits))

        return logits