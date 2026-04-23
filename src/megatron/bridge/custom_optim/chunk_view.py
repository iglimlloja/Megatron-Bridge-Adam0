import torch.nn as nn

class ModelChunksView(nn.Module):
    def __init__(self, model_chunks):
        super().__init__()
        self.chunks = nn.ModuleList(model_chunks)
        for chunk in model_chunks:
            if hasattr(chunk, "config"):
                self.config = chunk.config
                break