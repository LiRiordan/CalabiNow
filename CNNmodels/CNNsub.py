import torch
from torch import nn
from torch.utils.data import dataloader

class CNNsub(nn.Module):
    def __init__(self, i: int, name: str):
        ''' i: int; This is the number of vectors we consider. We will load the dfSub_i.parquet dataset and 
        learn a classifier on the 4xi-matrices which learns its output value.
            name: str; This will be the name used for saving the model.'''
        super().__init__()
        self.i = i
        self.name = name
        self.no_fc_layers = self.layer_test()
        self.Convolutional_layers = nn.Sequential(
                                            nn.Conv2d(1, 32, 4),
                                            nn.ReLU(),
                                            nn.Conv2d(32, 64, 3),
                                            nn.ReLU(),
                                            nn.Conv2d(64, 128, 2),
                                            nn.ReLU(),
                                            nn.MaxPool2d(2),
                                            )
        self.Fully_connected_layers = nn.Sequential(nn.Flatten(),
                                                    nn.Linear(self.no_fc_layers, self.no_fc_layers),
                                                    nn.ReLU(),
                                                    nn.Linear(self.no_fc_layers, 2))
        

    def layer_test(self) -> int:
        ''' Rather than calculate how many layers we have by the time we get to the fully
            connected layers we compute this by a simple pass through the convolutional layers.'''
        test = self.Convolutional_layers(torch.randn(1, 1, 4, self.i))
        return test.view(1, -1).shape[1]
    
    def forward(self, x):
        x = self.Convolutional_layers(x)
        return self.Fully_connected_layers(x)
        