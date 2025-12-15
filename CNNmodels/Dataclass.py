from torch.utils.data import Dataloader, Dataset
import polars as pl
import torch

class Dataclass_sub(Dataset):
    def __init__(self, df_name:str):
        ''' We define a custom Dataclass for the CNN to use during training on the sub polytope dataset. 
        We pass it the string which shows us where the dataframe we want to use lives.'''
        super().__init__()
        self.df = pl.read_parquet(df_name)
        self.input = self.df.to_series(0).to_list()
        self.output = self.df.to_series(1).to_list()

    def __len__(self):
        return len(self.df)
    
    def __getitem__(self, i: int):
        tensor_load = torch.tensor(self.input[i], dtype = torch.int32).unsqueeze(0).unsqueeze(0)
        return tensor_load, self.output[i]
    


### We will need to decide how to deal with the 10 columns. Do we want to combine them or keep them seperate?
# class Dataclass_total(Dataset):
#     def __init__(self, df_name:str):
#         ''' We define a custom Dataclass for the CNN to use during training on the total polytope dataset. 
#         We pass it the string which shows us where the dataframe we want to use lives.'''
#         super().__init__()
#         self.df = pl.read_parquet(df_name)
#         self.input = self.df.to_series(0).to_list()
#         self.output = self.df.to_series(2).to_list()

#     def __len__(self):
#         return len(self.df)
    
#     def __getitem__(self, i: int):
#         return self.input[i], self.output[i]
    