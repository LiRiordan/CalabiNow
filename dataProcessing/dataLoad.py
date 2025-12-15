import pandas as pd
from typing import Tuple
import polars as pl

def sub(x: list[int], k: int) -> list[list[int]]:
    '''x: list[int] the collection of coordinates but not grouped into k-vectors,
    k: int this is the k we will use for the grouping. We need to sort the resulting list
    so that we can use grouby later. Otherwise the sublists might have different orders.'''
    return sorted([list(p) for p in zip(*[iter(x)] * k)])

def threeDimArrayVals(df_in: pd.DataFrame, df_out: pd.DataFrame, k: int) -> Tuple[list[list[list[int]]], list[int]]:

    '''df_in: pd.DataFrame containing the input values with one coordinate per column.
    
        df_out: pd.Dataframe containing output values.

        k: int dimension of underlying vector space.

    We make a 3d-array to vectorise taking sublists.'''
    X = df_in.values.tolist()
    kn = len(X[0]) 
    if kn % k != 0:
        raise Exception(f'It appears that your dataframe inputs are not tuples of {k}-vectors. Check the dimension of your vector space.')
    Y = list(map(lambda x : sub(x, k), X))
    return list([list(i) for i in zip(*Y)]), [int(x[0]) for x in df_out.values]

def clean(k: int) -> None:
    ''' This is only run once to generate the dataset we care about. '''
    inputRoute = r'Datasets/input.csv'
    outputRoute = r'Datasets/output.csv'
    dfInput = pd.read_csv(inputRoute)
    dfOutput = pd.read_csv(outputRoute)
    Z, outList = threeDimArrayVals(dfInput, dfOutput, k)
    dd = pl.DataFrame(data = {})
    for i in range(len(Z)):
        dd = dd.with_columns(pl.Series(f'v_{i}', Z[i]))
    dd = dd.with_columns(pl.Series('Output', outList))
    dd.write_json('Datasets/dataVectorised.json')
    
    
        

            
    
