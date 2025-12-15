import polars as pl
import itertools as it
import numpy as np
import tqdm 
from tqdm import tqdm


def subPolyData(Z: list[list[list[int]]], outList: list[int], n: int) -> None:
    ''' Z: lis[list[list[int]]] is the 3d-array formed of the input vectors.

        outList: list[int] is the list of output values. 

        n: int tells us the number of vectors used to form the convex hull.
        '''   
    for i in range(2,10):
        print(f'Starting work on forming dataset for {i}-tuples \n---------')
        create=True
        for j in tqdm(it.combinations([t for t in range(n)], i)):
            XTemp = np.stack([Z[l] for l in j], axis = 1)
            if create:
                dx = pl.DataFrame(data = {'Input': XTemp, 'Output': outList, 'Indices': [i for i in range(len(XTemp))]})
                create = False
            else:
                dTemp = pl.DataFrame(data = {'Input': XTemp, 'Output': outList, 'Indices': [i for i in range(len(XTemp))]})
                dx = pl.concat([dx, dTemp], how='vertical')
        dfSub = (
            dx.lazy().group_by('Input').agg(pl.col('Output').max(), pl.col('Indices')).collect()
        )
        dfSub.write_parquet(f'Datasets/dfSub_{i}.parquet')

def distrCounts() -> None:    
    '''We would like the data of how many entries have output 1 in each dataframe. Run this once in order 
    save and view these numbers.'''
    for i in range(8):
        print(f'Analysing dfSub_{2+i}.parquet. \n-------')
        outcount = pl.scan_parquet(f'Datasets/dfSub_{2+i}.parquet')
        x = outcount.select(pl.col("Output").value_counts()).collect()
        x.write_parquet(f'Datasets/Counts_for_{2+i}.parquet')
        x = pl.read_parquet(f'Datasets/Counts_for_{2+i}.parquet')
        print(x.head())


        

    
    
    
    