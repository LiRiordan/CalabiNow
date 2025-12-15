import pandas as pd
from dataProcessing.dataLoad import clean, threeDimArrayVals
from dataProcessing.subpoly import subPolyData, distrCounts
from dataProcessing.total import total_data_gen, total_sanity

k = 4
n = 10

CLEAN = False
SUB_GEN = False
TOTAL = False
COUNTS = False
XG_TUNE = False


### Preprocessing to gather data into a sensible format.
if CLEAN:
    clean(k)

### Generate datasets for the subtuples. 
if SUB_GEN:
    df_in = pd.read_csv(r'Datasets/input.csv')
    df_out = pd.read_csv(r'Datasets/output.csv')
    Z, outList = threeDimArrayVals(df_in = df_in, df_out = df_out, k = k)
    subPolyData(Z = Z, outList = outList, n = n)

### Generate datasets which show the distribution of output values in the subpoly datasets.
if COUNTS:
    distrCounts()

### Generate the total dataset for the CNN total approach.
if TOTAL:
    total_data_gen()
    total_sanity()























