import polars as pl



def total_data_gen():
    ''' We generate the total dataset. This will be a dataset with a vector per column along with a column called 
    "Counter" which contains the number of subpolytopes of the associated polytope which are also subpolytopes of a 
    reflexvie polytope in the dataset.'''
    x = pl.read_json('Datasets/dataVectorised.json')
    counters = [0 for _ in range(len(x))]
    for i in range(2, 10):
        print(f'Working on total counts from {i}')
        z = pl.scan_parquet(f'Datasets/dfSub_{i}.parquet').filter(pl.col('Output') == 1).collect()
        for j in z.to_series(2).to_list():
            for l in j:
                counters[l] += 1
    y = x.with_columns(pl.Series('Counter', counters))
    y.write_parquet('Datasets/Total_data.parquet')

def total_sanity():
    ''' We check that the above counter method has worked by making sure that all the reflexive polytopes
     have counter 1012 = 2**10. We look at the variance and means of these columns. This will then guide our ML approaches.'''
    w = pl.scan_parquet('Datasets/Total_data.parquet')
    u = w.group_by('Output').agg(pl.mean('Counter')).collect()
    v = w.group_by('Output').agg(pl.var('Counter')).collect()
    print('Sanity check for average aggregate by output:')
    print(u.head())
    u.write_parquet('Datasets/Average_by_col.parquet')
    print('Insight for variance of values by output:')
    print(v.head())
    v.write_parquet('Datasets/Var_by_col.parquet')
