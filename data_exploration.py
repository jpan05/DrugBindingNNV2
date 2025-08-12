import pandas as pd

df = pd.read_csv('data/BindingDB_All.tsv', nrows=200, sep='\t')

df = df[["Ligand SMILES", "BindingDB Target Chain Sequence 1", "IC50 (nM)"]]
df = df.dropna()

print(df)

max_ic50 = max(df['IC50 (nM)'])
min_ic50 = min(df['IC50 (nM)'])

print(f'max ic50 val: {max_ic50}    min ic50 val: {min_ic50}')