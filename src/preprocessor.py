from sklearn.preprocessing import StandardScaler
from rdkit.Chem import rdMolDescriptors
from rdkit import Chem
import numpy as np
import pandas as pd

class Preprocessor:
    def __init__(self):
        self.scalar = StandardScaler()
        self.protein_scalar = StandardScaler()

    def smiles_to_fingerprint(self, smiles, n_bits=2048):
        """
        Convert a SMILES string to a fingerprint vector.

        Args:
            smiles (str): The SMILES string to convert.
            n_bits (int): The number of bits in the fingerprint.

        Returns:
            np.array: The fingerprint vector or a vector of zeros if the SMILES string is invalid.
        """
        try:
            mol = Chem.MolFromSmiles(smiles)
            if mol is None:
                return np.zeros(n_bits)
            fingerprint = rdMolDescriptors.GetMorganFingerprintAsBitVect(self, smiles, n_bits)
            return np.array(fingerprint)
        except:
            return np.zeros(n_bits)
    
    def protein_to_features(self, protein_seq):
        """
        Converts a protein sequence into a feature vector.
        """

        AMINO_ACIDS = 'ACDEFGHIKLMNPQRSTVWY'
        composition = np.zeros(len(AMINO_ACIDS))

        if protein_seq is None or len(protein_seq) == 0:
            return composition

        # for each amino acid, count the number of times it appears in the protein sequence
        # the resulting composition list is a list of the frequency of each amino acid in the protein sequence
        # the list items sum to 1
        for i, aa in enumerate(AMINO_ACIDS):
            composition[i] = protein_seq.count(aa) / len(protein_seq)

        additional_features = [
            len(protein_seq),
            protein_seq.count('C') / len(protein_seq),
            (protein_seq.count('K') + protein_seq.count('R')) / len(protein_seq),
            (protein_seq.count('D') + protein_seq.count('E')) / len(protein_seq),
        ]

        return np.concatenate([composition, additional_features])

    def preprocess_data(self, df):
        print("Cleaning data...")
        df = df[["Ligand SMILES", "BindingDB Target Chain Sequence 1", "IC50 (nM)"]]
        df = df.dropna()

        print("Loading drug features...")
        drug_features = []
        for smiles in df["Ligand SMILES"]:
            drug_features.append(self.smiles_to_fingerprint(smiles))
        drug_features = np.array(drug_features)

        print("Loading protein features...")
        protein_features = []
        for protein_seq in df['BindingDB Target Chain Sequence 1']:
            protein_features.append(self.protein_to_features(protein_seq))
        protein_features = np.array(protein_features)

        #log tranformation
        ic50_vals = pd.to_numeric(df['IC50 (nM)'], errors='coerce').values
        log_ic50_vals = np.log10(ic50_vals + 1)

        drug_features_scaled = self.scalar.fit_transform(drug_features)
        protein_features_scaled = self.protein_scalar.fit_transform(protein_features)

        combined_features = np.concatenate([drug_features_scaled, protein_features_scaled], axis=1)

        return combined_features, log_ic50_vals

# df = pd.read_csv('data/BindingDB_All.tsv', nrows=1000, sep='\t')
# preprocessor = Preprocessor()
# preprocessor.preprocess_data(df)

# combined, ic50 = preprocessor.preprocess_data(df)

# print(combined)

