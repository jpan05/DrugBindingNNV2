from sklearn.preprocessing import StandardScaler
from rdkit.Chem import rdMolDescriptors, rdFingerprintGenerator
from rdkit import Chem
import numpy as np
import pandas as pd

class Preprocessor:
    def __init__(self):
        self.scaler = StandardScaler()
        self.protein_scaler = StandardScaler()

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
            
            gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=n_bits)

            fingerprint = gen.GetFingerprint(mol)

            arr = np.zeros((n_bits,), dtype=int)
            Chem.DataStructs.ConvertToNumpyArray(fingerprint, arr)

            return arr
        except:
            return np.zeros(n_bits)
    
    def protein_to_features(self, protein_seq):
        """
        Converts a protein sequence into a feature vector.

        Args:
            protein_seq (str): the protein sequence to be converted.

        Returns:
            np.ndarray: feature vector containing amino acid composition.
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

    def preprocess_data(self, df, fit_scaler=True):
        """
        Main data preprocessing method that cleans data, extracts features, and scales inputs.

        Args:
            df (pd.DataFrame): Raw BindingDB dataset containing ligand SMILES, protein sequences, 
                                and IC50 binding affinity values.
            fit_scaler (bool): If True, fits new scalers on the data. If False, uses 
                          previously fitted scalers. Default True for training data, 
                          False for test/validation data.
        Returns:
             tuple: A tuple containing:
                - combined_features (np.ndarray): Scaled feature matrix combining molecular 
                    fingerprints and protein features (shape: [n_samples, n_features])
                - log_ic50_vals (np.ndarray): Log10-transformed IC50 values for regression targets

        """


        print("Cleaning data...")
        df = df[["Ligand SMILES", "BindingDB Target Chain Sequence 1", "IC50 (nM)"]]
        df['IC50 (nM)'] = pd.to_numeric(df['IC50 (nM)'], errors='coerce')
        df = df[df['IC50 (nM)'] > 0]
        df = df.dropna()
        print(f"{len(df)} rows after cleaning")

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
        
        ic50_vals = df['IC50 (nM)'].values
        log_ic50_vals = np.log10(ic50_vals + 1)

        if fit_scaler == True:
            drug_features_scaled = self.scaler.fit_transform(drug_features)
            protein_features_scaled = self.protein_scaler.fit_transform(protein_features)
        else:
            drug_features_scaled = self.scaler.transform(drug_features)
            protein_features_scaled = self.protein_scaler.transform(protein_features)
        
        combined_features = np.concatenate([drug_features_scaled, protein_features_scaled], axis=1)
        
        # Check for NaN or infinite values
        if np.any(np.isnan(combined_features)) or np.any(np.isinf(combined_features)):
            print("Warning: NaN or infinite values detected in features!")
            combined_features = np.nan_to_num(combined_features, nan=0.0, posinf=0.0, neginf=0.0)
        
        if np.any(np.isnan(log_ic50_vals)) or np.any(np.isinf(log_ic50_vals)):
            print("Warning: NaN or infinite values detected in labels!")
            log_ic50_vals = np.nan_to_num(log_ic50_vals, nan=0.0, posinf=0.0, neginf=0.0)

        return combined_features, log_ic50_vals


