# Drug Binding Neural Network (DrugBindingNN)

A machine learning neural network(NN) model for predicting drug-protein binding affinity using molecular fingerprints and protein sequence features. This project demonstrates the application of neural networks in drug discovery.

## Key Features

- **Molecular Representation**: Converts SMILES strings to Morgan fingerprints using RDKit
- **Protein Feature Engineering**: Extracts amino acid composition
- **Neural Network Architecture**: 4-layer neural network with ReLU activation and dropout
- **Data Preprocessing**: Data cleaning and feature scaling
- **Model Training**: Adam optimizer with learning rate scheduling and early stopping
- **Performance Evaluation**: MSE and R² metrics with training history visualization

## Architecture

The neural network consists of:
```
Input Layer → 512 → ReLU + Dropout(0.3) → 256 → ReLU + Dropout(0.3) → 128 → ReLU + Dropout(0.2) → 1
```

## Dataset
This project uses the BindingDB dataset from [BindingDB](https://www.bindingdb.org/rwd/bind/chemsearch/marvin/Download.jsp)
- **Download**: Under 'All data in BindingDB' 
- **File size**: ~1.42 GB
- **Placement**: Place downloaded file in `/data/` directory (create directory if needed)
- **Expected filename**: `BindingDB_All.tsv` 


## Tools Used

- **PyTorch**: Deep learning framework
- **RDKit**: Chemical informatics toolkit
- **scikit-learn**: Machine learning utilities
- **pandas**: Data manipulation
- **numpy**: Numerical computing
- **matplotlib**: Data visualization

## Project Structure

```
DrugBindingNNV2/
├── src/
│   ├── main.py              # Main execution script
│   ├── model.py             # Model architecture
│   ├── preprocessor.py      # Data preprocessing and feature engineering
│   └── training.py          # Training and evaluation functions
├── data/
│   └── BindingDB_All.tsv    # Dataset file
├── data_exploration.py      # Data exploration script
├── best_model.pth           # Trained model weights
└── README.md                # This file
```

## Getting Started

### Prerequisites

```bash
pip install torch pandas numpy scikit-learn matplotlib rdkit-pypi
```

### Usage

1. **Clone the repository**
```bash
git clone https://github.com/jpan05/DrugBindingNNV2.git
cd DrugBindingNNV2
```

2. **Run the main training script**
```bash
python src/main.py
```

## 📈 Model Performance

The model achieves competitive performance on drug-protein binding affinity prediction:
- **Training**: 50 epochs with early stopping
- **Optimization**: Adam optimizer with learning rate scheduling
- **Regularization**: Dropout layers to prevent overfitting
- **Evaluation**: Mean Squared Error (MSE) and R² score metrics

## Learning Outcomes

This project demonstrates:
- **Deep Learning**: Implementation of neural networks for regression tasks
- **Bioinformatics**: Processing molecular and protein data
- **Chemistry/Biology**: drug-protein interactions and structure
- **Data Science**: Data preprocessing pipelines
- **Machine Learning**: Model training, validation, and evaluation

## References

- [BindingDB](https://www.bindingdb.org/) - Database of measured binding affinities
- [RDKit](https://www.rdkit.org/) - Open-source cheminformatics toolkit
- [PyTorch](https://pytorch.org/) - Deep learning framework

## Author

**Jeffrey Pan** - [LinkedIn](https://www.linkedin.com/in/-jeffrey-pan/) - [GitHub](https://github.com/jpan05)



