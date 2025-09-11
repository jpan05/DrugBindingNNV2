from preprocessor import Preprocessor
from sklearn.model_selection import train_test_split
import pandas as pd
import torch
from torch.utils.data import DataLoader, TensorDataset
from model import Model
from training import train_model, evaluate_model, plot_training_history

def main():
    """
    Main entry point to the program. 
    """
    print("Loading Data...")

    EPOCHS = 50

    df = pd.read_csv('data/BindingDB_All.tsv', nrows=500000, sep='\t')

    preprocessor = Preprocessor()

    #training, validation, and evaluation splits
    df_train, df_temp = train_test_split(df, test_size=0.5, random_state=42)
    df_val, df_test = train_test_split(df_temp, test_size=0.5, random_state=42)

    X_train, y_train = preprocessor.preprocess_data(df_train, fit_scaler=True)

    X_val, y_val = preprocessor.preprocess_data(df_val, fit_scaler=False)
    X_test, y_test = preprocessor.preprocess_data(df_test, fit_scaler=False)    
    
    X_train_tensor = torch.FloatTensor(X_train)
    X_val_tensor = torch.FloatTensor(X_val)
    X_test_tensor = torch.FloatTensor(X_test)

    y_train_tensor = torch.FloatTensor(y_train)
    y_val_tensor = torch.FloatTensor(y_val)
    y_test_tensor = torch.FloatTensor(y_test)
    
    batch_size = 64
    train_dataset = TensorDataset(X_train_tensor, y_train_tensor)
    val_dataset = TensorDataset(X_val_tensor, y_val_tensor)
    test_dataset = TensorDataset(X_test_tensor, y_test_tensor)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size)
    test_loader = DataLoader(test_dataset, batch_size=batch_size)

    input_size = X_train.shape[1] 
    model = Model(input_size)

    #TRAIN MODEL
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model, train_losses, val_losses = train_model(model, train_loader, val_loader, epochs=EPOCHS, device=device)

    predictions, targets, mse, r2 = evaluate_model(model, test_loader, device)
    print(f"Test MSE: {mse:.4f}")
    print(f"Test R²: {r2:.4f}")

    plot_training_history(train_losses, val_losses)

if __name__ == "__main__":
    main()



