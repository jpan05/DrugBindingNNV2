from preprocessor import Preprocessor
from model import Model
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import mean_squared_error, r2_score
import matplotlib.pyplot as plt
import numpy as np

def train_model(model, train_loader, val_loader, epochs=100, lr=0.005, device='cpu'):
    """
    Train the neural network model with early stopping and learning rate scheduling.
    
    Args:
        model: PyTorch neural network model
        train_loader: DataLoader for training data
        val_loader: DataLoader for validation data
        epochs (int): Maximum number of training epochs (default: 100)
        lr (float): Learning rate (default: 0.005)
        device (str): Device to train on ('cpu' or 'cuda')
    
    Returns:
        tuple: (trained_model, train_losses, val_losses)
    """

    model = model.to(device)
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=10)

    #training loss per epoch
    train_losses = []

    #validation loss per epoch
    val_losses = []

    best_val_loss = float('inf')
    patience_counter = 0

    #looping through each epoch
    for epoch in range(epochs):
        model.train()

        #record the loss for this epoch
        train_loss = 0.0
        
        #looping through each batch
        for batch_features, batch_labels in train_loader:
            batch_features = batch_features.to(device)
            batch_labels = batch_labels.to(device)
            
            #clear grad
            optimizer.zero_grad()

            predictions = model(batch_features)
            loss = criterion(predictions.squeeze(), batch_labels) #(prediction, actual)
            
            # Check for NaN values
            if torch.isnan(loss):
                print(f"NaN loss detected! Predictions: {predictions[:5]}, Labels: {batch_labels[:5]}")
                continue
                
            loss.backward()
            optimizer.step()

            #accumulate the train loss to average later
            train_loss += loss.item()
        
        #model validation
        model.eval()
        val_loss = 0.0

        with torch.no_grad():
            for batch_features, batch_labels in val_loader:
                batch_features = batch_features.to(device)
                batch_labels = batch_labels.to(device)

                predictions = model(batch_features)
                loss = criterion(predictions.squeeze(), batch_labels)
                #accumulate the validation loss to average later
                val_loss += loss.item()
            
        avg_train_loss = train_loss / len(train_loader) #divide by number of batches
        avg_val_loss = val_loss / len(val_loader)

        train_losses.append(avg_train_loss)
        val_losses.append(avg_val_loss)

        scheduler.step(avg_train_loss)

        if best_val_loss is None or val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            patience_counter = 0
            torch.save(model.state_dict(), 'best_model.pth') #save the model
        else:
            patience_counter += 1
        
        if epoch % 10 == 0:
            print(f'Epoch {epoch}: Train loss = {avg_train_loss:.4f}, Val Loss = {avg_val_loss:.4f}')
        
        if patience_counter >=20:
            print('Early stopping at epoch: ', epoch)
            break
        
    # Load best model if it exists, otherwise keep current model
    try:
        model.load_state_dict(torch.load('best_model.pth'))
    except FileNotFoundError:
        print("No best model saved, keeping current model")
    
    return model, train_losses, val_losses

def evaluate_model(model, test_loader, device='cpu'):
    """
    Evaluate the trained model on test data.
    
    Args:
        model: Trained PyTorch model
        test_loader: DataLoader for test data
        device (str): Device to run evaluation on
    
    Returns:
        tuple: (predictions, actual_labels, mse_score, r2_score)
    """

    model.eval()
    predictions=[] 
    labels=[]

    with torch.no_grad():
        for batch_features, batch_labels in test_loader:
            batch_features = batch_features.to(device)
            batch_predictions = model(batch_features)

            predictions.extend(batch_predictions.squeeze().cpu().numpy())
            labels.extend(batch_labels.cpu().numpy())

    predictions = np.array(predictions)
    labels = np.array(labels)

    mse = mean_squared_error(labels, predictions)
    r2 = r2_score(labels, predictions)

    return predictions, labels, mse, r2

def plot_training_history(train_losses, val_losses):
    """
    Plot training and validation loss curves.

    Args:
        train_losses (list): Training loss values per epoch
        val_losses (list): Validation loss values per epoch
    """
    plt.figure(figsize=(10,5))
    plt.subplot(1, 2, 1)
    plt.plot(train_losses, label='Training Loss')
    plt.plot(val_losses, label='Validation Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('Training history')
    plt.legend()
    
    plt.tight_layout()
    plt.show()




