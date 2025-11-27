import numpy as np
import pandas as pd
import torch.nn as nn
import torch
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader, TensorDataset


well_data = pd.read_csv('well_data.csv')
print(well_data.head())

test_data = well_data[1500:2000]
train_data = well_data.drop(test_data.index)

y_test = test_data['QTOT'].values
y_train = train_data['QTOT'].values

random_seed = 12345
torch.manual_seed(random_seed)

def create_rand_val_set(data, val_size=0.2):
    """Creates a random validation set from the training data."""
    val_indices = np.random.choice(data.index, size=int(len(data) * val_size), replace=False)
    val_data = data.loc[val_indices]
    train_data = data.drop(val_indices)
    return train_data, val_data

train_data, val_data = create_rand_val_set(train_data)




class DeepRegressionNN(torch.nn.Module):
    def __init__(self, input_dim, hidden_dim, num_layers, output_dim=1):
        super().__init__()
        layers = []
        layer = nn.Linear(input_dim, hidden_dim)
        # layer.weight.data = torch.randn(hidden_dim, input_dim) * 0.01
        # layer.bias.data.fill_(0.0)
        layers.append(layer)
        layers.append(nn.ReLU())
        
        for layer in range(num_layers - 1):
            layer = nn.Linear(hidden_dim, hidden_dim)
            # layer.weight.data = torch.randn(hidden_dim, hidden_dim) * 0.01  # Small random weights initialization
            # layer.bias.data.fill_(0.0)  # Zero biases initialization
            layers.append(layer)
            layers.append(nn.ReLU())
        layer = nn.Linear(hidden_dim, output_dim)
        # layer.weight.data = torch.randn(output_dim, hidden_dim) * 0.01
        # layer.bias.data.fill_(0.0)
        layers.append(layer)
        self.model = nn.Sequential(*layers)

    def forward(self, x):
        return self.model(x)

# Example: 50 layers



def train(net: torch.nn.Module)-> torch.nn.Module: 
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-4)
    num_epochs = 100
    inputs = torch.from_numpy(train_data[['CHK', 'PWH', 'PDC', 'TWH', 'FGAS', 'FOIL']].values).float()
    targets = torch.tensor(train_data['QTOT'].values, dtype=torch.float32).view(-1, 1)
    
    train_dataset = TensorDataset(inputs, targets)
    train_loader = DataLoader(train_dataset, batch_size=10, shuffle=True)

    
    prev_val_loss = float('inf')
    patience = 5
    val_losses = []
    train_losses = []
    for epoch in range(num_epochs):
        for inputs, targets in train_loader:
            #input = input.unsqueeze(0)
            model.train()
        
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            loss.backward()
            optimizer.step()

        val_loss = validate(model)
        
        if val_loss > prev_val_loss:
            patience -= 1
            if patience == 0:
                print("Early stopping triggered")
                break
        else:
            patience = 5
            prev_val_loss = val_loss

        if (epoch+1) % 1 == 0:
            print(f'Epoch [{epoch+1}/{num_epochs}], Loss: {loss.item():.4f}')
        val_losses.append(val_loss)
        train_losses.append(loss.item())
    plot_training_validation_loss(train_losses, val_losses)    
        
        
    return net

def validate(net: torch.nn.Module)-> float:
    net.eval()
    inputs = torch.tensor(val_data[['CHK', 'PWH', 'PDC', 'TWH', 'FGAS', 'FOIL']].values, dtype=torch.float32)
    targets = torch.tensor(val_data['QTOT'].values, dtype=torch.float32).view(-1, 1)
    outputs = net(inputs)
    mse_val = torch.mean(torch.pow(outputs - targets, 2))
    print("MSE on Validation Set: ", mse_val.item())
    
    mae_val = torch.mean(torch.abs(outputs - targets))
    #print("MAE on Validation Set: ", mae_val.item())

    mape_val = torch.mean(torch.abs((outputs - targets) / targets)) * 100
    #print("MAPE on Validation Set: ", mape_val.item())

    return mse_val.item()

def test(net: torch.nn.Module) -> torch.nn.Module:
    net.eval()
    inputs = torch.tensor(test_data[['CHK', 'PWH', 'PDC', 'TWH', 'FGAS', 'FOIL']].values, dtype=torch.float32)
    targets = torch.tensor(test_data['QTOT'].values, dtype=torch.float32).view(-1, 1)

    with torch.no_grad():
        outputs = net(inputs)
        criterion = nn.MSELoss()
        loss = criterion(outputs, targets)
    
    print(f'Test Loss: {loss.item():.4f}')
    return outputs


def plot_training_validation_loss(train_losses, val_losses):
    epochs = range(1, len(train_losses) + 1)
    plt.figure(figsize=(10, 5))
    plt.plot(epochs, train_losses, label='Training Loss', color='blue')
    plt.plot(epochs, val_losses, label='Validation Loss', color='orange')
    plt.title('Training and Validation Loss over Epochs')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.legend()
    plt.show()

model = DeepRegressionNN(input_dim=6, hidden_dim=50, num_layers=2)
pred_train = train(model)
pred_val = test(model)

plt.figure(figsize=(16,9))
plt.plot(y_test, label='Actual QTOT', color='blue')
plt.plot(pred_val.numpy(), label='Predicted QTOT', color='red')
plt.title('Actual vs Predicted QTOT on Test Data')
plt.xlabel('Sample Index')
plt.ylabel('QTOT')
plt.legend()
plt.show()
