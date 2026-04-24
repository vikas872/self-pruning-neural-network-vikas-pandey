import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader, Subset
import matplotlib.pyplot as plt
import numpy as np
import math
import os

class PrunableLinear(nn.Module):
    """
    A custom linear layer that includes a learnable gate parameter for self-pruning.
    """
    def __init__(self, in_features: int, out_features: int):
        super(PrunableLinear, self).__init__()
        self.in_features = in_features
        self.out_features = out_features
        
        # Standard weights and biases
        self.weight = nn.Parameter(torch.empty((out_features, in_features)))
        self.bias = nn.Parameter(torch.empty(out_features))
        
        # Learnable gate scores, same shape as weight
        self.gate_scores = nn.Parameter(torch.empty((out_features, in_features)))
        
        self.reset_parameters()

    def reset_parameters(self):
        # Standard PyTorch init for Linear layer
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        fan_in, _ = nn.init._calculate_fan_in_and_fan_out(self.weight)
        bound = 1 / math.sqrt(fan_in) if fan_in > 0 else 0
        nn.init.uniform_(self.bias, -bound, bound)
        
        # Initialize gate scores to a positive value 
        # so that sigmoid(3.0) ~ 0.95, meaning all weights start fully active.
        nn.init.constant_(self.gate_scores, 3.0)

    def forward(self, x):
        # Turn gate scores into values between 0 and 1
        gates = torch.sigmoid(self.gate_scores)
        
        # Calculate pruned weights
        pruned_weights = self.weight * gates
        
        # Perform standard linear operation
        return F.linear(x, pruned_weights, self.bias)


class SelfPruningMLP(nn.Module):
    """
    A simple feed-forward neural network for CIFAR-10 classification using PrunableLinear layers.
    CIFAR-10 images are 3x32x32 = 3072 features.
    """
    def __init__(self, input_size=3072, hidden_sizes=[512, 256], num_classes=10):
        super(SelfPruningMLP, self).__init__()
        
        self.flatten = nn.Flatten()
        
        self.fc1 = PrunableLinear(input_size, hidden_sizes[0])
        self.fc2 = PrunableLinear(hidden_sizes[0], hidden_sizes[1])
        self.fc3 = PrunableLinear(hidden_sizes[1], num_classes)

    def forward(self, x):
        x = self.flatten(x)
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = self.fc3(x)
        return x

def calculate_sparsity_loss(model: nn.Module):
    """
    Calculates the L1 norm of all gates across the entire network.
    """
    sparsity_loss = 0.0
    for module in model.modules():
        if isinstance(module, PrunableLinear):
            gates = torch.sigmoid(module.gate_scores)
            # L1 norm of positive values is just their sum
            sparsity_loss += torch.sum(gates)
    return sparsity_loss

def calculate_sparsity_level(model: nn.Module, threshold: float = 1e-2):
    """
    Calculates the percentage of weights whose gate value is below the threshold.
    """
    total_weights = 0
    pruned_weights = 0
    
    with torch.no_grad():
        for module in model.modules():
            if isinstance(module, PrunableLinear):
                gates = torch.sigmoid(module.gate_scores)
                pruned_weights += torch.sum(gates < threshold).item()
                total_weights += gates.numel()
                
    return (pruned_weights / total_weights) * 100.0 if total_weights > 0 else 0.0

def train_and_evaluate(lmbda: float, epochs: int = 5, batch_size: int = 128, device_str: str = 'cpu'):
    print(f"\n{'='*50}\nTraining model with lambda = {lmbda}\n{'='*50}")
    
    device = torch.device(device_str)
    
    # Data Loading
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
    ])
    
    trainset = torchvision.datasets.CIFAR10(root='./data', train=True, download=True, transform=transform)
    testset = torchvision.datasets.CIFAR10(root='./data', train=False, download=True, transform=transform)
    
    trainloader = DataLoader(trainset, batch_size=batch_size, shuffle=True, num_workers=2)
    testloader = DataLoader(testset, batch_size=batch_size, shuffle=False, num_workers=2)
    
    # Model Setup
    model = SelfPruningMLP().to(device)
    criterion = nn.CrossEntropyLoss()
    
    # Use separate learning rates for weights and gates
    gate_params = [p for n, p in model.named_parameters() if 'gate_scores' in n]
    weight_params = [p for n, p in model.named_parameters() if 'gate_scores' not in n]
    
    optimizer = optim.Adam([
        {'params': weight_params, 'lr': 0.001},
        {'params': gate_params, 'lr': 0.05}
    ])
    
    for epoch in range(epochs):
        model.train()
        running_loss = 0.0
        running_cls_loss = 0.0
        running_sparsity_loss = 0.0
        
        for i, data in enumerate(trainloader, 0):
            inputs, labels = data
            inputs, labels = inputs.to(device), labels.to(device)
            
            optimizer.zero_grad()
            
            outputs = model(inputs)
            
            # Calculate Losses
            cls_loss = criterion(outputs, labels)
            sparsity_loss = calculate_sparsity_loss(model)
            
            total_loss = cls_loss + lmbda * sparsity_loss
            
            total_loss.backward()
            optimizer.step()
            
            running_loss += total_loss.item()
            running_cls_loss += cls_loss.item()
            running_sparsity_loss += sparsity_loss.item()
            
        # Evaluation at end of epoch
        sparsity_level = calculate_sparsity_level(model)
        print(f"Epoch {epoch+1}/{epochs} | "
              f"Total Loss: {running_loss/len(trainloader):.4f} | "
              f"Cls Loss: {running_cls_loss/len(trainloader):.4f} | "
              f"Sparsity Loss: {running_sparsity_loss/len(trainloader):.4f} | "
              f"Sparsity: {sparsity_level:.2f}%")
              
    # Final Test Accuracy
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for data in testloader:
            inputs, labels = data
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
            
    test_accuracy = 100 * correct / total
    final_sparsity = calculate_sparsity_level(model)
    
    print(f"Result for lambda {lmbda}: Test Accuracy: {test_accuracy:.2f}%, Sparsity Level: {final_sparsity:.2f}%")
    return model, test_accuracy, final_sparsity

def plot_gate_distribution(model: nn.Module, save_path: str):
    """
    Extracts all gate values from the model and plots a histogram.
    """
    all_gates = []
    with torch.no_grad():
        for module in model.modules():
            if isinstance(module, PrunableLinear):
                gates = torch.sigmoid(module.gate_scores).cpu().numpy().flatten()
                all_gates.extend(gates.tolist())
                
    plt.figure(figsize=(10, 6))
    plt.hist(all_gates, bins=50, color='skyblue', edgecolor='black')
    plt.title('Distribution of Gate Values after Training')
    plt.xlabel('Gate Value (0 = Pruned, 1 = Kept)')
    plt.ylabel('Frequency')
    plt.yscale('log') # Log scale helps see the distribution better when there's a huge spike at 0
    plt.grid(axis='y', alpha=0.75)
    plt.savefig(save_path)
    plt.close()
    print(f"Gate distribution plot saved to {save_path}")

if __name__ == '__main__':
    # Define experiment lambdas
    lambdas = [0.0, 1e-6, 1e-5, 1e-4]
    epochs = 15
    
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")
    
    results = []
    best_model = None
    best_lambda = None
    highest_sparsity_acceptable = 0.0
    
    for lmbda in lambdas:
        model, acc, sparsity = train_and_evaluate(lmbda, epochs=epochs, device_str=device)
        results.append({'Lambda': lmbda, 'Accuracy': acc, 'Sparsity': sparsity})
        
        # Consider "best model" as the one with high sparsity but accuracy > 40% (for MLP on CIFAR)
        # or simply the highest non-zero lambda if accuracy isn't completely destroyed
        if lmbda > 0 and sparsity > highest_sparsity_acceptable:
            highest_sparsity_acceptable = sparsity
            best_model = model
            best_lambda = lmbda
            
    if best_model is None and results:
        best_model = model # default to last trained
        
    print("\n--- Final Results Summary ---")
    print(f"{'Lambda':<15} | {'Test Accuracy (%)':<20} | {'Sparsity Level (%)':<20}")
    print("-" * 60)
    for res in results:
        print(f"{res['Lambda']:<15} | {res['Accuracy']:<20.2f} | {res['Sparsity']:<20.2f}")
        
    if best_model:
        plot_gate_distribution(best_model, 'gate_distribution.png')
