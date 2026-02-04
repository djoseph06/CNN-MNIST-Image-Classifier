import ssl
import certifi

def _patched_https_context():
    return ssl.create_default_context(cafile=certifi.where())

ssl._create_default_https_context = _patched_https_context

#import dependencies
import torch
import torch.nn as nn
from torch.optim import Adam
from torch.utils.data import DataLoader
from torchvision import datasets
from torchvision.transforms import ToTensor

#Get data
train = datasets.MNIST(root = "data", train = True, download = True, transform = ToTensor())
dataset = DataLoader(train, 32, shuffle=True)

# Image Classifier Neural network
class ImageClassifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = nn.Sequential(
            nn.Conv2d(1, 32, (3,3)),
            nn.ReLU(),
            nn.Conv2d(32, 64, (3,3)),
            nn.ReLU(),
            nn.Conv2d(64, 64, (3,3)),
            nn.ReLU(),
            nn.Flatten(),
            # Each 3x3 conv reduces height and width by 2.
            # Three conv layers → total reduction of 6 (28 → 22).
            nn.Linear(64 * (28-6) * (28-6), 10)
        )
    def forward(self, x):
        return self.model(x)

# Instance of the neural network, loss, optimizer
device = "cuda" if torch.cuda.is_available() else "cpu"
clf = ImageClassifier().to(device)
opt = Adam(clf.parameters(), lr=1e-3)
loss_fn = nn.CrossEntropyLoss()

clf.train()
#Training flow
if __name__ == "__main__":
    for epoch in range(10):
        print(f"Starting epoch {epoch}")
        for batch in dataset:
            X,y = batch
            X, y = X.to(device), y.to(device)
            yhat = clf(X)
            loss = loss_fn(yhat, y)

            # Apply Backprop
            opt.zero_grad()
            loss.backward()
            opt.step()

        print(f"Epoch: {epoch}, Loss is {loss.item()}")

    with  open('model_state.pt', 'wb') as f:
         torch.save(clf.state_dict(), f)

test = datasets.MNIST(
    root="data", train=False, download=True, transform=ToTensor()
)
test_loader = DataLoader(test, batch_size=32)

clf.eval()
correct = 0
total = 0

with torch.no_grad():
    for X, y in test_loader:
        X, y = X.to(device), y.to(device)
        outputs = clf(X)
        preds = outputs.argmax(dim=1)
        correct += (preds == y).sum().item()
        total += y.size(0)

print(f"Test accuracy: {correct / total:.4f}")








