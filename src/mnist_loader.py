import torch
from torchvision.datasets import MNIST
from torchvision import transforms
from torch.utils.data import Dataset

class MNISTDataset(Dataset):
    """
    Custom wrapper around torchvision's MNIST that flattens images
    and subsets the dataset for faster unlearning demonstrations.
    """
    def __init__(self):
        # Flatten 28x28 images to 784-dim vectors
        transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Lambda(lambda x: torch.flatten(x))
        ])
        
        # Download and load the data
        self.ds = MNIST(root='./data', train=True, download=True, transform=transform)

    def __len__(self):
        return len(self.ds)

    def __getitem__(self, idx):
        return self.ds[idx]
