import torch
import torch.nn as nn
import torch.nn.functional as F

class SigNet(nn.Module):
    """
    Siamese CNN for signature verification.
    Takes two signature images, produces embeddings,
    returns cosine similarity score.
    """
    def __init__(self):
        super(SigNet, self).__init__()
        # Feature extractor (shared weights — same network used for both inputs)
        # Conv block 1: Conv2d(1, 96, kernel=11, stride=1) -> ReLU -> MaxPool(3,2)
        self.conv1 = nn.Conv2d(1, 96, kernel_size=11, stride=1)
        self.pool1 = nn.MaxPool2d(kernel_size=3, stride=2)
        
        # Conv block 2: Conv2d(96, 256, kernel=5, padding=2) -> ReLU -> MaxPool(3,2)
        self.conv2 = nn.Conv2d(96, 256, kernel_size=5, padding=2)
        self.pool2 = nn.MaxPool2d(kernel_size=3, stride=2)
        
        # Conv block 3: Conv2d(256, 384, kernel=3, padding=1) -> ReLU
        self.conv3 = nn.Conv2d(256, 384, kernel_size=3, padding=1)
        
        # Conv block 4: Conv2d(384, 256, kernel=3, padding=1) -> ReLU -> MaxPool(3,2)
        self.conv4 = nn.Conv2d(384, 256, kernel_size=3, padding=1)
        self.pool4 = nn.MaxPool2d(kernel_size=3, stride=2)
        
        # Input size is 155x220
        # After conv1: 145x210 -> maxpool: 71x104
        # After conv2: 71x104 -> maxpool: 34x51
        # After conv3: 34x51
        # After conv4: 34x51 -> maxpool: 16x24
        
        # FC1: Linear(256*16*24, 1024) -> ReLU -> Dropout(0.5)
        # Assuming the exact sizes after pooling might differ slightly depending on exact padding, 
        # let's calculate based on standard formulas or use an adaptive pool for robustness
        self.adaptive_pool = nn.AdaptiveAvgPool2d((6, 6))
        # Now it will be 256*6*6
        
        self.fc1 = nn.Linear(256*6*6, 1024)
        self.dropout = nn.Dropout(0.5)
        
        # FC2: Linear(1024, 128) - embedding vector
        self.fc2 = nn.Linear(1024, 128)
        
    def forward_one(self, x):
        # Pass a single image through the feature extractor
        x = F.relu(self.conv1(x))
        x = self.pool1(x)
        
        x = F.relu(self.conv2(x))
        x = self.pool2(x)
        
        x = F.relu(self.conv3(x))
        
        x = F.relu(self.conv4(x))
        x = self.pool4(x)
        
        x = self.adaptive_pool(x)
        x = x.view(x.size(0), -1) # Flatten
        
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.fc2(x)
        
        # Return 128-dim embedding vector
        return x

    def forward(self, x1, x2):
        # Get embeddings for both images
        e1 = self.forward_one(x1)
        e2 = self.forward_one(x2)
        # Return cosine similarity
        return F.cosine_similarity(e1, e2)
        
