import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
from signet import SigNet

# Training script (CEDAR dataset)
# 55 signers * 24 genuine + 24 forged = 2640 signature pairs total

class ContrastiveLoss(nn.Module):
    def __init__(self, margin=0.5):
        super(ContrastiveLoss, self).__init__()
        self.margin = margin

    def forward(self, cosine_score, label):
        # label: 1 for similar (genuine), 0 for dissimilar (forged)
        # D = 1 - cosine_similarity
        D = 1 - cosine_score
        loss = (1 - label) * 0.5 * D**2 + label * 0.5 * torch.clamp(self.margin - D, min=0.0)**2
        return loss.mean()

class CEDARDataset(Dataset):
    def __init__(self, root_dir):
        self.root_dir = root_dir
        self.org_dir = os.path.join(root_dir, 'full_org')
        self.forg_dir = os.path.join(root_dir, 'full_forg')
        self.transform = transforms.Compose([
            transforms.Resize((155, 220)),
            transforms.Grayscale(),
            transforms.ToTensor() # already scales to [0,1]
        ])
        
        self.pairs = []
        
        print("Parsing CEDAR dataset...")
        # 55 signers
        for i in range(1, 56):
            # 24 samples per signer
            org_imgs = [os.path.join(self.org_dir, f"original_{i}_{j}.png") for j in range(1, 25)]
            forg_imgs = [os.path.join(self.forg_dir, f"forgeries_{i}_{j}.png") for j in range(1, 25)]
            
            # Filter ones that actually exist
            org_imgs = [path for path in org_imgs if os.path.exists(path)]
            forg_imgs = [path for path in forg_imgs if os.path.exists(path)]
            
            if not org_imgs:
                continue
                
            # Create 24 genuine pairs (label = 1)
            # Match 1st against 2nd, 2nd against 3rd, etc.
            for j in range(len(org_imgs) - 1):
                self.pairs.append((org_imgs[j], org_imgs[j+1], 1.0))
            self.pairs.append((org_imgs[-1], org_imgs[0], 1.0)) # wrap around to get 24th pair
                
            # Create 24 forged pairs (label = 0)
            # Match 1st org against all 24 forged
            for j in range(len(forg_imgs)):
                self.pairs.append((org_imgs[0], forg_imgs[j], 0.0))

        print(f"Total pairs created: {len(self.pairs)}")

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        img1_path, img2_path, label = self.pairs[idx]
        
        img1 = Image.open(img1_path).convert('L') # Convert to grayscale early just in case
        img2 = Image.open(img2_path).convert('L')
        
        if self.transform:
            img1 = self.transform(img1)
            img2 = self.transform(img2)
            
        return img1, img2, torch.tensor(label, dtype=torch.float32)

def train():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    model = SigNet().to(device)
    
    criterion = ContrastiveLoss()
    optimizer = optim.Adam(model.parameters(), lr=1e-4, weight_decay=5e-4)
    
    dataset_path = 'signatures/'
    if not os.path.exists(os.path.join(dataset_path, 'full_org')):
        print(f"ERROR: Dataset not found at {dataset_path}. Please download and extract it first.")
        return
        
    dataset = CEDARDataset(dataset_path)
    # Split into train and test sets
    train_size = int(0.8 * len(dataset))
    test_size = len(dataset) - train_size
    train_dataset, test_dataset = torch.utils.data.random_split(dataset, [train_size, test_size])
    
    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)
    
    best_val_loss = float('inf')
    epochs = 50
    
    for epoch in range(epochs):
        model.train()
        total_train_loss = 0
        
        for batch_idx, (img1, img2, label) in enumerate(train_loader):
            img1, img2, label = img1.to(device), img2.to(device), label.to(device)
            
            optimizer.zero_grad()
            score = model(img1, img2)
            loss = criterion(score, label)
            
            loss.backward()
            optimizer.step()
            total_train_loss += loss.item()
            
        avg_train_loss = total_train_loss / len(train_loader)
        
        # Validation
        model.eval()
        total_val_loss = 0
        correct = 0
        total = 0
        
        with torch.no_grad():
            for img1, img2, label in test_loader:
                img1, img2, label = img1.to(device), img2.to(device), label.to(device)
                score = model(img1, img2)
                loss = criterion(score, label)
                total_val_loss += loss.item()
                
                # Check accuracy based on distance (D)
                # D = 1 - cosine_sim. If D < margin, we say they match.
                # cosine = 1 means same, label = 1.
                predictions = (score > 0.5).float() # threshold at 0.5 cosine similarity
                correct += (predictions == label).sum().item()
                total += label.size(0)
                
        avg_val_loss = total_val_loss / len(test_loader)
        accuracy = (correct / total) * 100
        
        print(f"Epoch {epoch+1}/{epochs} | Train Loss: {avg_train_loss:.4f} | Val Loss: {avg_val_loss:.4f} | Val Accuracy: {accuracy:.2f}%")
        
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            torch.save(model.state_dict(), 'signet_weights.pth')
            print(f"--> Saved new best model at epoch {epoch+1}")
            
    print("Training complete! Best model saved to 'models/signet_weights.pth'")

if __name__ == "__main__":
    train()
