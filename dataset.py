import torch
import torch.nn as nn
import pandas as pd
import numpy as np
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
import os
from tqdm import tqdm


class LeavesDataset(Dataset):
    """Custom Leaves Dataset class"""

    def __init__(self, root, mode='train', train_ratio=0.8, transforms=None):
        self.root = root
        self.mode = mode
        self.transforms = transforms

        # Build label mapping from train.csv
        train_df = pd.read_csv(os.path.join(self.root, 'train.csv'))
        self.unique_labels = sorted(set(train_df['label']))
        self.class_to_idx = {label: idx for idx, label in enumerate(self.unique_labels)}
        self.idx_to_class = {idx: label for label, idx in self.class_to_idx.items()}

        if mode == 'infer':
            # Use test.csv (no labels)
            test_df = pd.read_csv(os.path.join(self.root, 'test.csv'))
            self.images = test_df['image'].values
            self.labels = None
        else:
            # Split train.csv into train/valid
            total = len(train_df)
            train_len = int(total * train_ratio)
            if mode == 'train':
                self.images = train_df['image'][:train_len].values
                self.labels = train_df['label'][:train_len].values
            elif mode == 'valid':
                self.images = train_df['image'][train_len:].values
                self.labels = train_df['label'][train_len:].values
            else:
                raise ValueError('mode must be train, valid, or infer')

        print(f'Finished loading {mode} set: {len(self.images)} samples')

    def __getitem__(self, index):
        img_path = os.path.join(self.root, self.images[index])
        image = Image.open(img_path).convert('RGB')
        if self.transforms is not None:
            image = self.transforms(image)
        if self.labels is None:
            return image, self.images[index]  # infer mode: return path as label
        return image, self.class_to_idx[self.labels[index]]

    def __len__(self):
        """Return dataset size"""
        return len(self.images)


if __name__=='__main__':
    # Data paths and parameters
    root = 'dataset'
    batch_size = 128

    # Define transforms outside the class
    transforms_train = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                            std=[0.229, 0.224, 0.225])
    ])

    transforms_test = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                            std=[0.229, 0.224, 0.225])
    ])

    # Create datasets
    train_dataset = LeavesDataset(root, mode='train', transforms=transforms_train)
    val_dataset = LeavesDataset(root, mode='valid', transforms=transforms_test)
    test_dataset = LeavesDataset(root, mode='test', transforms=transforms_test)

    # Create data loaders
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, 
                            num_workers=4, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False,
                        num_workers=4, pin_memory=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False,
                            num_workers=4, pin_memory=True)

    # Check dataset
    print(f"Train batches: {len(train_loader)}")
    print(f"Valid batches: {len(val_loader)}")
    print(f"Test batches: {len(test_loader)}")
    print(f"Number of classes: {len(train_dataset.class_to_idx)}")