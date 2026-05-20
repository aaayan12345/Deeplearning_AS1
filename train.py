import argparse
import os
import torch
import torch.nn as nn
import pandas as pd
from torch.utils.data import DataLoader
from torchvision import transforms
from torch.optim.lr_scheduler import CosineAnnealingLR
from datetime import datetime

from dataset import LeavesDataset
from model import MLP
from utils import plot_metrics


def get_args():
    p = argparse.ArgumentParser()
    p.add_argument('--data_root', default='leafdataset')
    p.add_argument('--epochs', type=int, default=20)
    p.add_argument('--batch_size', type=int, default=128)
    p.add_argument('--lr', type=float, default=1e-3)
    p.add_argument('--weight_decay', type=float, default=0)
    p.add_argument('--optimizer', default='adam', choices=['adam', 'sgd'])
    p.add_argument('--hidden_dim', type=int, default=512)
    p.add_argument('--num_layers', type=int, default=3)
    p.add_argument('--dropout', type=float, default=0.0)
    p.add_argument('--use_bn', action='store_true')
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--exp_name', default='exp')
    p.add_argument('--save_dir', default='experiments')
    return p.parse_args()


def accuracy(outputs, labels):
    return (outputs.argmax(1) == labels).float().mean().item()


def run_epoch(model, loader, criterion, optimizer, device, train=True):
    model.train() if train else model.eval()
    total_loss, total_acc = 0, 0
    with torch.set_grad_enabled(train):
        for imgs, labels in loader:
            imgs, labels = imgs.to(device), labels.to(device)
            out = model(imgs)
            loss = criterion(out, labels)
            if train:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            total_loss += loss.item()
            total_acc += accuracy(out, labels)
    n = len(loader)
    return total_loss / n, total_acc / n


def generate_submission(model, data_root, tf_test, device, save_path, idx_to_class):
    infer_ds = LeavesDataset(data_root, mode='infer', transforms=tf_test)
    infer_loader = DataLoader(infer_ds, batch_size=128, shuffle=False, num_workers=4)
    model.eval()
    rows = []
    with torch.no_grad():
        for imgs, paths in infer_loader:
            imgs = imgs.to(device)
            preds = model(imgs).argmax(1).cpu().tolist()
            for path, pred in zip(paths, preds):
                rows.append({'image': path, 'label': idx_to_class[pred]})
    pd.DataFrame(rows).to_csv(save_path, index=False)
    print(f'Submission saved to {save_path}')


def main():
    args = get_args()
    torch.manual_seed(args.seed)

    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    exp_tag = f'{args.exp_name}_{timestamp}'

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    tf_train = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.RandomCrop(224),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.4, hue=0.1),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    tf_test = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])

    train_ds = LeavesDataset(args.data_root, mode='train', transforms=tf_train)
    val_ds   = LeavesDataset(args.data_root, mode='valid', transforms=tf_test)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,  num_workers=4, pin_memory=True)
    val_loader   = DataLoader(val_ds,   batch_size=args.batch_size, shuffle=False, num_workers=4, pin_memory=True)

    num_classes = len(train_ds.class_to_idx)
    model = MLP(hidden_dim=args.hidden_dim, num_layers=args.num_layers,
                num_classes=num_classes, dropout=args.dropout, use_bn=args.use_bn).to(device)

    criterion = nn.CrossEntropyLoss()
    if args.optimizer == 'adam':
        optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    else:
        optimizer = torch.optim.SGD(model.parameters(), lr=args.lr, weight_decay=args.weight_decay, momentum=0.9)

    scheduler = CosineAnnealingLR(optimizer, T_max=args.epochs)

    train_losses, val_losses, train_accs, val_accs = [], [], [], []
    best_val_acc = 0.0

    os.makedirs(args.save_dir, exist_ok=True)

    for epoch in range(1, args.epochs + 1):
        tr_loss, tr_acc = run_epoch(model, train_loader, criterion, optimizer, device, train=True)
        vl_loss, vl_acc = run_epoch(model, val_loader,   criterion, optimizer, device, train=False)
        scheduler.step()
        train_losses.append(tr_loss); val_losses.append(vl_loss)
        train_accs.append(tr_acc);   val_accs.append(vl_acc)
        print(f'Epoch {epoch:3d} | train loss {tr_loss:.4f} acc {tr_acc:.4f} | val loss {vl_loss:.4f} acc {vl_acc:.4f}')

        if vl_acc > best_val_acc:
            best_val_acc = vl_acc
            torch.save(model.state_dict(), os.path.join(args.save_dir, f'{exp_tag}_best.pth'))

    plot_metrics(train_losses, val_losses, train_accs, val_accs, args.save_dir, exp_tag)
    print(f'\nBest val acc: {best_val_acc:.4f}')

    # Load best model and generate submission
    model.load_state_dict(torch.load(os.path.join(args.save_dir, f'{exp_tag}_best.pth')))
    submission_path = os.path.join(args.save_dir, f'{exp_tag}_submission.csv')
    generate_submission(model, args.data_root, tf_test, device, submission_path, train_ds.idx_to_class)


if __name__ == '__main__':
    main()

