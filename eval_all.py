"""Evaluate all saved .pth models on validation set and generate missing submission CSVs."""
import os, sys, torch, pandas as pd
from torch.utils.data import DataLoader
from torchvision import transforms
sys.path.insert(0, '/root/assignment_1')
from dataset import LeavesDataset
from model import MLP

DATA_ROOT = '/root/assignment_1/leafdataset'
EXP_DIR   = '/root/assignment_1/experiments'
DEVICE    = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

tf_test = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

val_ds  = LeavesDataset(DATA_ROOT, mode='valid', transforms=tf_test)
val_loader = DataLoader(val_ds, batch_size=256, shuffle=False, num_workers=4)
infer_ds = LeavesDataset(DATA_ROOT, mode='infer', transforms=tf_test)
infer_loader = DataLoader(infer_ds, batch_size=256, shuffle=False, num_workers=4)
idx_to_class = val_ds.idx_to_class
num_classes = len(idx_to_class)

# Model configs inferred from filename
CONFIGS = {
    'baseline':                          dict(hidden_dim=512,  num_layers=3, dropout=0.0, use_bn=False),
    'bn_baseline':                       dict(hidden_dim=512,  num_layers=3, dropout=0.0, use_bn=True),
    'bn_dim1024':                        dict(hidden_dim=1024, num_layers=3, dropout=0.0, use_bn=True),
    'bn_dim1024_l5':                     dict(hidden_dim=1024, num_layers=5, dropout=0.0, use_bn=True),
    'bn_dim1024_l5_cos_e100':            dict(hidden_dim=1024, num_layers=5, dropout=0.0, use_bn=True),
    'bn_dim1024_l5_cos_e150':            dict(hidden_dim=1024, num_layers=5, dropout=0.0, use_bn=True),
    'bn_dim1024_l5_do02_wd_cos_e100':    dict(hidden_dim=1024, num_layers=5, dropout=0.2, use_bn=True),
    'bn_dim1024_l6_cos_e100':            dict(hidden_dim=1024, num_layers=6, dropout=0.0, use_bn=True),
    'bn_dim2048_l5_cos_e100':            dict(hidden_dim=2048, num_layers=5, dropout=0.0, use_bn=True),
    'bn_dropout0.3':                     dict(hidden_dim=512,  num_layers=3, dropout=0.3, use_bn=True),
    'bn_layers5':                        dict(hidden_dim=512,  num_layers=5, dropout=0.0, use_bn=True),
    'bn_lr3e4_e50':                      dict(hidden_dim=512,  num_layers=3, dropout=0.0, use_bn=True),
    'bn_wd1e4':                          dict(hidden_dim=512,  num_layers=3, dropout=0.0, use_bn=True),
    'dropout_0.3':                       dict(hidden_dim=512,  num_layers=3, dropout=0.3, use_bn=False),
    'dropout_0.5':                       dict(hidden_dim=512,  num_layers=3, dropout=0.5, use_bn=False),
    'wd_1e4':                            dict(hidden_dim=512,  num_layers=3, dropout=0.0, use_bn=False),
    'aug_cos_e100':                      dict(hidden_dim=1024, num_layers=5, dropout=0.0, use_bn=True),
}

def get_config(pth_name):
    stem = pth_name.replace('_best.pth', '').replace('.pth', '')
    # strip timestamp suffix like _20260407_174221
    import re
    stem = re.sub(r'_\d{8}_\d{6}$', '', stem)
    return CONFIGS.get(stem)

def eval_model(model, loader):
    model.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for imgs, labels in loader:
            imgs, labels = imgs.to(DEVICE), labels.to(DEVICE)
            preds = model(imgs).argmax(1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)
    return correct / total

def gen_submission(model, save_path):
    model.eval()
    rows = []
    with torch.no_grad():
        for imgs, paths in infer_loader:
            imgs = imgs.to(DEVICE)
            preds = model(imgs).argmax(1).cpu().tolist()
            for path, pred in zip(paths, preds):
                rows.append({'image': path, 'label': idx_to_class[pred]})
    pd.DataFrame(rows).to_csv(save_path, index=False)
    print(f'  -> submission saved: {save_path}')

results = []
for fname in sorted(os.listdir(EXP_DIR)):
    if not fname.endswith('.pth'):
        continue
    cfg = get_config(fname)
    if cfg is None:
        print(f'SKIP (no config): {fname}')
        continue
    pth_path = os.path.join(EXP_DIR, fname)
    model = MLP(num_classes=num_classes, **cfg).to(DEVICE)
    model.load_state_dict(torch.load(pth_path, map_location=DEVICE))
    val_acc = eval_model(model, val_loader)
    print(f'{fname}: val_acc={val_acc:.4f}')

    # Generate submission if missing
    import re
    stem = fname.replace('_best.pth', '').replace('.pth', '')
    sub_path = os.path.join(EXP_DIR, f'{stem}_submission.csv')
    if not os.path.exists(sub_path):
        gen_submission(model, sub_path)

    results.append((val_acc, fname, sub_path))

results.sort(reverse=True)
print('\n=== RANKING ===')
for acc, name, sub in results:
    print(f'{acc:.4f}  {name}')
print(f'\nBest: {results[0][1]} -> {results[0][2]}')
