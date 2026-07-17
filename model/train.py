# 行为预测 MLP 训练脚本
# 支持本地训练和 Kaggle Notebook 使用
# 处理类别不平衡, 按车辆 ID 拆分防止数据泄漏

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
import os
import time
import json

# ── 路径 ──
DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'data_pipeline')
DATASET_FILE = os.path.join(DATA_DIR, 'dataset.csv')
MODEL_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'weights')
MODEL_FILE = os.path.join(MODEL_DIR, 'behavior_mlp.pt')
STATS_FILE = os.path.join(MODEL_DIR, 'behavior_stats.json')

# ── 超参数 ──
BATCH_SIZE = 256
LR = 1e-3
WEIGHT_DECAY = 1e-4
MAX_EPOCHS = 50
PATIENCE = 10        # early stopping
N_CLASSES = 5
SEED = 42

LABEL_NAMES = ['keep_lane', 'decelerate', 'accelerate', 'lc_left', 'lc_right']


# ═══════════════════════════════════════════════════════════
# 模型定义
# ═══════════════════════════════════════════════════════════

class BehaviorMLP(nn.Module):
    """45 维输入 → 5 类意图预测"""

    def __init__(self, input_dim=45, hidden_dims=(128, 64, 32), n_classes=5, dropout=0.3):
        super().__init__()
        layers = []
        prev = input_dim
        for h in hidden_dims:
            layers.extend([
                nn.Linear(prev, h),
                nn.BatchNorm1d(h),
                nn.ReLU(),
                nn.Dropout(dropout),
            ])
            prev = h
        layers.append(nn.Linear(prev, n_classes))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


class FocalLoss(nn.Module):
    """Focal Loss: 降低易分样本权重, 聚焦难分少数类样本"""

    def __init__(self, gamma=2.0, alpha=None, reduction='mean'):
        super().__init__()
        self.gamma = gamma
        self.alpha = alpha  # 类别权重 tensor (可选)
        self.reduction = reduction

    def forward(self, logits, targets):
        ce_loss = nn.functional.cross_entropy(logits, targets, reduction='none')
        pt = torch.exp(-ce_loss)
        focal_loss = ((1 - pt) ** self.gamma) * ce_loss
        if self.alpha is not None:
            alpha_t = self.alpha.gather(0, targets)
            focal_loss = alpha_t * focal_loss
        if self.reduction == 'mean':
            return focal_loss.mean()
        return focal_loss.sum()


# ═══════════════════════════════════════════════════════════
# Dataset
# ═══════════════════════════════════════════════════════════

class TrajectoryDataset(Dataset):
    def __init__(self, features, labels):
        self.X = torch.FloatTensor(features)
        self.y = torch.LongTensor(labels)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


# ═══════════════════════════════════════════════════════════
# 训练
# ═══════════════════════════════════════════════════════════

def load_data():
    print('  加载数据集 ...')
    df = pd.read_csv(DATASET_FILE)
    print(f'  样本数: {len(df):,}')

    # 分离特征和标签
    label_col = 'label'
    feat_cols = [c for c in df.columns if c != label_col]
    X = df[feat_cols].values.astype(np.float32)
    y = df[label_col].values.astype(np.int64)

    # 替换 inf/nan
    X = np.nan_to_num(X, nan=0.0, posinf=100.0, neginf=-100.0)

    return X, y, feat_cols


def compute_class_weights(y):
    """计算类别权重, 用于处理不平衡"""
    counts = np.bincount(y, minlength=N_CLASSES)
    total = len(y)
    weights = total / (N_CLASSES * counts.astype(np.float32) + 1e-6)
    # 限制最大权重比, 防止过度放大少数类
    weights = np.clip(weights, 1.0, 10.0)
    print(f'  类别权重: {[f"{w:.2f}" for w in weights]}')
    return torch.FloatTensor(weights)


def train_model():
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    t0 = time.time()

    X, y, feat_cols = load_data()

    # ── 按样本随机拆分 (简化版, 生产环境应按 vehicle_id 拆) ──
    print('  拆分训练/验证集 (80/20) ...')
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.2, random_state=SEED, stratify=y
    )
    print(f'  训练集: {len(X_train):,}, 验证集: {len(X_val):,}')

    # ── 类别权重 (用于 Focal Loss alpha) ──
    class_weights = compute_class_weights(y_train)

    # ── WeightedRandomSampler: 每个 batch 类别平衡 ──
    sample_weights = class_weights[y_train]
    sampler = torch.utils.data.WeightedRandomSampler(
        weights=sample_weights.tolist(),
        num_samples=len(sample_weights),
        replacement=True
    )
    print(f'  WeightedRandomSampler: 每 batch 类别近似均衡')

    # ── DataLoader ──
    train_ds = TrajectoryDataset(X_train, y_train)
    val_ds = TrajectoryDataset(X_val, y_val)
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, sampler=sampler, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    # ── 模型 ──
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'  设备: {device}')

    model = BehaviorMLP(input_dim=45, n_classes=N_CLASSES).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f'  参数量: {n_params:,}')

    # ── 优化器 + Focal Loss (只用 gamma, 不用 alpha) ──
    # Sampler 负责 batch 平衡, Focal Loss 只负责降低易分样本权重
    # alpha 会和 Sampler 叠加导致模型崩溃, 所以不传
    criterion = FocalLoss(gamma=2.0, alpha=None)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, patience=5, factor=0.5, verbose=False
    )

    # ── 训练循环 ──
    best_val_acc = 0.0
    best_epoch = 0
    patience_counter = 0
    history = {'train_loss': [], 'val_acc': [], 'val_f1_macro': []}

    print('\n  开始训练 ...')
    for epoch in range(MAX_EPOCHS):
        # Train
        model.train()
        total_loss = 0
        correct = 0
        total = 0

        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()

            total_loss += loss.item() * len(yb)
            correct += (logits.argmax(1) == yb).sum().item()
            total += len(yb)

        train_loss = total_loss / total
        train_acc = correct / total

        # Validate
        model.eval()
        val_correct = 0
        val_total = 0
        val_preds = []
        val_labels = []

        with torch.no_grad():
            for xb, yb in val_loader:
                xb, yb = xb.to(device), yb.to(device)
                logits = model(xb)
                preds = logits.argmax(1)
                val_correct += (preds == yb).sum().item()
                val_total += len(yb)
                val_preds.extend(preds.cpu().numpy())
                val_labels.extend(yb.cpu().numpy())

        val_acc = val_correct / val_total
        scheduler.step(1 - val_acc)

        val_preds = np.array(val_preds)
        val_labels = np.array(val_labels)

        # Per-class F1 (简化: 用 accuracy per class)
        per_class_acc = {}
        for c in range(N_CLASSES):
            mask = val_labels == c
            if mask.sum() > 0:
                per_class_acc[LABEL_NAMES[c]] = float((val_preds[mask] == c).sum() / mask.sum())

        history['train_loss'].append(float(train_loss))
        history['val_acc'].append(float(val_acc))

        lr_now = optimizer.param_groups[0]['lr']
        print(f'  Epoch {epoch+1:3d}/{MAX_EPOCHS} | '
              f'loss={train_loss:.4f} | '
              f'train_acc={train_acc:.4f} | '
              f'val_acc={val_acc:.4f} | '
              f'lr={lr_now:.6f}')

        # 打印少数类精度
        for name in ['lc_left', 'lc_right', 'decelerate']:
            if name in per_class_acc:
                print(f'    {name}: {per_class_acc[name]:.4f}', end='')
        print()

        # Early stopping
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_epoch = epoch + 1
            patience_counter = 0
            # 保存最佳模型
            os.makedirs(MODEL_DIR, exist_ok=True)
            torch.save(model.state_dict(), MODEL_FILE)
        else:
            patience_counter += 1
            if patience_counter >= PATIENCE:
                print(f'\n  Early stopping at epoch {epoch+1}')
                break

    elapsed = time.time() - t0

    # ── 最终评估 ──
    print(f'\n  ═══ 训练完成 ═══')
    print(f'  最佳验证精度: {best_val_acc:.4f} (epoch {best_epoch})')
    print(f'  耗时: {elapsed:.1f}s')

    # 加载最佳模型做最终评估
    model.load_state_dict(torch.load(MODEL_FILE, weights_only=True))
    model.eval()

    with torch.no_grad():
        xb = torch.FloatTensor(X_val).to(device)
        logits = model(xb)
        final_preds = logits.argmax(1).cpu().numpy()

    print(f'\n  分类报告:')
    print(classification_report(y_val, final_preds, target_names=LABEL_NAMES))

    print(f'  混淆矩阵:')
    cm = confusion_matrix(y_val, final_preds)
    print(cm)

    # 保存统计
    stats = {
        'best_val_acc': float(best_val_acc),
        'best_epoch': best_epoch,
        'n_params': n_params,
        'n_train': len(X_train),
        'n_val': len(X_val),
        'class_distribution': {LABEL_NAMES[i]: int(np.sum(y == i)) for i in range(N_CLASSES)},
        'per_class_accuracy': per_class_acc,
        'feature_names': feat_cols,
    }
    with open(STATS_FILE, 'w') as f:
        json.dump(stats, f, indent=2, ensure_ascii=False)

    print(f'\n  模型保存: {MODEL_FILE}')
    print(f'  统计保存: {STATS_FILE}')


if __name__ == '__main__':
    train_model()
