import copy
import json
import os
import random
import time
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from torch.utils.data import DataLoader, Dataset, TensorDataset


# ======================================================================
# 1. 路径配置：运行前重点检查这里
# ======================================================================

STANDARDIZED_DATA_PATH = (
    r"C:\Users\袁泽宇\Desktop\1denoising_ae_stage3"
    r"\standardized_multisnr_data.npz"
)

PAIR_INDEX_PATH = (
    r"C:\Users\袁泽宇\Desktop\1denoising_ae_stage4"
    r"\denoising_pair_indices.npz"
)

DENOISING_AE_PATH = (
    r"C:\Users\袁泽宇\Desktop\1denoising_ae_stage5_training"
    r"\best_denoising_autoencoder.pth"
)

NORMAL_MANIFOLD_MODEL_PATH = (
    r"C:\Users\袁泽宇\Desktop\1normal_manifold_stage7"
    r"\best_normal_manifold_model.pth"
)

OUTPUT_DIR = Path(
    r"C:\Users\袁泽宇\Desktop\method_comparison_experiment"
)


# ======================================================================
# 2. 实验参数
# ======================================================================

INPUT_DIM = 60
LATENT_DIM = 32
NUM_CLASSES = 14
NORMAL_CLASS_INDEX = 0
INPUT_SNRS = [0, 15, 30, 60]

CLASS_NAMES = [
    "Normal", "DP",
    "fcomp1", "fcomp2", "fcomp3", "fcomp4", "fcomp5", "fcomp6",
    "fcomb1", "fcomb2", "fcomb3", "fcomb4", "fcomb5", "fcomb6",
]

METHODS = [
    "mlp",
    "cnn1d",
    "ae_classifier",
    "dae_classifier",
    "dae_reconstruction_error",
    "proposed",
]

METHOD_NAMES = {
    "mlp": "MLP",
    "cnn1d": "1D-CNN",
    "ae_classifier": "AE+Classifier",
    "dae_classifier": "DAE+Classifier",
    "dae_reconstruction_error": "DAE+Reconstruction Error",
    "proposed": "Proposed Method",
}

METHOD_NAMES_CN = {
    "mlp": "MLP",
    "cnn1d": "1D-CNN",
    "ae_classifier": "AE+分类器",
    "dae_classifier": "DAE+分类器",
    "dae_reconstruction_error": "DAE+普通重构误差",
    "proposed": "本文方法",
}

METHOD_INPUT_DESCRIPTIONS = {
    "mlp": "原始60维特征",
    "cnn1d": "原始60维特征",
    "ae_classifier": "普通AE潜在特征",
    "dae_classifier": "去噪潜在特征",
    "dae_reconstruction_error": "去噪潜在特征与普通重构误差",
    "proposed": "去噪潜在特征与正常流形残差",
}

RANDOM_SEEDS = [42, 52, 62]

# 分类器训练参数
TRAIN_BATCH_SIZE = 256
FEATURE_BATCH_SIZE = 512
NUM_WORKERS = 0
MAX_EPOCHS = 150
EARLY_STOPPING_PATIENCE = 20
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-4
LABEL_SMOOTHING = 0.02
GRADIENT_CLIP_NORM = 5.0
AUXILIARY_LOSS_WEIGHT = 0.30
NORMAL_CLASS_WEIGHT_MULTIPLIER = 1.20
BINARY_WEIGHT_POWER = 0.50

# 普通 AE 预训练参数
AE_BATCH_SIZE = 256
AE_MAX_EPOCHS = 150
AE_EARLY_STOPPING_PATIENCE = 20
AE_LEARNING_RATE = 1e-3
AE_WEIGHT_DECAY = 1e-4
AE_HUBER_BETA = 1.0

# 网络结构参数
PRETRAINED_DROPOUT = 0.10
FUSION_DIM = 64
LATENT_MLP_EXPANSION = 2
LATENT_BLOCKS = 2
RESIDUAL_BRANCH_CHANNELS = 32
RESIDUAL_KERNEL_SIZES = [3, 5, 7]
ECA_KERNEL_SIZE = 3
DROPOUT = 0.20
RESIDUAL_STD_EPS = 1e-6

# 调试时可设置为 True，仅运行第一个随机种子、减少训练轮数
QUICK_TEST = False

# 已训练过普通 AE 时可复用对应 checkpoint
REUSE_ORDINARY_AE_CHECKPOINT = True

# 保存每个分类器最优权重
SAVE_BEST_MODELS = True


# ======================================================================
# 3. 输出目录与绘图设置
# ======================================================================

RESULT_DIR = OUTPUT_DIR / "results"
MODEL_DIR = OUTPUT_DIR / "models"
AE_MODEL_DIR = OUTPUT_DIR / "ordinary_ae_models"
PREDICTION_DIR = OUTPUT_DIR / "predictions"
CONFUSION_DIR = OUTPUT_DIR / "confusion_matrices"
PLOT_DIR = OUTPUT_DIR / "plots"

plt.rcParams["font.sans-serif"] = [
    "Microsoft YaHei", "SimHei", "Arial Unicode MS", "DejaVu Sans"
]
plt.rcParams["axes.unicode_minus"] = False
warnings.filterwarnings("ignore", category=UserWarning, module="matplotlib")


# ======================================================================
# 4. 通用工具
# ======================================================================

def create_directories() -> None:
    for directory in [
        OUTPUT_DIR, RESULT_DIR, MODEL_DIR, AE_MODEL_DIR,
        PREDICTION_DIR, CONFUSION_DIR, PLOT_DIR,
    ]:
        directory.mkdir(parents=True, exist_ok=True)


def set_random_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    if torch.backends.cudnn.is_available():
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def torch_load_compatible(path: str, device: torch.device):
    try:
        return torch.load(path, map_location=device, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=device)


def count_parameters(model: nn.Module) -> Tuple[int, int]:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


def format_mean_std(mean_value: float, std_value: float) -> str:
    return f"{mean_value * 100:.2f} ± {std_value * 100:.2f}"


def labels_to_binary(labels: torch.Tensor) -> torch.Tensor:
    return (labels != NORMAL_CLASS_INDEX).long()


# ======================================================================
# 5. 数据读取与数据划分
# ======================================================================

def load_source_data() -> Dict[str, np.ndarray]:
    required_paths = [
        STANDARDIZED_DATA_PATH,
        PAIR_INDEX_PATH,
        DENOISING_AE_PATH,
        NORMAL_MANIFOLD_MODEL_PATH,
    ]
    for path in required_paths:
        if not os.path.exists(path):
            raise FileNotFoundError(
                f"找不到必要文件：\n{path}\n请修改脚本顶部的路径配置。"
            )

    standardized = np.load(STANDARDIZED_DATA_PATH, allow_pickle=True)
    pair_data = np.load(PAIR_INDEX_PATH, allow_pickle=True)

    required_standardized_keys = [
        "X_60_scaled", "X_30_scaled", "X_15_scaled", "X_0_scaled",
        "label_14", "base_sample_id",
    ]
    required_pair_keys = [
        "train_pair_base_indices", "train_pair_input_snrs",
        "val_pair_base_indices", "val_pair_input_snrs",
        "test_pair_base_indices", "test_pair_input_snrs",
    ]

    for key in required_standardized_keys:
        if key not in standardized.files:
            raise KeyError(f"标准化数据文件缺少键：{key}")
    for key in required_pair_keys:
        if key not in pair_data.files:
            raise KeyError(f"数据划分文件缺少键：{key}")

    data = {
        "X_60": standardized["X_60_scaled"].astype(np.float32),
        "X_30": standardized["X_30_scaled"].astype(np.float32),
        "X_15": standardized["X_15_scaled"].astype(np.float32),
        "X_0": standardized["X_0_scaled"].astype(np.float32),
        "label_14": standardized["label_14"].astype(np.int64),
        "base_sample_id": standardized["base_sample_id"].astype(np.int64),
        "train_pair_base_indices": pair_data["train_pair_base_indices"].astype(np.int64),
        "train_pair_input_snrs": pair_data["train_pair_input_snrs"].astype(np.int64),
        "val_pair_base_indices": pair_data["val_pair_base_indices"].astype(np.int64),
        "val_pair_input_snrs": pair_data["val_pair_input_snrs"].astype(np.int64),
        "test_pair_base_indices": pair_data["test_pair_base_indices"].astype(np.int64),
        "test_pair_input_snrs": pair_data["test_pair_input_snrs"].astype(np.int64),
    }

    sample_count = data["X_60"].shape[0]
    for key in ["X_0", "X_15", "X_30", "X_60"]:
        if data[key].shape != (sample_count, INPUT_DIM):
            raise ValueError(
                f"{key} 形状为 {data[key].shape}，预期为 ({sample_count}, {INPUT_DIM})"
            )
        if not np.isfinite(data[key]).all():
            raise ValueError(f"{key} 中存在 NaN 或无穷大。")

    unique_labels = np.unique(data["label_14"])
    if not np.array_equal(unique_labels, np.arange(NUM_CLASSES)):
        raise ValueError(
            f"label_14 必须为连续的 0～{NUM_CLASSES - 1}，实际为 {unique_labels.tolist()}"
        )

    return data


def build_split_arrays(data: Dict[str, np.ndarray], split: str) -> Dict[str, np.ndarray]:
    if split == "train":
        indices = data["train_pair_base_indices"]
        snrs = data["train_pair_input_snrs"]
    elif split == "validation":
        indices = data["val_pair_base_indices"]
        snrs = data["val_pair_input_snrs"]
    elif split == "test":
        indices = data["test_pair_base_indices"]
        snrs = data["test_pair_input_snrs"]
    else:
        raise ValueError(f"未知数据划分：{split}")

    feature_by_snr = {
        0: data["X_0"],
        15: data["X_15"],
        30: data["X_30"],
        60: data["X_60"],
    }

    x = np.empty((len(indices), INPUT_DIM), dtype=np.float32)
    for snr in INPUT_SNRS:
        mask = snrs == snr
        x[mask] = feature_by_snr[snr][indices[mask]]

    split_data = {
        "x": x,
        "label": data["label_14"][indices].astype(np.int64),
        "input_snr": snrs.astype(np.int64),
        "base_sample_id": data["base_sample_id"][indices].astype(np.int64),
    }

    if not np.isfinite(x).all():
        raise ValueError(f"{split} 输入中存在 NaN 或无穷大。")

    print(
        f"{split:10s}: X={x.shape}, "
        f"各SNR数量={dict(zip(*np.unique(snrs, return_counts=True)))}"
    )
    return split_data


# ======================================================================
# 6. 第 3 章预训练网络
# ======================================================================

class DenoisingEncoder(nn.Module):
    def __init__(
        self,
        input_dim: int = INPUT_DIM,
        latent_dim: int = LATENT_DIM,
        dropout: float = PRETRAINED_DROPOUT,
    ):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(128, 64),
            nn.LayerNorm(64),
            nn.GELU(),
            nn.Linear(64, latent_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x)


class Decoder(nn.Module):
    def __init__(
        self,
        latent_dim: int = LATENT_DIM,
        output_dim: int = INPUT_DIM,
        dropout: float = PRETRAINED_DROPOUT,
    ):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(latent_dim, 64),
            nn.GELU(),
            nn.Linear(64, 128),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(128, output_dim),
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.network(z)


class OrdinaryAutoencoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = DenoisingEncoder()
        self.decoder = Decoder()

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        z = self.encoder(x)
        reconstruction = self.decoder(z)
        return reconstruction, z


def load_pretrained_dae_models(
    device: torch.device,
) -> Tuple[nn.Module, nn.Module, nn.Module]:
    encoder = DenoisingEncoder().to(device)
    clean_decoder = Decoder().to(device)
    normal_decoder = Decoder().to(device)

    dae_checkpoint = torch_load_compatible(DENOISING_AE_PATH, device)
    normal_checkpoint = torch_load_compatible(NORMAL_MANIFOLD_MODEL_PATH, device)

    if "encoder_state_dict" not in dae_checkpoint:
        raise KeyError("去噪自编码器 checkpoint 中缺少 encoder_state_dict")
    if "decoder_state_dict" not in dae_checkpoint:
        raise KeyError("去噪自编码器 checkpoint 中缺少 decoder_state_dict")
    if "normal_decoder_state_dict" not in normal_checkpoint:
        raise KeyError("正常流形 checkpoint 中缺少 normal_decoder_state_dict")

    encoder.load_state_dict(dae_checkpoint["encoder_state_dict"])
    clean_decoder.load_state_dict(dae_checkpoint["decoder_state_dict"])
    normal_decoder.load_state_dict(normal_checkpoint["normal_decoder_state_dict"])

    for model in [encoder, clean_decoder, normal_decoder]:
        model.eval()
        for parameter in model.parameters():
            parameter.requires_grad = False

    print("\n第3章预训练模型加载完成：去噪编码器、通用解码器、正常流形解码器均已冻结。")
    return encoder, clean_decoder, normal_decoder


# ======================================================================
# 7. 普通 AE 预训练
# ======================================================================

def create_tensor_loader(
    x: np.ndarray,
    batch_size: int,
    shuffle: bool,
    seed: int,
) -> DataLoader:
    dataset = TensorDataset(torch.from_numpy(x).float())
    generator = torch.Generator()
    generator.manual_seed(seed)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        generator=generator if shuffle else None,
        num_workers=NUM_WORKERS,
        pin_memory=torch.cuda.is_available(),
        drop_last=False,
    )


def evaluate_autoencoder(
    model: OrdinaryAutoencoder,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> float:
    model.eval()
    loss_sum = 0.0
    sample_count = 0
    with torch.no_grad():
        for (x_batch,) in loader:
            x_batch = x_batch.to(device, non_blocking=True)
            reconstruction, _ = model(x_batch)
            loss = criterion(reconstruction, x_batch)
            batch_size = x_batch.size(0)
            loss_sum += loss.item() * batch_size
            sample_count += batch_size
    return loss_sum / max(sample_count, 1)


def train_ordinary_autoencoder(
    train_x: np.ndarray,
    validation_x: np.ndarray,
    seed: int,
    device: torch.device,
) -> Tuple[OrdinaryAutoencoder, pd.DataFrame]:
    checkpoint_path = AE_MODEL_DIR / f"ordinary_ae_seed_{seed}.pth"

    if REUSE_ORDINARY_AE_CHECKPOINT and checkpoint_path.exists():
        model = OrdinaryAutoencoder().to(device)
        checkpoint = torch_load_compatible(str(checkpoint_path), device)
        model.load_state_dict(checkpoint["model_state_dict"])
        model.eval()
        print(f"复用普通AE权重：{checkpoint_path}")
        history = pd.DataFrame(checkpoint.get("history", []))
        return model, history

    set_random_seed(seed)
    model = OrdinaryAutoencoder().to(device)
    train_loader = create_tensor_loader(train_x, AE_BATCH_SIZE, True, seed)
    validation_loader = create_tensor_loader(validation_x, AE_BATCH_SIZE, False, seed)

    criterion = nn.SmoothL1Loss(beta=AE_HUBER_BETA)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=AE_LEARNING_RATE, weight_decay=AE_WEIGHT_DECAY
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=6, min_lr=1e-6
    )

    max_epochs = 10 if QUICK_TEST else AE_MAX_EPOCHS
    patience = 5 if QUICK_TEST else AE_EARLY_STOPPING_PATIENCE

    best_validation_loss = np.inf
    best_epoch = 0
    best_state = None
    no_improvement = 0
    history_records = []

    print(f"\n开始预训练普通AE，seed={seed}")
    for epoch in range(1, max_epochs + 1):
        model.train()
        train_loss_sum = 0.0
        train_count = 0

        for (x_batch,) in train_loader:
            x_batch = x_batch.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            reconstruction, _ = model(x_batch)
            loss = criterion(reconstruction, x_batch)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), GRADIENT_CLIP_NORM)
            optimizer.step()

            batch_size = x_batch.size(0)
            train_loss_sum += loss.item() * batch_size
            train_count += batch_size

        train_loss = train_loss_sum / max(train_count, 1)
        validation_loss = evaluate_autoencoder(model, validation_loader, criterion, device)
        current_lr = optimizer.param_groups[0]["lr"]
        history_records.append({
            "seed": seed,
            "epoch": epoch,
            "learning_rate": current_lr,
            "train_reconstruction_loss": train_loss,
            "validation_reconstruction_loss": validation_loss,
        })

        print(
            f"AE Epoch {epoch:03d}/{max_epochs} | LR={current_lr:.2e} | "
            f"Train={train_loss:.6f} | Val={validation_loss:.6f}"
        )

        if validation_loss < best_validation_loss - 1e-10:
            best_validation_loss = validation_loss
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            no_improvement = 0
        else:
            no_improvement += 1

        scheduler.step(validation_loss)
        if no_improvement >= patience:
            print(f"普通AE触发早停，最佳轮次：{best_epoch}")
            break

    if best_state is None:
        raise RuntimeError("普通AE未获得有效最优权重。")

    model.load_state_dict(best_state)
    model.eval()
    history_df = pd.DataFrame(history_records)
    torch.save({
        "seed": seed,
        "best_epoch": best_epoch,
        "best_validation_loss": best_validation_loss,
        "model_state_dict": best_state,
        "history": history_records,
    }, checkpoint_path)
    return model, history_df


# ======================================================================
# 8. 预训练特征提取与残差构造
# ======================================================================

def batch_extract_dae_features(
    split_data: Dict[str, np.ndarray],
    encoder: nn.Module,
    clean_decoder: nn.Module,
    normal_decoder: nn.Module,
    device: torch.device,
) -> Dict[str, np.ndarray]:
    loader = create_tensor_loader(
        split_data["x"], FEATURE_BATCH_SIZE, False, seed=0
    )

    latent_list = []
    clean_reconstruction_list = []
    normal_reconstruction_list = []

    encoder.eval()
    clean_decoder.eval()
    normal_decoder.eval()

    with torch.no_grad():
        for (x_batch,) in loader:
            x_batch = x_batch.to(device, non_blocking=True)
            latent = encoder(x_batch)
            clean_reconstruction = clean_decoder(latent)
            normal_reconstruction = normal_decoder(latent)
            latent_list.append(latent.cpu().numpy())
            clean_reconstruction_list.append(clean_reconstruction.cpu().numpy())
            normal_reconstruction_list.append(normal_reconstruction.cpu().numpy())

    latent = np.concatenate(latent_list, axis=0).astype(np.float32)
    clean_reconstruction = np.concatenate(clean_reconstruction_list, axis=0).astype(np.float32)
    normal_reconstruction = np.concatenate(normal_reconstruction_list, axis=0).astype(np.float32)

    ordinary_reconstruction_error = np.abs(
        split_data["x"] - clean_reconstruction
    ).astype(np.float32)

    normal_manifold_residual = np.abs(
        clean_reconstruction - normal_reconstruction
    ).astype(np.float32)

    return {
        "latent": latent,
        "ordinary_residual": ordinary_reconstruction_error,
        "normal_residual": normal_manifold_residual,
    }


def batch_extract_ordinary_ae_latent(
    split_data: Dict[str, np.ndarray],
    model: OrdinaryAutoencoder,
    device: torch.device,
) -> np.ndarray:
    loader = create_tensor_loader(
        split_data["x"], FEATURE_BATCH_SIZE, False, seed=0
    )
    latent_list = []
    model.eval()
    with torch.no_grad():
        for (x_batch,) in loader:
            x_batch = x_batch.to(device, non_blocking=True)
            _, latent = model(x_batch)
            latent_list.append(latent.cpu().numpy())
    return np.concatenate(latent_list, axis=0).astype(np.float32)


def fit_and_apply_normal_residual_standardization(
    train_residual: np.ndarray,
    validation_residual: np.ndarray,
    test_residual: np.ndarray,
    train_labels: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    normal_mask = train_labels == NORMAL_CLASS_INDEX
    if not np.any(normal_mask):
        raise ValueError("训练集中不存在正常样本，无法拟合残差标准化参数。")

    mean = np.mean(train_residual[normal_mask], axis=0).astype(np.float32)
    std = np.std(train_residual[normal_mask], axis=0, ddof=0).astype(np.float32)
    std = np.maximum(std, RESIDUAL_STD_EPS).astype(np.float32)

    def transform(residual: np.ndarray) -> np.ndarray:
        transformed = ((residual - mean) / std).astype(np.float32)
        if not np.isfinite(transformed).all():
            raise ValueError("残差标准化后存在 NaN 或无穷大。")
        return transformed

    return (
        transform(train_residual),
        transform(validation_residual),
        transform(test_residual),
        mean,
        std,
    )


# ======================================================================
# 9. 分类数据集
# ======================================================================

class ComparisonDataset(Dataset):
    def __init__(
        self,
        input1: np.ndarray,
        label: np.ndarray,
        input_snr: np.ndarray,
        base_sample_id: np.ndarray,
        input2: Optional[np.ndarray] = None,
    ):
        self.input1 = torch.from_numpy(input1).float()
        self.input2 = None if input2 is None else torch.from_numpy(input2).float()
        self.label = torch.from_numpy(label).long()
        self.input_snr = torch.from_numpy(input_snr).long()
        self.base_sample_id = torch.from_numpy(base_sample_id).long()

    def __len__(self) -> int:
        return len(self.label)

    def __getitem__(self, index: int) -> Dict[str, torch.Tensor]:
        item = {
            "input1": self.input1[index],
            "label": self.label[index],
            "input_snr": self.input_snr[index],
            "base_sample_id": self.base_sample_id[index],
        }
        if self.input2 is not None:
            item["input2"] = self.input2[index]
        return item


def create_comparison_loader(
    method_data: Dict[str, np.ndarray],
    shuffle: bool,
    seed: int,
) -> DataLoader:
    dataset = ComparisonDataset(
        input1=method_data["input1"],
        input2=method_data.get("input2"),
        label=method_data["label"],
        input_snr=method_data["input_snr"],
        base_sample_id=method_data["base_sample_id"],
    )
    generator = torch.Generator()
    generator.manual_seed(seed)
    return DataLoader(
        dataset,
        batch_size=TRAIN_BATCH_SIZE,
        shuffle=shuffle,
        generator=generator if shuffle else None,
        num_workers=NUM_WORKERS,
        pin_memory=torch.cuda.is_available(),
        drop_last=False,
    )


# ======================================================================
# 10. 分类模型
# ======================================================================

class ResMLPBlock(nn.Module):
    def __init__(self, dim: int, expansion: int = 2, dropout: float = 0.2):
        super().__init__()
        hidden_dim = dim * expansion
        self.pre_norm = nn.LayerNorm(dim)
        self.transform = nn.Sequential(
            nn.Linear(dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, dim),
            nn.Dropout(dropout),
        )
        self.output_norm = nn.LayerNorm(dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.output_norm(x + self.transform(self.pre_norm(x)))


class LatentFeatureBranch(nn.Module):
    def __init__(self):
        super().__init__()
        self.input_projection = nn.Sequential(
            nn.Linear(LATENT_DIM, FUSION_DIM),
            nn.GELU(),
            nn.Dropout(DROPOUT),
        )
        self.blocks = nn.Sequential(*[
            ResMLPBlock(FUSION_DIM, LATENT_MLP_EXPANSION, DROPOUT)
            for _ in range(LATENT_BLOCKS)
        ])

    def forward(self, latent: torch.Tensor) -> torch.Tensor:
        return self.blocks(self.input_projection(latent))


class RawMLPBackbone(nn.Module):
    def __init__(self):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(INPUT_DIM, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Dropout(DROPOUT),
            nn.Linear(128, FUSION_DIM),
            nn.LayerNorm(FUSION_DIM),
            nn.GELU(),
            nn.Dropout(DROPOUT),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x)


class SingleScaleCNNBackbone(nn.Module):
    """所有卷积层仅采用 k=3，属于单尺度一维卷积网络。"""
    def __init__(self):
        super().__init__()
        self.network = nn.Sequential(
            nn.Conv1d(1, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm1d(32),
            nn.GELU(),
            nn.Dropout(DROPOUT),
            nn.Conv1d(32, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm1d(64),
            nn.GELU(),
            nn.AdaptiveAvgPool1d(1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x.unsqueeze(1)).squeeze(-1)


class ECAAttention1D(nn.Module):
    def __init__(self, kernel_size: int = 3):
        super().__init__()
        self.global_pool = nn.AdaptiveAvgPool1d(1)
        self.channel_conv = nn.Conv1d(
            1, 1, kernel_size=kernel_size,
            padding=(kernel_size - 1) // 2, bias=False,
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        descriptor = self.global_pool(x).squeeze(-1).unsqueeze(1)
        attention = self.sigmoid(self.channel_conv(descriptor)).squeeze(1).unsqueeze(-1)
        return x * attention, attention.squeeze(-1)


class MultiScaleResidualBranch(nn.Module):
    def __init__(self):
        super().__init__()
        self.branches = nn.ModuleList([
            nn.Sequential(
                nn.Conv1d(
                    1, RESIDUAL_BRANCH_CHANNELS,
                    kernel_size=kernel_size,
                    padding=(kernel_size - 1) // 2,
                    bias=False,
                ),
                nn.BatchNorm1d(RESIDUAL_BRANCH_CHANNELS),
                nn.GELU(),
                nn.Dropout(DROPOUT),
            )
            for kernel_size in RESIDUAL_KERNEL_SIZES
        ])
        total_channels = RESIDUAL_BRANCH_CHANNELS * len(RESIDUAL_KERNEL_SIZES)
        self.eca = ECAAttention1D(ECA_KERNEL_SIZE)
        self.global_pool = nn.AdaptiveAvgPool1d(1)
        self.output_projection = nn.Sequential(
            nn.Linear(total_channels, FUSION_DIM),
            nn.LayerNorm(FUSION_DIM),
            nn.GELU(),
            nn.Dropout(DROPOUT),
        )

    def forward(self, residual: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        x = residual.unsqueeze(1)
        x = torch.cat([branch(x) for branch in self.branches], dim=1)
        x, attention = self.eca(x)
        x = self.global_pool(x).squeeze(-1)
        return self.output_projection(x), attention


class ClassificationHeads(nn.Module):
    def __init__(self):
        super().__init__()
        self.main_classifier = nn.Sequential(
            nn.Linear(FUSION_DIM, FUSION_DIM),
            nn.GELU(),
            nn.Dropout(DROPOUT),
            nn.Linear(FUSION_DIM, NUM_CLASSES),
        )
        self.binary_classifier = nn.Sequential(
            nn.Linear(FUSION_DIM, FUSION_DIM // 2),
            nn.GELU(),
            nn.Dropout(DROPOUT),
            nn.Linear(FUSION_DIM // 2, 2),
        )

    def forward(self, feature: torch.Tensor) -> Dict[str, Optional[torch.Tensor]]:
        return {
            "main_logits": self.main_classifier(feature),
            "binary_logits": self.binary_classifier(feature),
            "gate_alpha": None,
            "eca_attention": None,
        }


class SingleInputClassifier(nn.Module):
    def __init__(self, backbone: nn.Module):
        super().__init__()
        self.backbone = backbone
        self.heads = ClassificationHeads()

    def forward(self, input1: torch.Tensor) -> Dict[str, Optional[torch.Tensor]]:
        feature = self.backbone(input1)
        return self.heads(feature)


class GatedDualChannelClassifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.latent_branch = LatentFeatureBranch()
        self.residual_branch = MultiScaleResidualBranch()
        self.gate_network = nn.Sequential(
            nn.Linear(FUSION_DIM * 2, FUSION_DIM),
            nn.GELU(),
            nn.Dropout(DROPOUT * 0.5),
            nn.Linear(FUSION_DIM, FUSION_DIM),
            nn.Sigmoid(),
        )
        self.fusion_norm = nn.LayerNorm(FUSION_DIM)
        self.heads = ClassificationHeads()

    def forward(
        self,
        latent: torch.Tensor,
        residual: torch.Tensor,
    ) -> Dict[str, Optional[torch.Tensor]]:
        latent_feature = self.latent_branch(latent)
        residual_feature, eca_attention = self.residual_branch(residual)
        alpha = self.gate_network(torch.cat([latent_feature, residual_feature], dim=1))
        fused = alpha * latent_feature + (1.0 - alpha) * residual_feature
        output = self.heads(self.fusion_norm(fused))
        output["gate_alpha"] = alpha
        output["eca_attention"] = eca_attention
        return output


def build_model(method: str) -> nn.Module:
    if method == "mlp":
        return SingleInputClassifier(RawMLPBackbone())
    if method == "cnn1d":
        return SingleInputClassifier(SingleScaleCNNBackbone())
    if method in ["ae_classifier", "dae_classifier"]:
        return SingleInputClassifier(LatentFeatureBranch())
    if method in ["dae_reconstruction_error", "proposed"]:
        return GatedDualChannelClassifier()
    raise ValueError(f"未知方法：{method}")


def forward_model(
    model: nn.Module,
    batch: Dict[str, torch.Tensor],
    device: torch.device,
) -> Dict[str, Optional[torch.Tensor]]:
    input1 = batch["input1"].to(device, non_blocking=True)
    if "input2" in batch:
        input2 = batch["input2"].to(device, non_blocking=True)
        return model(input1, input2)
    return model(input1)


# ======================================================================
# 11. 类别权重与评价指标
# ======================================================================

def calculate_main_class_weights(train_labels: np.ndarray) -> torch.Tensor:
    counts = np.bincount(train_labels, minlength=NUM_CLASSES).astype(np.float64)
    if np.any(counts == 0):
        raise ValueError(f"训练集中缺少类别：{np.where(counts == 0)[0].tolist()}")
    total = counts.sum()
    weights = total / (NUM_CLASSES * counts)
    weights = weights / weights.mean()
    weights[NORMAL_CLASS_INDEX] *= NORMAL_CLASS_WEIGHT_MULTIPLIER
    return torch.tensor(weights, dtype=torch.float32)


def calculate_binary_class_weights(train_labels: np.ndarray) -> torch.Tensor:
    binary_labels = (train_labels != NORMAL_CLASS_INDEX).astype(np.int64)
    counts = np.bincount(binary_labels, minlength=2).astype(np.float64)
    total = counts.sum()
    weights = (total / (2.0 * counts)) ** BINARY_WEIGHT_POWER
    weights = weights / weights.mean()
    return torch.tensor(weights, dtype=torch.float32)


def calculate_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "macro_precision": float(precision_score(
            y_true, y_pred, average="macro", zero_division=0
        )),
        "macro_recall": float(recall_score(
            y_true, y_pred, average="macro", zero_division=0
        )),
        "macro_f1": float(f1_score(
            y_true, y_pred, average="macro", zero_division=0
        )),
        "weighted_f1": float(f1_score(
            y_true, y_pred, average="weighted", zero_division=0
        )),
    }


# ======================================================================
# 12. 分类模型训练与评价
# ======================================================================

def run_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    main_criterion: nn.Module,
    binary_criterion: nn.Module,
    device: torch.device,
    optimizer: Optional[torch.optim.Optimizer] = None,
) -> Dict[str, object]:
    is_training = optimizer is not None
    model.train(is_training)

    total_loss_sum = 0.0
    main_loss_sum = 0.0
    binary_loss_sum = 0.0
    sample_count = 0

    y_true_list = []
    y_pred_list = []
    probability_list = []
    binary_probability_list = []
    snr_list = []
    base_id_list = []
    gate_list = []

    context = torch.enable_grad() if is_training else torch.no_grad()
    with context:
        for batch in loader:
            labels = batch["label"].to(device, non_blocking=True)
            binary_labels = labels_to_binary(labels)

            if is_training:
                optimizer.zero_grad(set_to_none=True)

            output = forward_model(model, batch, device)
            main_loss = main_criterion(output["main_logits"], labels)
            binary_loss = binary_criterion(output["binary_logits"], binary_labels)
            total_loss = main_loss + AUXILIARY_LOSS_WEIGHT * binary_loss

            if is_training:
                total_loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), GRADIENT_CLIP_NORM)
                optimizer.step()

            probabilities = torch.softmax(output["main_logits"], dim=1)
            binary_probabilities = torch.softmax(output["binary_logits"], dim=1)
            predictions = torch.argmax(probabilities, dim=1)

            batch_size = labels.size(0)
            total_loss_sum += total_loss.item() * batch_size
            main_loss_sum += main_loss.item() * batch_size
            binary_loss_sum += binary_loss.item() * batch_size
            sample_count += batch_size

            y_true_list.append(labels.detach().cpu().numpy())
            y_pred_list.append(predictions.detach().cpu().numpy())
            probability_list.append(probabilities.detach().cpu().numpy())
            binary_probability_list.append(binary_probabilities.detach().cpu().numpy())
            snr_list.append(batch["input_snr"].numpy())
            base_id_list.append(batch["base_sample_id"].numpy())
            if output["gate_alpha"] is not None:
                gate_list.append(output["gate_alpha"].detach().cpu().numpy())

    y_true = np.concatenate(y_true_list)
    y_pred = np.concatenate(y_pred_list)
    probabilities = np.concatenate(probability_list, axis=0)
    binary_probabilities = np.concatenate(binary_probability_list, axis=0)

    metrics = calculate_metrics(y_true, y_pred)
    metrics.update({
        "total_loss": total_loss_sum / max(sample_count, 1),
        "main_loss": main_loss_sum / max(sample_count, 1),
        "binary_loss": binary_loss_sum / max(sample_count, 1),
        "mean_confidence": float(np.mean(np.max(probabilities, axis=1))),
        "mean_gate_alpha": float(np.mean(np.concatenate(gate_list, axis=0)))
        if gate_list else np.nan,
    })

    return {
        "metrics": metrics,
        "y_true": y_true,
        "y_pred": y_pred,
        "probabilities": probabilities,
        "binary_probabilities": binary_probabilities,
        "input_snr": np.concatenate(snr_list).astype(np.int64),
        "base_sample_id": np.concatenate(base_id_list).astype(np.int64),
    }


def save_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    method: str,
    seed: int,
) -> None:
    cm = confusion_matrix(y_true, y_pred, labels=np.arange(NUM_CLASSES))
    fig, ax = plt.subplots(figsize=(11, 9.5))
    image = ax.imshow(cm, interpolation="nearest", cmap="Blues", aspect="equal")
    colorbar = fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    colorbar.set_label("Number of Samples", fontsize=12)

    ticks = np.arange(NUM_CLASSES)
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    ax.set_xticklabels(CLASS_NAMES, rotation=45, ha="right", fontsize=9)
    ax.set_yticklabels(CLASS_NAMES, fontsize=9)
    ax.set_xlabel("Predicted Class", fontsize=13)
    ax.set_ylabel("True Class", fontsize=13)
    ax.set_title(f"{METHOD_NAMES[method]} (Seed {seed})", fontsize=14)

    threshold = cm.max() / 2.0
    for row in range(cm.shape[0]):
        for col in range(cm.shape[1]):
            ax.text(
                col, row, str(cm[row, col]), ha="center", va="center",
                fontsize=7.5,
                color="white" if cm[row, col] > threshold else "black",
            )

    ax.set_ylim(NUM_CLASSES - 0.5, -0.5)
    fig.tight_layout()
    fig.savefig(
        CONFUSION_DIR / f"{method}_seed_{seed}_confusion_matrix.png",
        dpi=600,
        bbox_inches="tight",
    )
    plt.close(fig)


def save_test_predictions(
    result: Dict[str, object],
    method: str,
    seed: int,
) -> None:
    probabilities = result["probabilities"]
    dataframe = pd.DataFrame({
        "method": METHOD_NAMES[method],
        "seed": seed,
        "base_sample_id": result["base_sample_id"],
        "input_snr": result["input_snr"],
        "true_label": result["y_true"],
        "true_name": [CLASS_NAMES[i] for i in result["y_true"]],
        "pred_label": result["y_pred"],
        "pred_name": [CLASS_NAMES[i] for i in result["y_pred"]],
        "correct": (result["y_true"] == result["y_pred"]).astype(np.int64),
        "max_probability": np.max(probabilities, axis=1),
    })
    for class_index, class_name in enumerate(CLASS_NAMES):
        dataframe[f"prob_{class_index}_{class_name}"] = probabilities[:, class_index]
    dataframe.to_csv(
        PREDICTION_DIR / f"{method}_seed_{seed}_test_predictions.csv",
        index=False,
        encoding="utf-8-sig",
    )


def calculate_per_snr_results(
    result: Dict[str, object],
    method: str,
    seed: int,
) -> List[Dict[str, object]]:
    records = []
    for snr in INPUT_SNRS:
        mask = result["input_snr"] == snr
        metrics = calculate_metrics(result["y_true"][mask], result["y_pred"][mask])
        records.append({
            "method": method,
            "method_name": METHOD_NAMES[method],
            "seed": seed,
            "snr_db": snr,
            "sample_count": int(mask.sum()),
            **metrics,
        })
    return records


def train_classifier_once(
    method: str,
    seed: int,
    train_data: Dict[str, np.ndarray],
    validation_data: Dict[str, np.ndarray],
    test_data: Dict[str, np.ndarray],
    main_class_weights: torch.Tensor,
    binary_class_weights: torch.Tensor,
    device: torch.device,
) -> Tuple[Dict[str, object], pd.DataFrame, List[Dict[str, object]]]:
    set_random_seed(seed)
    train_loader = create_comparison_loader(train_data, True, seed)
    validation_loader = create_comparison_loader(validation_data, False, seed)
    test_loader = create_comparison_loader(test_data, False, seed)

    model = build_model(method).to(device)
    total_parameters, trainable_parameters = count_parameters(model)

    main_criterion = nn.CrossEntropyLoss(
        weight=main_class_weights.to(device),
        label_smoothing=LABEL_SMOOTHING,
    )
    binary_criterion = nn.CrossEntropyLoss(weight=binary_class_weights.to(device))
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=6, min_lr=1e-6
    )

    max_epochs = 10 if QUICK_TEST else MAX_EPOCHS
    patience = 5 if QUICK_TEST else EARLY_STOPPING_PATIENCE

    best_macro_f1 = -np.inf
    best_validation_loss = np.inf
    best_epoch = 0
    best_state = None
    no_improvement = 0
    history_records = []
    start_time = time.time()

    print("\n" + "=" * 105)
    print(f"方法：{METHOD_NAMES[method]} | seed={seed} | 参数量={total_parameters:,}")
    print("=" * 105)

    for epoch in range(1, max_epochs + 1):
        train_result = run_one_epoch(
            model, train_loader, main_criterion, binary_criterion, device, optimizer
        )
        validation_result = run_one_epoch(
            model, validation_loader, main_criterion, binary_criterion, device, None
        )

        train_metrics = train_result["metrics"]
        validation_metrics = validation_result["metrics"]
        current_lr = optimizer.param_groups[0]["lr"]

        history_records.append({
            "method": method,
            "method_name": METHOD_NAMES[method],
            "seed": seed,
            "epoch": epoch,
            "learning_rate": current_lr,
            "train_total_loss": train_metrics["total_loss"],
            "train_accuracy": train_metrics["accuracy"],
            "train_macro_f1": train_metrics["macro_f1"],
            "validation_total_loss": validation_metrics["total_loss"],
            "validation_accuracy": validation_metrics["accuracy"],
            "validation_macro_precision": validation_metrics["macro_precision"],
            "validation_macro_recall": validation_metrics["macro_recall"],
            "validation_macro_f1": validation_metrics["macro_f1"],
            "validation_mean_gate_alpha": validation_metrics["mean_gate_alpha"],
        })

        print(
            f"Epoch {epoch:03d}/{max_epochs} | LR={current_lr:.2e} | "
            f"Train Acc={train_metrics['accuracy']:.4f} | "
            f"Val Loss={validation_metrics['total_loss']:.6f} | "
            f"Val Acc={validation_metrics['accuracy']:.4f} | "
            f"Val Macro-F1={validation_metrics['macro_f1']:.4f}"
        )

        current_macro_f1 = validation_metrics["macro_f1"]
        current_loss = validation_metrics["total_loss"]
        improved = (
            current_macro_f1 > best_macro_f1 + 1e-8
            or (
                abs(current_macro_f1 - best_macro_f1) <= 1e-8
                and current_loss < best_validation_loss
            )
        )

        if improved:
            best_macro_f1 = current_macro_f1
            best_validation_loss = current_loss
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            no_improvement = 0
        else:
            no_improvement += 1

        scheduler.step(current_macro_f1)
        if no_improvement >= patience:
            print(f"触发早停：验证集 Macro-F1 连续 {patience} 轮未提升。")
            break

    if best_state is None:
        raise RuntimeError(f"{METHOD_NAMES[method]} 未获得有效最优模型。")

    training_time = time.time() - start_time
    model.load_state_dict(best_state)
    validation_result = run_one_epoch(
        model, validation_loader, main_criterion, binary_criterion, device, None
    )
    test_result = run_one_epoch(
        model, test_loader, main_criterion, binary_criterion, device, None
    )

    if SAVE_BEST_MODELS:
        torch.save({
            "method": method,
            "method_name": METHOD_NAMES[method],
            "seed": seed,
            "best_epoch": best_epoch,
            "model_state_dict": best_state,
            "validation_metrics": validation_result["metrics"],
            "test_metrics": test_result["metrics"],
        }, MODEL_DIR / f"{method}_seed_{seed}_best.pth")

    save_test_predictions(test_result, method, seed)
    save_confusion_matrix(test_result["y_true"], test_result["y_pred"], method, seed)
    per_snr_records = calculate_per_snr_results(test_result, method, seed)

    summary = {
        "method": method,
        "method_name": METHOD_NAMES[method],
        "method_name_cn": METHOD_NAMES_CN[method],
        "input_feature": METHOD_INPUT_DESCRIPTIONS[method],
        "seed": seed,
        "best_epoch": best_epoch,
        "total_parameters": total_parameters,
        "trainable_parameters": trainable_parameters,
        "training_time_seconds": training_time,
        "validation_accuracy": validation_result["metrics"]["accuracy"],
        "validation_macro_f1": validation_result["metrics"]["macro_f1"],
        "test_accuracy": test_result["metrics"]["accuracy"],
        "test_balanced_accuracy": test_result["metrics"]["balanced_accuracy"],
        "test_macro_precision": test_result["metrics"]["macro_precision"],
        "test_macro_recall": test_result["metrics"]["macro_recall"],
        "test_macro_f1": test_result["metrics"]["macro_f1"],
        "test_weighted_f1": test_result["metrics"]["weighted_f1"],
        "test_mean_confidence": test_result["metrics"]["mean_confidence"],
        "test_mean_gate_alpha": test_result["metrics"]["mean_gate_alpha"],
    }

    report = classification_report(
        test_result["y_true"],
        test_result["y_pred"],
        labels=np.arange(NUM_CLASSES),
        target_names=CLASS_NAMES,
        zero_division=0,
        output_dict=True,
    )
    with open(
        RESULT_DIR / f"{method}_seed_{seed}_classification_report.json",
        "w", encoding="utf-8"
    ) as file:
        json.dump(report, file, ensure_ascii=False, indent=2)

    print(
        f"完成：{METHOD_NAMES[method]} | seed={seed} | "
        f"最佳轮次={best_epoch} | Test Accuracy={summary['test_accuracy']:.4f} | "
        f"Test Macro-F1={summary['test_macro_f1']:.4f}"
    )
    return summary, pd.DataFrame(history_records), per_snr_records


# ======================================================================
# 13. 方法输入构造
# ======================================================================

def package_method_data(
    split_data: Dict[str, np.ndarray],
    input1: np.ndarray,
    input2: Optional[np.ndarray] = None,
) -> Dict[str, np.ndarray]:
    result = {
        "input1": input1.astype(np.float32),
        "label": split_data["label"],
        "input_snr": split_data["input_snr"],
        "base_sample_id": split_data["base_sample_id"],
    }
    if input2 is not None:
        result["input2"] = input2.astype(np.float32)
    return result


def construct_method_datasets(
    method: str,
    split_arrays: Dict[str, Dict[str, np.ndarray]],
    dae_features: Dict[str, Dict[str, np.ndarray]],
    ordinary_ae_latent: Optional[Dict[str, np.ndarray]],
    standardized_residuals: Dict[str, Dict[str, np.ndarray]],
) -> Dict[str, Dict[str, np.ndarray]]:
    output = {}
    for split in ["train", "validation", "test"]:
        base = split_arrays[split]
        if method in ["mlp", "cnn1d"]:
            output[split] = package_method_data(base, base["x"])
        elif method == "ae_classifier":
            if ordinary_ae_latent is None:
                raise ValueError("AE+分类器缺少普通AE潜在特征。")
            output[split] = package_method_data(base, ordinary_ae_latent[split])
        elif method == "dae_classifier":
            output[split] = package_method_data(base, dae_features[split]["latent"])
        elif method == "dae_reconstruction_error":
            output[split] = package_method_data(
                base,
                dae_features[split]["latent"],
                standardized_residuals["ordinary"][split],
            )
        elif method == "proposed":
            output[split] = package_method_data(
                base,
                dae_features[split]["latent"],
                standardized_residuals["normal"][split],
            )
        else:
            raise ValueError(f"未知方法：{method}")
    return output


# ======================================================================
# 14. 结果汇总与绘图
# ======================================================================

def summarize_results(all_runs_df: pd.DataFrame) -> pd.DataFrame:
    metrics = [
        "test_accuracy",
        "test_balanced_accuracy",
        "test_macro_precision",
        "test_macro_recall",
        "test_macro_f1",
        "test_weighted_f1",
        "test_mean_confidence",
        "test_mean_gate_alpha",
        "training_time_seconds",
        "best_epoch",
        "total_parameters",
    ]

    records = []
    for method in METHODS:
        group = all_runs_df[all_runs_df["method"] == method]
        if group.empty:
            continue
        record = {
            "method": method,
            "method_name": METHOD_NAMES[method],
            "method_name_cn": METHOD_NAMES_CN[method],
            "input_feature": METHOD_INPUT_DESCRIPTIONS[method],
            "run_count": len(group),
        }
        for metric in metrics:
            values = group[metric].dropna().to_numpy(dtype=float)
            record[f"{metric}_mean"] = float(np.mean(values)) if len(values) else np.nan
            record[f"{metric}_std"] = (
                float(np.std(values, ddof=1)) if len(values) > 1 else 0.0
            )
        records.append(record)

    return pd.DataFrame(records)


def export_table7(summary_df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for method in METHODS:
        row = summary_df[summary_df["method"] == method]
        if row.empty:
            continue
        row = row.iloc[0]
        rows.append({
            "方法": METHOD_NAMES_CN[method],
            "输入特征": METHOD_INPUT_DESCRIPTIONS[method],
            "Accuracy/%": format_mean_std(
                row["test_accuracy_mean"], row["test_accuracy_std"]
            ),
            "Macro Precision/%": format_mean_std(
                row["test_macro_precision_mean"],
                row["test_macro_precision_std"],
            ),
            "Macro Recall/%": format_mean_std(
                row["test_macro_recall_mean"],
                row["test_macro_recall_std"],
            ),
            "Macro-F1/%": format_mean_std(
                row["test_macro_f1_mean"], row["test_macro_f1_std"]
            ),
        })
    return pd.DataFrame(rows)


def plot_comparison(summary_df: pd.DataFrame) -> None:
    ordered = summary_df.set_index("method").loc[
        [method for method in METHODS if method in summary_df["method"].values]
    ].reset_index()

    x = np.arange(len(ordered))
    width = 0.36

    accuracy_mean = ordered["test_accuracy_mean"].to_numpy() * 100
    accuracy_std = ordered["test_accuracy_std"].to_numpy() * 100
    macro_f1_mean = ordered["test_macro_f1_mean"].to_numpy() * 100
    macro_f1_std = ordered["test_macro_f1_std"].to_numpy() * 100

    fig, ax = plt.subplots(figsize=(12, 6.8))
    bars1 = ax.bar(
        x - width / 2, accuracy_mean, width,
        yerr=accuracy_std, capsize=4, label="Accuracy"
    )
    bars2 = ax.bar(
        x + width / 2, macro_f1_mean, width,
        yerr=macro_f1_std, capsize=4, label="Macro-F1"
    )

    ax.set_ylabel("Performance (%)", fontsize=13)
    ax.set_xlabel("Method", fontsize=13)
    ax.set_xticks(x)
    ax.set_xticklabels(ordered["method_name"], rotation=20, ha="right", fontsize=10)
    ax.legend(fontsize=11)
    ax.grid(axis="y", linestyle="--", alpha=0.35)

    lower_bound = max(0.0, min(np.min(accuracy_mean), np.min(macro_f1_mean)) - 5.0)
    ax.set_ylim(lower_bound, 100.5)

    for bars in [bars1, bars2]:
        for bar in bars:
            height = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                height + 0.5,
                f"{height:.2f}",
                ha="center", va="bottom", fontsize=8.5,
            )

    fig.tight_layout()
    fig.savefig(
        PLOT_DIR / "comparison_accuracy_macro_f1.png",
        dpi=600,
        bbox_inches="tight",
    )
    plt.close(fig)


# ======================================================================
# 15. 主程序
# ======================================================================

def main() -> None:
    create_directories()

    seeds = [RANDOM_SEEDS[0]] if QUICK_TEST else RANDOM_SEEDS
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("=" * 110)
    print("不同故障诊断方法对比实验")
    print("=" * 110)
    print(f"运行设备：{device}")
    print(f"随机种子：{seeds}")
    print(f"输出目录：{OUTPUT_DIR}")

    source_data = load_source_data()
    split_arrays = {
        split: build_split_arrays(source_data, split)
        for split in ["train", "validation", "test"]
    }

    # 预先提取固定的 DAE 特征，避免每个随机种子重复计算
    dae_encoder, clean_decoder, normal_decoder = load_pretrained_dae_models(device)
    dae_features = {
        split: batch_extract_dae_features(
            split_arrays[split], dae_encoder, clean_decoder, normal_decoder, device
        )
        for split in ["train", "validation", "test"]
    }

    # 分别使用训练集正常样本拟合两种残差的标准化参数
    (
        ordinary_train, ordinary_validation, ordinary_test,
        ordinary_mean, ordinary_std,
    ) = fit_and_apply_normal_residual_standardization(
        dae_features["train"]["ordinary_residual"],
        dae_features["validation"]["ordinary_residual"],
        dae_features["test"]["ordinary_residual"],
        split_arrays["train"]["label"],
    )

    (
        normal_train, normal_validation, normal_test,
        normal_mean, normal_std,
    ) = fit_and_apply_normal_residual_standardization(
        dae_features["train"]["normal_residual"],
        dae_features["validation"]["normal_residual"],
        dae_features["test"]["normal_residual"],
        split_arrays["train"]["label"],
    )

    np.savez(
        RESULT_DIR / "residual_standardization_parameters.npz",
        ordinary_residual_mean=ordinary_mean,
        ordinary_residual_std=ordinary_std,
        normal_residual_mean=normal_mean,
        normal_residual_std=normal_std,
    )

    standardized_residuals = {
        "ordinary": {
            "train": ordinary_train,
            "validation": ordinary_validation,
            "test": ordinary_test,
        },
        "normal": {
            "train": normal_train,
            "validation": normal_validation,
            "test": normal_test,
        },
    }

    main_class_weights = calculate_main_class_weights(split_arrays["train"]["label"])
    binary_class_weights = calculate_binary_class_weights(split_arrays["train"]["label"])

    all_run_records = []
    all_history_frames = []
    all_ae_history_frames = []
    all_per_snr_records = []

    for seed in seeds:
        # 普通AE只为 AE+分类器组训练一次，然后冻结编码器提取潜在特征
        ordinary_ae, ae_history = train_ordinary_autoencoder(
            split_arrays["train"]["x"],
            split_arrays["validation"]["x"],
            seed,
            device,
        )
        if not ae_history.empty:
            all_ae_history_frames.append(ae_history)

        ordinary_ae_latent = {
            split: batch_extract_ordinary_ae_latent(
                split_arrays[split], ordinary_ae, device
            )
            for split in ["train", "validation", "test"]
        }

        # 释放普通AE解码器占用，潜在特征已保存到内存
        del ordinary_ae
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        for method in METHODS:
            datasets = construct_method_datasets(
                method=method,
                split_arrays=split_arrays,
                dae_features=dae_features,
                ordinary_ae_latent=ordinary_ae_latent,
                standardized_residuals=standardized_residuals,
            )

            summary, history_df, per_snr_records = train_classifier_once(
                method=method,
                seed=seed,
                train_data=datasets["train"],
                validation_data=datasets["validation"],
                test_data=datasets["test"],
                main_class_weights=main_class_weights,
                binary_class_weights=binary_class_weights,
                device=device,
            )

            all_run_records.append(summary)
            all_history_frames.append(history_df)
            all_per_snr_records.extend(per_snr_records)

            # 每完成一组立即保存，意外中断时不会丢失已完成结果
            pd.DataFrame(all_run_records).to_csv(
                RESULT_DIR / "comparison_all_runs_partial.csv",
                index=False,
                encoding="utf-8-sig",
            )

    all_runs_df = pd.DataFrame(all_run_records)
    all_runs_df.to_csv(
        RESULT_DIR / "comparison_all_runs.csv",
        index=False,
        encoding="utf-8-sig",
    )

    if all_history_frames:
        pd.concat(all_history_frames, ignore_index=True).to_csv(
            RESULT_DIR / "training_histories.csv",
            index=False,
            encoding="utf-8-sig",
        )

    if all_ae_history_frames:
        pd.concat(all_ae_history_frames, ignore_index=True).to_csv(
            RESULT_DIR / "ordinary_ae_training_histories.csv",
            index=False,
            encoding="utf-8-sig",
        )

    pd.DataFrame(all_per_snr_records).to_csv(
        RESULT_DIR / "comparison_per_snr_results.csv",
        index=False,
        encoding="utf-8-sig",
    )

    summary_df = summarize_results(all_runs_df)
    summary_df.to_csv(
        RESULT_DIR / "comparison_summary_mean_std.csv",
        index=False,
        encoding="utf-8-sig",
    )

    table7_df = export_table7(summary_df)
    table7_df.to_csv(
        RESULT_DIR / "table7_for_paper.csv",
        index=False,
        encoding="utf-8-sig",
    )

    plot_comparison(summary_df)

    print("\n" + "=" * 110)
    print("对比实验全部完成：以下结果为三次独立实验的均值 ± 标准差")
    print("=" * 110)
    print(table7_df.to_string(index=False))
    print(f"\n完整结果目录：{RESULT_DIR}")
    print(f"论文表7：{RESULT_DIR / 'table7_for_paper.csv'}")
    print(f"对比图：{PLOT_DIR / 'comparison_accuracy_macro_f1.png'}")


if __name__ == "__main__":
    main()
