import os
import json
import random
import warnings
from typing import Dict, Tuple, List, Optional

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
)


# ============================================================
# 1. 路径配置
# ============================================================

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

OUTPUT_DIR = (
    r"C:\Users\袁泽宇\Desktop\dual_channel_stage9_improved"
)

BEST_MODEL_PATH = os.path.join(
    OUTPUT_DIR,
    "best_dual_channel_improved_model.pth",
)

RESULT_DIR = os.path.join(
    OUTPUT_DIR,
    "results",
)

PLOT_DIR = os.path.join(
    OUTPUT_DIR,
    "plots",
)

RESIDUAL_NORMALIZER_PATH = os.path.join(
    OUTPUT_DIR,
    "normal_residual_standardizer.npz",
)


# ============================================================
# 2. 参数配置
# ============================================================

INPUT_DIM = 60
LATENT_DIM = 32
PRETRAINED_DROPOUT = 0.10

INPUT_SNRS = [0, 15, 30, 60]

LABEL_14_NAMES = [
    "Normal",
    "DP",
    "fcomp1",
    "fcomp2",
    "fcomp3",
    "fcomp4",
    "fcomp5",
    "fcomp6",
    "fcomb1",
    "fcomb2",
    "fcomb3",
    "fcomb4",
    "fcomb5",
    "fcomb6",
]

BINARY_LABEL_NAMES = [
    "Normal",
    "Fault",
]

NUM_CLASSES = len(LABEL_14_NAMES)
NORMAL_CLASS_INDEX = 0

FEATURE_BATCH_SIZE = 512
TRAIN_BATCH_SIZE = 256
NUM_WORKERS = 0

MAX_EPOCHS = 150
EARLY_STOPPING_PATIENCE = 20

LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-4
LABEL_SMOOTHING = 0.02
GRADIENT_CLIP_NORM = 5.0

FUSION_DIM = 64
LATENT_MLP_EXPANSION = 2
LATENT_BLOCKS = 2
RESIDUAL_BRANCH_CHANNELS = 32
RESIDUAL_KERNEL_SIZES = [3, 5, 7]
ECA_KERNEL_SIZE = 3
DROPOUT = 0.20

# 正常类别主任务权重增益，建议先在1.1～1.3之间调整
NORMAL_CLASS_WEIGHT_MULTIPLIER = 1.20

# 二分类辅助损失权重，建议先在0.2～0.5之间调整
AUXILIARY_LOSS_WEIGHT = 0.30

# 二分类权重采用逆频率的平方根，避免权重过于极端
BINARY_WEIGHT_POWER = 0.50

# 标准差下限，避免除零
RESIDUAL_STD_EPS = 1e-6

# 验证集正常阈值搜索范围
THRESHOLD_MIN = 0.05
THRESHOLD_MAX = 0.95
THRESHOLD_STEP = 0.005

RANDOM_SEED = 42
USE_CLASS_WEIGHTS = True
SAVE_TEST_PROBABILITIES = True


# ============================================================
# 3. 环境设置
# ============================================================

plt.rcParams["font.sans-serif"] = [
    "SimHei",
    "Microsoft YaHei",
    "Arial Unicode MS",
    "DejaVu Sans",
]
plt.rcParams["axes.unicode_minus"] = False

warnings.filterwarnings(
    "ignore",
    category=UserWarning,
    module="matplotlib",
)


# ============================================================
# 4. 通用工具
# ============================================================

def create_directories() -> None:
    for path in [OUTPUT_DIR, RESULT_DIR, PLOT_DIR]:
        os.makedirs(path, exist_ok=True)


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
        return torch.load(
            path,
            map_location=device,
            weights_only=False,
        )
    except TypeError:
        return torch.load(
            path,
            map_location=device,
        )


def to_python_value(value):
    if isinstance(value, np.generic):
        return value.item()

    if isinstance(value, np.ndarray):
        return value.tolist()

    if isinstance(value, dict):
        return {
            str(key): to_python_value(item)
            for key, item in value.items()
        }

    if isinstance(value, (list, tuple)):
        return [
            to_python_value(item)
            for item in value
        ]

    return value


def labels_to_binary(
    labels: torch.Tensor,
) -> torch.Tensor:
    """
    0类为正常，其余13类均为故障。
    """
    return (
        labels != NORMAL_CLASS_INDEX
    ).long()


# ============================================================
# 5. 读取与检查数据
# ============================================================

def load_all_data() -> Dict[str, np.ndarray]:
    required_paths = [
        STANDARDIZED_DATA_PATH,
        PAIR_INDEX_PATH,
        DENOISING_AE_PATH,
        NORMAL_MANIFOLD_MODEL_PATH,
    ]

    for path in required_paths:
        if not os.path.exists(path):
            raise FileNotFoundError(
                f"找不到必要文件：\n{path}"
            )

    standardized = np.load(
        STANDARDIZED_DATA_PATH,
        allow_pickle=True,
    )

    pair_data = np.load(
        PAIR_INDEX_PATH,
        allow_pickle=True,
    )

    required_standardized_keys = [
        "X_60_scaled",
        "X_30_scaled",
        "X_15_scaled",
        "X_0_scaled",
        "label_14",
        "base_sample_id",
    ]

    required_pair_keys = [
        "train_pair_base_indices",
        "train_pair_input_snrs",
        "val_pair_base_indices",
        "val_pair_input_snrs",
        "test_pair_base_indices",
        "test_pair_input_snrs",
    ]

    for key in required_standardized_keys:
        if key not in standardized.files:
            raise KeyError(
                f"标准化数据文件中缺少键：{key}"
            )

    for key in required_pair_keys:
        if key not in pair_data.files:
            raise KeyError(
                f"数据对索引文件中缺少键：{key}"
            )

    data = {
        "X_60": standardized["X_60_scaled"].astype(np.float32),
        "X_30": standardized["X_30_scaled"].astype(np.float32),
        "X_15": standardized["X_15_scaled"].astype(np.float32),
        "X_0": standardized["X_0_scaled"].astype(np.float32),
        "label_14": standardized["label_14"].astype(np.int64),
        "base_sample_id": standardized["base_sample_id"].astype(np.int64),

        "train_pair_base_indices":
            pair_data["train_pair_base_indices"].astype(np.int64),
        "train_pair_input_snrs":
            pair_data["train_pair_input_snrs"].astype(np.int64),

        "val_pair_base_indices":
            pair_data["val_pair_base_indices"].astype(np.int64),
        "val_pair_input_snrs":
            pair_data["val_pair_input_snrs"].astype(np.int64),

        "test_pair_base_indices":
            pair_data["test_pair_base_indices"].astype(np.int64),
        "test_pair_input_snrs":
            pair_data["test_pair_input_snrs"].astype(np.int64),
    }

    validate_data(data)
    return data


def validate_data(
    data: Dict[str, np.ndarray],
) -> None:
    sample_count = data["X_60"].shape[0]

    for key in ["X_60", "X_30", "X_15", "X_0"]:
        array = data[key]

        if array.ndim != 2:
            raise ValueError(
                f"{key}必须是二维数组，当前形状：{array.shape}"
            )

        if array.shape != (sample_count, INPUT_DIM):
            raise ValueError(
                f"{key}形状错误：{array.shape}，"
                f"预期为({sample_count}, {INPUT_DIM})。"
            )

        if not np.isfinite(array).all():
            raise ValueError(
                f"{key}中存在NaN或无穷大。"
            )

    unique_labels = np.unique(
        data["label_14"]
    )

    expected_labels = np.arange(
        NUM_CLASSES
    )

    if not np.array_equal(
        unique_labels,
        expected_labels,
    ):
        raise ValueError(
            "label_14类别编号必须为连续的0～13。\n"
            f"实际类别：{unique_labels.tolist()}"
        )

    split_keys = {
        "训练集": (
            "train_pair_base_indices",
            "train_pair_input_snrs",
        ),
        "验证集": (
            "val_pair_base_indices",
            "val_pair_input_snrs",
        ),
        "测试集": (
            "test_pair_base_indices",
            "test_pair_input_snrs",
        ),
    }

    print("\n数据检查：")
    print(f"基础样本数量：{sample_count}")
    print(f"输入特征维度：{INPUT_DIM}")
    print(f"状态类别数量：{NUM_CLASSES}")

    for split_name, (index_key, snr_key) in split_keys.items():
        indices = data[index_key]
        snrs = data[snr_key]

        if len(indices) != len(snrs):
            raise ValueError(
                f"{split_name}索引数量与SNR数量不一致。"
            )

        if len(indices) == 0:
            raise ValueError(
                f"{split_name}为空。"
            )

        if np.min(indices) < 0 or np.max(indices) >= sample_count:
            raise IndexError(
                f"{split_name}存在越界索引。"
            )

        invalid_snrs = sorted(
            set(np.unique(snrs).tolist())
            - set(INPUT_SNRS)
        )

        if invalid_snrs:
            raise ValueError(
                f"{split_name}存在不支持的SNR：{invalid_snrs}"
            )

        print(
            f"{split_name}数据对：{len(indices)}"
        )


# ============================================================
# 6. 第3章预训练模型
# ============================================================

class DenoisingEncoder(nn.Module):

    def __init__(
        self,
        input_dim: int = 60,
        latent_dim: int = 32,
        dropout: float = 0.1,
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

    def forward(
        self,
        x: torch.Tensor,
    ) -> torch.Tensor:
        return self.network(x)


class Decoder(nn.Module):

    def __init__(
        self,
        latent_dim: int = 32,
        output_dim: int = 60,
        dropout: float = 0.1,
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

    def forward(
        self,
        z: torch.Tensor,
    ) -> torch.Tensor:
        return self.network(z)


def load_pretrained_models(
    device: torch.device,
) -> Tuple[nn.Module, nn.Module, nn.Module]:
    encoder = DenoisingEncoder(
        input_dim=INPUT_DIM,
        latent_dim=LATENT_DIM,
        dropout=PRETRAINED_DROPOUT,
    ).to(device)

    clean_decoder = Decoder(
        latent_dim=LATENT_DIM,
        output_dim=INPUT_DIM,
        dropout=PRETRAINED_DROPOUT,
    ).to(device)

    normal_decoder = Decoder(
        latent_dim=LATENT_DIM,
        output_dim=INPUT_DIM,
        dropout=PRETRAINED_DROPOUT,
    ).to(device)

    denoising_checkpoint = torch_load_compatible(
        DENOISING_AE_PATH,
        device,
    )

    normal_checkpoint = torch_load_compatible(
        NORMAL_MANIFOLD_MODEL_PATH,
        device,
    )

    encoder.load_state_dict(
        denoising_checkpoint["encoder_state_dict"]
    )

    clean_decoder.load_state_dict(
        denoising_checkpoint["decoder_state_dict"]
    )

    normal_decoder.load_state_dict(
        normal_checkpoint["normal_decoder_state_dict"]
    )

    for model in [encoder, clean_decoder, normal_decoder]:
        for parameter in model.parameters():
            parameter.requires_grad = False
        model.eval()

    print("\n第3章预训练模型加载完成：")
    print("去噪编码器：已冻结")
    print("通用去噪解码器：已冻结")
    print("正常流形解码器：已冻结")

    return encoder, clean_decoder, normal_decoder


# ============================================================
# 7. 原始数据对数据集
# ============================================================

class PairInputDataset(Dataset):

    def __init__(
        self,
        data: Dict[str, np.ndarray],
        pair_base_indices: np.ndarray,
        pair_input_snrs: np.ndarray,
    ):
        super().__init__()

        self.data = data
        self.pair_base_indices = np.asarray(
            pair_base_indices,
            dtype=np.int64,
        )
        self.pair_input_snrs = np.asarray(
            pair_input_snrs,
            dtype=np.int64,
        )

        self.feature_by_snr = {
            0: data["X_0"],
            15: data["X_15"],
            30: data["X_30"],
            60: data["X_60"],
        }

    def __len__(self) -> int:
        return len(self.pair_base_indices)

    def __getitem__(
        self,
        index: int,
    ) -> Dict[str, torch.Tensor]:
        base_index = int(
            self.pair_base_indices[index]
        )

        input_snr = int(
            self.pair_input_snrs[index]
        )

        x_input = self.feature_by_snr[
            input_snr
        ][base_index]

        return {
            "x_input": torch.from_numpy(
                x_input.copy()
            ).float(),

            "label": torch.tensor(
                self.data["label_14"][base_index],
                dtype=torch.long,
            ),

            "input_snr": torch.tensor(
                input_snr,
                dtype=torch.long,
            ),

            "base_sample_id": torch.tensor(
                self.data["base_sample_id"][base_index],
                dtype=torch.long,
            ),
        }


def create_pair_loader(
    data: Dict[str, np.ndarray],
    split_name: str,
) -> DataLoader:
    if split_name == "train":
        indices = data["train_pair_base_indices"]
        snrs = data["train_pair_input_snrs"]

    elif split_name == "validation":
        indices = data["val_pair_base_indices"]
        snrs = data["val_pair_input_snrs"]

    elif split_name == "test":
        indices = data["test_pair_base_indices"]
        snrs = data["test_pair_input_snrs"]

    else:
        raise ValueError(
            f"未知数据划分：{split_name}"
        )

    dataset = PairInputDataset(
        data=data,
        pair_base_indices=indices,
        pair_input_snrs=snrs,
    )

    return DataLoader(
        dataset,
        batch_size=FEATURE_BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=torch.cuda.is_available(),
        drop_last=False,
    )


# ============================================================
# 8. 生成双通道输入特征
# ============================================================

def extract_dual_channel_features(
    split_name: str,
    loader: DataLoader,
    encoder: nn.Module,
    clean_decoder: nn.Module,
    normal_decoder: nn.Module,
    device: torch.device,
) -> Dict[str, np.ndarray]:
    latent_list = []
    residual_list = []
    label_list = []
    snr_list = []
    base_id_list = []

    encoder.eval()
    clean_decoder.eval()
    normal_decoder.eval()

    with torch.no_grad():
        for batch in loader:
            x_input = batch["x_input"].to(
                device,
                non_blocking=True,
            )

            latent = encoder(x_input)
            clean_reconstruction = clean_decoder(latent)
            normal_reconstruction = normal_decoder(latent)

            residual_absolute = torch.abs(
                clean_reconstruction
                - normal_reconstruction
            )

            latent_list.append(
                latent.cpu().numpy()
            )
            residual_list.append(
                residual_absolute.cpu().numpy()
            )
            label_list.append(
                batch["label"].numpy()
            )
            snr_list.append(
                batch["input_snr"].numpy()
            )
            base_id_list.append(
                batch["base_sample_id"].numpy()
            )

    result = {
        "latent": np.concatenate(
            latent_list,
            axis=0,
        ).astype(np.float32),

        "residual": np.concatenate(
            residual_list,
            axis=0,
        ).astype(np.float32),

        "label": np.concatenate(
            label_list,
            axis=0,
        ).astype(np.int64),

        "input_snr": np.concatenate(
            snr_list,
            axis=0,
        ).astype(np.int64),

        "base_sample_id": np.concatenate(
            base_id_list,
            axis=0,
        ).astype(np.int64),
    }

    for key in ["latent", "residual"]:
        if not np.isfinite(result[key]).all():
            raise ValueError(
                f"{split_name}的{key}中存在NaN或无穷大。"
            )

    print(
        f"{split_name}特征生成完成："
        f"latent={result['latent'].shape}，"
        f"raw_residual={result['residual'].shape}"
    )

    return result


# ============================================================
# 9. 正常残差基线标准化
# ============================================================

def fit_normal_residual_standardizer(
    train_features: Dict[str, np.ndarray],
) -> Tuple[np.ndarray, np.ndarray]:
    normal_mask = (
        train_features["label"]
        == NORMAL_CLASS_INDEX
    )

    normal_count = int(
        np.sum(normal_mask)
    )

    if normal_count == 0:
        raise ValueError(
            "训练集中不存在正常样本，无法计算正常残差基线。"
        )

    normal_residual = train_features[
        "residual"
    ][normal_mask]

    mean = np.mean(
        normal_residual,
        axis=0,
    ).astype(np.float32)

    std = np.std(
        normal_residual,
        axis=0,
        ddof=0,
    ).astype(np.float32)

    std = np.maximum(
        std,
        RESIDUAL_STD_EPS,
    ).astype(np.float32)

    np.savez(
        RESIDUAL_NORMALIZER_PATH,
        normal_residual_mean=mean,
        normal_residual_std=std,
        normal_training_sample_count=np.array(
            [normal_count],
            dtype=np.int64,
        ),
    )

    print("\n正常残差基线计算完成：")
    print(f"训练集正常数据对数量：{normal_count}")
    print(
        f"残差均值范围："
        f"[{mean.min():.6f}, {mean.max():.6f}]"
    )
    print(
        f"残差标准差范围："
        f"[{std.min():.6f}, {std.max():.6f}]"
    )

    return mean, std


def apply_residual_standardization(
    feature_data: Dict[str, np.ndarray],
    mean: np.ndarray,
    std: np.ndarray,
    split_name: str,
) -> None:
    standardized = (
        feature_data["residual"] - mean
    ) / std

    standardized = standardized.astype(
        np.float32
    )

    if not np.isfinite(standardized).all():
        raise ValueError(
            f"{split_name}残差标准化后存在NaN或无穷大。"
        )

    feature_data["residual_raw"] = (
        feature_data["residual"]
    )

    feature_data["residual"] = standardized

    print(
        f"{split_name}残差标准化完成："
        f"均值={standardized.mean():.6f}，"
        f"标准差={standardized.std():.6f}"
    )


# ============================================================
# 10. 双通道特征数据集
# ============================================================

class DualFeatureDataset(Dataset):

    def __init__(
        self,
        feature_data: Dict[str, np.ndarray],
    ):
        super().__init__()

        self.latent = torch.from_numpy(
            feature_data["latent"]
        ).float()

        self.residual = torch.from_numpy(
            feature_data["residual"]
        ).float()

        self.label = torch.from_numpy(
            feature_data["label"]
        ).long()

        self.input_snr = torch.from_numpy(
            feature_data["input_snr"]
        ).long()

        self.base_sample_id = torch.from_numpy(
            feature_data["base_sample_id"]
        ).long()

    def __len__(self) -> int:
        return len(self.label)

    def __getitem__(
        self,
        index: int,
    ) -> Dict[str, torch.Tensor]:
        return {
            "latent": self.latent[index],
            "residual": self.residual[index],
            "label": self.label[index],
            "input_snr": self.input_snr[index],
            "base_sample_id": self.base_sample_id[index],
        }


def create_feature_loader(
    feature_data: Dict[str, np.ndarray],
    shuffle: bool,
) -> DataLoader:
    dataset = DualFeatureDataset(
        feature_data
    )

    return DataLoader(
        dataset,
        batch_size=TRAIN_BATCH_SIZE,
        shuffle=shuffle,
        num_workers=NUM_WORKERS,
        pin_memory=torch.cuda.is_available(),
        drop_last=False,
    )


# ============================================================
# 11. 潜在特征通道：ResMLP
# ============================================================

class ResMLPBlock(nn.Module):

    def __init__(
        self,
        dim: int,
        expansion: int = 2,
        dropout: float = 0.2,
    ):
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

    def forward(
        self,
        x: torch.Tensor,
    ) -> torch.Tensor:
        transformed = self.transform(
            self.pre_norm(x)
        )

        return self.output_norm(
            x + transformed
        )


class LatentFeatureBranch(nn.Module):

    def __init__(
        self,
        latent_dim: int,
        output_dim: int,
        expansion: int,
        num_blocks: int,
        dropout: float,
    ):
        super().__init__()

        self.input_projection = nn.Sequential(
            nn.Linear(latent_dim, output_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

        self.blocks = nn.Sequential(
            *[
                ResMLPBlock(
                    dim=output_dim,
                    expansion=expansion,
                    dropout=dropout,
                )
                for _ in range(num_blocks)
            ]
        )

    def forward(
        self,
        latent: torch.Tensor,
    ) -> torch.Tensor:
        x = self.input_projection(latent)
        return self.blocks(x)


# ============================================================
# 12. 残差特征通道：多尺度1D-CNN + ECA
# ============================================================

class ECAAttention1D(nn.Module):

    def __init__(
        self,
        kernel_size: int = 3,
    ):
        super().__init__()

        if kernel_size % 2 == 0:
            raise ValueError(
                "ECA卷积核大小必须为奇数。"
            )

        self.global_pool = nn.AdaptiveAvgPool1d(1)

        self.channel_conv = nn.Conv1d(
            in_channels=1,
            out_channels=1,
            kernel_size=kernel_size,
            padding=(kernel_size - 1) // 2,
            bias=False,
        )

        self.sigmoid = nn.Sigmoid()

    def forward(
        self,
        x: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        # x: [B, C, L]
        descriptor = self.global_pool(
            x
        ).squeeze(-1)                     # [B, C]

        descriptor = descriptor.unsqueeze(
            1
        )                                  # [B, 1, C]

        attention = self.sigmoid(
            self.channel_conv(descriptor)
        )                                  # [B, 1, C]

        attention = attention.squeeze(
            1
        ).unsqueeze(-1)                    # [B, C, 1]

        return x * attention, attention.squeeze(-1)


class MultiScaleResidualBranch(nn.Module):

    def __init__(
        self,
        residual_dim: int,
        output_dim: int,
        branch_channels: int,
        kernel_sizes: List[int],
        eca_kernel_size: int,
        dropout: float,
    ):
        super().__init__()

        self.residual_dim = residual_dim
        self.branches = nn.ModuleList()

        for kernel_size in kernel_sizes:
            if kernel_size % 2 == 0:
                raise ValueError(
                    "多尺度卷积核大小必须为奇数。"
                )

            self.branches.append(
                nn.Sequential(
                    nn.Conv1d(
                        in_channels=1,
                        out_channels=branch_channels,
                        kernel_size=kernel_size,
                        padding=(kernel_size - 1) // 2,
                        bias=False,
                    ),
                    nn.BatchNorm1d(branch_channels),
                    nn.GELU(),
                    nn.Dropout(dropout),
                )
            )

        total_channels = (
            branch_channels
            * len(kernel_sizes)
        )

        self.eca = ECAAttention1D(
            kernel_size=eca_kernel_size
        )

        self.global_pool = nn.AdaptiveAvgPool1d(1)

        self.output_projection = nn.Sequential(
            nn.Linear(total_channels, output_dim),
            nn.LayerNorm(output_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

    def forward(
        self,
        residual: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        x = residual.unsqueeze(1)

        multi_scale_features = [
            branch(x)
            for branch in self.branches
        ]

        x = torch.cat(
            multi_scale_features,
            dim=1,
        )

        x, attention = self.eca(x)

        x = self.global_pool(
            x
        ).squeeze(-1)

        x = self.output_projection(x)

        return x, attention


# ============================================================
# 13. 门控融合、14分类主分支与二分类辅助分支
# ============================================================

class ImprovedGatedDualChannelClassifier(nn.Module):

    def __init__(
        self,
        latent_dim: int,
        residual_dim: int,
        num_classes: int,
        fusion_dim: int,
        latent_expansion: int,
        latent_blocks: int,
        residual_branch_channels: int,
        residual_kernel_sizes: List[int],
        eca_kernel_size: int,
        dropout: float,
    ):
        super().__init__()

        self.latent_branch = LatentFeatureBranch(
            latent_dim=latent_dim,
            output_dim=fusion_dim,
            expansion=latent_expansion,
            num_blocks=latent_blocks,
            dropout=dropout,
        )

        self.residual_branch = MultiScaleResidualBranch(
            residual_dim=residual_dim,
            output_dim=fusion_dim,
            branch_channels=residual_branch_channels,
            kernel_sizes=residual_kernel_sizes,
            eca_kernel_size=eca_kernel_size,
            dropout=dropout,
        )

        self.gate_network = nn.Sequential(
            nn.Linear(fusion_dim * 2, fusion_dim),
            nn.GELU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(fusion_dim, fusion_dim),
            nn.Sigmoid(),
        )

        self.fusion_norm = nn.LayerNorm(
            fusion_dim
        )

        self.main_classifier = nn.Sequential(
            nn.Linear(fusion_dim, fusion_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(fusion_dim, num_classes),
        )

        self.binary_classifier = nn.Sequential(
            nn.Linear(fusion_dim, fusion_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(fusion_dim // 2, 2),
        )

    def forward(
        self,
        latent: torch.Tensor,
        residual: torch.Tensor,
    ) -> Tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        latent_feature = self.latent_branch(
            latent
        )

        residual_feature, eca_attention = (
            self.residual_branch(residual)
        )

        concatenated = torch.cat(
            [latent_feature, residual_feature],
            dim=1,
        )

        alpha = self.gate_network(
            concatenated
        )

        fused_feature = (
            alpha * latent_feature
            + (1.0 - alpha) * residual_feature
        )

        fused_feature = self.fusion_norm(
            fused_feature
        )

        main_logits = self.main_classifier(
            fused_feature
        )

        binary_logits = self.binary_classifier(
            fused_feature
        )

        return (
            main_logits,
            binary_logits,
            alpha,
            eca_attention,
        )


# ============================================================
# 14. 类别权重
# ============================================================

def calculate_main_class_weights(
    train_labels: np.ndarray,
) -> torch.Tensor:
    counts = np.bincount(
        train_labels,
        minlength=NUM_CLASSES,
    ).astype(np.float64)

    if np.any(counts == 0):
        missing = np.where(
            counts == 0
        )[0].tolist()

        raise ValueError(
            f"训练集中缺少类别：{missing}"
        )

    total = np.sum(counts)

    weights = total / (
        NUM_CLASSES * counts
    )

    weights = weights / np.mean(
        weights
    )

    weights[NORMAL_CLASS_INDEX] *= (
        NORMAL_CLASS_WEIGHT_MULTIPLIER
    )

    print("\n14分类训练集分布与损失权重：")
    for index in range(NUM_CLASSES):
        print(
            f"{index:2d} "
            f"{LABEL_14_NAMES[index]:>8s}："
            f"样本={int(counts[index]):5d}，"
            f"权重={weights[index]:.4f}"
        )

    return torch.tensor(
        weights,
        dtype=torch.float32,
    )


def calculate_binary_class_weights(
    train_labels: np.ndarray,
) -> torch.Tensor:
    binary_labels = (
        train_labels != NORMAL_CLASS_INDEX
    ).astype(np.int64)

    counts = np.bincount(
        binary_labels,
        minlength=2,
    ).astype(np.float64)

    total = np.sum(counts)

    weights = (
        total / (2.0 * counts)
    ) ** BINARY_WEIGHT_POWER

    weights = weights / np.mean(
        weights
    )

    print("\n正常/故障辅助任务分布与损失权重：")
    for index in range(2):
        print(
            f"{index} {BINARY_LABEL_NAMES[index]:>6s}："
            f"样本={int(counts[index]):5d}，"
            f"权重={weights[index]:.4f}"
        )

    return torch.tensor(
        weights,
        dtype=torch.float32,
    )


# ============================================================
# 15. 评价指标
# ============================================================

def calculate_multiclass_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> Dict[str, float]:
    normal_true = (
        y_true == NORMAL_CLASS_INDEX
    ).astype(np.int64)

    normal_pred = (
        y_pred == NORMAL_CLASS_INDEX
    ).astype(np.int64)

    return {
        "accuracy": float(
            accuracy_score(y_true, y_pred)
        ),

        "balanced_accuracy": float(
            balanced_accuracy_score(y_true, y_pred)
        ),

        "macro_precision": float(
            precision_score(
                y_true,
                y_pred,
                average="macro",
                zero_division=0,
            )
        ),

        "macro_recall": float(
            recall_score(
                y_true,
                y_pred,
                average="macro",
                zero_division=0,
            )
        ),

        "macro_f1": float(
            f1_score(
                y_true,
                y_pred,
                average="macro",
                zero_division=0,
            )
        ),

        "weighted_f1": float(
            f1_score(
                y_true,
                y_pred,
                average="weighted",
                zero_division=0,
            )
        ),

        "normal_precision": float(
            precision_score(
                normal_true,
                normal_pred,
                zero_division=0,
            )
        ),

        "normal_recall": float(
            recall_score(
                normal_true,
                normal_pred,
                zero_division=0,
            )
        ),

        "normal_f1": float(
            f1_score(
                normal_true,
                normal_pred,
                zero_division=0,
            )
        ),
    }


def calculate_binary_metrics(
    y_true_multiclass: np.ndarray,
    binary_pred: np.ndarray,
) -> Dict[str, float]:
    binary_true = (
        y_true_multiclass != NORMAL_CLASS_INDEX
    ).astype(np.int64)

    return {
        "binary_accuracy": float(
            accuracy_score(
                binary_true,
                binary_pred,
            )
        ),

        "binary_balanced_accuracy": float(
            balanced_accuracy_score(
                binary_true,
                binary_pred,
            )
        ),

        "binary_macro_f1": float(
            f1_score(
                binary_true,
                binary_pred,
                average="macro",
                zero_division=0,
            )
        ),
    }


# ============================================================
# 16. 单轮训练与模型评价
# ============================================================

def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    main_criterion: nn.Module,
    binary_criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> Dict[str, float]:
    model.train()

    total_loss_sum = 0.0
    main_loss_sum = 0.0
    binary_loss_sum = 0.0
    total_samples = 0

    true_labels = []
    predicted_labels = []

    for batch in loader:
        latent = batch["latent"].to(
            device,
            non_blocking=True,
        )

        residual = batch["residual"].to(
            device,
            non_blocking=True,
        )

        labels = batch["label"].to(
            device,
            non_blocking=True,
        )

        binary_labels = labels_to_binary(
            labels
        )

        optimizer.zero_grad(
            set_to_none=True
        )

        (
            main_logits,
            binary_logits,
            _,
            _,
        ) = model(
            latent,
            residual,
        )

        main_loss = main_criterion(
            main_logits,
            labels,
        )

        binary_loss = binary_criterion(
            binary_logits,
            binary_labels,
        )

        total_loss = (
            main_loss
            + AUXILIARY_LOSS_WEIGHT * binary_loss
        )

        total_loss.backward()

        if GRADIENT_CLIP_NORM is not None:
            nn.utils.clip_grad_norm_(
                model.parameters(),
                max_norm=GRADIENT_CLIP_NORM,
            )

        optimizer.step()

        batch_size = labels.size(0)

        total_loss_sum += (
            total_loss.item() * batch_size
        )

        main_loss_sum += (
            main_loss.item() * batch_size
        )

        binary_loss_sum += (
            binary_loss.item() * batch_size
        )

        total_samples += batch_size

        predictions = torch.argmax(
            main_logits,
            dim=1,
        )

        true_labels.append(
            labels.detach().cpu().numpy()
        )

        predicted_labels.append(
            predictions.detach().cpu().numpy()
        )

    y_true = np.concatenate(
        true_labels
    )

    y_pred = np.concatenate(
        predicted_labels
    )

    return {
        "total_loss": float(
            total_loss_sum / max(total_samples, 1)
        ),

        "main_loss": float(
            main_loss_sum / max(total_samples, 1)
        ),

        "binary_loss": float(
            binary_loss_sum / max(total_samples, 1)
        ),

        "accuracy": float(
            accuracy_score(y_true, y_pred)
        ),

        "macro_f1": float(
            f1_score(
                y_true,
                y_pred,
                average="macro",
                zero_division=0,
            )
        ),
    }


def evaluate_model(
    model: nn.Module,
    loader: DataLoader,
    main_criterion: nn.Module,
    binary_criterion: nn.Module,
    device: torch.device,
) -> Dict[str, object]:
    model.eval()

    total_loss_sum = 0.0
    main_loss_sum = 0.0
    binary_loss_sum = 0.0
    total_samples = 0

    true_labels = []
    raw_predicted_labels = []
    main_probability_list = []
    binary_probability_list = []
    gate_list = []
    eca_attention_list = []
    snr_list = []
    base_id_list = []

    with torch.no_grad():
        for batch in loader:
            latent = batch["latent"].to(
                device,
                non_blocking=True,
            )

            residual = batch["residual"].to(
                device,
                non_blocking=True,
            )

            labels = batch["label"].to(
                device,
                non_blocking=True,
            )

            binary_labels = labels_to_binary(
                labels
            )

            (
                main_logits,
                binary_logits,
                alpha,
                eca_attention,
            ) = model(
                latent,
                residual,
            )

            main_loss = main_criterion(
                main_logits,
                labels,
            )

            binary_loss = binary_criterion(
                binary_logits,
                binary_labels,
            )

            total_loss = (
                main_loss
                + AUXILIARY_LOSS_WEIGHT * binary_loss
            )

            main_probabilities = torch.softmax(
                main_logits,
                dim=1,
            )

            binary_probabilities = torch.softmax(
                binary_logits,
                dim=1,
            )

            raw_predictions = torch.argmax(
                main_probabilities,
                dim=1,
            )

            batch_size = labels.size(0)

            total_loss_sum += (
                total_loss.item() * batch_size
            )

            main_loss_sum += (
                main_loss.item() * batch_size
            )

            binary_loss_sum += (
                binary_loss.item() * batch_size
            )

            total_samples += batch_size

            true_labels.append(
                labels.cpu().numpy()
            )

            raw_predicted_labels.append(
                raw_predictions.cpu().numpy()
            )

            main_probability_list.append(
                main_probabilities.cpu().numpy()
            )

            binary_probability_list.append(
                binary_probabilities.cpu().numpy()
            )

            gate_list.append(
                alpha.cpu().numpy()
            )

            eca_attention_list.append(
                eca_attention.cpu().numpy()
            )

            snr_list.append(
                batch["input_snr"].numpy()
            )

            base_id_list.append(
                batch["base_sample_id"].numpy()
            )

    y_true = np.concatenate(
        true_labels
    )

    y_pred_raw = np.concatenate(
        raw_predicted_labels
    )

    main_probabilities = np.concatenate(
        main_probability_list,
        axis=0,
    )

    binary_probabilities = np.concatenate(
        binary_probability_list,
        axis=0,
    )

    gates = np.concatenate(
        gate_list,
        axis=0,
    )

    eca_attention = np.concatenate(
        eca_attention_list,
        axis=0,
    )

    raw_metrics = calculate_multiclass_metrics(
        y_true,
        y_pred_raw,
    )

    binary_pred = np.argmax(
        binary_probabilities,
        axis=1,
    )

    binary_metrics = calculate_binary_metrics(
        y_true,
        binary_pred,
    )

    raw_metrics.update(
        binary_metrics
    )

    raw_metrics["total_loss"] = float(
        total_loss_sum / max(total_samples, 1)
    )

    raw_metrics["main_loss"] = float(
        main_loss_sum / max(total_samples, 1)
    )

    raw_metrics["binary_loss"] = float(
        binary_loss_sum / max(total_samples, 1)
    )

    raw_metrics["mean_confidence"] = float(
        np.mean(
            np.max(
                main_probabilities,
                axis=1,
            )
        )
    )

    raw_metrics["mean_gate_alpha"] = float(
        np.mean(gates)
    )

    return {
        "raw_metrics": raw_metrics,
        "y_true": y_true,
        "y_pred_raw": y_pred_raw,
        "main_probabilities": main_probabilities,
        "binary_probabilities": binary_probabilities,
        "gates": gates,
        "eca_attention": eca_attention,
        "input_snr": np.concatenate(
            snr_list
        ).astype(np.int64),
        "base_sample_id": np.concatenate(
            base_id_list
        ).astype(np.int64),
    }


# ============================================================
# 17. 验证集阈值选择与最终14分类决策
# ============================================================

def hierarchical_predictions(
    main_probabilities: np.ndarray,
    binary_probabilities: np.ndarray,
    normal_threshold: float,
) -> np.ndarray:
    """
    辅助分支正常概率大于等于阈值时输出Normal；
    否则从13个故障类别中选择概率最大的类别。
    """
    normal_probability = (
        binary_probabilities[:, 0]
    )

    best_fault_class = (
        np.argmax(
            main_probabilities[:, 1:],
            axis=1,
        )
        + 1
    )

    return np.where(
        normal_probability >= normal_threshold,
        NORMAL_CLASS_INDEX,
        best_fault_class,
    ).astype(np.int64)


def select_validation_decision_rule(
    validation_result: Dict[str, object],
) -> Tuple[Dict[str, object], pd.DataFrame]:
    y_true = validation_result["y_true"]
    raw_pred = validation_result["y_pred_raw"]
    main_probabilities = validation_result[
        "main_probabilities"
    ]
    binary_probabilities = validation_result[
        "binary_probabilities"
    ]

    raw_metrics = calculate_multiclass_metrics(
        y_true,
        raw_pred,
    )

    best_rule = {
        "strategy": "main_argmax",
        "normal_threshold": None,
        "validation_metrics": raw_metrics,
        "validation_predictions": raw_pred.copy(),
    }

    best_score = (
        raw_metrics["macro_f1"],
        raw_metrics["normal_f1"],
        raw_metrics["accuracy"],
    )

    records = [
        {
            "strategy": "main_argmax",
            "normal_threshold": np.nan,
            **raw_metrics,
        }
    ]

    thresholds = np.arange(
        THRESHOLD_MIN,
        THRESHOLD_MAX + THRESHOLD_STEP / 2.0,
        THRESHOLD_STEP,
    )

    for threshold in thresholds:
        predictions = hierarchical_predictions(
            main_probabilities=main_probabilities,
            binary_probabilities=binary_probabilities,
            normal_threshold=float(threshold),
        )

        metrics = calculate_multiclass_metrics(
            y_true,
            predictions,
        )

        records.append(
            {
                "strategy": "auxiliary_gate",
                "normal_threshold": float(threshold),
                **metrics,
            }
        )

        # 第一目标：Macro-F1
        # 相同情况下优先Normal-F1，再优先Accuracy
        score = (
            metrics["macro_f1"],
            metrics["normal_f1"],
            metrics["accuracy"],
        )

        if score > best_score:
            best_score = score

            best_rule = {
                "strategy": "auxiliary_gate",
                "normal_threshold": float(threshold),
                "validation_metrics": metrics,
                "validation_predictions": predictions,
            }

    search_df = pd.DataFrame(
        records
    )

    print("\n验证集决策规则选择完成：")
    print(
        f"采用策略：{best_rule['strategy']}"
    )

    if best_rule["normal_threshold"] is not None:
        print(
            f"正常判定阈值："
            f"{best_rule['normal_threshold']:.3f}"
        )

    selected_metrics = best_rule[
        "validation_metrics"
    ]

    print(
        f"验证集Macro-F1："
        f"{selected_metrics['macro_f1']:.6f}"
    )

    print(
        f"验证集Normal Precision："
        f"{selected_metrics['normal_precision']:.6f}"
    )

    print(
        f"验证集Normal Recall："
        f"{selected_metrics['normal_recall']:.6f}"
    )

    print(
        f"验证集Normal F1："
        f"{selected_metrics['normal_f1']:.6f}"
    )

    return best_rule, search_df


def apply_decision_rule(
    result: Dict[str, object],
    decision_rule: Dict[str, object],
) -> np.ndarray:
    if decision_rule["strategy"] == "main_argmax":
        return result["y_pred_raw"].copy()

    if decision_rule["strategy"] == "auxiliary_gate":
        return hierarchical_predictions(
            main_probabilities=result[
                "main_probabilities"
            ],
            binary_probabilities=result[
                "binary_probabilities"
            ],
            normal_threshold=float(
                decision_rule["normal_threshold"]
            ),
        )

    raise ValueError(
        f"未知决策策略：{decision_rule['strategy']}"
    )


# ============================================================
# 18. 训练双通道模型
# ============================================================

def train_dual_channel_model(
    model: nn.Module,
    train_loader: DataLoader,
    validation_loader: DataLoader,
    main_criterion: nn.Module,
    binary_criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler,
    device: torch.device,
    residual_mean: np.ndarray,
    residual_std: np.ndarray,
) -> pd.DataFrame:
    history_records = []

    best_macro_f1 = -np.inf
    best_normal_f1 = -np.inf
    best_validation_loss = np.inf
    best_epoch = 0
    epochs_without_improvement = 0

    print("\n" + "=" * 100)
    print("开始训练改进版双通道故障诊断模型")
    print("=" * 100)

    for epoch in range(
        1,
        MAX_EPOCHS + 1,
    ):
        train_metrics = train_one_epoch(
            model=model,
            loader=train_loader,
            main_criterion=main_criterion,
            binary_criterion=binary_criterion,
            optimizer=optimizer,
            device=device,
        )

        validation_result = evaluate_model(
            model=model,
            loader=validation_loader,
            main_criterion=main_criterion,
            binary_criterion=binary_criterion,
            device=device,
        )

        validation_metrics = validation_result[
            "raw_metrics"
        ]

        current_lr = optimizer.param_groups[
            0
        ]["lr"]

        record = {
            "epoch": epoch,
            "learning_rate": current_lr,

            "train_total_loss":
                train_metrics["total_loss"],
            "train_main_loss":
                train_metrics["main_loss"],
            "train_binary_loss":
                train_metrics["binary_loss"],
            "train_accuracy":
                train_metrics["accuracy"],
            "train_macro_f1":
                train_metrics["macro_f1"],

            "validation_total_loss":
                validation_metrics["total_loss"],
            "validation_main_loss":
                validation_metrics["main_loss"],
            "validation_binary_loss":
                validation_metrics["binary_loss"],
            "validation_accuracy":
                validation_metrics["accuracy"],
            "validation_balanced_accuracy":
                validation_metrics["balanced_accuracy"],
            "validation_macro_precision":
                validation_metrics["macro_precision"],
            "validation_macro_recall":
                validation_metrics["macro_recall"],
            "validation_macro_f1":
                validation_metrics["macro_f1"],
            "validation_normal_precision":
                validation_metrics["normal_precision"],
            "validation_normal_recall":
                validation_metrics["normal_recall"],
            "validation_normal_f1":
                validation_metrics["normal_f1"],
            "validation_binary_balanced_accuracy":
                validation_metrics[
                    "binary_balanced_accuracy"
                ],
            "validation_mean_gate_alpha":
                validation_metrics["mean_gate_alpha"],
        }

        history_records.append(record)

        print(
            f"Epoch {epoch:03d}/{MAX_EPOCHS} | "
            f"LR={current_lr:.2e} | "
            f"Train Total={train_metrics['total_loss']:.6f} | "
            f"Train Acc={train_metrics['accuracy']:.4f} | "
            f"Val Total={validation_metrics['total_loss']:.6f} | "
            f"Val Acc={validation_metrics['accuracy']:.4f} | "
            f"Val Macro-F1={validation_metrics['macro_f1']:.4f} | "
            f"Val Normal-F1={validation_metrics['normal_f1']:.4f}"
        )

        current_macro_f1 = validation_metrics[
            "macro_f1"
        ]

        current_normal_f1 = validation_metrics[
            "normal_f1"
        ]

        current_validation_loss = validation_metrics[
            "total_loss"
        ]

        improved = (
            current_macro_f1
            > best_macro_f1 + 1e-8
        ) or (
            abs(
                current_macro_f1
                - best_macro_f1
            ) <= 1e-8
            and current_normal_f1
            > best_normal_f1 + 1e-8
        ) or (
            abs(
                current_macro_f1
                - best_macro_f1
            ) <= 1e-8
            and abs(
                current_normal_f1
                - best_normal_f1
            ) <= 1e-8
            and current_validation_loss
            < best_validation_loss
        )

        if improved:
            best_macro_f1 = current_macro_f1
            best_normal_f1 = current_normal_f1
            best_validation_loss = current_validation_loss
            best_epoch = epoch
            epochs_without_improvement = 0

            checkpoint = {
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),

                "best_validation_macro_f1":
                    best_macro_f1,
                "best_validation_normal_f1":
                    best_normal_f1,
                "best_validation_total_loss":
                    best_validation_loss,

                "normal_residual_mean":
                    residual_mean,
                "normal_residual_std":
                    residual_std,

                "label_names":
                    LABEL_14_NAMES,
                "binary_label_names":
                    BINARY_LABEL_NAMES,

                "input_dim":
                    INPUT_DIM,
                "latent_dim":
                    LATENT_DIM,
                "num_classes":
                    NUM_CLASSES,
                "fusion_dim":
                    FUSION_DIM,

                "training_config": {
                    "normal_class_weight_multiplier":
                        NORMAL_CLASS_WEIGHT_MULTIPLIER,
                    "auxiliary_loss_weight":
                        AUXILIARY_LOSS_WEIGHT,
                    "binary_weight_power":
                        BINARY_WEIGHT_POWER,
                    "label_smoothing":
                        LABEL_SMOOTHING,
                },

                "model_config": {
                    "latent_mlp_expansion":
                        LATENT_MLP_EXPANSION,
                    "latent_blocks":
                        LATENT_BLOCKS,
                    "residual_branch_channels":
                        RESIDUAL_BRANCH_CHANNELS,
                    "residual_kernel_sizes":
                        RESIDUAL_KERNEL_SIZES,
                    "eca_kernel_size":
                        ECA_KERNEL_SIZE,
                    "dropout":
                        DROPOUT,
                },
            }

            torch.save(
                checkpoint,
                BEST_MODEL_PATH,
            )

        else:
            epochs_without_improvement += 1

        scheduler.step(
            current_macro_f1
        )

        if (
            epochs_without_improvement
            >= EARLY_STOPPING_PATIENCE
        ):
            print(
                "\n触发早停：验证集Macro-F1连续"
                f"{EARLY_STOPPING_PATIENCE}轮未提升。"
            )
            break

    print(
        f"\n训练完成，最佳轮次：{best_epoch}，"
        f"最佳验证集Macro-F1：{best_macro_f1:.6f}，"
        f"最佳轮次Normal-F1：{best_normal_f1:.6f}"
    )

    return pd.DataFrame(
        history_records
    )


# ============================================================
# 19. 分信噪比正常状态统计
# ============================================================

def build_normal_snr_report(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    snrs: np.ndarray,
    result_name: str,
) -> pd.DataFrame:
    records = []

    for snr in INPUT_SNRS:
        mask = (
            snrs == snr
        )

        if np.sum(mask) == 0:
            continue

        group_true = y_true[mask]
        group_pred = y_pred[mask]

        normal_true = (
            group_true == NORMAL_CLASS_INDEX
        ).astype(np.int64)

        normal_pred = (
            group_pred == NORMAL_CLASS_INDEX
        ).astype(np.int64)

        normal_support = int(
            np.sum(normal_true)
        )

        normal_correct = int(
            np.sum(
                (normal_true == 1)
                & (normal_pred == 1)
            )
        )

        records.append(
            {
                "result_name": result_name,
                "snr_db": int(snr),
                "total_samples": int(np.sum(mask)),
                "normal_support": normal_support,
                "normal_correct": normal_correct,

                "normal_precision": float(
                    precision_score(
                        normal_true,
                        normal_pred,
                        zero_division=0,
                    )
                ),

                "normal_recall": float(
                    recall_score(
                        normal_true,
                        normal_pred,
                        zero_division=0,
                    )
                ),

                "normal_f1": float(
                    f1_score(
                        normal_true,
                        normal_pred,
                        zero_division=0,
                    )
                ),

                "group_accuracy": float(
                    accuracy_score(
                        group_true,
                        group_pred,
                    )
                ),
            }
        )

    return pd.DataFrame(
        records
    )


# ============================================================
# 20. 绘图
# ============================================================

def plot_training_loss(
    history_df: pd.DataFrame,
) -> None:
    plt.figure(
        figsize=(8.5, 6.0)
    )

    plt.plot(
        history_df["epoch"],
        history_df["train_total_loss"],
        linewidth=1.8,
        label="Training total loss",
    )

    plt.plot(
        history_df["epoch"],
        history_df["validation_total_loss"],
        linewidth=1.8,
        label="Validation total loss",
    )

    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Training and Validation Total Loss")
    plt.grid(alpha=0.25)
    plt.legend()
    plt.tight_layout()

    plt.savefig(
        os.path.join(
            PLOT_DIR,
            "01_training_validation_total_loss.png",
        ),
        dpi=600,
        bbox_inches="tight",
    )

    plt.close()


def plot_validation_metrics(
    history_df: pd.DataFrame,
) -> None:
    plt.figure(
        figsize=(8.5, 6.0)
    )

    plt.plot(
        history_df["epoch"],
        history_df["validation_accuracy"],
        linewidth=1.8,
        label="Accuracy",
    )

    plt.plot(
        history_df["epoch"],
        history_df["validation_macro_f1"],
        linewidth=1.8,
        label="Macro-F1",
    )

    plt.plot(
        history_df["epoch"],
        history_df["validation_normal_f1"],
        linewidth=1.8,
        label="Normal F1",
    )

    plt.xlabel("Epoch")
    plt.ylabel("Score")
    plt.ylim(0.0, 1.02)
    plt.title("Validation Performance")
    plt.grid(alpha=0.25)
    plt.legend()
    plt.tight_layout()

    plt.savefig(
        os.path.join(
            PLOT_DIR,
            "02_validation_metrics.png",
        ),
        dpi=600,
        bbox_inches="tight",
    )

    plt.close()


def plot_confusion_matrix(
    matrix: np.ndarray,
    class_names: List[str],
    save_name: str,
    title: str,
    normalized: bool,
) -> None:
    if normalized:
        row_sums = matrix.sum(
            axis=1,
            keepdims=True,
        )

        display_matrix = np.divide(
            matrix,
            row_sums,
            out=np.zeros_like(
                matrix,
                dtype=np.float64,
            ),
            where=row_sums != 0,
        ) * 100.0

        colorbar_label = "Percentage (%)"

    else:
        display_matrix = matrix
        colorbar_label = "Count"

    figure_size = max(
        10.5,
        len(class_names) * 0.78,
    )

    plt.figure(
        figsize=(
            figure_size,
            figure_size * 0.90,
        )
    )

    image = plt.imshow(
        display_matrix,
        interpolation="nearest",
        aspect="auto",
    )

    colorbar = plt.colorbar(
        image,
        fraction=0.046,
        pad=0.04,
    )

    colorbar.set_label(
        colorbar_label
    )

    ticks = np.arange(
        len(class_names)
    )

    plt.xticks(
        ticks,
        class_names,
        rotation=45,
        ha="right",
    )

    plt.yticks(
        ticks,
        class_names,
    )

    plt.xlabel("Predicted Class")
    plt.ylabel("True Class")
    plt.title(title)

    threshold = (
        float(np.max(display_matrix)) / 2.0
        if display_matrix.size > 0
        else 0.0
    )

    for row in range(
        display_matrix.shape[0]
    ):
        for column in range(
            display_matrix.shape[1]
        ):
            value = display_matrix[
                row,
                column,
            ]

            text = (
                f"{value:.1f}"
                if normalized
                else f"{int(value)}"
            )

            plt.text(
                column,
                row,
                text,
                horizontalalignment="center",
                verticalalignment="center",
                fontsize=7.5,
                color=(
                    "white"
                    if value > threshold
                    else "black"
                ),
            )

    plt.tight_layout()

    plt.savefig(
        os.path.join(
            PLOT_DIR,
            save_name,
        ),
        dpi=600,
        bbox_inches="tight",
    )

    plt.close()


def plot_normal_snr_recall(
    report_df: pd.DataFrame,
) -> None:
    if report_df.empty:
        return

    plt.figure(
        figsize=(8.0, 5.5)
    )

    for result_name in report_df[
        "result_name"
    ].unique():
        subset = report_df[
            report_df["result_name"]
            == result_name
        ]

        plt.plot(
            subset["snr_db"],
            subset["normal_recall"],
            marker="o",
            linewidth=1.8,
            label=result_name,
        )

    plt.xlabel("Input SNR (dB)")
    plt.ylabel("Normal Recall")
    plt.ylim(0.0, 1.02)
    plt.title("Normal-State Recall under Different SNRs")
    plt.grid(alpha=0.25)
    plt.legend()
    plt.tight_layout()

    plt.savefig(
        os.path.join(
            PLOT_DIR,
            "05_normal_recall_by_snr.png",
        ),
        dpi=600,
        bbox_inches="tight",
    )

    plt.close()


# ============================================================
# 21. 保存最终结果
# ============================================================

def save_confusion_matrix_files(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    file_prefix: str,
) -> np.ndarray:
    matrix = confusion_matrix(
        y_true,
        y_pred,
        labels=np.arange(NUM_CLASSES),
    )

    matrix_df = pd.DataFrame(
        matrix,
        index=[
            f"True_{name}"
            for name in LABEL_14_NAMES
        ],
        columns=[
            f"Pred_{name}"
            for name in LABEL_14_NAMES
        ],
    )

    matrix_df.to_csv(
        os.path.join(
            RESULT_DIR,
            f"{file_prefix}_confusion_matrix_counts.csv",
        ),
        encoding="utf-8-sig",
    )

    row_sums = matrix.sum(
        axis=1,
        keepdims=True,
    )

    normalized = np.divide(
        matrix,
        row_sums,
        out=np.zeros_like(
            matrix,
            dtype=np.float64,
        ),
        where=row_sums != 0,
    )

    normalized_df = pd.DataFrame(
        normalized,
        index=[
            f"True_{name}"
            for name in LABEL_14_NAMES
        ],
        columns=[
            f"Pred_{name}"
            for name in LABEL_14_NAMES
        ],
    )

    normalized_df.to_csv(
        os.path.join(
            RESULT_DIR,
            f"{file_prefix}_confusion_matrix_normalized.csv",
        ),
        encoding="utf-8-sig",
    )

    return matrix


def save_classification_report(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    file_name: str,
) -> None:
    report_dict = classification_report(
        y_true,
        y_pred,
        labels=np.arange(NUM_CLASSES),
        target_names=LABEL_14_NAMES,
        output_dict=True,
        zero_division=0,
    )

    pd.DataFrame(
        report_dict
    ).transpose().to_csv(
        os.path.join(
            RESULT_DIR,
            file_name,
        ),
        encoding="utf-8-sig",
    )


def save_final_results(
    history_df: pd.DataFrame,
    threshold_search_df: pd.DataFrame,
    decision_rule: Dict[str, object],
    validation_result: Dict[str, object],
    test_result: Dict[str, object],
    validation_final_pred: np.ndarray,
    test_final_pred: np.ndarray,
) -> None:
    history_df.to_csv(
        os.path.join(
            RESULT_DIR,
            "training_history.csv",
        ),
        index=False,
        encoding="utf-8-sig",
    )

    threshold_search_df.to_csv(
        os.path.join(
            RESULT_DIR,
            "validation_threshold_search.csv",
        ),
        index=False,
        encoding="utf-8-sig",
    )

    validation_raw_metrics = (
        validation_result["raw_metrics"]
    )

    validation_final_metrics = (
        calculate_multiclass_metrics(
            validation_result["y_true"],
            validation_final_pred,
        )
    )

    test_raw_metrics = (
        test_result["raw_metrics"]
    )

    test_final_metrics = (
        calculate_multiclass_metrics(
            test_result["y_true"],
            test_final_pred,
        )
    )

    metrics_summary = {
        "best_model_path":
            BEST_MODEL_PATH,

        "decision_rule": {
            "strategy":
                decision_rule["strategy"],
            "normal_threshold":
                decision_rule["normal_threshold"],
        },

        "validation_raw_metrics":
            validation_raw_metrics,

        "validation_final_metrics":
            validation_final_metrics,

        "test_raw_metrics":
            test_raw_metrics,

        "test_final_metrics":
            test_final_metrics,
    }

    with open(
        os.path.join(
            RESULT_DIR,
            "overall_metrics.json",
        ),
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            to_python_value(metrics_summary),
            file,
            ensure_ascii=False,
            indent=4,
        )

    save_classification_report(
        y_true=test_result["y_true"],
        y_pred=test_result["y_pred_raw"],
        file_name=(
            "test_raw_classification_report.csv"
        ),
    )

    save_classification_report(
        y_true=test_result["y_true"],
        y_pred=test_final_pred,
        file_name=(
            "test_final_classification_report.csv"
        ),
    )

    raw_matrix = save_confusion_matrix_files(
        y_true=test_result["y_true"],
        y_pred=test_result["y_pred_raw"],
        file_prefix="test_raw",
    )

    final_matrix = save_confusion_matrix_files(
        y_true=test_result["y_true"],
        y_pred=test_final_pred,
        file_prefix="test_final",
    )

    validation_snr_report = pd.concat(
        [
            build_normal_snr_report(
                y_true=validation_result["y_true"],
                y_pred=validation_result["y_pred_raw"],
                snrs=validation_result["input_snr"],
                result_name="Validation Raw",
            ),

            build_normal_snr_report(
                y_true=validation_result["y_true"],
                y_pred=validation_final_pred,
                snrs=validation_result["input_snr"],
                result_name="Validation Final",
            ),
        ],
        ignore_index=True,
    )

    test_snr_report = pd.concat(
        [
            build_normal_snr_report(
                y_true=test_result["y_true"],
                y_pred=test_result["y_pred_raw"],
                snrs=test_result["input_snr"],
                result_name="Test Raw",
            ),

            build_normal_snr_report(
                y_true=test_result["y_true"],
                y_pred=test_final_pred,
                snrs=test_result["input_snr"],
                result_name="Test Final",
            ),
        ],
        ignore_index=True,
    )

    validation_snr_report.to_csv(
        os.path.join(
            RESULT_DIR,
            "validation_normal_metrics_by_snr.csv",
        ),
        index=False,
        encoding="utf-8-sig",
    )

    test_snr_report.to_csv(
        os.path.join(
            RESULT_DIR,
            "test_normal_metrics_by_snr.csv",
        ),
        index=False,
        encoding="utf-8-sig",
    )

    probability_data = {
        "base_sample_id":
            test_result["base_sample_id"],

        "input_snr":
            test_result["input_snr"],

        "true_label":
            test_result["y_true"],

        "true_name": [
            LABEL_14_NAMES[index]
            for index in test_result["y_true"]
        ],

        "raw_pred_label":
            test_result["y_pred_raw"],

        "raw_pred_name": [
            LABEL_14_NAMES[index]
            for index in test_result["y_pred_raw"]
        ],

        "final_pred_label":
            test_final_pred,

        "final_pred_name": [
            LABEL_14_NAMES[index]
            for index in test_final_pred
        ],

        "main_normal_probability":
            test_result["main_probabilities"][:, 0],

        "auxiliary_normal_probability":
            test_result["binary_probabilities"][:, 0],

        "main_max_probability": np.max(
            test_result["main_probabilities"],
            axis=1,
        ),

        "mean_gate_alpha": np.mean(
            test_result["gates"],
            axis=1,
        ),
    }

    if SAVE_TEST_PROBABILITIES:
        for class_index, class_name in enumerate(
            LABEL_14_NAMES
        ):
            probability_data[
                f"prob_{class_index}_{class_name}"
            ] = test_result[
                "main_probabilities"
            ][:, class_index]

    pd.DataFrame(
        probability_data
    ).to_csv(
        os.path.join(
            RESULT_DIR,
            "test_predictions.csv",
        ),
        index=False,
        encoding="utf-8-sig",
    )

    plot_training_loss(
        history_df
    )

    plot_validation_metrics(
        history_df
    )

    plot_confusion_matrix(
        matrix=raw_matrix,
        class_names=LABEL_14_NAMES,
        save_name=(
            "03_test_raw_confusion_matrix.png"
        ),
        title=(
            "Raw Confusion Matrix of the "
            "Improved Dual-Channel Model"
        ),
        normalized=False,
    )

    plot_confusion_matrix(
        matrix=final_matrix,
        class_names=LABEL_14_NAMES,
        save_name=(
            "04_test_final_confusion_matrix.png"
        ),
        title=(
            "Final Confusion Matrix of the "
            "Improved Dual-Channel Model"
        ),
        normalized=False,
    )

    plot_normal_snr_recall(
        test_snr_report
    )


# ============================================================
# 22. 控制台输出
# ============================================================

def print_result_metrics(
    title: str,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    extra_metrics: Optional[
        Dict[str, float]
    ] = None,
) -> None:
    metrics = calculate_multiclass_metrics(
        y_true,
        y_pred,
    )

    print("\n" + "=" * 92)
    print(title)
    print("=" * 92)

    print(
        f"Accuracy             : "
        f"{metrics['accuracy']:.6f}"
    )

    print(
        f"Balanced Accuracy    : "
        f"{metrics['balanced_accuracy']:.6f}"
    )

    print(
        f"Macro Precision      : "
        f"{metrics['macro_precision']:.6f}"
    )

    print(
        f"Macro Recall         : "
        f"{metrics['macro_recall']:.6f}"
    )

    print(
        f"Macro F1             : "
        f"{metrics['macro_f1']:.6f}"
    )

    print(
        f"Weighted F1          : "
        f"{metrics['weighted_f1']:.6f}"
    )

    print(
        f"Normal Precision     : "
        f"{metrics['normal_precision']:.6f}"
    )

    print(
        f"Normal Recall        : "
        f"{metrics['normal_recall']:.6f}"
    )

    print(
        f"Normal F1            : "
        f"{metrics['normal_f1']:.6f}"
    )

    if extra_metrics is not None:
        for key in [
            "total_loss",
            "main_loss",
            "binary_loss",
            "binary_accuracy",
            "binary_balanced_accuracy",
            "binary_macro_f1",
            "mean_confidence",
            "mean_gate_alpha",
        ]:
            if key in extra_metrics:
                print(
                    f"{key:21s}: "
                    f"{extra_metrics[key]:.6f}"
                )


def print_classification_result(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> None:
    print("\n" + "=" * 92)
    print("独立测试集最终分类报告")
    print("=" * 92)

    print(
        classification_report(
            y_true,
            y_pred,
            labels=np.arange(NUM_CLASSES),
            target_names=LABEL_14_NAMES,
            digits=4,
            zero_division=0,
        )
    )

    matrix = confusion_matrix(
        y_true,
        y_pred,
        labels=np.arange(NUM_CLASSES),
    )

    matrix_df = pd.DataFrame(
        matrix,
        index=[
            f"True_{name}"
            for name in LABEL_14_NAMES
        ],
        columns=[
            f"Pred_{name}"
            for name in LABEL_14_NAMES
        ],
    )

    print("\n独立测试集最终混淆矩阵：")
    print(
        matrix_df.to_string()
    )


def print_normal_snr_report(
    report_df: pd.DataFrame,
) -> None:
    print("\n" + "=" * 92)
    print("独立测试集不同SNR下正常状态识别结果")
    print("=" * 92)

    display_columns = [
        "result_name",
        "snr_db",
        "normal_support",
        "normal_correct",
        "normal_precision",
        "normal_recall",
        "normal_f1",
        "group_accuracy",
    ]

    print(
        report_df[
            display_columns
        ].to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}",
        )
    )


# ============================================================
# 23. 主函数
# ============================================================

def main() -> None:
    create_directories()
    set_random_seed(
        RANDOM_SEED
    )

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    print("=" * 100)
    print("改进版双通道故障诊断模型")
    print("=" * 100)
    print(f"运行设备：{device}")
    print(f"结果目录：{OUTPUT_DIR}")

    # --------------------------------------------------------
    # 数据与第3章预训练模型
    # --------------------------------------------------------

    data = load_all_data()

    (
        encoder,
        clean_decoder,
        normal_decoder,
    ) = load_pretrained_models(
        device
    )

    train_pair_loader = create_pair_loader(
        data,
        "train",
    )

    validation_pair_loader = create_pair_loader(
        data,
        "validation",
    )

    test_pair_loader = create_pair_loader(
        data,
        "test",
    )

    print("\n开始生成双通道输入特征……")

    train_features = extract_dual_channel_features(
        split_name="训练集",
        loader=train_pair_loader,
        encoder=encoder,
        clean_decoder=clean_decoder,
        normal_decoder=normal_decoder,
        device=device,
    )

    validation_features = extract_dual_channel_features(
        split_name="验证集",
        loader=validation_pair_loader,
        encoder=encoder,
        clean_decoder=clean_decoder,
        normal_decoder=normal_decoder,
        device=device,
    )

    test_features = extract_dual_channel_features(
        split_name="测试集",
        loader=test_pair_loader,
        encoder=encoder,
        clean_decoder=clean_decoder,
        normal_decoder=normal_decoder,
        device=device,
    )

    # --------------------------------------------------------
    # 仅由训练集正常样本计算残差基线
    # --------------------------------------------------------

    residual_mean, residual_std = (
        fit_normal_residual_standardizer(
            train_features
        )
    )

    apply_residual_standardization(
        train_features,
        residual_mean,
        residual_std,
        "训练集",
    )

    apply_residual_standardization(
        validation_features,
        residual_mean,
        residual_std,
        "验证集",
    )

    apply_residual_standardization(
        test_features,
        residual_mean,
        residual_std,
        "测试集",
    )

    del encoder
    del clean_decoder
    del normal_decoder

    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    train_loader = create_feature_loader(
        train_features,
        shuffle=True,
    )

    validation_loader = create_feature_loader(
        validation_features,
        shuffle=False,
    )

    test_loader = create_feature_loader(
        test_features,
        shuffle=False,
    )

    # --------------------------------------------------------
    # 创建改进模型
    # --------------------------------------------------------

    model = ImprovedGatedDualChannelClassifier(
        latent_dim=LATENT_DIM,
        residual_dim=INPUT_DIM,
        num_classes=NUM_CLASSES,
        fusion_dim=FUSION_DIM,
        latent_expansion=LATENT_MLP_EXPANSION,
        latent_blocks=LATENT_BLOCKS,
        residual_branch_channels=(
            RESIDUAL_BRANCH_CHANNELS
        ),
        residual_kernel_sizes=(
            RESIDUAL_KERNEL_SIZES
        ),
        eca_kernel_size=ECA_KERNEL_SIZE,
        dropout=DROPOUT,
    ).to(device)

    parameter_count = sum(
        parameter.numel()
        for parameter in model.parameters()
    )

    trainable_parameter_count = sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad
    )

    print("\n改进版双通道模型创建完成：")
    print(f"总参数量：{parameter_count:,}")
    print(
        f"可训练参数量："
        f"{trainable_parameter_count:,}"
    )

    # --------------------------------------------------------
    # 损失函数、优化器与调度器
    # --------------------------------------------------------

    if USE_CLASS_WEIGHTS:
        main_weights = (
            calculate_main_class_weights(
                train_features["label"]
            ).to(device)
        )

        binary_weights = (
            calculate_binary_class_weights(
                train_features["label"]
            ).to(device)
        )

    else:
        main_weights = None
        binary_weights = None

    main_criterion = nn.CrossEntropyLoss(
        weight=main_weights,
        label_smoothing=LABEL_SMOOTHING,
    )

    binary_criterion = nn.CrossEntropyLoss(
        weight=binary_weights,
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
    )

    scheduler = (
        torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode="max",
            factor=0.5,
            patience=6,
            min_lr=1e-6,
        )
    )

    # --------------------------------------------------------
    # 模型训练
    # --------------------------------------------------------

    history_df = train_dual_channel_model(
        model=model,
        train_loader=train_loader,
        validation_loader=validation_loader,
        main_criterion=main_criterion,
        binary_criterion=binary_criterion,
        optimizer=optimizer,
        scheduler=scheduler,
        device=device,
        residual_mean=residual_mean,
        residual_std=residual_std,
    )

    # --------------------------------------------------------
    # 加载最佳模型
    # --------------------------------------------------------

    if not os.path.exists(
        BEST_MODEL_PATH
    ):
        raise FileNotFoundError(
            "训练结束后未找到最优模型文件。"
        )

    best_checkpoint = torch_load_compatible(
        BEST_MODEL_PATH,
        device,
    )

    model.load_state_dict(
        best_checkpoint["model_state_dict"]
    )

    model.eval()

    validation_result = evaluate_model(
        model=model,
        loader=validation_loader,
        main_criterion=main_criterion,
        binary_criterion=binary_criterion,
        device=device,
    )

    test_result = evaluate_model(
        model=model,
        loader=test_loader,
        main_criterion=main_criterion,
        binary_criterion=binary_criterion,
        device=device,
    )

    # --------------------------------------------------------
    # 仅使用验证集选择最终决策规则
    # --------------------------------------------------------

    (
        decision_rule,
        threshold_search_df,
    ) = select_validation_decision_rule(
        validation_result
    )

    validation_final_pred = apply_decision_rule(
        validation_result,
        decision_rule,
    )

    test_final_pred = apply_decision_rule(
        test_result,
        decision_rule,
    )

    # --------------------------------------------------------
    # 输出结果
    # --------------------------------------------------------

    print_result_metrics(
        title="最优模型验证集原始14分类结果",
        y_true=validation_result["y_true"],
        y_pred=validation_result["y_pred_raw"],
        extra_metrics=validation_result[
            "raw_metrics"
        ],
    )

    print_result_metrics(
        title="最优模型验证集最终决策结果",
        y_true=validation_result["y_true"],
        y_pred=validation_final_pred,
    )

    print_result_metrics(
        title="最优模型独立测试集原始14分类结果",
        y_true=test_result["y_true"],
        y_pred=test_result["y_pred_raw"],
        extra_metrics=test_result[
            "raw_metrics"
        ],
    )

    print_result_metrics(
        title="最优模型独立测试集最终决策结果",
        y_true=test_result["y_true"],
        y_pred=test_final_pred,
    )

    print_classification_result(
        y_true=test_result["y_true"],
        y_pred=test_final_pred,
    )

    test_snr_report = pd.concat(
        [
            build_normal_snr_report(
                y_true=test_result["y_true"],
                y_pred=test_result["y_pred_raw"],
                snrs=test_result["input_snr"],
                result_name="Test Raw",
            ),

            build_normal_snr_report(
                y_true=test_result["y_true"],
                y_pred=test_final_pred,
                snrs=test_result["input_snr"],
                result_name="Test Final",
            ),
        ],
        ignore_index=True,
    )

    print_normal_snr_report(
        test_snr_report
    )

    # --------------------------------------------------------
    # 保存全部结果
    # --------------------------------------------------------

    save_final_results(
        history_df=history_df,
        threshold_search_df=threshold_search_df,
        decision_rule=decision_rule,
        validation_result=validation_result,
        test_result=test_result,
        validation_final_pred=validation_final_pred,
        test_final_pred=test_final_pred,
    )

    # 将最终决策规则写回模型检查点
    best_checkpoint["decision_rule"] = {
        "strategy": decision_rule["strategy"],
        "normal_threshold":
            decision_rule["normal_threshold"],
    }

    torch.save(
        best_checkpoint,
        BEST_MODEL_PATH,
    )

    print("\n" + "=" * 92)
    print("全部运行完成")
    print("=" * 92)
    print(f"最优模型：{BEST_MODEL_PATH}")
    print(f"残差标准化参数：{RESIDUAL_NORMALIZER_PATH}")
    print(f"结果文件：{RESULT_DIR}")
    print(f"论文图像：{PLOT_DIR}")


if __name__ == "__main__":
    main()
