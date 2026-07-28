import os
import json
import random
import warnings
from typing import Dict, Tuple, List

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
    r"C:\Users\袁泽宇\Desktop\dual_channel_stage9"
)

BEST_MODEL_PATH = os.path.join(
    OUTPUT_DIR,
    "best_dual_channel_model.pth"
)

RESULT_DIR = os.path.join(
    OUTPUT_DIR,
    "results"
)

PLOT_DIR = os.path.join(
    OUTPUT_DIR,
    "plots"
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

NUM_CLASSES = len(LABEL_14_NAMES)

# 特征生成
FEATURE_BATCH_SIZE = 512

# 分类模型训练
TRAIN_BATCH_SIZE = 256
NUM_WORKERS = 0
MAX_EPOCHS = 150
EARLY_STOPPING_PATIENCE = 20

LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-4
LABEL_SMOOTHING = 0.02
GRADIENT_CLIP_NORM = 5.0

# 网络结构
FUSION_DIM = 64
LATENT_MLP_EXPANSION = 2
LATENT_BLOCKS = 2
RESIDUAL_BRANCH_CHANNELS = 32
RESIDUAL_KERNEL_SIZES = [3, 5, 7]
ECA_KERNEL_SIZE = 3
DROPOUT = 0.20

RANDOM_SEED = 42

# True：按照训练集类别数量设置交叉熵权重
USE_CLASS_WEIGHTS = True

# True：保存每个测试样本的预测概率
SAVE_TEST_PROBABILITIES = True


# ============================================================
# 3. 绘图与警告设置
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
# 4. 工具函数
# ============================================================

def create_directories() -> None:
    for path in [
        OUTPUT_DIR,
        RESULT_DIR,
        PLOT_DIR,
    ]:
        os.makedirs(
            path,
            exist_ok=True,
        )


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


def torch_load_compatible(
    path: str,
    device: torch.device,
):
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


# ============================================================
# 5. 读取并检查数据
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
        "X_60": standardized[
            "X_60_scaled"
        ].astype(np.float32),

        "X_30": standardized[
            "X_30_scaled"
        ].astype(np.float32),

        "X_15": standardized[
            "X_15_scaled"
        ].astype(np.float32),

        "X_0": standardized[
            "X_0_scaled"
        ].astype(np.float32),

        "label_14": standardized[
            "label_14"
        ].astype(np.int64),

        "base_sample_id": standardized[
            "base_sample_id"
        ].astype(np.int64),

        "train_pair_base_indices": pair_data[
            "train_pair_base_indices"
        ].astype(np.int64),

        "train_pair_input_snrs": pair_data[
            "train_pair_input_snrs"
        ].astype(np.int64),

        "val_pair_base_indices": pair_data[
            "val_pair_base_indices"
        ].astype(np.int64),

        "val_pair_input_snrs": pair_data[
            "val_pair_input_snrs"
        ].astype(np.int64),

        "test_pair_base_indices": pair_data[
            "test_pair_base_indices"
        ].astype(np.int64),

        "test_pair_input_snrs": pair_data[
            "test_pair_input_snrs"
        ].astype(np.int64),
    }

    validate_data(data)

    return data


def validate_data(
    data: Dict[str, np.ndarray],
) -> None:

    sample_count = data["X_60"].shape[0]

    for key in [
        "X_60",
        "X_30",
        "X_15",
        "X_0",
    ]:
        array = data[key]

        if array.ndim != 2:
            raise ValueError(
                f"{key}必须是二维数组，当前形状：{array.shape}"
            )

        if array.shape[0] != sample_count:
            raise ValueError(
                f"{key}样本数量与X_60不一致。"
            )

        if array.shape[1] != INPUT_DIM:
            raise ValueError(
                f"{key}特征维度错误：{array.shape[1]}，"
                f"预期为{INPUT_DIM}。"
            )

        if not np.isfinite(array).all():
            raise ValueError(
                f"{key}中存在NaN或无穷大。"
            )

    if len(data["label_14"]) != sample_count:
        raise ValueError(
            "label_14数量与样本数量不一致。"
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
            "label_14类别编号不是连续的0～13。\n"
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

    for split_name, (
        index_key,
        snr_key,
    ) in split_keys.items():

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
            nn.Linear(
                input_dim,
                128,
            ),
            nn.LayerNorm(
                128,
            ),
            nn.GELU(),
            nn.Dropout(
                dropout,
            ),

            nn.Linear(
                128,
                64,
            ),
            nn.LayerNorm(
                64,
            ),
            nn.GELU(),

            nn.Linear(
                64,
                latent_dim,
            ),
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
            nn.Linear(
                latent_dim,
                64,
            ),
            nn.GELU(),

            nn.Linear(
                64,
                128,
            ),
            nn.GELU(),
            nn.Dropout(
                dropout,
            ),

            nn.Linear(
                128,
                output_dim,
            ),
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
        denoising_checkpoint[
            "encoder_state_dict"
        ]
    )

    clean_decoder.load_state_dict(
        denoising_checkpoint[
            "decoder_state_dict"
        ]
    )

    normal_decoder.load_state_dict(
        normal_checkpoint[
            "normal_decoder_state_dict"
        ]
    )

    for model in [
        encoder,
        clean_decoder,
        normal_decoder,
    ]:
        for parameter in model.parameters():
            parameter.requires_grad = False

        model.eval()

    print("\n第3章预训练模型加载完成：")
    print("去噪编码器：已冻结")
    print("通用去噪解码器：已冻结")
    print("正常流形解码器：已冻结")

    return (
        encoder,
        clean_decoder,
        normal_decoder,
    )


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
        return len(
            self.pair_base_indices
        )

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
                self.data["label_14"][
                    base_index
                ],
                dtype=torch.long,
            ),

            "input_snr": torch.tensor(
                input_snr,
                dtype=torch.long,
            ),

            "base_sample_id": torch.tensor(
                self.data["base_sample_id"][
                    base_index
                ],
                dtype=torch.long,
            ),
        }


def create_pair_loader(
    data: Dict[str, np.ndarray],
    split_name: str,
) -> DataLoader:

    if split_name == "train":
        indices = data[
            "train_pair_base_indices"
        ]
        snrs = data[
            "train_pair_input_snrs"
        ]

    elif split_name == "validation":
        indices = data[
            "val_pair_base_indices"
        ]
        snrs = data[
            "val_pair_input_snrs"
        ]

    elif split_name == "test":
        indices = data[
            "test_pair_base_indices"
        ]
        snrs = data[
            "test_pair_input_snrs"
        ]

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
            x_input = batch[
                "x_input"
            ].to(
                device,
                non_blocking=True,
            )

            latent = encoder(
                x_input
            )

            clean_reconstruction = clean_decoder(
                latent
            )

            normal_reconstruction = normal_decoder(
                latent
            )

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

    for key in [
        "latent",
        "residual",
    ]:
        if not np.isfinite(
            result[key]
        ).all():
            raise ValueError(
                f"{split_name}的{key}中存在NaN或无穷大。"
            )

    print(
        f"{split_name}特征生成完成："
        f"latent={result['latent'].shape}，"
        f"residual={result['residual'].shape}"
    )

    return result


# ============================================================
# 9. 双通道特征数据集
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
        return len(
            self.label
        )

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
# 10. 潜在特征通道：ResMLP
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

        self.pre_norm = nn.LayerNorm(
            dim
        )

        self.transform = nn.Sequential(
            nn.Linear(
                dim,
                hidden_dim,
            ),
            nn.GELU(),
            nn.Dropout(
                dropout,
            ),
            nn.Linear(
                hidden_dim,
                dim,
            ),
            nn.Dropout(
                dropout,
            ),
        )

        self.output_norm = nn.LayerNorm(
            dim
        )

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
            nn.Linear(
                latent_dim,
                output_dim,
            ),
            nn.GELU(),
            nn.Dropout(
                dropout,
            ),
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

        x = self.input_projection(
            latent
        )

        return self.blocks(x)


# ============================================================
# 11. 正常流形残差通道：MS-CNN + ECA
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

        self.global_pool = nn.AdaptiveAvgPool1d(
            1
        )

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

        channel_descriptor = self.global_pool(
            x
        ).squeeze(-1)                 # [B, C]

        channel_descriptor = (
            channel_descriptor.unsqueeze(1)
        )                              # [B, 1, C]

        attention = self.sigmoid(
            self.channel_conv(
                channel_descriptor
            )
        )                              # [B, 1, C]

        attention = (
            attention
            .squeeze(1)
            .unsqueeze(-1)
        )                              # [B, C, 1]

        return (
            x * attention,
            attention.squeeze(-1),
        )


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

            branch = nn.Sequential(
                nn.Conv1d(
                    in_channels=1,
                    out_channels=branch_channels,
                    kernel_size=kernel_size,
                    padding=(kernel_size - 1) // 2,
                    bias=False,
                ),
                nn.BatchNorm1d(
                    branch_channels
                ),
                nn.GELU(),
                nn.Dropout(
                    dropout,
                ),
            )

            self.branches.append(
                branch
            )

        total_channels = (
            branch_channels
            * len(kernel_sizes)
        )

        self.eca = ECAAttention1D(
            kernel_size=eca_kernel_size
        )

        self.global_pool = nn.AdaptiveAvgPool1d(
            1
        )

        self.output_projection = nn.Sequential(
            nn.Linear(
                total_channels,
                output_dim,
            ),
            nn.LayerNorm(
                output_dim
            ),
            nn.GELU(),
            nn.Dropout(
                dropout,
            ),
        )

    def forward(
        self,
        residual: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        # residual: [B, residual_dim]

        x = residual.unsqueeze(1)       # [B, 1, residual_dim]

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

        x = self.output_projection(
            x
        )

        return x, attention


# ============================================================
# 12. 门控融合与分类
# ============================================================

class GatedDualChannelClassifier(nn.Module):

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
            nn.Linear(
                fusion_dim * 2,
                fusion_dim,
            ),
            nn.GELU(),
            nn.Dropout(
                dropout * 0.5,
            ),
            nn.Linear(
                fusion_dim,
                fusion_dim,
            ),
            nn.Sigmoid(),
        )

        self.fusion_norm = nn.LayerNorm(
            fusion_dim
        )

        self.classifier = nn.Sequential(
            nn.Linear(
                fusion_dim,
                fusion_dim,
            ),
            nn.GELU(),
            nn.Dropout(
                dropout,
            ),
            nn.Linear(
                fusion_dim,
                num_classes,
            ),
        )

    def forward(
        self,
        latent: torch.Tensor,
        residual: torch.Tensor,
    ) -> Tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:

        latent_feature = self.latent_branch(
            latent
        )

        residual_feature, eca_attention = (
            self.residual_branch(
                residual
            )
        )

        concatenated = torch.cat(
            [
                latent_feature,
                residual_feature,
            ],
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

        logits = self.classifier(
            fused_feature
        )

        return (
            logits,
            alpha,
            eca_attention,
        )


# ============================================================
# 13. 损失函数与类别权重
# ============================================================

def calculate_class_weights(
    train_labels: np.ndarray,
    num_classes: int,
) -> torch.Tensor:

    counts = np.bincount(
        train_labels,
        minlength=num_classes,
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
        num_classes * counts
    )

    # 归一化，使平均权重为1
    weights = weights / np.mean(
        weights
    )

    print("\n训练集类别分布与权重：")
    for class_index in range(
        num_classes
    ):
        print(
            f"{class_index:2d} "
            f"{LABEL_14_NAMES[class_index]:>8s}："
            f"样本={int(counts[class_index]):5d}，"
            f"权重={weights[class_index]:.4f}"
        )

    return torch.tensor(
        weights,
        dtype=torch.float32,
    )


# ============================================================
# 14. 评价指标
# ============================================================

def calculate_multiclass_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> Dict[str, float]:

    return {
        "accuracy": float(
            accuracy_score(
                y_true,
                y_pred,
            )
        ),

        "balanced_accuracy": float(
            balanced_accuracy_score(
                y_true,
                y_pred,
            )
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
    }


# ============================================================
# 15. 单轮训练与评价
# ============================================================

def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> Tuple[float, float]:

    model.train()

    total_loss = 0.0
    total_samples = 0

    true_labels = []
    predicted_labels = []

    for batch in loader:

        latent = batch[
            "latent"
        ].to(
            device,
            non_blocking=True,
        )

        residual = batch[
            "residual"
        ].to(
            device,
            non_blocking=True,
        )

        labels = batch[
            "label"
        ].to(
            device,
            non_blocking=True,
        )

        optimizer.zero_grad(
            set_to_none=True
        )

        logits, _, _ = model(
            latent,
            residual,
        )

        loss = criterion(
            logits,
            labels,
        )

        loss.backward()

        if GRADIENT_CLIP_NORM is not None:
            nn.utils.clip_grad_norm_(
                model.parameters(),
                max_norm=GRADIENT_CLIP_NORM,
            )

        optimizer.step()

        batch_size = labels.size(0)

        total_loss += (
            loss.item()
            * batch_size
        )

        total_samples += batch_size

        predictions = torch.argmax(
            logits,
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

    average_loss = (
        total_loss
        / max(total_samples, 1)
    )

    accuracy = accuracy_score(
        y_true,
        y_pred,
    )

    return (
        float(average_loss),
        float(accuracy),
    )


def evaluate_model(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> Dict[str, object]:

    model.eval()

    total_loss = 0.0
    total_samples = 0

    true_labels = []
    predicted_labels = []
    probability_list = []
    gate_list = []
    eca_attention_list = []
    snr_list = []
    base_id_list = []

    with torch.no_grad():

        for batch in loader:

            latent = batch[
                "latent"
            ].to(
                device,
                non_blocking=True,
            )

            residual = batch[
                "residual"
            ].to(
                device,
                non_blocking=True,
            )

            labels = batch[
                "label"
            ].to(
                device,
                non_blocking=True,
            )

            logits, alpha, eca_attention = model(
                latent,
                residual,
            )

            loss = criterion(
                logits,
                labels,
            )

            probabilities = torch.softmax(
                logits,
                dim=1,
            )

            predictions = torch.argmax(
                probabilities,
                dim=1,
            )

            batch_size = labels.size(0)

            total_loss += (
                loss.item()
                * batch_size
            )

            total_samples += batch_size

            true_labels.append(
                labels.cpu().numpy()
            )

            predicted_labels.append(
                predictions.cpu().numpy()
            )

            probability_list.append(
                probabilities.cpu().numpy()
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

    y_pred = np.concatenate(
        predicted_labels
    )

    probabilities = np.concatenate(
        probability_list,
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

    metrics = calculate_multiclass_metrics(
        y_true,
        y_pred,
    )

    metrics["loss"] = float(
        total_loss
        / max(total_samples, 1)
    )

    metrics["mean_confidence"] = float(
        np.mean(
            np.max(
                probabilities,
                axis=1,
            )
        )
    )

    # alpha越大，潜在特征通道贡献越大
    metrics["mean_gate_alpha"] = float(
        np.mean(gates)
    )

    return {
        "metrics": metrics,
        "y_true": y_true,
        "y_pred": y_pred,
        "probabilities": probabilities,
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
# 16. 训练双通道模型
# ============================================================

def train_dual_channel_model(
    model: nn.Module,
    train_loader: DataLoader,
    validation_loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler,
    device: torch.device,
) -> pd.DataFrame:

    history_records = []

    best_macro_f1 = -np.inf
    best_validation_loss = np.inf
    best_epoch = 0
    epochs_without_improvement = 0

    print("\n" + "=" * 90)
    print("开始训练双通道故障诊断模型")
    print("=" * 90)

    for epoch in range(
        1,
        MAX_EPOCHS + 1,
    ):

        train_loss, train_accuracy = (
            train_one_epoch(
                model=model,
                loader=train_loader,
                criterion=criterion,
                optimizer=optimizer,
                device=device,
            )
        )

        validation_result = evaluate_model(
            model=model,
            loader=validation_loader,
            criterion=criterion,
            device=device,
        )

        validation_metrics = (
            validation_result["metrics"]
        )

        current_lr = optimizer.param_groups[
            0
        ]["lr"]

        record = {
            "epoch": epoch,
            "learning_rate": current_lr,
            "train_loss": train_loss,
            "train_accuracy": train_accuracy,
            "validation_loss": (
                validation_metrics["loss"]
            ),
            "validation_accuracy": (
                validation_metrics["accuracy"]
            ),
            "validation_balanced_accuracy": (
                validation_metrics[
                    "balanced_accuracy"
                ]
            ),
            "validation_macro_precision": (
                validation_metrics[
                    "macro_precision"
                ]
            ),
            "validation_macro_recall": (
                validation_metrics[
                    "macro_recall"
                ]
            ),
            "validation_macro_f1": (
                validation_metrics[
                    "macro_f1"
                ]
            ),
            "validation_weighted_f1": (
                validation_metrics[
                    "weighted_f1"
                ]
            ),
            "validation_mean_gate_alpha": (
                validation_metrics[
                    "mean_gate_alpha"
                ]
            ),
        }

        history_records.append(
            record
        )

        print(
            f"Epoch {epoch:03d}/{MAX_EPOCHS} | "
            f"LR={current_lr:.2e} | "
            f"Train Loss={train_loss:.6f} | "
            f"Train Acc={train_accuracy:.4f} | "
            f"Val Loss={validation_metrics['loss']:.6f} | "
            f"Val Acc={validation_metrics['accuracy']:.4f} | "
            f"Val Macro-F1={validation_metrics['macro_f1']:.4f}"
        )

        current_macro_f1 = validation_metrics[
            "macro_f1"
        ]

        current_validation_loss = (
            validation_metrics["loss"]
        )

        improved = (
            current_macro_f1
            > best_macro_f1 + 1e-8
        ) or (
            abs(
                current_macro_f1
                - best_macro_f1
            ) <= 1e-8
            and current_validation_loss
            < best_validation_loss
        )

        if improved:

            best_macro_f1 = (
                current_macro_f1
            )

            best_validation_loss = (
                current_validation_loss
            )

            best_epoch = epoch
            epochs_without_improvement = 0

            checkpoint = {
                "epoch": epoch,
                "model_state_dict": (
                    model.state_dict()
                ),
                "optimizer_state_dict": (
                    optimizer.state_dict()
                ),
                "best_validation_macro_f1": (
                    best_macro_f1
                ),
                "best_validation_loss": (
                    best_validation_loss
                ),
                "label_names": LABEL_14_NAMES,
                "input_dim": INPUT_DIM,
                "latent_dim": LATENT_DIM,
                "num_classes": NUM_CLASSES,
                "fusion_dim": FUSION_DIM,
                "residual_kernel_sizes": (
                    RESIDUAL_KERNEL_SIZES
                ),
                "model_config": {
                    "latent_mlp_expansion": (
                        LATENT_MLP_EXPANSION
                    ),
                    "latent_blocks": (
                        LATENT_BLOCKS
                    ),
                    "residual_branch_channels": (
                        RESIDUAL_BRANCH_CHANNELS
                    ),
                    "eca_kernel_size": (
                        ECA_KERNEL_SIZE
                    ),
                    "dropout": DROPOUT,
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
        f"最佳验证集Macro-F1：{best_macro_f1:.6f}"
    )

    return pd.DataFrame(
        history_records
    )


# ============================================================
# 17. 绘图
# ============================================================

def plot_training_loss(
    history_df: pd.DataFrame,
) -> None:

    plt.figure(
        figsize=(8.5, 6.0)
    )

    plt.plot(
        history_df["epoch"],
        history_df["train_loss"],
        linewidth=1.8,
        label="Training loss",
    )

    plt.plot(
        history_df["epoch"],
        history_df["validation_loss"],
        linewidth=1.8,
        label="Validation loss",
    )

    plt.xlabel(
        "Epoch"
    )
    plt.ylabel(
        "Loss"
    )
    plt.title(
        "Training and Validation Loss"
    )
    plt.grid(
        alpha=0.25
    )
    plt.legend()
    plt.tight_layout()

    plt.savefig(
        os.path.join(
            PLOT_DIR,
            "01_training_validation_loss.png",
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
        history_df[
            "validation_balanced_accuracy"
        ],
        linewidth=1.8,
        label="Balanced accuracy",
    )

    plt.plot(
        history_df["epoch"],
        history_df["validation_macro_f1"],
        linewidth=1.8,
        label="Macro-F1",
    )

    plt.xlabel(
        "Epoch"
    )
    plt.ylabel(
        "Score"
    )
    plt.ylim(
        0.0,
        1.02,
    )
    plt.title(
        "Validation Performance"
    )
    plt.grid(
        alpha=0.25
    )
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

        value_format = ".1f"
        colorbar_label = "Percentage (%)"

    else:
        display_matrix = matrix
        value_format = "d"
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
        cmap="Blues",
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

    tick_positions = np.arange(
        len(class_names)
    )

    plt.xticks(
        tick_positions,
        class_names,
        rotation=45,
        ha="right",
    )

    plt.yticks(
        tick_positions,
        class_names,
    )

    plt.xlabel(
        "Predicted Class"
    )
    plt.ylabel(
        "True Class"
    )
    plt.title(
        title
    )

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

            if normalized:
                text = f"{value:{value_format}}"
            else:
                text = f"{int(value):d}"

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


# ============================================================
# 18. 保存测试结果
# ============================================================

def save_final_results(
    history_df: pd.DataFrame,
    validation_result: Dict[str, object],
    test_result: Dict[str, object],
) -> None:

    history_path = os.path.join(
        RESULT_DIR,
        "training_history.csv",
    )

    history_df.to_csv(
        history_path,
        index=False,
        encoding="utf-8-sig",
    )

    metrics_summary = {
        "best_model_path": BEST_MODEL_PATH,
        "validation_metrics": (
            validation_result["metrics"]
        ),
        "test_metrics": (
            test_result["metrics"]
        ),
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
            to_python_value(
                metrics_summary
            ),
            file,
            ensure_ascii=False,
            indent=4,
        )

    report_dict = classification_report(
        test_result["y_true"],
        test_result["y_pred"],
        labels=np.arange(
            NUM_CLASSES
        ),
        target_names=LABEL_14_NAMES,
        output_dict=True,
        zero_division=0,
    )

    report_df = pd.DataFrame(
        report_dict
    ).transpose()

    report_df.to_csv(
        os.path.join(
            RESULT_DIR,
            "test_classification_report.csv",
        ),
        encoding="utf-8-sig",
    )

    matrix = confusion_matrix(
        test_result["y_true"],
        test_result["y_pred"],
        labels=np.arange(
            NUM_CLASSES
        ),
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
            "test_confusion_matrix_counts.csv",
        ),
        encoding="utf-8-sig",
    )

    row_sums = matrix.sum(
        axis=1,
        keepdims=True,
    )

    matrix_normalized = np.divide(
        matrix,
        row_sums,
        out=np.zeros_like(
            matrix,
            dtype=np.float64,
        ),
        where=row_sums != 0,
    )

    normalized_df = pd.DataFrame(
        matrix_normalized,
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
            "test_confusion_matrix_normalized.csv",
        ),
        encoding="utf-8-sig",
    )

    prediction_data = {
        "base_sample_id": (
            test_result["base_sample_id"]
        ),
        "input_snr": (
            test_result["input_snr"]
        ),
        "true_label": (
            test_result["y_true"]
        ),
        "true_name": [
            LABEL_14_NAMES[index]
            for index in test_result["y_true"]
        ],
        "pred_label": (
            test_result["y_pred"]
        ),
        "pred_name": [
            LABEL_14_NAMES[index]
            for index in test_result["y_pred"]
        ],
        "max_probability": np.max(
            test_result["probabilities"],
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
            prediction_data[
                f"prob_{class_index}_{class_name}"
            ] = test_result[
                "probabilities"
            ][:, class_index]

    prediction_df = pd.DataFrame(
        prediction_data
    )

    prediction_df.to_csv(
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
        matrix=matrix,
        class_names=LABEL_14_NAMES,
        save_name=(
            "03_test_confusion_matrix_counts.png"
        ),
        title=(
            "Confusion Matrix of the "
            "Dual-Channel Diagnostic Model"
        ),
        normalized=False,
    )

    plot_confusion_matrix(
        matrix=matrix,
        class_names=LABEL_14_NAMES,
        save_name=(
            "04_test_confusion_matrix_normalized.png"
        ),
        title=(
            "Normalized Confusion Matrix of the "
            "Dual-Channel Diagnostic Model"
        ),
        normalized=True,
    )


# ============================================================
# 19. 控制台输出
# ============================================================

def print_overall_results(
    result_name: str,
    result: Dict[str, object],
) -> None:

    metrics = result[
        "metrics"
    ]

    print("\n" + "=" * 88)
    print(result_name)
    print("=" * 88)

    print(
        f"Loss                 : "
        f"{metrics['loss']:.6f}"
    )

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
        f"Mean Confidence      : "
        f"{metrics['mean_confidence']:.6f}"
    )

    print(
        f"Mean Gate Alpha      : "
        f"{metrics['mean_gate_alpha']:.6f}"
    )

    print(
        "\n说明：Mean Gate Alpha越接近1，"
        "整体越偏向潜在特征通道；"
        "越接近0，整体越偏向残差特征通道。"
    )


def print_test_classification_report(
    test_result: Dict[str, object],
) -> None:

    print("\n" + "=" * 88)
    print("独立测试集分类报告")
    print("=" * 88)

    report_text = classification_report(
        test_result["y_true"],
        test_result["y_pred"],
        labels=np.arange(
            NUM_CLASSES
        ),
        target_names=LABEL_14_NAMES,
        digits=4,
        zero_division=0,
    )

    print(report_text)

    matrix = confusion_matrix(
        test_result["y_true"],
        test_result["y_pred"],
        labels=np.arange(
            NUM_CLASSES
        ),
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

    print("\n独立测试集混淆矩阵：")
    print(matrix_df.to_string())


# ============================================================
# 20. 主函数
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

    print("=" * 90)
    print("双通道故障诊断模型")
    print("=" * 90)
    print(f"运行设备：{device}")
    print(f"结果目录：{OUTPUT_DIR}")

    # --------------------------------------------------------
    # 读取数据与加载第3章模型
    # --------------------------------------------------------

    data = load_all_data()

    (
        encoder,
        clean_decoder,
        normal_decoder,
    ) = load_pretrained_models(
        device
    )

    # --------------------------------------------------------
    # 生成训练、验证、测试双通道特征
    # --------------------------------------------------------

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

    # 释放预训练模型占用的显存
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
    # 创建双通道分类模型
    # --------------------------------------------------------

    model = GatedDualChannelClassifier(
        latent_dim=LATENT_DIM,
        residual_dim=INPUT_DIM,
        num_classes=NUM_CLASSES,
        fusion_dim=FUSION_DIM,
        latent_expansion=(
            LATENT_MLP_EXPANSION
        ),
        latent_blocks=LATENT_BLOCKS,
        residual_branch_channels=(
            RESIDUAL_BRANCH_CHANNELS
        ),
        residual_kernel_sizes=(
            RESIDUAL_KERNEL_SIZES
        ),
        eca_kernel_size=(
            ECA_KERNEL_SIZE
        ),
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

    print("\n双通道分类模型创建完成：")
    print(
        f"总参数量：{parameter_count:,}"
    )
    print(
        f"可训练参数量："
        f"{trainable_parameter_count:,}"
    )

    # --------------------------------------------------------
    # 损失函数、优化器与学习率调度
    # --------------------------------------------------------

    if USE_CLASS_WEIGHTS:
        class_weights = calculate_class_weights(
            train_labels=(
                train_features["label"]
            ),
            num_classes=NUM_CLASSES,
        ).to(device)

    else:
        class_weights = None

    criterion = nn.CrossEntropyLoss(
        weight=class_weights,
        label_smoothing=LABEL_SMOOTHING,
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
    # 训练
    # --------------------------------------------------------

    history_df = train_dual_channel_model(
        model=model,
        train_loader=train_loader,
        validation_loader=validation_loader,
        criterion=criterion,
        optimizer=optimizer,
        scheduler=scheduler,
        device=device,
    )

    # --------------------------------------------------------
    # 加载最优模型并最终评价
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
        best_checkpoint[
            "model_state_dict"
        ]
    )

    model.eval()

    validation_result = evaluate_model(
        model=model,
        loader=validation_loader,
        criterion=criterion,
        device=device,
    )

    test_result = evaluate_model(
        model=model,
        loader=test_loader,
        criterion=criterion,
        device=device,
    )

    print_overall_results(
        "最优模型验证集总体诊断结果",
        validation_result,
    )

    print_overall_results(
        "最优模型独立测试集总体诊断结果",
        test_result,
    )

    print_test_classification_report(
        test_result
    )

    # --------------------------------------------------------
    # 保存结果
    # --------------------------------------------------------

    save_final_results(
        history_df=history_df,
        validation_result=validation_result,
        test_result=test_result,
    )

    print("\n" + "=" * 88)
    print("全部运行完成")
    print("=" * 88)
    print(f"最优模型：{BEST_MODEL_PATH}")
    print(f"结果文件：{RESULT_DIR}")
    print(f"论文图像：{PLOT_DIR}")


if __name__ == "__main__":
    main()
