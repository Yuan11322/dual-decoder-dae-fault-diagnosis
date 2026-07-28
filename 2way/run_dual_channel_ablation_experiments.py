import os
import gc
import json
import time
import random
import warnings
from pathlib import Path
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
    r"C:\Users\袁泽宇\Desktop\dual_channel_ablation_stage10"
)

MODEL_DIR = os.path.join(
    OUTPUT_DIR,
    "models",
)

RESULT_DIR = os.path.join(
    OUTPUT_DIR,
    "results",
)

PLOT_DIR = os.path.join(
    OUTPUT_DIR,
    "plots",
)

HISTORY_DIR = os.path.join(
    RESULT_DIR,
    "training_history",
)

REPORT_DIR = os.path.join(
    RESULT_DIR,
    "classification_reports",
)

MATRIX_DIR = os.path.join(
    RESULT_DIR,
    "confusion_matrices",
)

FEATURE_CACHE_PATH = os.path.join(
    OUTPUT_DIR,
    "dual_channel_feature_cache.npz",
)

RESIDUAL_NORMALIZER_PATH = os.path.join(
    OUTPUT_DIR,
    "normal_residual_standardizer.npz",
)


# ============================================================
# 2. 数据与标签配置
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
NORMAL_CLASS_INDEX = 0

BINARY_LABEL_NAMES = [
    "Normal",
    "Fault",
]


# ============================================================
# 3. 消融实验配置
# ============================================================

MODEL_VARIANTS = [
    "latent_only",
    "residual_only",
    "concat",
    "gated",
]

MODEL_DISPLAY_NAMES = {
    "latent_only": "潜在特征单通道",
    "residual_only": "残差特征单通道",
    "concat": "双通道直接拼接",
    "gated": "门控融合双通道",
}

# 正式论文建议使用3次重复实验。
# 首次检查程序时可临时改成：[42]
RANDOM_SEEDS = [42, 52, 62]

# 是否读取已经生成的潜在特征和残差缓存
USE_FEATURE_CACHE = True

# 是否保存每个随机种子的最优模型
SAVE_EACH_BEST_MODEL = True


# ============================================================
# 4. 训练参数
# ============================================================

FEATURE_BATCH_SIZE = 512
TRAIN_BATCH_SIZE = 256
NUM_WORKERS = 0

MAX_EPOCHS = 150
EARLY_STOPPING_PATIENCE = 20

LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-4
LABEL_SMOOTHING = 0.02
GRADIENT_CLIP_NORM = 5.0

# 完整模型使用的共同网络参数
FUSION_DIM = 64
LATENT_MLP_EXPANSION = 2
LATENT_BLOCKS = 2
RESIDUAL_BRANCH_CHANNELS = 32
RESIDUAL_KERNEL_SIZES = [3, 5, 7]
ECA_KERNEL_SIZE = 3
DROPOUT = 0.20

# 14分类中Normal类别轻度增权
NORMAL_CLASS_WEIGHT_MULTIPLIER = 1.20

# 正常/故障辅助损失
AUXILIARY_LOSS_WEIGHT = 0.30
BINARY_WEIGHT_POWER = 0.50

# 残差标准化
RESIDUAL_STD_EPS = 1e-6


# ============================================================
# 5. 绘图设置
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
# 6. 通用工具
# ============================================================

def create_directories() -> None:
    for directory in [
        OUTPUT_DIR,
        MODEL_DIR,
        RESULT_DIR,
        PLOT_DIR,
        HISTORY_DIR,
        REPORT_DIR,
        MATRIX_DIR,
    ]:
        os.makedirs(
            directory,
            exist_ok=True,
        )


def set_random_seed(
    seed: int,
) -> None:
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


def labels_to_binary(
    labels: torch.Tensor,
) -> torch.Tensor:
    return (
        labels != NORMAL_CLASS_INDEX
    ).long()


def count_parameters(
    model: nn.Module,
) -> Tuple[int, int]:
    total = sum(
        parameter.numel()
        for parameter in model.parameters()
    )

    trainable = sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad
    )

    return total, trainable


# ============================================================
# 7. 读取并检查数据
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
        "X_60":
            standardized["X_60_scaled"].astype(np.float32),

        "X_30":
            standardized["X_30_scaled"].astype(np.float32),

        "X_15":
            standardized["X_15_scaled"].astype(np.float32),

        "X_0":
            standardized["X_0_scaled"].astype(np.float32),

        "label_14":
            standardized["label_14"].astype(np.int64),

        "base_sample_id":
            standardized["base_sample_id"].astype(np.int64),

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

    for key in [
        "X_60",
        "X_30",
        "X_15",
        "X_0",
    ]:
        array = data[key]

        if array.ndim != 2:
            raise ValueError(
                f"{key}必须为二维数组，当前形状为：{array.shape}"
            )

        if array.shape != (
            sample_count,
            INPUT_DIM,
        ):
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

        if (
            np.min(indices) < 0
            or np.max(indices) >= sample_count
        ):
            raise IndexError(
                f"{split_name}存在越界索引。"
            )

        invalid_snrs = sorted(
            set(
                np.unique(snrs).tolist()
            )
            - set(INPUT_SNRS)
        )

        if invalid_snrs:
            raise ValueError(
                f"{split_name}存在不支持的SNR：{invalid_snrs}"
            )

        print(
            f"{split_name}数据对数量：{len(indices)}"
        )


# ============================================================
# 8. 第3章预训练网络
# ============================================================

class DenoisingEncoder(nn.Module):

    def __init__(
        self,
        input_dim: int = 60,
        latent_dim: int = 32,
        dropout: float = 0.10,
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
        dropout: float = 0.10,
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
        denoising_checkpoint["encoder_state_dict"]
    )

    clean_decoder.load_state_dict(
        denoising_checkpoint["decoder_state_dict"]
    )

    normal_decoder.load_state_dict(
        normal_checkpoint["normal_decoder_state_dict"]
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
# 9. 原始数据对数据集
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
            "x_input":
                torch.from_numpy(
                    x_input.copy()
                ).float(),

            "label":
                torch.tensor(
                    self.data["label_14"][base_index],
                    dtype=torch.long,
                ),

            "input_snr":
                torch.tensor(
                    input_snr,
                    dtype=torch.long,
                ),

            "base_sample_id":
                torch.tensor(
                    self.data["base_sample_id"][base_index],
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
# 10. 生成潜在特征与正常流形残差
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

            current_reconstruction = clean_decoder(
                latent
            )

            normal_reconstruction = normal_decoder(
                latent
            )

            absolute_residual = torch.abs(
                current_reconstruction
                - normal_reconstruction
            )

            latent_list.append(
                latent.cpu().numpy()
            )

            residual_list.append(
                absolute_residual.cpu().numpy()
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
        "latent":
            np.concatenate(
                latent_list,
                axis=0,
            ).astype(np.float32),

        "residual":
            np.concatenate(
                residual_list,
                axis=0,
            ).astype(np.float32),

        "label":
            np.concatenate(
                label_list,
                axis=0,
            ).astype(np.int64),

        "input_snr":
            np.concatenate(
                snr_list,
                axis=0,
            ).astype(np.int64),

        "base_sample_id":
            np.concatenate(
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


def save_feature_cache(
    train_features: Dict[str, np.ndarray],
    validation_features: Dict[str, np.ndarray],
    test_features: Dict[str, np.ndarray],
) -> None:
    np.savez_compressed(
        FEATURE_CACHE_PATH,

        train_latent=train_features["latent"],
        train_residual=train_features["residual"],
        train_label=train_features["label"],
        train_input_snr=train_features["input_snr"],
        train_base_sample_id=train_features["base_sample_id"],

        validation_latent=validation_features["latent"],
        validation_residual=validation_features["residual"],
        validation_label=validation_features["label"],
        validation_input_snr=validation_features["input_snr"],
        validation_base_sample_id=validation_features["base_sample_id"],

        test_latent=test_features["latent"],
        test_residual=test_features["residual"],
        test_label=test_features["label"],
        test_input_snr=test_features["input_snr"],
        test_base_sample_id=test_features["base_sample_id"],
    )

    print(
        f"\n双通道特征缓存已保存：\n{FEATURE_CACHE_PATH}"
    )


def load_feature_cache() -> Tuple[
    Dict[str, np.ndarray],
    Dict[str, np.ndarray],
    Dict[str, np.ndarray],
]:
    cache = np.load(
        FEATURE_CACHE_PATH,
        allow_pickle=True,
    )

    train_features = {
        "latent":
            cache["train_latent"].astype(np.float32),
        "residual":
            cache["train_residual"].astype(np.float32),
        "label":
            cache["train_label"].astype(np.int64),
        "input_snr":
            cache["train_input_snr"].astype(np.int64),
        "base_sample_id":
            cache["train_base_sample_id"].astype(np.int64),
    }

    validation_features = {
        "latent":
            cache["validation_latent"].astype(np.float32),
        "residual":
            cache["validation_residual"].astype(np.float32),
        "label":
            cache["validation_label"].astype(np.int64),
        "input_snr":
            cache["validation_input_snr"].astype(np.int64),
        "base_sample_id":
            cache["validation_base_sample_id"].astype(np.int64),
    }

    test_features = {
        "latent":
            cache["test_latent"].astype(np.float32),
        "residual":
            cache["test_residual"].astype(np.float32),
        "label":
            cache["test_label"].astype(np.int64),
        "input_snr":
            cache["test_input_snr"].astype(np.int64),
        "base_sample_id":
            cache["test_base_sample_id"].astype(np.int64),
    }

    print(
        f"\n已读取双通道特征缓存：\n{FEATURE_CACHE_PATH}"
    )

    print(
        f"训练集：latent={train_features['latent'].shape}，"
        f"residual={train_features['residual'].shape}"
    )

    print(
        f"验证集：latent={validation_features['latent'].shape}，"
        f"residual={validation_features['residual'].shape}"
    )

    print(
        f"测试集：latent={test_features['latent'].shape}，"
        f"residual={test_features['residual'].shape}"
    )

    return (
        train_features,
        validation_features,
        test_features,
    )


def prepare_feature_data(
    data: Dict[str, np.ndarray],
    device: torch.device,
) -> Tuple[
    Dict[str, np.ndarray],
    Dict[str, np.ndarray],
    Dict[str, np.ndarray],
]:
    if (
        USE_FEATURE_CACHE
        and os.path.exists(
            FEATURE_CACHE_PATH
        )
    ):
        return load_feature_cache()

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

    print(
        "\n开始生成潜在特征和正常流形残差……"
    )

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

    save_feature_cache(
        train_features,
        validation_features,
        test_features,
    )

    del encoder
    del clean_decoder
    del normal_decoder

    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    gc.collect()

    return (
        train_features,
        validation_features,
        test_features,
    )


# ============================================================
# 11. 正常残差基线标准化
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
            "训练集中不存在正常样本，无法计算残差标准化参数。"
        )

    normal_residual = train_features[
        "residual"
    ][normal_mask]

    residual_mean = np.mean(
        normal_residual,
        axis=0,
    ).astype(np.float32)

    residual_std = np.std(
        normal_residual,
        axis=0,
        ddof=0,
    ).astype(np.float32)

    residual_std = np.maximum(
        residual_std,
        RESIDUAL_STD_EPS,
    ).astype(np.float32)

    np.savez(
        RESIDUAL_NORMALIZER_PATH,
        normal_residual_mean=residual_mean,
        normal_residual_std=residual_std,
        normal_training_sample_count=np.array(
            [normal_count],
            dtype=np.int64,
        ),
    )

    print("\n正常残差标准化参数计算完成：")
    print(f"训练集正常数据对数量：{normal_count}")

    print(
        f"均值范围："
        f"[{residual_mean.min():.6f}, "
        f"{residual_mean.max():.6f}]"
    )

    print(
        f"标准差范围："
        f"[{residual_std.min():.6f}, "
        f"{residual_std.max():.6f}]"
    )

    return (
        residual_mean,
        residual_std,
    )


def standardize_residual_inplace(
    feature_data: Dict[str, np.ndarray],
    residual_mean: np.ndarray,
    residual_std: np.ndarray,
    split_name: str,
) -> None:
    standardized_residual = (
        feature_data["residual"]
        - residual_mean
    ) / residual_std

    standardized_residual = (
        standardized_residual.astype(
            np.float32
        )
    )

    if not np.isfinite(
        standardized_residual
    ).all():
        raise ValueError(
            f"{split_name}残差标准化后存在NaN或无穷大。"
        )

    feature_data["residual"] = (
        standardized_residual
    )

    print(
        f"{split_name}残差标准化完成："
        f"均值={standardized_residual.mean():.6f}，"
        f"标准差={standardized_residual.std():.6f}"
    )


# ============================================================
# 12. 特征数据集与DataLoader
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
            "latent":
                self.latent[index],

            "residual":
                self.residual[index],

            "label":
                self.label[index],

            "input_snr":
                self.input_snr[index],

            "base_sample_id":
                self.base_sample_id[index],
        }


def create_feature_loader(
    feature_data: Dict[str, np.ndarray],
    shuffle: bool,
    seed: int,
) -> DataLoader:
    dataset = DualFeatureDataset(
        feature_data
    )

    generator = torch.Generator()
    generator.manual_seed(
        seed
    )

    return DataLoader(
        dataset,
        batch_size=TRAIN_BATCH_SIZE,
        shuffle=shuffle,
        generator=generator if shuffle else None,
        num_workers=NUM_WORKERS,
        pin_memory=torch.cuda.is_available(),
        drop_last=False,
    )


# ============================================================
# 13. 潜在特征通道：ResMLP
# ============================================================

class ResMLPBlock(nn.Module):

    def __init__(
        self,
        dim: int,
        expansion: int = 2,
        dropout: float = 0.20,
    ):
        super().__init__()

        hidden_dim = (
            dim * expansion
        )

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
        feature = self.input_projection(
            latent
        )

        return self.blocks(
            feature
        )


# ============================================================
# 14. 残差通道：多尺度1D-CNN + ECA
# ============================================================

class ECAAttention1D(nn.Module):

    def __init__(
        self,
        kernel_size: int = 3,
    ):
        super().__init__()

        if kernel_size % 2 == 0:
            raise ValueError(
                "ECA卷积核必须为奇数。"
            )

        self.global_pool = nn.AdaptiveAvgPool1d(
            1
        )

        self.channel_conv = nn.Conv1d(
            in_channels=1,
            out_channels=1,
            kernel_size=kernel_size,
            padding=(
                kernel_size - 1
            ) // 2,
            bias=False,
        )

        self.sigmoid = nn.Sigmoid()

    def forward(
        self,
        x: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        descriptor = self.global_pool(
            x
        ).squeeze(
            -1
        )

        descriptor = descriptor.unsqueeze(
            1
        )

        attention = self.sigmoid(
            self.channel_conv(
                descriptor
            )
        )

        attention = attention.squeeze(
            1
        ).unsqueeze(
            -1
        )

        weighted_feature = (
            x * attention
        )

        return (
            weighted_feature,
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
                    "多尺度卷积核必须为奇数。"
                )

            self.branches.append(
                nn.Sequential(
                    nn.Conv1d(
                        in_channels=1,
                        out_channels=branch_channels,
                        kernel_size=kernel_size,
                        padding=(
                            kernel_size - 1
                        ) // 2,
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
                output_dim,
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
        input_feature = residual.unsqueeze(
            1
        )

        branch_features = [
            branch(
                input_feature
            )
            for branch in self.branches
        ]

        multi_scale_feature = torch.cat(
            branch_features,
            dim=1,
        )

        weighted_feature, attention = self.eca(
            multi_scale_feature
        )

        pooled_feature = self.global_pool(
            weighted_feature
        ).squeeze(
            -1
        )

        output_feature = self.output_projection(
            pooled_feature
        )

        return (
            output_feature,
            attention,
        )


# ============================================================
# 15. 统一分类头
# ============================================================

class MainAndAuxiliaryHeads(nn.Module):

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        num_classes: int,
        dropout: float,
    ):
        super().__init__()

        self.main_classifier = nn.Sequential(
            nn.Linear(
                input_dim,
                hidden_dim,
            ),
            nn.GELU(),
            nn.Dropout(
                dropout,
            ),
            nn.Linear(
                hidden_dim,
                num_classes,
            ),
        )

        self.binary_classifier = nn.Sequential(
            nn.Linear(
                input_dim,
                max(
                    hidden_dim // 2,
                    16,
                ),
            ),
            nn.GELU(),
            nn.Dropout(
                dropout,
            ),
            nn.Linear(
                max(
                    hidden_dim // 2,
                    16,
                ),
                2,
            ),
        )

    def forward(
        self,
        feature: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        main_logits = self.main_classifier(
            feature
        )

        binary_logits = self.binary_classifier(
            feature
        )

        return (
            main_logits,
            binary_logits,
        )


# ============================================================
# 16. 四种消融模型
# ============================================================

class LatentOnlyClassifier(nn.Module):

    def __init__(self):
        super().__init__()

        self.latent_branch = LatentFeatureBranch(
            latent_dim=LATENT_DIM,
            output_dim=FUSION_DIM,
            expansion=LATENT_MLP_EXPANSION,
            num_blocks=LATENT_BLOCKS,
            dropout=DROPOUT,
        )

        self.feature_norm = nn.LayerNorm(
            FUSION_DIM
        )

        self.heads = MainAndAuxiliaryHeads(
            input_dim=FUSION_DIM,
            hidden_dim=FUSION_DIM,
            num_classes=NUM_CLASSES,
            dropout=DROPOUT,
        )

    def forward(
        self,
        latent: torch.Tensor,
        residual: torch.Tensor,
    ) -> Dict[str, Optional[torch.Tensor]]:
        del residual

        latent_feature = self.latent_branch(
            latent
        )

        latent_feature = self.feature_norm(
            latent_feature
        )

        (
            main_logits,
            binary_logits,
        ) = self.heads(
            latent_feature
        )

        return {
            "main_logits":
                main_logits,

            "binary_logits":
                binary_logits,

            "gate_alpha":
                None,

            "eca_attention":
                None,
        }


class ResidualOnlyClassifier(nn.Module):

    def __init__(self):
        super().__init__()

        self.residual_branch = MultiScaleResidualBranch(
            residual_dim=INPUT_DIM,
            output_dim=FUSION_DIM,
            branch_channels=RESIDUAL_BRANCH_CHANNELS,
            kernel_sizes=RESIDUAL_KERNEL_SIZES,
            eca_kernel_size=ECA_KERNEL_SIZE,
            dropout=DROPOUT,
        )

        self.feature_norm = nn.LayerNorm(
            FUSION_DIM
        )

        self.heads = MainAndAuxiliaryHeads(
            input_dim=FUSION_DIM,
            hidden_dim=FUSION_DIM,
            num_classes=NUM_CLASSES,
            dropout=DROPOUT,
        )

    def forward(
        self,
        latent: torch.Tensor,
        residual: torch.Tensor,
    ) -> Dict[str, Optional[torch.Tensor]]:
        del latent

        (
            residual_feature,
            eca_attention,
        ) = self.residual_branch(
            residual
        )

        residual_feature = self.feature_norm(
            residual_feature
        )

        (
            main_logits,
            binary_logits,
        ) = self.heads(
            residual_feature
        )

        return {
            "main_logits":
                main_logits,

            "binary_logits":
                binary_logits,

            "gate_alpha":
                None,

            "eca_attention":
                eca_attention,
        }


class ConcatenationDualChannelClassifier(nn.Module):

    def __init__(self):
        super().__init__()

        self.latent_branch = LatentFeatureBranch(
            latent_dim=LATENT_DIM,
            output_dim=FUSION_DIM,
            expansion=LATENT_MLP_EXPANSION,
            num_blocks=LATENT_BLOCKS,
            dropout=DROPOUT,
        )

        self.residual_branch = MultiScaleResidualBranch(
            residual_dim=INPUT_DIM,
            output_dim=FUSION_DIM,
            branch_channels=RESIDUAL_BRANCH_CHANNELS,
            kernel_sizes=RESIDUAL_KERNEL_SIZES,
            eca_kernel_size=ECA_KERNEL_SIZE,
            dropout=DROPOUT,
        )

        concatenated_dim = (
            FUSION_DIM * 2
        )

        self.feature_norm = nn.LayerNorm(
            concatenated_dim
        )

        self.heads = MainAndAuxiliaryHeads(
            input_dim=concatenated_dim,
            hidden_dim=FUSION_DIM,
            num_classes=NUM_CLASSES,
            dropout=DROPOUT,
        )

    def forward(
        self,
        latent: torch.Tensor,
        residual: torch.Tensor,
    ) -> Dict[str, Optional[torch.Tensor]]:
        latent_feature = self.latent_branch(
            latent
        )

        (
            residual_feature,
            eca_attention,
        ) = self.residual_branch(
            residual
        )

        concatenated_feature = torch.cat(
            [
                latent_feature,
                residual_feature,
            ],
            dim=1,
        )

        concatenated_feature = self.feature_norm(
            concatenated_feature
        )

        (
            main_logits,
            binary_logits,
        ) = self.heads(
            concatenated_feature
        )

        return {
            "main_logits":
                main_logits,

            "binary_logits":
                binary_logits,

            "gate_alpha":
                None,

            "eca_attention":
                eca_attention,
        }


class GatedDualChannelClassifier(nn.Module):

    def __init__(self):
        super().__init__()

        self.latent_branch = LatentFeatureBranch(
            latent_dim=LATENT_DIM,
            output_dim=FUSION_DIM,
            expansion=LATENT_MLP_EXPANSION,
            num_blocks=LATENT_BLOCKS,
            dropout=DROPOUT,
        )

        self.residual_branch = MultiScaleResidualBranch(
            residual_dim=INPUT_DIM,
            output_dim=FUSION_DIM,
            branch_channels=RESIDUAL_BRANCH_CHANNELS,
            kernel_sizes=RESIDUAL_KERNEL_SIZES,
            eca_kernel_size=ECA_KERNEL_SIZE,
            dropout=DROPOUT,
        )

        self.gate_network = nn.Sequential(
            nn.Linear(
                FUSION_DIM * 2,
                FUSION_DIM,
            ),
            nn.GELU(),
            nn.Dropout(
                DROPOUT * 0.5,
            ),
            nn.Linear(
                FUSION_DIM,
                FUSION_DIM,
            ),
            nn.Sigmoid(),
        )

        self.fusion_norm = nn.LayerNorm(
            FUSION_DIM
        )

        self.heads = MainAndAuxiliaryHeads(
            input_dim=FUSION_DIM,
            hidden_dim=FUSION_DIM,
            num_classes=NUM_CLASSES,
            dropout=DROPOUT,
        )

    def forward(
        self,
        latent: torch.Tensor,
        residual: torch.Tensor,
    ) -> Dict[str, Optional[torch.Tensor]]:
        latent_feature = self.latent_branch(
            latent
        )

        (
            residual_feature,
            eca_attention,
        ) = self.residual_branch(
            residual
        )

        concatenated_feature = torch.cat(
            [
                latent_feature,
                residual_feature,
            ],
            dim=1,
        )

        gate_alpha = self.gate_network(
            concatenated_feature
        )

        fused_feature = (
            gate_alpha
            * latent_feature
            + (
                1.0 - gate_alpha
            )
            * residual_feature
        )

        fused_feature = self.fusion_norm(
            fused_feature
        )

        (
            main_logits,
            binary_logits,
        ) = self.heads(
            fused_feature
        )

        return {
            "main_logits":
                main_logits,

            "binary_logits":
                binary_logits,

            "gate_alpha":
                gate_alpha,

            "eca_attention":
                eca_attention,
        }


def build_model(
    variant: str,
) -> nn.Module:
    if variant == "latent_only":
        return LatentOnlyClassifier()

    if variant == "residual_only":
        return ResidualOnlyClassifier()

    if variant == "concat":
        return ConcatenationDualChannelClassifier()

    if variant == "gated":
        return GatedDualChannelClassifier()

    raise ValueError(
        f"未知模型类型：{variant}"
    )


# ============================================================
# 17. 类别权重
# ============================================================

def calculate_main_class_weights(
    train_labels: np.ndarray,
) -> torch.Tensor:
    class_counts = np.bincount(
        train_labels,
        minlength=NUM_CLASSES,
    ).astype(np.float64)

    if np.any(
        class_counts == 0
    ):
        missing_classes = np.where(
            class_counts == 0
        )[0].tolist()

        raise ValueError(
            f"训练集中缺少类别：{missing_classes}"
        )

    total_count = np.sum(
        class_counts
    )

    class_weights = (
        total_count
        / (
            NUM_CLASSES
            * class_counts
        )
    )

    class_weights = (
        class_weights
        / np.mean(
            class_weights
        )
    )

    class_weights[
        NORMAL_CLASS_INDEX
    ] *= (
        NORMAL_CLASS_WEIGHT_MULTIPLIER
    )

    print("\n14分类类别分布与损失权重：")

    for class_index in range(
        NUM_CLASSES
    ):
        print(
            f"{class_index:2d} "
            f"{LABEL_14_NAMES[class_index]:>8s}："
            f"样本={int(class_counts[class_index]):5d}，"
            f"权重={class_weights[class_index]:.4f}"
        )

    return torch.tensor(
        class_weights,
        dtype=torch.float32,
    )


def calculate_binary_class_weights(
    train_labels: np.ndarray,
) -> torch.Tensor:
    binary_labels = (
        train_labels
        != NORMAL_CLASS_INDEX
    ).astype(
        np.int64
    )

    binary_counts = np.bincount(
        binary_labels,
        minlength=2,
    ).astype(
        np.float64
    )

    total_count = np.sum(
        binary_counts
    )

    binary_weights = (
        total_count
        / (
            2.0
            * binary_counts
        )
    ) ** BINARY_WEIGHT_POWER

    binary_weights = (
        binary_weights
        / np.mean(
            binary_weights
        )
    )

    print("\n正常/故障辅助任务分布与损失权重：")

    for class_index in range(
        2
    ):
        print(
            f"{class_index} "
            f"{BINARY_LABEL_NAMES[class_index]:>6s}："
            f"样本={int(binary_counts[class_index]):5d}，"
            f"权重={binary_weights[class_index]:.4f}"
        )

    return torch.tensor(
        binary_weights,
        dtype=torch.float32,
    )


# ============================================================
# 18. 评价指标
# ============================================================

def calculate_multiclass_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> Dict[str, float]:
    normal_true = (
        y_true
        == NORMAL_CLASS_INDEX
    ).astype(
        np.int64
    )

    normal_pred = (
        y_pred
        == NORMAL_CLASS_INDEX
    ).astype(
        np.int64
    )

    return {
        "accuracy":
            float(
                accuracy_score(
                    y_true,
                    y_pred,
                )
            ),

        "balanced_accuracy":
            float(
                balanced_accuracy_score(
                    y_true,
                    y_pred,
                )
            ),

        "macro_precision":
            float(
                precision_score(
                    y_true,
                    y_pred,
                    average="macro",
                    zero_division=0,
                )
            ),

        "macro_recall":
            float(
                recall_score(
                    y_true,
                    y_pred,
                    average="macro",
                    zero_division=0,
                )
            ),

        "macro_f1":
            float(
                f1_score(
                    y_true,
                    y_pred,
                    average="macro",
                    zero_division=0,
                )
            ),

        "weighted_f1":
            float(
                f1_score(
                    y_true,
                    y_pred,
                    average="weighted",
                    zero_division=0,
                )
            ),

        "normal_precision":
            float(
                precision_score(
                    normal_true,
                    normal_pred,
                    zero_division=0,
                )
            ),

        "normal_recall":
            float(
                recall_score(
                    normal_true,
                    normal_pred,
                    zero_division=0,
                )
            ),

        "normal_f1":
            float(
                f1_score(
                    normal_true,
                    normal_pred,
                    zero_division=0,
                )
            ),
    }


# ============================================================
# 19. 单轮训练与评价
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

    y_true_list = []
    y_pred_list = []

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

        binary_labels = labels_to_binary(
            labels
        )

        optimizer.zero_grad(
            set_to_none=True
        )

        output = model(
            latent,
            residual,
        )

        main_loss = main_criterion(
            output["main_logits"],
            labels,
        )

        binary_loss = binary_criterion(
            output["binary_logits"],
            binary_labels,
        )

        total_loss = (
            main_loss
            + AUXILIARY_LOSS_WEIGHT
            * binary_loss
        )

        total_loss.backward()

        if GRADIENT_CLIP_NORM is not None:
            nn.utils.clip_grad_norm_(
                model.parameters(),
                max_norm=GRADIENT_CLIP_NORM,
            )

        optimizer.step()

        batch_size = labels.size(
            0
        )

        total_loss_sum += (
            total_loss.item()
            * batch_size
        )

        main_loss_sum += (
            main_loss.item()
            * batch_size
        )

        binary_loss_sum += (
            binary_loss.item()
            * batch_size
        )

        total_samples += batch_size

        predictions = torch.argmax(
            output["main_logits"],
            dim=1,
        )

        y_true_list.append(
            labels.detach().cpu().numpy()
        )

        y_pred_list.append(
            predictions.detach().cpu().numpy()
        )

    y_true = np.concatenate(
        y_true_list
    )

    y_pred = np.concatenate(
        y_pred_list
    )

    return {
        "total_loss":
            float(
                total_loss_sum
                / max(
                    total_samples,
                    1,
                )
            ),

        "main_loss":
            float(
                main_loss_sum
                / max(
                    total_samples,
                    1,
                )
            ),

        "binary_loss":
            float(
                binary_loss_sum
                / max(
                    total_samples,
                    1,
                )
            ),

        "accuracy":
            float(
                accuracy_score(
                    y_true,
                    y_pred,
                )
            ),

        "macro_f1":
            float(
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

    y_true_list = []
    y_pred_list = []
    probability_list = []
    binary_probability_list = []
    gate_list = []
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

            binary_labels = labels_to_binary(
                labels
            )

            output = model(
                latent,
                residual,
            )

            main_loss = main_criterion(
                output["main_logits"],
                labels,
            )

            binary_loss = binary_criterion(
                output["binary_logits"],
                binary_labels,
            )

            total_loss = (
                main_loss
                + AUXILIARY_LOSS_WEIGHT
                * binary_loss
            )

            probabilities = torch.softmax(
                output["main_logits"],
                dim=1,
            )

            binary_probabilities = torch.softmax(
                output["binary_logits"],
                dim=1,
            )

            predictions = torch.argmax(
                probabilities,
                dim=1,
            )

            batch_size = labels.size(
                0
            )

            total_loss_sum += (
                total_loss.item()
                * batch_size
            )

            main_loss_sum += (
                main_loss.item()
                * batch_size
            )

            binary_loss_sum += (
                binary_loss.item()
                * batch_size
            )

            total_samples += batch_size

            y_true_list.append(
                labels.cpu().numpy()
            )

            y_pred_list.append(
                predictions.cpu().numpy()
            )

            probability_list.append(
                probabilities.cpu().numpy()
            )

            binary_probability_list.append(
                binary_probabilities.cpu().numpy()
            )

            if output[
                "gate_alpha"
            ] is not None:
                gate_list.append(
                    output[
                        "gate_alpha"
                    ].cpu().numpy()
                )

            snr_list.append(
                batch[
                    "input_snr"
                ].numpy()
            )

            base_id_list.append(
                batch[
                    "base_sample_id"
                ].numpy()
            )

    y_true = np.concatenate(
        y_true_list
    )

    y_pred = np.concatenate(
        y_pred_list
    )

    probabilities = np.concatenate(
        probability_list,
        axis=0,
    )

    binary_probabilities = np.concatenate(
        binary_probability_list,
        axis=0,
    )

    metrics = calculate_multiclass_metrics(
        y_true,
        y_pred,
    )

    binary_true = (
        y_true
        != NORMAL_CLASS_INDEX
    ).astype(
        np.int64
    )

    binary_pred = np.argmax(
        binary_probabilities,
        axis=1,
    )

    metrics.update(
        {
            "total_loss":
                float(
                    total_loss_sum
                    / max(
                        total_samples,
                        1,
                    )
                ),

            "main_loss":
                float(
                    main_loss_sum
                    / max(
                        total_samples,
                        1,
                    )
                ),

            "binary_loss":
                float(
                    binary_loss_sum
                    / max(
                        total_samples,
                        1,
                    )
                ),

            "binary_accuracy":
                float(
                    accuracy_score(
                        binary_true,
                        binary_pred,
                    )
                ),

            "binary_balanced_accuracy":
                float(
                    balanced_accuracy_score(
                        binary_true,
                        binary_pred,
                    )
                ),

            "binary_macro_f1":
                float(
                    f1_score(
                        binary_true,
                        binary_pred,
                        average="macro",
                        zero_division=0,
                    )
                ),

            "mean_confidence":
                float(
                    np.mean(
                        np.max(
                            probabilities,
                            axis=1,
                        )
                    )
                ),
        }
    )

    if gate_list:
        gates = np.concatenate(
            gate_list,
            axis=0,
        )

        metrics[
            "mean_gate_alpha"
        ] = float(
            np.mean(
                gates
            )
        )

    else:
        gates = None

        metrics[
            "mean_gate_alpha"
        ] = np.nan

    return {
        "metrics":
            metrics,

        "y_true":
            y_true,

        "y_pred":
            y_pred,

        "probabilities":
            probabilities,

        "binary_probabilities":
            binary_probabilities,

        "gates":
            gates,

        "input_snr":
            np.concatenate(
                snr_list
            ).astype(
                np.int64
            ),

        "base_sample_id":
            np.concatenate(
                base_id_list
            ).astype(
                np.int64
            ),
    }


# ============================================================
# 20. 单个模型、单个随机种子训练
# ============================================================

def train_single_experiment(
    variant: str,
    seed: int,
    train_features: Dict[str, np.ndarray],
    validation_features: Dict[str, np.ndarray],
    test_features: Dict[str, np.ndarray],
    main_class_weights: torch.Tensor,
    binary_class_weights: torch.Tensor,
    device: torch.device,
) -> Tuple[
    Dict[str, object],
    pd.DataFrame,
    Dict[str, object],
]:
    set_random_seed(
        seed
    )

    train_loader = create_feature_loader(
        train_features,
        shuffle=True,
        seed=seed,
    )

    validation_loader = create_feature_loader(
        validation_features,
        shuffle=False,
        seed=seed,
    )

    test_loader = create_feature_loader(
        test_features,
        shuffle=False,
        seed=seed,
    )

    model = build_model(
        variant
    ).to(
        device
    )

    (
        total_parameters,
        trainable_parameters,
    ) = count_parameters(
        model
    )

    main_criterion = nn.CrossEntropyLoss(
        weight=main_class_weights,
        label_smoothing=LABEL_SMOOTHING,
    )

    binary_criterion = nn.CrossEntropyLoss(
        weight=binary_class_weights,
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
    )

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="max",
        factor=0.5,
        patience=6,
        min_lr=1e-6,
    )

    model_name = MODEL_DISPLAY_NAMES[
        variant
    ]

    print("\n" + "=" * 110)
    print(
        f"开始实验：{model_name} | "
        f"variant={variant} | seed={seed}"
    )
    print("=" * 110)

    print(
        f"总参数量：{total_parameters:,}"
    )

    print(
        f"可训练参数量：{trainable_parameters:,}"
    )

    best_macro_f1 = -np.inf
    best_normal_f1 = -np.inf
    best_validation_loss = np.inf
    best_epoch = 0
    epochs_without_improvement = 0

    best_state_dict = None

    history_records = []

    start_time = time.time()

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
            "metrics"
        ]

        current_lr = optimizer.param_groups[
            0
        ]["lr"]

        history_records.append(
            {
                "variant":
                    variant,

                "model_name":
                    model_name,

                "seed":
                    seed,

                "epoch":
                    epoch,

                "learning_rate":
                    current_lr,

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

                "validation_binary_macro_f1":
                    validation_metrics["binary_macro_f1"],

                "validation_mean_gate_alpha":
                    validation_metrics["mean_gate_alpha"],
            }
        )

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
            best_macro_f1 = (
                current_macro_f1
            )

            best_normal_f1 = (
                current_normal_f1
            )

            best_validation_loss = (
                current_validation_loss
            )

            best_epoch = epoch
            epochs_without_improvement = 0

            best_state_dict = {
                key:
                    value.detach().cpu().clone()
                for key, value
                in model.state_dict().items()
            }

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

    training_time_seconds = (
        time.time()
        - start_time
    )

    if best_state_dict is None:
        raise RuntimeError(
            f"{model_name}未保存到有效的最优参数。"
        )

    model.load_state_dict(
        best_state_dict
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

    print(
        f"\n{model_name}训练完成："
        f"最佳轮次={best_epoch}，"
        f"最佳验证集Macro-F1={best_macro_f1:.6f}，"
        f"测试集Macro-F1={test_result['metrics']['macro_f1']:.6f}"
    )

    checkpoint_path = os.path.join(
        MODEL_DIR,
        f"{variant}_seed_{seed}_best.pth",
    )

    if SAVE_EACH_BEST_MODEL:
        torch.save(
            {
                "variant":
                    variant,

                "model_name":
                    model_name,

                "seed":
                    seed,

                "best_epoch":
                    best_epoch,

                "model_state_dict":
                    best_state_dict,

                "validation_metrics":
                    validation_result["metrics"],

                "test_metrics":
                    test_result["metrics"],

                "model_config": {
                    "input_dim":
                        INPUT_DIM,

                    "latent_dim":
                        LATENT_DIM,

                    "fusion_dim":
                        FUSION_DIM,

                    "num_classes":
                        NUM_CLASSES,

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

                "training_config": {
                    "learning_rate":
                        LEARNING_RATE,

                    "weight_decay":
                        WEIGHT_DECAY,

                    "label_smoothing":
                        LABEL_SMOOTHING,

                    "normal_class_weight_multiplier":
                        NORMAL_CLASS_WEIGHT_MULTIPLIER,

                    "auxiliary_loss_weight":
                        AUXILIARY_LOSS_WEIGHT,

                    "binary_weight_power":
                        BINARY_WEIGHT_POWER,
                },
            },
            checkpoint_path,
        )

    run_summary = {
        "variant":
            variant,

        "model_name":
            model_name,

        "seed":
            seed,

        "best_epoch":
            best_epoch,

        "total_parameters":
            total_parameters,

        "trainable_parameters":
            trainable_parameters,

        "training_time_seconds":
            float(
                training_time_seconds
            ),

        "validation_accuracy":
            validation_result[
                "metrics"
            ]["accuracy"],

        "validation_macro_f1":
            validation_result[
                "metrics"
            ]["macro_f1"],

        "validation_normal_f1":
            validation_result[
                "metrics"
            ]["normal_f1"],

        "test_accuracy":
            test_result[
                "metrics"
            ]["accuracy"],

        "test_balanced_accuracy":
            test_result[
                "metrics"
            ]["balanced_accuracy"],

        "test_macro_precision":
            test_result[
                "metrics"
            ]["macro_precision"],

        "test_macro_recall":
            test_result[
                "metrics"
            ]["macro_recall"],

        "test_macro_f1":
            test_result[
                "metrics"
            ]["macro_f1"],

        "test_weighted_f1":
            test_result[
                "metrics"
            ]["weighted_f1"],

        "test_normal_precision":
            test_result[
                "metrics"
            ]["normal_precision"],

        "test_normal_recall":
            test_result[
                "metrics"
            ]["normal_recall"],

        "test_normal_f1":
            test_result[
                "metrics"
            ]["normal_f1"],

        "test_binary_macro_f1":
            test_result[
                "metrics"
            ]["binary_macro_f1"],

        "test_mean_confidence":
            test_result[
                "metrics"
            ]["mean_confidence"],

        "test_mean_gate_alpha":
            test_result[
                "metrics"
            ]["mean_gate_alpha"],
    }

    history_df = pd.DataFrame(
        history_records
    )

    experiment_extra = {
        "checkpoint_path":
            checkpoint_path
            if SAVE_EACH_BEST_MODEL
            else None,

        "validation_result":
            validation_result,

        "test_result":
            test_result,
    }

    del model
    del optimizer
    del scheduler
    del train_loader
    del validation_loader
    del test_loader

    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    gc.collect()

    return (
        run_summary,
        history_df,
        experiment_extra,
    )


# ============================================================
# 21. 保存单次实验结果
# ============================================================

def save_single_run_results(
    variant: str,
    seed: int,
    history_df: pd.DataFrame,
    test_result: Dict[str, object],
) -> None:
    model_name = MODEL_DISPLAY_NAMES[
        variant
    ]

    history_path = os.path.join(
        HISTORY_DIR,
        f"{variant}_seed_{seed}_history.csv",
    )

    history_df.to_csv(
        history_path,
        index=False,
        encoding="utf-8-sig",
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
            REPORT_DIR,
            f"{variant}_seed_{seed}_classification_report.csv",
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
            MATRIX_DIR,
            f"{variant}_seed_{seed}_confusion_matrix_counts.csv",
        ),
        encoding="utf-8-sig",
    )

    row_sums = matrix.sum(
        axis=1,
        keepdims=True,
    )

    normalized_matrix = np.divide(
        matrix,
        row_sums,
        out=np.zeros_like(
            matrix,
            dtype=np.float64,
        ),
        where=row_sums != 0,
    )

    normalized_df = pd.DataFrame(
        normalized_matrix,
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
            MATRIX_DIR,
            f"{variant}_seed_{seed}_confusion_matrix_normalized.csv",
        ),
        encoding="utf-8-sig",
    )

    prediction_data = {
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

        "pred_label":
            test_result["y_pred"],

        "pred_name": [
            LABEL_14_NAMES[index]
            for index in test_result["y_pred"]
        ],

        "max_probability":
            np.max(
                test_result["probabilities"],
                axis=1,
            ),
    }

    if test_result["gates"] is not None:
        prediction_data[
            "mean_gate_alpha"
        ] = np.mean(
            test_result["gates"],
            axis=1,
        )

    for class_index, class_name in enumerate(
        LABEL_14_NAMES
    ):
        prediction_data[
            f"prob_{class_index}_{class_name}"
        ] = test_result[
            "probabilities"
        ][:, class_index]

    pd.DataFrame(
        prediction_data
    ).to_csv(
        os.path.join(
            RESULT_DIR,
            f"{variant}_seed_{seed}_test_predictions.csv",
        ),
        index=False,
        encoding="utf-8-sig",
    )

    print(
        f"{model_name}（seed={seed}）结果已保存。"
    )


# ============================================================
# 22. 汇总多次重复实验
# ============================================================

SUMMARY_METRICS = [
    "test_accuracy",
    "test_balanced_accuracy",
    "test_macro_precision",
    "test_macro_recall",
    "test_macro_f1",
    "test_normal_precision",
    "test_normal_recall",
    "test_normal_f1",
]


def build_summary_tables(
    all_runs_df: pd.DataFrame,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    summary_records = []
    paper_records = []

    for variant in MODEL_VARIANTS:
        subset = all_runs_df[
            all_runs_df["variant"]
            == variant
        ]

        if subset.empty:
            continue

        summary_record = {
            "variant":
                variant,

            "model_name":
                MODEL_DISPLAY_NAMES[variant],

            "repeat_count":
                len(subset),

            "parameter_count":
                int(
                    subset[
                        "trainable_parameters"
                    ].iloc[0]
                ),

            "best_epoch_mean":
                float(
                    subset[
                        "best_epoch"
                    ].mean()
                ),

            "training_time_seconds_mean":
                float(
                    subset[
                        "training_time_seconds"
                    ].mean()
                ),
        }

        paper_record = {
            "模型":
                MODEL_DISPLAY_NAMES[
                    variant
                ],
        }

        for metric in SUMMARY_METRICS:
            mean_value = float(
                subset[
                    metric
                ].mean()
            )

            std_value = float(
                subset[
                    metric
                ].std(
                    ddof=1
                )
                if len(subset) > 1
                else 0.0
            )

            summary_record[
                f"{metric}_mean"
            ] = mean_value

            summary_record[
                f"{metric}_std"
            ] = std_value

        paper_record[
            "Accuracy"
        ] = (
            f"{summary_record['test_accuracy_mean']:.4f}"
            f" ± "
            f"{summary_record['test_accuracy_std']:.4f}"
        )

        paper_record[
            "Macro Precision"
        ] = (
            f"{summary_record['test_macro_precision_mean']:.4f}"
            f" ± "
            f"{summary_record['test_macro_precision_std']:.4f}"
        )

        paper_record[
            "Macro Recall"
        ] = (
            f"{summary_record['test_macro_recall_mean']:.4f}"
            f" ± "
            f"{summary_record['test_macro_recall_std']:.4f}"
        )

        paper_record[
            "Macro-F1"
        ] = (
            f"{summary_record['test_macro_f1_mean']:.4f}"
            f" ± "
            f"{summary_record['test_macro_f1_std']:.4f}"
        )

        paper_record[
            "Normal-F1"
        ] = (
            f"{summary_record['test_normal_f1_mean']:.4f}"
            f" ± "
            f"{summary_record['test_normal_f1_std']:.4f}"
        )

        summary_records.append(
            summary_record
        )

        paper_records.append(
            paper_record
        )

    summary_df = pd.DataFrame(
        summary_records
    )

    paper_df = pd.DataFrame(
        paper_records
    )

    return (
        summary_df,
        paper_df,
    )


def build_improvement_table(
    summary_df: pd.DataFrame,
) -> pd.DataFrame:
    if summary_df.empty:
        return pd.DataFrame()

    indexed = summary_df.set_index(
        "variant"
    )

    if "gated" not in indexed.index:
        return pd.DataFrame()

    gated_macro_f1 = float(
        indexed.loc[
            "gated",
            "test_macro_f1_mean",
        ]
    )

    gated_accuracy = float(
        indexed.loc[
            "gated",
            "test_accuracy_mean",
        ]
    )

    gated_normal_f1 = float(
        indexed.loc[
            "gated",
            "test_normal_f1_mean",
        ]
    )

    records = []

    for baseline_variant in [
        "latent_only",
        "residual_only",
        "concat",
    ]:
        if baseline_variant not in indexed.index:
            continue

        records.append(
            {
                "完整模型相对对象":
                    MODEL_DISPLAY_NAMES[
                        baseline_variant
                    ],

                "Accuracy提升":
                    gated_accuracy
                    - float(
                        indexed.loc[
                            baseline_variant,
                            "test_accuracy_mean",
                        ]
                    ),

                "Macro-F1提升":
                    gated_macro_f1
                    - float(
                        indexed.loc[
                            baseline_variant,
                            "test_macro_f1_mean",
                        ]
                    ),

                "Normal-F1提升":
                    gated_normal_f1
                    - float(
                        indexed.loc[
                            baseline_variant,
                            "test_normal_f1_mean",
                        ]
                    ),
            }
        )

    return pd.DataFrame(
        records
    )


# ============================================================
# 23. 绘制消融对比图
# ============================================================

def plot_metric_comparison(
    summary_df: pd.DataFrame,
    metric_name: str,
    y_label: str,
    title: str,
    file_name: str,
) -> None:
    mean_column = (
        f"{metric_name}_mean"
    )

    std_column = (
        f"{metric_name}_std"
    )

    if (
        mean_column
        not in summary_df.columns
    ):
        return

    model_names = summary_df[
        "model_name"
    ].tolist()

    means = summary_df[
        mean_column
    ].to_numpy()

    standard_deviations = summary_df[
        std_column
    ].to_numpy()

    positions = np.arange(
        len(model_names)
    )

    plt.figure(
        figsize=(
            9.0,
            6.0,
        )
    )

    bars = plt.bar(
        positions,
        means,
        yerr=standard_deviations,
        capsize=5,
    )

    plt.xticks(
        positions,
        model_names,
        rotation=15,
    )

    plt.ylabel(
        y_label
    )

    plt.title(
        title
    )

    lower_limit = max(
        0.0,
        float(
            np.min(
                means
                - standard_deviations
            )
            - 0.05
        ),
    )

    upper_limit = min(
        1.02,
        float(
            np.max(
                means
                + standard_deviations
            )
            + 0.04
        ),
    )

    if upper_limit > lower_limit:
        plt.ylim(
            lower_limit,
            upper_limit,
        )

    plt.grid(
        axis="y",
        alpha=0.25,
    )

    for bar, mean_value in zip(
        bars,
        means,
    ):
        plt.text(
            bar.get_x()
            + bar.get_width()
            / 2.0,
            bar.get_height()
            + 0.003,
            f"{mean_value:.4f}",
            ha="center",
            va="bottom",
            fontsize=9,
        )

    plt.tight_layout()

    plt.savefig(
        os.path.join(
            PLOT_DIR,
            file_name,
        ),
        dpi=600,
        bbox_inches="tight",
    )

    plt.close()


def plot_seed_curves(
    all_histories_df: pd.DataFrame,
    metric_column: str,
    y_label: str,
    title: str,
    file_name: str,
) -> None:
    plt.figure(
        figsize=(
            9.0,
            6.0,
        )
    )

    for variant in MODEL_VARIANTS:
        subset = all_histories_df[
            all_histories_df["variant"]
            == variant
        ]

        if subset.empty:
            continue

        grouped = subset.groupby(
            "epoch"
        )[metric_column]

        mean_series = grouped.mean()

        plt.plot(
            mean_series.index,
            mean_series.values,
            linewidth=1.8,
            label=MODEL_DISPLAY_NAMES[
                variant
            ],
        )

    plt.xlabel(
        "Epoch"
    )

    plt.ylabel(
        y_label
    )

    plt.title(
        title
    )

    plt.grid(
        alpha=0.25
    )

    plt.legend()

    plt.tight_layout()

    plt.savefig(
        os.path.join(
            PLOT_DIR,
            file_name,
        ),
        dpi=600,
        bbox_inches="tight",
    )

    plt.close()


# ============================================================
# 24. 控制台打印
# ============================================================

def print_single_test_result(
    run_summary: Dict[str, object],
) -> None:
    print("\n" + "-" * 90)

    print(
        f"{run_summary['model_name']} | "
        f"seed={run_summary['seed']} | "
        f"最佳轮次={run_summary['best_epoch']}"
    )

    print("-" * 90)

    print(
        f"Accuracy         : "
        f"{run_summary['test_accuracy']:.6f}"
    )

    print(
        f"Macro Precision  : "
        f"{run_summary['test_macro_precision']:.6f}"
    )

    print(
        f"Macro Recall     : "
        f"{run_summary['test_macro_recall']:.6f}"
    )

    print(
        f"Macro-F1         : "
        f"{run_summary['test_macro_f1']:.6f}"
    )

    print(
        f"Normal Precision : "
        f"{run_summary['test_normal_precision']:.6f}"
    )

    print(
        f"Normal Recall    : "
        f"{run_summary['test_normal_recall']:.6f}"
    )

    print(
        f"Normal-F1        : "
        f"{run_summary['test_normal_f1']:.6f}"
    )

    if np.isfinite(
        run_summary[
            "test_mean_gate_alpha"
        ]
    ):
        print(
            f"Mean Gate Alpha  : "
            f"{run_summary['test_mean_gate_alpha']:.6f}"
        )


def print_final_summary(
    summary_df: pd.DataFrame,
    paper_df: pd.DataFrame,
) -> None:
    print("\n" + "=" * 110)
    print("双通道特征消融实验最终结果")
    print("=" * 110)

    display_columns = [
        "模型",
        "Accuracy",
        "Macro Precision",
        "Macro Recall",
        "Macro-F1",
        "Normal-F1",
    ]

    print(
        paper_df[
            display_columns
        ].to_string(
            index=False
        )
    )

    if not summary_df.empty:
        best_row = summary_df.loc[
            summary_df[
                "test_macro_f1_mean"
            ].idxmax()
        ]

        print(
            "\n平均Macro-F1最高模型："
            f"{best_row['model_name']}，"
            f"Macro-F1="
            f"{best_row['test_macro_f1_mean']:.6f}"
            f" ± "
            f"{best_row['test_macro_f1_std']:.6f}"
        )


# ============================================================
# 25. 主函数
# ============================================================

def main() -> None:
    create_directories()

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    print("=" * 110)
    print("4.5.1 双通道特征消融实验")
    print("=" * 110)
    print(f"运行设备：{device}")
    print(f"随机种子：{RANDOM_SEEDS}")
    print(f"输出目录：{OUTPUT_DIR}")

    # --------------------------------------------------------
    # 读取数据并生成共享特征
    # --------------------------------------------------------

    data = load_all_data()

    (
        train_features,
        validation_features,
        test_features,
    ) = prepare_feature_data(
        data,
        device,
    )

    # --------------------------------------------------------
    # 使用同一组训练集正常样本拟合残差标准化参数
    # --------------------------------------------------------

    (
        residual_mean,
        residual_std,
    ) = fit_normal_residual_standardizer(
        train_features
    )

    standardize_residual_inplace(
        train_features,
        residual_mean,
        residual_std,
        "训练集",
    )

    standardize_residual_inplace(
        validation_features,
        residual_mean,
        residual_std,
        "验证集",
    )

    standardize_residual_inplace(
        test_features,
        residual_mean,
        residual_std,
        "测试集",
    )

    # --------------------------------------------------------
    # 所有消融模型共同使用相同损失权重
    # --------------------------------------------------------

    main_class_weights = (
        calculate_main_class_weights(
            train_features["label"]
        ).to(
            device
        )
    )

    binary_class_weights = (
        calculate_binary_class_weights(
            train_features["label"]
        ).to(
            device
        )
    )

    # --------------------------------------------------------
    # 依次训练4类模型
    # --------------------------------------------------------

    all_run_summaries = []
    all_history_frames = []

    for variant in MODEL_VARIANTS:
        for seed in RANDOM_SEEDS:
            (
                run_summary,
                history_df,
                experiment_extra,
            ) = train_single_experiment(
                variant=variant,
                seed=seed,
                train_features=train_features,
                validation_features=validation_features,
                test_features=test_features,
                main_class_weights=main_class_weights,
                binary_class_weights=binary_class_weights,
                device=device,
            )

            all_run_summaries.append(
                run_summary
            )

            all_history_frames.append(
                history_df
            )

            save_single_run_results(
                variant=variant,
                seed=seed,
                history_df=history_df,
                test_result=experiment_extra[
                    "test_result"
                ],
            )

            print_single_test_result(
                run_summary
            )

    # --------------------------------------------------------
    # 汇总结果
    # --------------------------------------------------------

    all_runs_df = pd.DataFrame(
        all_run_summaries
    )

    all_histories_df = pd.concat(
        all_history_frames,
        ignore_index=True,
    )

    (
        summary_df,
        paper_df,
    ) = build_summary_tables(
        all_runs_df
    )

    improvement_df = build_improvement_table(
        summary_df
    )

    all_runs_df.to_csv(
        os.path.join(
            RESULT_DIR,
            "ablation_all_runs.csv",
        ),
        index=False,
        encoding="utf-8-sig",
    )

    all_histories_df.to_csv(
        os.path.join(
            RESULT_DIR,
            "ablation_all_training_histories.csv",
        ),
        index=False,
        encoding="utf-8-sig",
    )

    summary_df.to_csv(
        os.path.join(
            RESULT_DIR,
            "ablation_summary_mean_std.csv",
        ),
        index=False,
        encoding="utf-8-sig",
    )

    paper_df.to_csv(
        os.path.join(
            RESULT_DIR,
            "ablation_table_for_paper.csv",
        ),
        index=False,
        encoding="utf-8-sig",
    )

    improvement_df.to_csv(
        os.path.join(
            RESULT_DIR,
            "gated_model_improvement.csv",
        ),
        index=False,
        encoding="utf-8-sig",
    )

    experiment_config = {
        "model_variants":
            MODEL_VARIANTS,

        "model_display_names":
            MODEL_DISPLAY_NAMES,

        "random_seeds":
            RANDOM_SEEDS,

        "training_config": {
            "max_epochs":
                MAX_EPOCHS,

            "early_stopping_patience":
                EARLY_STOPPING_PATIENCE,

            "batch_size":
                TRAIN_BATCH_SIZE,

            "learning_rate":
                LEARNING_RATE,

            "weight_decay":
                WEIGHT_DECAY,

            "label_smoothing":
                LABEL_SMOOTHING,

            "normal_class_weight_multiplier":
                NORMAL_CLASS_WEIGHT_MULTIPLIER,

            "auxiliary_loss_weight":
                AUXILIARY_LOSS_WEIGHT,

            "binary_weight_power":
                BINARY_WEIGHT_POWER,
        },

        "model_config": {
            "input_dim":
                INPUT_DIM,

            "latent_dim":
                LATENT_DIM,

            "fusion_dim":
                FUSION_DIM,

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

    with open(
        os.path.join(
            RESULT_DIR,
            "ablation_experiment_config.json",
        ),
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            to_python_value(
                experiment_config
            ),
            file,
            ensure_ascii=False,
            indent=4,
        )

    # --------------------------------------------------------
    # 绘制论文图
    # --------------------------------------------------------

    plot_metric_comparison(
        summary_df=summary_df,
        metric_name="test_accuracy",
        y_label="Accuracy",
        title="Accuracy Comparison of Ablation Models",
        file_name="01_ablation_accuracy.png",
    )

    plot_metric_comparison(
        summary_df=summary_df,
        metric_name="test_macro_f1",
        y_label="Macro-F1",
        title="Macro-F1 Comparison of Ablation Models",
        file_name="02_ablation_macro_f1.png",
    )

    plot_metric_comparison(
        summary_df=summary_df,
        metric_name="test_normal_f1",
        y_label="Normal F1",
        title="Normal-State F1 Comparison of Ablation Models",
        file_name="03_ablation_normal_f1.png",
    )

    plot_seed_curves(
        all_histories_df=all_histories_df,
        metric_column="validation_macro_f1",
        y_label="Validation Macro-F1",
        title="Validation Macro-F1 of Ablation Models",
        file_name="04_ablation_validation_macro_f1_curve.png",
    )

    # --------------------------------------------------------
    # 输出最终表格
    # --------------------------------------------------------

    print_final_summary(
        summary_df,
        paper_df,
    )

    print("\n" + "=" * 110)
    print("全部消融实验运行完成")
    print("=" * 110)
    print(f"逐次实验结果：{RESULT_DIR}")
    print(f"最优模型文件：{MODEL_DIR}")
    print(f"论文图像：{PLOT_DIR}")
    print(
        "论文主表："
        f"{os.path.join(RESULT_DIR, 'ablation_table_for_paper.csv')}"
    )


if __name__ == "__main__":
    main()
