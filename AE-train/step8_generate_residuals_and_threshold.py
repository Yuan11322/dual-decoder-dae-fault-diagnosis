import os
import json
import random
import inspect
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    balanced_accuracy_score,
    confusion_matrix,
    roc_auc_score,
    average_precision_score,
    roc_curve,
    precision_recall_curve,
)


# ============================================================
# 1. 路径配置
# ============================================================

STANDARDIZED_DATA_PATH = (
    r"C:\Users\袁泽宇\Desktop\denoising_ae_stage3"
    r"\standardized_multisnr_data.npz"
)

PAIR_INDEX_PATH = (
    r"C:\Users\袁泽宇\Desktop\denoising_ae_stage4"
    r"\denoising_pair_indices.npz"
)

DENOISING_AE_PATH = (
    r"C:\Users\袁泽宇\Desktop\denoising_ae_stage5_training"
    r"\best_denoising_autoencoder.pth"
)

NORMAL_MANIFOLD_MODEL_PATH = (
    r"C:\Users\袁泽宇\Desktop\normal_manifold_stage7"
    r"\best_normal_manifold_model.pth"
)

OUTPUT_DIR = (
    r"C:\Users\袁泽宇\Desktop\normal_residual_stage8"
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
DROPOUT = 0.10

BATCH_SIZE = 128
NUM_WORKERS = 0

INPUT_SNRS = [0, 15, 30, 60]

NORMAL_LABEL = 0
RANDOM_SEED = 42

# 主异常分数
PRIMARY_SCORE_NAME = "residual_mae"

# 主阈值：验证集正常样本残差MAE的99%分位数
PRIMARY_THRESHOLD_PERCENTILE = 99.0

# 同时计算以下候选阈值，用于论文对比
THRESHOLD_PERCENTILES = [
    95.0,
    97.5,
    99.0,
]

# 是否生成双通道特征t-SNE
RUN_TSNE = True
TSNE_PERPLEXITY = 30
TSNE_ITERATIONS = 1000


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

LABEL_4_NAMES = [
    "Normal",
    "DP",
    "fcomp",
    "fcomb",
]


# ============================================================
# 3. 绘图设置
# ============================================================

plt.rcParams["font.sans-serif"] = [
    "SimHei",
    "Microsoft YaHei",
    "Arial Unicode MS",
]

plt.rcParams["axes.unicode_minus"] = False

warnings.filterwarnings(
    "ignore",
    category=UserWarning,
    module="matplotlib"
)


# ============================================================
# 4. 固定随机种子
# ============================================================

def set_random_seed(seed):

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

    if torch.backends.cudnn.is_available():
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


# ============================================================
# 5. 读取数据
# ============================================================

def load_all_data():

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
        allow_pickle=True
    )

    pair_data = np.load(
        PAIR_INDEX_PATH,
        allow_pickle=True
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

        "train_indices": standardized[
            "train_indices"
        ].astype(np.int64),

        "val_indices": standardized[
            "val_indices"
        ].astype(np.int64),

        "test_indices": standardized[
            "test_indices"
        ].astype(np.int64),

        "label_14": standardized[
            "label_14"
        ].astype(np.int64),

        "label_4": standardized[
            "label_4"
        ].astype(np.int64),

        "base_sample_id": standardized[
            "base_sample_id"
        ].astype(np.int64),

        "feature_names": standardized[
            "feature_names"
        ].astype(str),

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

    return data


# ============================================================
# 6. 数据检查
# ============================================================

def validate_data(data):

    for key in [
        "X_60",
        "X_30",
        "X_15",
        "X_0",
    ]:
        array = data[key]

        if array.shape != (3500, INPUT_DIM):
            raise ValueError(
                f"{key}形状错误：{array.shape}"
            )

        if np.isnan(array).any():
            raise ValueError(
                f"{key}中存在NaN。"
            )

        if np.isinf(array).any():
            raise ValueError(
                f"{key}中存在无穷大。"
            )

        print(f"{key}：{array.shape}")

    expected_pair_counts = {
        "train": 11200,
        "validation": 1400,
        "test": 1400,
    }

    actual_pair_counts = {
        "train": len(
            data["train_pair_base_indices"]
        ),
        "validation": len(
            data["val_pair_base_indices"]
        ),
        "test": len(
            data["test_pair_base_indices"]
        ),
    }

    for split_name, expected_count in (
        expected_pair_counts.items()
    ):
        actual_count = actual_pair_counts[
            split_name
        ]

        if actual_count != expected_count:
            raise ValueError(
                f"{split_name}数据对数量错误："
                f"{actual_count}，预期{expected_count}"
            )

    if len(data["feature_names"]) != INPUT_DIM:
        raise ValueError(
            "特征名称数量不是60。"
        )

    print("\n数据检查通过：")
    print(
        f"训练集数据对："
        f"{actual_pair_counts['train']}"
    )
    print(
        f"验证集数据对："
        f"{actual_pair_counts['validation']}"
    )
    print(
        f"测试集数据对："
        f"{actual_pair_counts['test']}"
    )


# ============================================================
# 7. 模型结构
# ============================================================

class DenoisingEncoder(nn.Module):

    def __init__(
        self,
        input_dim=60,
        latent_dim=32,
        dropout=0.1
    ):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(
                input_dim,
                128
            ),
            nn.LayerNorm(
                128
            ),
            nn.GELU(),
            nn.Dropout(
                dropout
            ),
            nn.Linear(
                128,
                64
            ),
            nn.LayerNorm(
                64
            ),
            nn.GELU(),
            nn.Linear(
                64,
                latent_dim
            )
        )

    def forward(self, x):
        return self.network(x)


class Decoder(nn.Module):

    def __init__(
        self,
        latent_dim=32,
        output_dim=60,
        dropout=0.1
    ):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(
                latent_dim,
                64
            ),
            nn.GELU(),
            nn.Linear(
                64,
                128
            ),
            nn.GELU(),
            nn.Dropout(
                dropout
            ),
            nn.Linear(
                128,
                output_dim
            )
        )

    def forward(self, z):
        return self.network(z)


# ============================================================
# 8. 加载模型
# ============================================================

def load_models(device):

    encoder = DenoisingEncoder(
        input_dim=INPUT_DIM,
        latent_dim=LATENT_DIM,
        dropout=DROPOUT
    ).to(device)

    clean_decoder = Decoder(
        latent_dim=LATENT_DIM,
        output_dim=INPUT_DIM,
        dropout=DROPOUT
    ).to(device)

    normal_decoder = Decoder(
        latent_dim=LATENT_DIM,
        output_dim=INPUT_DIM,
        dropout=DROPOUT
    ).to(device)

    try:
        denoising_checkpoint = torch.load(
            DENOISING_AE_PATH,
            map_location=device,
            weights_only=False
        )
    except TypeError:
        denoising_checkpoint = torch.load(
            DENOISING_AE_PATH,
            map_location=device
        )

    try:
        normal_checkpoint = torch.load(
            NORMAL_MANIFOLD_MODEL_PATH,
            map_location=device,
            weights_only=False
        )
    except TypeError:
        normal_checkpoint = torch.load(
            NORMAL_MANIFOLD_MODEL_PATH,
            map_location=device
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

    print("\n模型加载完成：")
    print(
        "共享编码器最佳轮次："
        f"{denoising_checkpoint.get('epoch', 'unknown')}"
    )
    print(
        "正常流形解码器最佳轮次："
        f"{normal_checkpoint.get('best_epoch', 'unknown')}"
    )
    print("三个模型均已冻结并切换到评估模式。")

    return (
        encoder,
        clean_decoder,
        normal_decoder,
        denoising_checkpoint,
        normal_checkpoint
    )


# ============================================================
# 9. 数据集
# ============================================================

class ResidualPairDataset(Dataset):

    def __init__(
        self,
        data,
        pair_base_indices,
        pair_input_snrs
    ):
        super().__init__()

        self.data = data

        self.pair_base_indices = np.asarray(
            pair_base_indices,
            dtype=np.int64
        )

        self.pair_input_snrs = np.asarray(
            pair_input_snrs,
            dtype=np.int64
        )

        self.feature_by_snr = {
            0: data["X_0"],
            15: data["X_15"],
            30: data["X_30"],
            60: data["X_60"],
        }

    def __len__(self):
        return len(
            self.pair_base_indices
        )

    def __getitem__(self, index):

        base_index = int(
            self.pair_base_indices[index]
        )

        input_snr = int(
            self.pair_input_snrs[index]
        )

        x_input = torch.from_numpy(
            self.feature_by_snr[
                input_snr
            ][base_index].copy()
        ).float()

        x_target_60 = torch.from_numpy(
            self.data["X_60"][
                base_index
            ].copy()
        ).float()

        return {
            "x_input": x_input,

            # 仅用于离线评价，不参与在线残差定义
            "x_target_60": x_target_60,

            "input_snr": torch.tensor(
                input_snr,
                dtype=torch.long
            ),

            "base_sample_id": torch.tensor(
                self.data["base_sample_id"][
                    base_index
                ],
                dtype=torch.long
            ),

            "label_14": torch.tensor(
                self.data["label_14"][
                    base_index
                ],
                dtype=torch.long
            ),

            "label_4": torch.tensor(
                self.data["label_4"][
                    base_index
                ],
                dtype=torch.long
            ),
        }


def create_loader(
    data,
    split_name
):

    if split_name == "train":
        base_indices = data[
            "train_pair_base_indices"
        ]

        input_snrs = data[
            "train_pair_input_snrs"
        ]

    elif split_name == "validation":
        base_indices = data[
            "val_pair_base_indices"
        ]

        input_snrs = data[
            "val_pair_input_snrs"
        ]

    elif split_name == "test":
        base_indices = data[
            "test_pair_base_indices"
        ]

        input_snrs = data[
            "test_pair_input_snrs"
        ]

    else:
        raise ValueError(
            f"未知数据集：{split_name}"
        )

    dataset = ResidualPairDataset(
        data=data,
        pair_base_indices=base_indices,
        pair_input_snrs=input_snrs
    )

    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=torch.cuda.is_available(),
        drop_last=False
    )

    return dataset, loader


# ============================================================
# 10. 生成潜在特征和残差
# ============================================================

def infer_split(
    encoder,
    clean_decoder,
    normal_decoder,
    loader,
    device
):

    lists = {
        "latent": [],
        "latent_reference_60": [],
        "clean_reconstruction": [],
        "normal_reconstruction": [],
        "x_target_60": [],
        "input_snr": [],
        "base_sample_id": [],
        "label_14": [],
        "label_4": [],
    }

    encoder.eval()
    clean_decoder.eval()
    normal_decoder.eval()

    with torch.no_grad():

        for batch in loader:

            x_input = batch[
                "x_input"
            ].to(
                device,
                non_blocking=True
            )

            x_target_60 = batch[
                "x_target_60"
            ].to(
                device,
                non_blocking=True
            )

            latent = encoder(
                x_input
            )

            latent_reference_60 = encoder(
                x_target_60
            )

            clean_reconstruction = clean_decoder(
                latent
            )

            normal_reconstruction = normal_decoder(
                latent
            )

            lists[
                "latent"
            ].append(
                latent.cpu().numpy()
            )

            lists[
                "latent_reference_60"
            ].append(
                latent_reference_60.cpu().numpy()
            )

            lists[
                "clean_reconstruction"
            ].append(
                clean_reconstruction.cpu().numpy()
            )

            lists[
                "normal_reconstruction"
            ].append(
                normal_reconstruction.cpu().numpy()
            )

            lists[
                "x_target_60"
            ].append(
                x_target_60.cpu().numpy()
            )

            for key in [
                "input_snr",
                "base_sample_id",
                "label_14",
                "label_4",
            ]:
                lists[key].append(
                    batch[key].numpy()
                )

    results = {
        key: np.concatenate(
            value,
            axis=0
        )
        for key, value in lists.items()
    }

    # 在线可用残差：
    # 通用去噪状态 - 正常流形投影
    residual_signed = (
        results["clean_reconstruction"]
        - results["normal_reconstruction"]
    )

    residual_absolute = np.abs(
        residual_signed
    )

    results["residual_signed"] = (
        residual_signed.astype(np.float32)
    )

    results["residual_absolute"] = (
        residual_absolute.astype(np.float32)
    )

    results["residual_mae"] = np.mean(
        residual_absolute,
        axis=1
    ).astype(np.float32)

    results["residual_rmse"] = np.sqrt(
        np.mean(
            residual_signed ** 2,
            axis=1
        )
    ).astype(np.float32)

    results["residual_l2"] = np.linalg.norm(
        residual_signed,
        axis=1
    ).astype(np.float32)

    results["residual_max"] = np.max(
        residual_absolute,
        axis=1
    ).astype(np.float32)

    results["latent_distance_to_60"] = (
        np.linalg.norm(
            results["latent"]
            - results["latent_reference_60"],
            axis=1
        ).astype(np.float32)
    )

    # 仅用于离线参考
    results[
        "clean_target_mae"
    ] = np.mean(
        np.abs(
            results["clean_reconstruction"]
            - results["x_target_60"]
        ),
        axis=1
    ).astype(np.float32)

    results[
        "normal_target_mae"
    ] = np.mean(
        np.abs(
            results["normal_reconstruction"]
            - results["x_target_60"]
        ),
        axis=1
    ).astype(np.float32)

    return results


# ============================================================
# 11. 阈值确定
# ============================================================

def calculate_thresholds(
    validation_results
):

    normal_mask = (
        validation_results[
            "label_14"
        ] == NORMAL_LABEL
    )

    normal_scores = validation_results[
        PRIMARY_SCORE_NAME
    ][normal_mask]

    if len(normal_scores) != 100:
        print(
            "提示：验证集正常数据对数量不是100，"
            f"实际为{len(normal_scores)}。"
        )

    threshold_records = []

    for percentile in (
        THRESHOLD_PERCENTILES
    ):
        threshold = float(
            np.percentile(
                normal_scores,
                percentile
            )
        )

        threshold_records.append({
            "threshold_method": (
                f"normal_validation_"
                f"percentile_{percentile:g}"
            ),
            "threshold_value": threshold,
            "normal_sample_count": int(
                len(normal_scores)
            ),
        })

    median = float(
        np.median(
            normal_scores
        )
    )

    mad = float(
        np.median(
            np.abs(
                normal_scores - median
            )
        )
    )

    robust_sigma = (
        1.4826 * mad
    )

    robust_threshold = (
        median + 3.0 * robust_sigma
    )

    threshold_records.append({
        "threshold_method": (
            "normal_validation_median_plus_3MAD"
        ),
        "threshold_value": float(
            robust_threshold
        ),
        "normal_sample_count": int(
            len(normal_scores)
        ),
    })

    primary_threshold = float(
        np.percentile(
            normal_scores,
            PRIMARY_THRESHOLD_PERCENTILE
        )
    )

    # 每种SNR的阈值，仅用于辅助实验
    per_snr_thresholds = {}

    for snr in INPUT_SNRS:

        snr_mask = (
            normal_mask
            &
            (
                validation_results[
                    "input_snr"
                ] == snr
            )
        )

        snr_scores = validation_results[
            PRIMARY_SCORE_NAME
        ][snr_mask]

        per_snr_thresholds[snr] = float(
            np.percentile(
                snr_scores,
                PRIMARY_THRESHOLD_PERCENTILE
            )
        )

    threshold_df = pd.DataFrame(
        threshold_records
    )

    return {
        "primary_threshold": (
            primary_threshold
        ),
        "threshold_table": threshold_df,
        "per_snr_thresholds": (
            per_snr_thresholds
        ),
        "normal_validation_scores": (
            normal_scores
        ),
        "normal_validation_median": median,
        "normal_validation_mad": mad,
    }


# ============================================================
# 12. 二分类指标
# ============================================================

def calculate_binary_metrics(
    y_true,
    scores,
    threshold
):

    y_true = np.asarray(
        y_true,
        dtype=np.int64
    )

    scores = np.asarray(
        scores,
        dtype=np.float64
    )

    y_pred = (
        scores > threshold
    ).astype(np.int64)

    matrix = confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1]
    )

    tn, fp, fn, tp = (
        matrix.ravel()
    )

    specificity = (
        tn / (tn + fp)
        if (tn + fp) > 0
        else np.nan
    )

    false_positive_rate = (
        fp / (tn + fp)
        if (tn + fp) > 0
        else np.nan
    )

    false_negative_rate = (
        fn / (fn + tp)
        if (fn + tp) > 0
        else np.nan
    )

    try:
        roc_auc = roc_auc_score(
            y_true,
            scores
        )
    except ValueError:
        roc_auc = np.nan

    try:
        average_precision = (
            average_precision_score(
                y_true,
                scores
            )
        )
    except ValueError:
        average_precision = np.nan

    return {
        "sample_count": int(
            len(y_true)
        ),

        "normal_count": int(
            np.sum(y_true == 0)
        ),

        "fault_count": int(
            np.sum(y_true == 1)
        ),

        "threshold": float(
            threshold
        ),

        "accuracy": float(
            accuracy_score(
                y_true,
                y_pred
            )
        ),

        "balanced_accuracy": float(
            balanced_accuracy_score(
                y_true,
                y_pred
            )
        ),

        "precision": float(
            precision_score(
                y_true,
                y_pred,
                zero_division=0
            )
        ),

        "recall": float(
            recall_score(
                y_true,
                y_pred,
                zero_division=0
            )
        ),

        "f1": float(
            f1_score(
                y_true,
                y_pred,
                zero_division=0
            )
        ),

        "specificity": float(
            specificity
        ),

        "false_positive_rate": float(
            false_positive_rate
        ),

        "false_negative_rate": float(
            false_negative_rate
        ),

        "roc_auc": float(
            roc_auc
        ),

        "average_precision": float(
            average_precision
        ),

        "TN": int(tn),
        "FP": int(fp),
        "FN": int(fn),
        "TP": int(tp),
    }


def evaluate_detection(
    results,
    threshold,
    split_name
):

    scores = results[
        PRIMARY_SCORE_NAME
    ]

    y_true = (
        results[
            "label_14"
        ] != NORMAL_LABEL
    ).astype(np.int64)

    overall_metrics = (
        calculate_binary_metrics(
            y_true=y_true,
            scores=scores,
            threshold=threshold
        )
    )

    overall_metrics[
        "split"
    ] = split_name

    overall_df = pd.DataFrame([
        overall_metrics
    ])

    snr_records = []

    for snr in INPUT_SNRS:

        mask = (
            results[
                "input_snr"
            ] == snr
        )

        metrics = calculate_binary_metrics(
            y_true=y_true[mask],
            scores=scores[mask],
            threshold=threshold
        )

        metrics["split"] = split_name
        metrics["input_snr"] = snr

        snr_records.append(
            metrics
        )

    snr_df = pd.DataFrame(
        snr_records
    )

    predicted_fault = (
        scores > threshold
    ).astype(np.int64)

    class_records = []

    for label in range(14):

        mask = (
            results[
                "label_14"
            ] == label
        )

        current_scores = scores[
            mask
        ]

        positive_rate = float(
            np.mean(
                predicted_fault[
                    mask
                ] == 1
            )
        )

        class_records.append({
            "split": split_name,
            "label_14": label,
            "label_name": (
                LABEL_14_NAMES[label]
            ),
            "sample_count": int(
                np.sum(mask)
            ),
            "score_mean": float(
                np.mean(current_scores)
            ),
            "score_std": float(
                np.std(current_scores)
            ),
            "score_median": float(
                np.median(current_scores)
            ),
            "score_min": float(
                np.min(current_scores)
            ),
            "score_max": float(
                np.max(current_scores)
            ),
            "predicted_fault_rate": (
                positive_rate
            ),
            "detection_rate": (
                positive_rate
                if label != NORMAL_LABEL
                else np.nan
            ),
            "false_positive_rate": (
                positive_rate
                if label == NORMAL_LABEL
                else np.nan
            ),
        })

    class_df = pd.DataFrame(
        class_records
    )

    class_snr_records = []

    for label in range(14):

        for snr in INPUT_SNRS:

            mask = (
                (
                    results[
                        "label_14"
                    ] == label
                )
                &
                (
                    results[
                        "input_snr"
                    ] == snr
                )
            )

            current_scores = scores[
                mask
            ]

            positive_rate = float(
                np.mean(
                    predicted_fault[
                        mask
                    ] == 1
                )
            )

            class_snr_records.append({
                "split": split_name,
                "label_14": label,
                "label_name": (
                    LABEL_14_NAMES[label]
                ),
                "input_snr": snr,
                "sample_count": int(
                    np.sum(mask)
                ),
                "score_mean": float(
                    np.mean(current_scores)
                ),
                "score_std": float(
                    np.std(current_scores)
                ),
                "predicted_fault_rate": (
                    positive_rate
                ),
            })

    class_snr_df = pd.DataFrame(
        class_snr_records
    )

    return {
        "overall": overall_df,
        "by_snr": snr_df,
        "by_class": class_df,
        "by_class_snr": class_snr_df,
        "y_true": y_true,
        "y_pred": predicted_fault,
        "scores": scores,
    }


# ============================================================
# 13. 按SNR阈值的辅助评价
# ============================================================

def evaluate_per_snr_thresholds(
    results,
    per_snr_thresholds,
    split_name
):

    y_true = (
        results["label_14"]
        != NORMAL_LABEL
    ).astype(np.int64)

    scores = results[
        PRIMARY_SCORE_NAME
    ]

    thresholds_used = np.array([
        per_snr_thresholds[
            int(snr)
        ]
        for snr in results[
            "input_snr"
        ]
    ])

    y_pred = (
        scores > thresholds_used
    ).astype(np.int64)

    matrix = confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1]
    )

    tn, fp, fn, tp = matrix.ravel()

    return pd.DataFrame([{
        "split": split_name,
        "threshold_mode": (
            "SNR-specific auxiliary"
        ),
        "accuracy": float(
            accuracy_score(
                y_true,
                y_pred
            )
        ),
        "balanced_accuracy": float(
            balanced_accuracy_score(
                y_true,
                y_pred
            )
        ),
        "precision": float(
            precision_score(
                y_true,
                y_pred,
                zero_division=0
            )
        ),
        "recall": float(
            recall_score(
                y_true,
                y_pred,
                zero_division=0
            )
        ),
        "f1": float(
            f1_score(
                y_true,
                y_pred,
                zero_division=0
            )
        ),
        "TN": int(tn),
        "FP": int(fp),
        "FN": int(fn),
        "TP": int(tp),
    }])


# ============================================================
# 14. 残差特征统计
# ============================================================

def calculate_feature_statistics(
    test_results,
    feature_names
):

    records = []

    for label in range(14):

        for snr in INPUT_SNRS:

            mask = (
                (
                    test_results[
                        "label_14"
                    ] == label
                )
                &
                (
                    test_results[
                        "input_snr"
                    ] == snr
                )
            )

            mean_absolute_residual = np.mean(
                test_results[
                    "residual_absolute"
                ][mask],
                axis=0
            )

            mean_signed_residual = np.mean(
                test_results[
                    "residual_signed"
                ][mask],
                axis=0
            )

            for feature_index, feature_name in (
                enumerate(feature_names)
            ):
                records.append({
                    "label_14": label,
                    "label_name": (
                        LABEL_14_NAMES[label]
                    ),
                    "input_snr": snr,
                    "feature_index": (
                        feature_index
                    ),
                    "feature_name": (
                        feature_name
                    ),
                    "mean_absolute_residual": float(
                        mean_absolute_residual[
                            feature_index
                        ]
                    ),
                    "mean_signed_residual": float(
                        mean_signed_residual[
                            feature_index
                        ]
                    ),
                })

    feature_df = pd.DataFrame(
        records
    )

    normal_mask = (
        test_results[
            "label_14"
        ] == NORMAL_LABEL
    )

    fault_mask = ~normal_mask

    normal_feature_mean = np.mean(
        test_results[
            "residual_absolute"
        ][normal_mask],
        axis=0
    )

    fault_feature_mean = np.mean(
        test_results[
            "residual_absolute"
        ][fault_mask],
        axis=0
    )

    difference = (
        fault_feature_mean
        - normal_feature_mean
    )

    ratio = (
        fault_feature_mean
        / (
            normal_feature_mean
            + 1e-12
        )
    )

    discriminative_df = pd.DataFrame({
        "feature_index": np.arange(
            INPUT_DIM
        ),
        "feature_name": feature_names,
        "normal_mean_abs_residual": (
            normal_feature_mean
        ),
        "fault_mean_abs_residual": (
            fault_feature_mean
        ),
        "fault_minus_normal": (
            difference
        ),
        "fault_normal_ratio": ratio,
    })

    discriminative_df = (
        discriminative_df.sort_values(
            "fault_minus_normal",
            ascending=False
        )
    )

    return (
        feature_df,
        discriminative_df
    )


# ============================================================
# 15. 样本明细表
# ============================================================

def create_sample_dataframe(
    results,
    threshold,
    split_name
):

    predicted_fault = (
        results[
            PRIMARY_SCORE_NAME
        ] > threshold
    ).astype(np.int64)

    records = []

    for index in range(
        len(results["input_snr"])
    ):

        label_14 = int(
            results[
                "label_14"
            ][index]
        )

        label_4 = int(
            results[
                "label_4"
            ][index]
        )

        true_fault = int(
            label_14 != NORMAL_LABEL
        )

        records.append({
            "split": split_name,

            "Base_Sample_ID": int(
                results[
                    "base_sample_id"
                ][index]
            ),

            "input_snr": int(
                results[
                    "input_snr"
                ][index]
            ),

            "label_14": label_14,

            "label_14_name": (
                LABEL_14_NAMES[
                    label_14
                ]
            ),

            "label_4": label_4,

            "label_4_name": (
                LABEL_4_NAMES[
                    label_4
                ]
            ),

            "true_fault": true_fault,

            "predicted_fault": int(
                predicted_fault[
                    index
                ]
            ),

            "correct_detection": bool(
                true_fault
                == predicted_fault[
                    index
                ]
            ),

            "residual_MAE": float(
                results[
                    "residual_mae"
                ][index]
            ),

            "residual_RMSE": float(
                results[
                    "residual_rmse"
                ][index]
            ),

            "residual_L2": float(
                results[
                    "residual_l2"
                ][index]
            ),

            "residual_MAX": float(
                results[
                    "residual_max"
                ][index]
            ),

            "threshold": float(
                threshold
            ),

            "latent_distance_to_60": float(
                results[
                    "latent_distance_to_60"
                ][index]
            ),

            "clean_target_MAE_offline": float(
                results[
                    "clean_target_mae"
                ][index]
            ),

            "normal_target_MAE_offline": float(
                results[
                    "normal_target_mae"
                ][index]
            ),
        })

    return pd.DataFrame(
        records
    )


# ============================================================
# 16. 图像保存工具
# ============================================================

def save_figure(
    figure,
    file_name
):

    path = os.path.join(
        PLOT_DIR,
        file_name
    )

    figure.tight_layout()

    figure.savefig(
        path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(figure)

    return path


# ============================================================
# 17. 验证集正常分数与阈值
# ============================================================

def plot_validation_threshold(
    normal_scores,
    threshold
):

    figure, axis = plt.subplots(
        figsize=(8, 5)
    )

    axis.hist(
        normal_scores,
        bins=20,
        alpha=0.75
    )

    axis.axvline(
        threshold,
        linestyle="--",
        linewidth=2,
        label=(
            f"99%阈值={threshold:.6f}"
        )
    )

    axis.set_xlabel(
        "正常流形残差MAE"
    )

    axis.set_ylabel(
        "正常验证样本数量"
    )

    axis.set_title(
        "验证集正常样本残差分布与异常阈值"
    )

    axis.grid(
        alpha=0.3
    )

    axis.legend()

    return save_figure(
        figure,
        "01_validation_normal_threshold.png"
    )


# ============================================================
# 18. 正常与故障分数直方图
# ============================================================

def plot_test_score_histogram(
    results,
    threshold
):

    normal_scores = results[
        PRIMARY_SCORE_NAME
    ][
        results[
            "label_14"
        ] == NORMAL_LABEL
    ]

    fault_scores = results[
        PRIMARY_SCORE_NAME
    ][
        results[
            "label_14"
        ] != NORMAL_LABEL
    ]

    figure, axis = plt.subplots(
        figsize=(9, 5)
    )

    axis.hist(
        normal_scores,
        bins=30,
        alpha=0.65,
        label="正常样本"
    )

    axis.hist(
        fault_scores,
        bins=40,
        alpha=0.65,
        label="故障样本"
    )

    axis.axvline(
        threshold,
        linestyle="--",
        linewidth=2,
        label=f"异常阈值={threshold:.6f}"
    )

    axis.set_xlabel(
        "正常流形残差MAE"
    )

    axis.set_ylabel(
        "测试数据对数量"
    )

    axis.set_title(
        "测试集正常与故障残差分布"
    )

    axis.grid(
        alpha=0.3
    )

    axis.legend()

    return save_figure(
        figure,
        "02_test_score_histogram.png"
    )


# ============================================================
# 19. ROC与PR曲线
# ============================================================

def plot_roc_curve(
    detection_result
):

    y_true = detection_result[
        "y_true"
    ]

    scores = detection_result[
        "scores"
    ]

    fpr, tpr, _ = roc_curve(
        y_true,
        scores
    )

    auc_value = roc_auc_score(
        y_true,
        scores
    )

    figure, axis = plt.subplots(
        figsize=(7, 6)
    )

    axis.plot(
        fpr,
        tpr,
        label=f"AUC={auc_value:.6f}"
    )

    axis.plot(
        [0, 1],
        [0, 1],
        linestyle="--"
    )

    axis.set_xlabel(
        "假阳性率"
    )

    axis.set_ylabel(
        "真阳性率"
    )

    axis.set_title(
        "测试集正常—故障检测ROC曲线"
    )

    axis.grid(
        alpha=0.3
    )

    axis.legend()

    return save_figure(
        figure,
        "03_test_roc_curve.png"
    )


def plot_pr_curve(
    detection_result
):

    y_true = detection_result[
        "y_true"
    ]

    scores = detection_result[
        "scores"
    ]

    precision_values, recall_values, _ = (
        precision_recall_curve(
            y_true,
            scores
        )
    )

    ap_value = average_precision_score(
        y_true,
        scores
    )

    figure, axis = plt.subplots(
        figsize=(7, 6)
    )

    axis.plot(
        recall_values,
        precision_values,
        label=f"AP={ap_value:.6f}"
    )

    axis.set_xlabel(
        "召回率"
    )

    axis.set_ylabel(
        "精确率"
    )

    axis.set_title(
        "测试集正常—故障检测PR曲线"
    )

    axis.grid(
        alpha=0.3
    )

    axis.legend()

    return save_figure(
        figure,
        "04_test_pr_curve.png"
    )


# ============================================================
# 20. 混淆矩阵
# ============================================================

def plot_confusion_matrix(
    detection_result
):

    matrix = confusion_matrix(
        detection_result[
            "y_true"
        ],
        detection_result[
            "y_pred"
        ],
        labels=[0, 1]
    )

    figure, axis = plt.subplots(
        figsize=(6, 5)
    )

    image = axis.imshow(
        matrix
    )

    axis.set_xticks(
        [0, 1]
    )

    axis.set_yticks(
        [0, 1]
    )

    axis.set_xticklabels([
        "预测正常",
        "预测故障"
    ])

    axis.set_yticklabels([
        "真实正常",
        "真实故障"
    ])

    axis.set_xlabel(
        "预测结果"
    )

    axis.set_ylabel(
        "真实结果"
    )

    axis.set_title(
        "测试集异常检测混淆矩阵"
    )

    for row in range(2):
        for column in range(2):
            axis.text(
                column,
                row,
                str(
                    matrix[
                        row,
                        column
                    ]
                ),
                ha="center",
                va="center",
                fontsize=13
            )

    figure.colorbar(
        image,
        ax=axis
    )

    return save_figure(
        figure,
        "05_test_confusion_matrix.png"
    )


# ============================================================
# 21. 不同SNR正常与故障箱线图
# ============================================================

def plot_score_boxplot_by_snr(
    results
):

    values = []
    positions = []
    labels = []

    position = 1

    for snr in INPUT_SNRS:

        for status_name, is_fault in [
            ("正常", False),
            ("故障", True),
        ]:
            mask = (
                (
                    results[
                        "input_snr"
                    ] == snr
                )
                &
                (
                    (
                        results[
                            "label_14"
                        ] != NORMAL_LABEL
                    )
                    == is_fault
                )
            )

            values.append(
                results[
                    PRIMARY_SCORE_NAME
                ][mask]
            )

            positions.append(
                position
            )

            labels.append(
                f"{snr}dB\n{status_name}"
            )

            position += 1

        position += 0.5

    figure, axis = plt.subplots(
        figsize=(12, 6)
    )

    axis.boxplot(
        values,
        positions=positions,
        tick_labels=labels,
        showfliers=False
    )

    axis.set_xlabel(
        "输入SNR与状态"
    )

    axis.set_ylabel(
        "正常流形残差MAE"
    )

    axis.set_title(
        "不同SNR下正常与故障残差分布"
    )

    axis.grid(
        axis="y",
        alpha=0.3
    )

    return save_figure(
        figure,
        "06_score_boxplot_by_snr_status.png"
    )


# ============================================================
# 22. 14类残差箱线图
# ============================================================

def plot_score_boxplot_by_class(
    results
):

    values = []

    for label in range(14):
        values.append(
            results[
                PRIMARY_SCORE_NAME
            ][
                results[
                    "label_14"
                ] == label
            ]
        )

    figure, axis = plt.subplots(
        figsize=(14, 6)
    )

    axis.boxplot(
        values,
        tick_labels=(
            LABEL_14_NAMES
        ),
        showfliers=False
    )

    axis.set_xlabel(
        "工况类别"
    )

    axis.set_ylabel(
        "正常流形残差MAE"
    )

    axis.set_title(
        "测试集14类工况残差分布"
    )

    axis.tick_params(
        axis="x",
        rotation=45
    )

    axis.grid(
        axis="y",
        alpha=0.3
    )

    return save_figure(
        figure,
        "07_score_boxplot_by_class.png"
    )


# ============================================================
# 23. 各类别检测率
# ============================================================

def plot_class_detection_rate(
    class_df
):

    current = class_df[
        class_df[
            "label_14"
        ] != NORMAL_LABEL
    ].copy()

    figure, axis = plt.subplots(
        figsize=(12, 6)
    )

    bars = axis.bar(
        current[
            "label_name"
        ],
        current[
            "detection_rate"
        ] * 100.0
    )

    axis.set_ylim(
        0,
        105
    )

    axis.set_xlabel(
        "故障类别"
    )

    axis.set_ylabel(
        "检测率（%）"
    )

    axis.set_title(
        "测试集各故障类别异常检测率"
    )

    axis.tick_params(
        axis="x",
        rotation=45
    )

    axis.grid(
        axis="y",
        alpha=0.3
    )

    for bar, value in zip(
        bars,
        current[
            "detection_rate"
        ] * 100.0
    ):
        axis.text(
            bar.get_x()
            + bar.get_width() / 2,
            bar.get_height(),
            f"{value:.1f}%",
            ha="center",
            va="bottom",
            fontsize=8
        )

    return save_figure(
        figure,
        "08_detection_rate_by_class.png"
    )


# ============================================================
# 24. 类别—SNR热力图
# ============================================================

def create_class_snr_matrix(
    class_snr_df,
    value_column
):

    matrix = np.zeros(
        (
            14,
            len(INPUT_SNRS)
        ),
        dtype=np.float64
    )

    for label in range(14):

        for snr_index, snr in enumerate(
            INPUT_SNRS
        ):
            current = class_snr_df[
                (
                    class_snr_df[
                        "label_14"
                    ] == label
                )
                &
                (
                    class_snr_df[
                        "input_snr"
                    ] == snr
                )
            ]

            matrix[
                label,
                snr_index
            ] = float(
                current.iloc[0][
                    value_column
                ]
            )

    return matrix


def plot_class_snr_heatmap(
    class_snr_df,
    value_column,
    title,
    colorbar_label,
    file_name,
    percentage=False
):

    matrix = create_class_snr_matrix(
        class_snr_df,
        value_column
    )

    if percentage:
        matrix = matrix * 100.0

    figure, axis = plt.subplots(
        figsize=(8, 9)
    )

    image = axis.imshow(
        matrix,
        aspect="auto"
    )

    axis.set_xticks(
        np.arange(
            len(INPUT_SNRS)
        )
    )

    axis.set_xticklabels([
        f"{snr} dB"
        for snr in INPUT_SNRS
    ])

    axis.set_yticks(
        np.arange(14)
    )

    axis.set_yticklabels(
        LABEL_14_NAMES
    )

    axis.set_xlabel(
        "输入信噪比"
    )

    axis.set_ylabel(
        "工况类别"
    )

    axis.set_title(
        title
    )

    colorbar = figure.colorbar(
        image,
        ax=axis
    )

    colorbar.set_label(
        colorbar_label
    )

    return save_figure(
        figure,
        file_name
    )


# ============================================================
# 25. 残差特征热力图
# ============================================================

def plot_feature_residual_heatmap(
    feature_df
):

    # 对4种SNR取平均
    grouped = (
        feature_df
        .groupby(
            [
                "label_14",
                "feature_index"
            ]
        )[
            "mean_absolute_residual"
        ]
        .mean()
        .reset_index()
    )

    matrix = np.zeros(
        (
            14,
            INPUT_DIM
        ),
        dtype=np.float64
    )

    for label in range(14):

        current = grouped[
            grouped[
                "label_14"
            ] == label
        ].sort_values(
            "feature_index"
        )

        matrix[label] = current[
            "mean_absolute_residual"
        ].to_numpy()

    figure, axis = plt.subplots(
        figsize=(15, 8)
    )

    image = axis.imshow(
        matrix,
        aspect="auto"
    )

    axis.set_xticks(
        np.arange(
            0,
            INPUT_DIM,
            5
        )
    )

    axis.set_xticklabels(
        np.arange(
            0,
            INPUT_DIM,
            5
        )
    )

    axis.set_yticks(
        np.arange(14)
    )

    axis.set_yticklabels(
        LABEL_14_NAMES
    )

    axis.set_xlabel(
        "残差特征编号"
    )

    axis.set_ylabel(
        "工况类别"
    )

    axis.set_title(
        "测试集14类工况平均绝对残差特征热力图"
    )

    colorbar = figure.colorbar(
        image,
        ax=axis
    )

    colorbar.set_label(
        "平均绝对残差"
    )

    return save_figure(
        figure,
        "11_feature_residual_heatmap.png"
    )


# ============================================================
# 26. 高判别力残差特征
# ============================================================

def plot_top_discriminative_features(
    discriminative_df,
    top_n=15
):

    current = (
        discriminative_df
        .head(top_n)
        .sort_values(
            "fault_minus_normal",
            ascending=True
        )
    )

    figure, axis = plt.subplots(
        figsize=(10, 6)
    )

    bars = axis.barh(
        current[
            "feature_name"
        ],
        current[
            "fault_minus_normal"
        ]
    )

    axis.set_xlabel(
        "故障与正常平均绝对残差差值"
    )

    axis.set_ylabel(
        "特征名称"
    )

    axis.set_title(
        f"判别能力最高的{top_n}个残差特征"
    )

    axis.grid(
        axis="x",
        alpha=0.3
    )

    for bar, value in zip(
        bars,
        current[
            "fault_minus_normal"
        ]
    ):
        axis.text(
            bar.get_width(),
            bar.get_y()
            + bar.get_height() / 2,
            f"{value:.4f}",
            va="center",
            ha="left",
            fontsize=8
        )

    return save_figure(
        figure,
        "12_top_discriminative_residual_features.png"
    )


# ============================================================
# 27. 残差分数CDF
# ============================================================

def plot_score_cdf(
    results
):

    figure, axis = plt.subplots(
        figsize=(8, 6)
    )

    for status_name, mask in [
        (
            "正常样本",
            results[
                "label_14"
            ] == NORMAL_LABEL
        ),
        (
            "故障样本",
            results[
                "label_14"
            ] != NORMAL_LABEL
        ),
    ]:
        values = np.sort(
            results[
                PRIMARY_SCORE_NAME
            ][mask]
        )

        cumulative = np.arange(
            1,
            len(values) + 1
        ) / len(values)

        axis.plot(
            values,
            cumulative,
            label=status_name
        )

    axis.set_xlabel(
        "正常流形残差MAE"
    )

    axis.set_ylabel(
        "累计比例"
    )

    axis.set_title(
        "正常与故障样本残差分数累积分布"
    )

    axis.grid(
        alpha=0.3
    )

    axis.legend()

    return save_figure(
        figure,
        "13_score_cdf_normal_fault.png"
    )


# ============================================================
# 28. 潜在距离与残差分数
# ============================================================

def plot_latent_residual_scatter(
    results
):

    figure, axis = plt.subplots(
        figsize=(8, 6)
    )

    for snr in INPUT_SNRS:

        mask = (
            results[
                "input_snr"
            ] == snr
        )

        axis.scatter(
            results[
                "latent_distance_to_60"
            ][mask],
            results[
                PRIMARY_SCORE_NAME
            ][mask],
            s=18,
            alpha=0.6,
            label=f"{snr} dB"
        )

    axis.set_xlabel(
        "与60 dB参考的潜在距离"
    )

    axis.set_ylabel(
        "正常流形残差MAE"
    )

    axis.set_title(
        "跨噪声潜在距离与正常流形残差关系"
    )

    axis.grid(
        alpha=0.3
    )

    axis.legend()

    return save_figure(
        figure,
        "14_latent_distance_vs_residual_score.png"
    )


# ============================================================
# 29. 分SNR ROC与PR
# ============================================================

def plot_per_snr_roc(
    results
):

    y_true_all = (
        results[
            "label_14"
        ] != NORMAL_LABEL
    ).astype(np.int64)

    figure, axis = plt.subplots(
        figsize=(8, 6)
    )

    for snr in INPUT_SNRS:

        mask = (
            results[
                "input_snr"
            ] == snr
        )

        y_true = y_true_all[
            mask
        ]

        scores = results[
            PRIMARY_SCORE_NAME
        ][mask]

        fpr, tpr, _ = roc_curve(
            y_true,
            scores
        )

        auc_value = roc_auc_score(
            y_true,
            scores
        )

        axis.plot(
            fpr,
            tpr,
            label=(
                f"{snr} dB "
                f"(AUC={auc_value:.4f})"
            )
        )

    axis.plot(
        [0, 1],
        [0, 1],
        linestyle="--"
    )

    axis.set_xlabel(
        "假阳性率"
    )

    axis.set_ylabel(
        "真阳性率"
    )

    axis.set_title(
        "不同SNR下的正常—故障ROC曲线"
    )

    axis.grid(
        alpha=0.3
    )

    axis.legend()

    return save_figure(
        figure,
        "15_per_snr_roc_curves.png"
    )


def plot_per_snr_pr(
    results
):

    y_true_all = (
        results[
            "label_14"
        ] != NORMAL_LABEL
    ).astype(np.int64)

    figure, axis = plt.subplots(
        figsize=(8, 6)
    )

    for snr in INPUT_SNRS:

        mask = (
            results[
                "input_snr"
            ] == snr
        )

        y_true = y_true_all[
            mask
        ]

        scores = results[
            PRIMARY_SCORE_NAME
        ][mask]

        precision_values, recall_values, _ = (
            precision_recall_curve(
                y_true,
                scores
            )
        )

        ap_value = average_precision_score(
            y_true,
            scores
        )

        axis.plot(
            recall_values,
            precision_values,
            label=(
                f"{snr} dB "
                f"(AP={ap_value:.4f})"
            )
        )

    axis.set_xlabel(
        "召回率"
    )

    axis.set_ylabel(
        "精确率"
    )

    axis.set_title(
        "不同SNR下的正常—故障PR曲线"
    )

    axis.grid(
        alpha=0.3
    )

    axis.legend()

    return save_figure(
        figure,
        "16_per_snr_pr_curves.png"
    )


# ============================================================
# 30. 代表性残差图
# ============================================================

def plot_representative_residuals(
    results
):

    paths = []

    broad_labels = [
        (0, "Normal"),
        (1, "DP"),
        (2, "fcomp"),
        (3, "fcomb"),
    ]

    feature_index = np.arange(
        INPUT_DIM
    )

    for label_4, label_name in (
        broad_labels
    ):

        candidate_indices = np.where(
            results[
                "label_4"
            ] == label_4
        )[0]

        current_scores = results[
            PRIMARY_SCORE_NAME
        ][candidate_indices]

        median_score = np.median(
            current_scores
        )

        local_index = int(
            np.argmin(
                np.abs(
                    current_scores
                    - median_score
                )
            )
        )

        selected = int(
            candidate_indices[
                local_index
            ]
        )

        figure, axes = plt.subplots(
            2,
            1,
            figsize=(12, 8),
            sharex=True
        )

        axes[0].plot(
            feature_index,
            results[
                "clean_reconstruction"
            ][selected],
            label="通用去噪重构"
        )

        axes[0].plot(
            feature_index,
            results[
                "normal_reconstruction"
            ][selected],
            label="正常流形重构"
        )

        axes[0].set_ylabel(
            "标准化特征值"
        )

        axes[0].set_title(
            f"{label_name}代表性样本双解码重构对比 "
            f"(SNR={int(results['input_snr'][selected])} dB, "
            f"Base ID={int(results['base_sample_id'][selected])})"
        )

        axes[0].grid(
            alpha=0.3
        )

        axes[0].legend()

        axes[1].plot(
            feature_index,
            results[
                "residual_signed"
            ][selected],
            label="有符号正常流形残差"
        )

        axes[1].axhline(
            0.0,
            linewidth=1
        )

        axes[1].set_xlabel(
            "特征编号"
        )

        axes[1].set_ylabel(
            "残差"
        )

        axes[1].grid(
            alpha=0.3
        )

        axes[1].legend()

        path = save_figure(
            figure,
            f"17_representative_residual_{label_name}.png"
        )

        paths.append(path)

    return paths


# ============================================================
# 31. 各SNR正常误报率
# ============================================================

def plot_normal_false_positive_rate(
    class_snr_df
):

    normal_df = class_snr_df[
        class_snr_df[
            "label_14"
        ] == NORMAL_LABEL
    ].sort_values(
        "input_snr"
    )

    values = (
        normal_df[
            "predicted_fault_rate"
        ].to_numpy()
        * 100.0
    )

    figure, axis = plt.subplots(
        figsize=(7, 5)
    )

    bars = axis.bar(
        [
            f"{snr} dB"
            for snr in normal_df[
                "input_snr"
            ]
        ],
        values
    )

    axis.set_xlabel(
        "输入信噪比"
    )

    axis.set_ylabel(
        "正常样本误报率（%）"
    )

    axis.set_title(
        "不同SNR正常样本误报率"
    )

    axis.set_ylim(
        0,
        max(
            5.0,
            float(
                np.max(values)
                + 2.0
            )
        )
    )

    axis.grid(
        axis="y",
        alpha=0.3
    )

    for bar, value in zip(
        bars,
        values
    ):
        axis.text(
            bar.get_x()
            + bar.get_width() / 2,
            bar.get_height(),
            f"{value:.1f}%",
            ha="center",
            va="bottom"
        )

    return save_figure(
        figure,
        "21_normal_false_positive_rate_by_snr.png"
    )


# ============================================================
# 32. 双通道特征t-SNE
# ============================================================

def calculate_tsne(
    feature_matrix
):

    try:
        from sklearn.manifold import TSNE
    except ImportError:
        print(
            "未安装scikit-learn，跳过t-SNE。"
        )
        return None

    feature_matrix = np.asarray(
        feature_matrix,
        dtype=np.float64
    )

    # 仅用于可视化的列标准化
    mean = np.mean(
        feature_matrix,
        axis=0
    )

    std = np.std(
        feature_matrix,
        axis=0
    )

    std[
        std < 1e-12
    ] = 1.0

    feature_matrix = (
        feature_matrix - mean
    ) / std

    parameters = inspect.signature(
        TSNE
    ).parameters

    kwargs = {
        "n_components": 2,
        "perplexity": min(
            TSNE_PERPLEXITY,
            max(
                5,
                (
                    len(feature_matrix)
                    - 1
                ) // 3
            )
        ),
        "learning_rate": "auto",
        "init": "pca",
        "random_state": RANDOM_SEED,
    }

    if "max_iter" in parameters:
        kwargs[
            "max_iter"
        ] = TSNE_ITERATIONS
    else:
        kwargs[
            "n_iter"
        ] = TSNE_ITERATIONS

    tsne = TSNE(
        **kwargs
    )

    return tsne.fit_transform(
        feature_matrix
    )


def plot_tsne_by_class(
    embedding,
    labels
):

    figure, axis = plt.subplots(
        figsize=(9, 7)
    )

    for label in range(14):

        mask = (
            labels == label
        )

        axis.scatter(
            embedding[
                mask,
                0
            ],
            embedding[
                mask,
                1
            ],
            s=16,
            alpha=0.65,
            label=LABEL_14_NAMES[
                label
            ]
        )

    axis.set_xlabel(
        "t-SNE维度1"
    )

    axis.set_ylabel(
        "t-SNE维度2"
    )

    axis.set_title(
        "潜在特征与残差融合特征t-SNE（按14类）"
    )

    axis.grid(
        alpha=0.2
    )

    axis.legend(
        bbox_to_anchor=(
            1.02,
            1.0
        ),
        loc="upper left",
        fontsize=8
    )

    return save_figure(
        figure,
        "22_dual_channel_tsne_by_class.png"
    )


def plot_tsne_by_snr(
    embedding,
    snrs
):

    figure, axis = plt.subplots(
        figsize=(8, 7)
    )

    for snr in INPUT_SNRS:

        mask = (
            snrs == snr
        )

        axis.scatter(
            embedding[
                mask,
                0
            ],
            embedding[
                mask,
                1
            ],
            s=16,
            alpha=0.65,
            label=f"{snr} dB"
        )

    axis.set_xlabel(
        "t-SNE维度1"
    )

    axis.set_ylabel(
        "t-SNE维度2"
    )

    axis.set_title(
        "潜在特征与残差融合特征t-SNE（按SNR）"
    )

    axis.grid(
        alpha=0.2
    )

    axis.legend()

    return save_figure(
        figure,
        "23_dual_channel_tsne_by_snr.png"
    )


def create_dual_channel_tsne(
    test_results
):

    if not RUN_TSNE:
        return [], None

    dual_channel_features = np.concatenate(
        [
            test_results[
                "latent"
            ],
            test_results[
                "residual_absolute"
            ],
        ],
        axis=1
    )

    print(
        "\n正在计算92维双通道特征t-SNE……"
    )

    embedding = calculate_tsne(
        dual_channel_features
    )

    if embedding is None:
        return [], None

    paths = [
        plot_tsne_by_class(
            embedding,
            test_results[
                "label_14"
            ]
        ),
        plot_tsne_by_snr(
            embedding,
            test_results[
                "input_snr"
            ]
        ),
    ]

    tsne_path = os.path.join(
        OUTPUT_DIR,
        "dual_channel_tsne_results.npz"
    )

    np.savez_compressed(
        tsne_path,
        embedding=embedding,
        label_14=test_results[
            "label_14"
        ],
        label_4=test_results[
            "label_4"
        ],
        input_snr=test_results[
            "input_snr"
        ],
        base_sample_id=test_results[
            "base_sample_id"
        ],
    )

    return paths, tsne_path


# ============================================================
# 33. 保存双通道数据
# ============================================================

def save_dual_channel_features(
    train_results,
    val_results,
    test_results
):

    path = os.path.join(
        OUTPUT_DIR,
        "dual_channel_residual_features.npz"
    )

    save_dict = {}

    for split_name, results in [
        ("train", train_results),
        ("val", val_results),
        ("test", test_results),
    ]:

        save_dict[
            f"{split_name}_latent"
        ] = results[
            "latent"
        ].astype(np.float32)

        save_dict[
            f"{split_name}_residual_signed"
        ] = results[
            "residual_signed"
        ].astype(np.float32)

        save_dict[
            f"{split_name}_residual_absolute"
        ] = results[
            "residual_absolute"
        ].astype(np.float32)

        save_dict[
            f"{split_name}_residual_mae"
        ] = results[
            "residual_mae"
        ].astype(np.float32)

        save_dict[
            f"{split_name}_residual_rmse"
        ] = results[
            "residual_rmse"
        ].astype(np.float32)

        save_dict[
            f"{split_name}_input_snr"
        ] = results[
            "input_snr"
        ].astype(np.int64)

        save_dict[
            f"{split_name}_base_sample_id"
        ] = results[
            "base_sample_id"
        ].astype(np.int64)

        save_dict[
            f"{split_name}_label_14"
        ] = results[
            "label_14"
        ].astype(np.int64)

        save_dict[
            f"{split_name}_label_4"
        ] = results[
            "label_4"
        ].astype(np.int64)

    np.savez_compressed(
        path,
        **save_dict
    )

    return path


# ============================================================
# 34. 保存Excel、阈值和配置
# ============================================================

def save_results(
    threshold_result,
    validation_detection,
    test_detection,
    per_snr_validation_df,
    per_snr_test_df,
    feature_df,
    discriminative_df,
    validation_sample_df,
    test_sample_df,
    primary_threshold,
    per_snr_thresholds
):

    metrics_path = os.path.join(
        OUTPUT_DIR,
        "residual_detection_metrics.xlsx"
    )

    with pd.ExcelWriter(
        metrics_path,
        engine="openpyxl"
    ) as writer:

        threshold_result[
            "threshold_table"
        ].to_excel(
            writer,
            sheet_name="阈值候选",
            index=False
        )

        validation_detection[
            "overall"
        ].to_excel(
            writer,
            sheet_name="验证集总体检测",
            index=False
        )

        test_detection[
            "overall"
        ].to_excel(
            writer,
            sheet_name="测试集总体检测",
            index=False
        )

        validation_detection[
            "by_snr"
        ].to_excel(
            writer,
            sheet_name="验证集分SNR检测",
            index=False
        )

        test_detection[
            "by_snr"
        ].to_excel(
            writer,
            sheet_name="测试集分SNR检测",
            index=False
        )

        test_detection[
            "by_class"
        ].to_excel(
            writer,
            sheet_name="测试集分类别检测",
            index=False
        )

        test_detection[
            "by_class_snr"
        ].to_excel(
            writer,
            sheet_name="测试集类别SNR检测",
            index=False
        )

        per_snr_validation_df.to_excel(
            writer,
            sheet_name="SNR阈值验证结果",
            index=False
        )

        per_snr_test_df.to_excel(
            writer,
            sheet_name="SNR阈值测试结果",
            index=False
        )

        feature_df.to_excel(
            writer,
            sheet_name="类别SNR残差特征",
            index=False
        )

        discriminative_df.to_excel(
            writer,
            sheet_name="残差特征判别排序",
            index=False
        )

        validation_sample_df.to_excel(
            writer,
            sheet_name="验证集样本明细",
            index=False
        )

        test_sample_df.to_excel(
            writer,
            sheet_name="测试集样本明细",
            index=False
        )

    threshold_path = os.path.join(
        OUTPUT_DIR,
        "residual_thresholds.npz"
    )

    np.savez_compressed(
        threshold_path,

        primary_score_name=np.array(
            [PRIMARY_SCORE_NAME],
            dtype=str
        ),

        primary_threshold=np.array(
            [primary_threshold],
            dtype=np.float64
        ),

        primary_percentile=np.array(
            [
                PRIMARY_THRESHOLD_PERCENTILE
            ],
            dtype=np.float64
        ),

        per_snr_snrs=np.array(
            INPUT_SNRS,
            dtype=np.int64
        ),

        per_snr_thresholds=np.array(
            [
                per_snr_thresholds[
                    snr
                ]
                for snr in INPUT_SNRS
            ],
            dtype=np.float64
        ),

        normal_validation_median=np.array(
            [
                threshold_result[
                    "normal_validation_median"
                ]
            ],
            dtype=np.float64
        ),

        normal_validation_mad=np.array(
            [
                threshold_result[
                    "normal_validation_mad"
                ]
            ],
            dtype=np.float64
        ),
    )

    return metrics_path, threshold_path


def save_summary_and_config(
    primary_threshold,
    validation_detection,
    test_detection,
    dual_channel_path,
    metrics_path,
    threshold_path,
    tsne_path,
    plot_paths,
    device
):

    summary_path = os.path.join(
        OUTPUT_DIR,
        "residual_analysis_summary.txt"
    )

    test_row = (
        test_detection[
            "overall"
        ].iloc[0]
    )

    with open(
        summary_path,
        "w",
        encoding="utf-8"
    ) as file:

        file.write(
            "正常流形残差与异常检测分析\n"
        )

        file.write(
            "=" * 80 + "\n"
        )

        file.write(
            "在线残差定义：\n"
        )

        file.write(
            "r = D_clean(E(x)) - "
            "D_normal(E(x))\n\n"
        )

        file.write(
            "阈值拟合数据："
            "验证集正常样本\n"
        )

        file.write(
            "主异常分数："
            f"{PRIMARY_SCORE_NAME}\n"
        )

        file.write(
            "主阈值："
            f"{primary_threshold:.10f}\n\n"
        )

        file.write(
            "测试集总体结果：\n"
        )

        for column in [
            "accuracy",
            "balanced_accuracy",
            "precision",
            "recall",
            "f1",
            "specificity",
            "false_positive_rate",
            "roc_auc",
            "average_precision",
            "TN",
            "FP",
            "FN",
            "TP",
        ]:
            file.write(
                f"{column}: "
                f"{test_row[column]}\n"
            )

    config_path = os.path.join(
        OUTPUT_DIR,
        "stage8_config.json"
    )

    config = {
        "standardized_data_path": (
            STANDARDIZED_DATA_PATH
        ),

        "pair_index_path": (
            PAIR_INDEX_PATH
        ),

        "denoising_autoencoder_path": (
            DENOISING_AE_PATH
        ),

        "normal_manifold_model_path": (
            NORMAL_MANIFOLD_MODEL_PATH
        ),

        "output_directory": OUTPUT_DIR,

        "device": str(device),

        "residual_definition": (
            "clean_decoder(encoder(x)) "
            "- normal_decoder(encoder(x))"
        ),

        "online_target_required": False,

        "primary_score": (
            PRIMARY_SCORE_NAME
        ),

        "threshold_fit_split": (
            "validation"
        ),

        "threshold_fit_class": (
            "Normal only"
        ),

        "primary_threshold_percentile": (
            PRIMARY_THRESHOLD_PERCENTILE
        ),

        "primary_threshold": float(
            primary_threshold
        ),

        "train_pair_count": 11200,

        "validation_pair_count": 1400,

        "test_pair_count": 1400,

        "latent_dimension": LATENT_DIM,

        "residual_dimension": INPUT_DIM,

        "dual_channel_dimension": (
            LATENT_DIM + INPUT_DIM
        ),

        "test_set_used_for_threshold": (
            False
        ),

        "dual_channel_feature_path": (
            dual_channel_path
        ),

        "metrics_path": metrics_path,

        "threshold_path": threshold_path,

        "tsne_path": tsne_path,

        "plot_count": len(
            plot_paths
        ),

        "random_seed": RANDOM_SEED,
    }

    with open(
        config_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            config,
            file,
            ensure_ascii=False,
            indent=4
        )

    return summary_path, config_path


# ============================================================
# 35. 主函数
# ============================================================

def main():

    print("=" * 80)
    print("第八步：生成正常流形残差并进行异常阈值分析")
    print("=" * 80)

    set_random_seed(
        RANDOM_SEED
    )

    os.makedirs(
        OUTPUT_DIR,
        exist_ok=True
    )

    os.makedirs(
        PLOT_DIR,
        exist_ok=True
    )

    # --------------------------------------------------------
    # 1. 读取与检查数据
    # --------------------------------------------------------

    print("\n[1/10] 读取标准化数据和数据对索引")

    data = load_all_data()

    print("\n[2/10] 检查数据")

    validate_data(
        data
    )

    # --------------------------------------------------------
    # 2. 加载模型
    # --------------------------------------------------------

    print("\n[3/10] 加载冻结编码器和双解码器")

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    print(
        f"推理设备：{device}"
    )

    (
        encoder,
        clean_decoder,
        normal_decoder,
        denoising_checkpoint,
        normal_checkpoint
    ) = load_models(
        device
    )

    # --------------------------------------------------------
    # 3. 创建DataLoader
    # --------------------------------------------------------

    print("\n[4/10] 创建训练、验证和测试DataLoader")

    train_dataset, train_loader = (
        create_loader(
            data,
            "train"
        )
    )

    val_dataset, val_loader = (
        create_loader(
            data,
            "validation"
        )
    )

    test_dataset, test_loader = (
        create_loader(
            data,
            "test"
        )
    )

    print(
        f"训练集：{len(train_dataset)}"
    )
    print(
        f"验证集：{len(val_dataset)}"
    )
    print(
        f"测试集：{len(test_dataset)}"
    )

    # --------------------------------------------------------
    # 4. 生成全数据残差
    # --------------------------------------------------------

    print("\n[5/10] 生成训练集潜在特征和残差")

    train_results = infer_split(
        encoder=encoder,
        clean_decoder=clean_decoder,
        normal_decoder=normal_decoder,
        loader=train_loader,
        device=device
    )

    print("\n[6/10] 生成验证集潜在特征和残差")

    val_results = infer_split(
        encoder=encoder,
        clean_decoder=clean_decoder,
        normal_decoder=normal_decoder,
        loader=val_loader,
        device=device
    )

    print("\n[7/10] 生成测试集潜在特征和残差")

    test_results = infer_split(
        encoder=encoder,
        clean_decoder=clean_decoder,
        normal_decoder=normal_decoder,
        loader=test_loader,
        device=device
    )

    # --------------------------------------------------------
    # 5. 确定阈值
    # --------------------------------------------------------

    print("\n[8/10] 使用验证集正常样本确定阈值")

    threshold_result = (
        calculate_thresholds(
            val_results
        )
    )

    primary_threshold = (
        threshold_result[
            "primary_threshold"
        ]
    )

    per_snr_thresholds = (
        threshold_result[
            "per_snr_thresholds"
        ]
    )

    print(
        "主异常分数："
        f"{PRIMARY_SCORE_NAME}"
    )

    print(
        "验证集正常样本99%分位阈值："
        f"{primary_threshold:.10f}"
    )

    print("\n各SNR辅助阈值：")

    for snr in INPUT_SNRS:
        print(
            f"{snr:2d} dB："
            f"{per_snr_thresholds[snr]:.10f}"
        )

    # --------------------------------------------------------
    # 6. 异常检测评价
    # --------------------------------------------------------

    print("\n[9/10] 评价验证集和独立测试集")

    validation_detection = (
        evaluate_detection(
            results=val_results,
            threshold=primary_threshold,
            split_name="validation"
        )
    )

    test_detection = (
        evaluate_detection(
            results=test_results,
            threshold=primary_threshold,
            split_name="test"
        )
    )

    per_snr_validation_df = (
        evaluate_per_snr_thresholds(
            results=val_results,
            per_snr_thresholds=(
                per_snr_thresholds
            ),
            split_name="validation"
        )
    )

    per_snr_test_df = (
        evaluate_per_snr_thresholds(
            results=test_results,
            per_snr_thresholds=(
                per_snr_thresholds
            ),
            split_name="test"
        )
    )

    print("\n测试集总体异常检测结果：")

    display_columns = [
        "accuracy",
        "balanced_accuracy",
        "precision",
        "recall",
        "f1",
        "specificity",
        "false_positive_rate",
        "roc_auc",
        "average_precision",
        "TN",
        "FP",
        "FN",
        "TP",
    ]

    print(
        test_detection[
            "overall"
        ][
            display_columns
        ].to_string(
            index=False
        )
    )

    # --------------------------------------------------------
    # 7. 统计和保存
    # --------------------------------------------------------

    (
        feature_df,
        discriminative_df
    ) = calculate_feature_statistics(
        test_results=test_results,
        feature_names=data[
            "feature_names"
        ]
    )

    validation_sample_df = (
        create_sample_dataframe(
            results=val_results,
            threshold=primary_threshold,
            split_name="validation"
        )
    )

    test_sample_df = (
        create_sample_dataframe(
            results=test_results,
            threshold=primary_threshold,
            split_name="test"
        )
    )

    dual_channel_path = (
        save_dual_channel_features(
            train_results=train_results,
            val_results=val_results,
            test_results=test_results
        )
    )

    (
        metrics_path,
        threshold_path
    ) = save_results(
        threshold_result=(
            threshold_result
        ),
        validation_detection=(
            validation_detection
        ),
        test_detection=(
            test_detection
        ),
        per_snr_validation_df=(
            per_snr_validation_df
        ),
        per_snr_test_df=(
            per_snr_test_df
        ),
        feature_df=feature_df,
        discriminative_df=(
            discriminative_df
        ),
        validation_sample_df=(
            validation_sample_df
        ),
        test_sample_df=(
            test_sample_df
        ),
        primary_threshold=(
            primary_threshold
        ),
        per_snr_thresholds=(
            per_snr_thresholds
        )
    )

    # --------------------------------------------------------
    # 8. 绘图
    # --------------------------------------------------------

    print("\n[10/10] 生成残差分析图像")

    plot_paths = []

    plot_paths.append(
        plot_validation_threshold(
            normal_scores=(
                threshold_result[
                    "normal_validation_scores"
                ]
            ),
            threshold=primary_threshold
        )
    )

    plot_paths.append(
        plot_test_score_histogram(
            results=test_results,
            threshold=primary_threshold
        )
    )

    plot_paths.append(
        plot_roc_curve(
            test_detection
        )
    )

    plot_paths.append(
        plot_pr_curve(
            test_detection
        )
    )

    plot_paths.append(
        plot_confusion_matrix(
            test_detection
        )
    )

    plot_paths.append(
        plot_score_boxplot_by_snr(
            test_results
        )
    )

    plot_paths.append(
        plot_score_boxplot_by_class(
            test_results
        )
    )

    plot_paths.append(
        plot_class_detection_rate(
            test_detection[
                "by_class"
            ]
        )
    )

    plot_paths.append(
        plot_class_snr_heatmap(
            class_snr_df=test_detection[
                "by_class_snr"
            ],
            value_column="score_mean",
            title=(
                "测试集不同类别与SNR的"
                "平均残差分数"
            ),
            colorbar_label=(
                "平均残差MAE"
            ),
            file_name=(
                "09_mean_score_class_snr_heatmap.png"
            )
        )
    )

    plot_paths.append(
        plot_class_snr_heatmap(
            class_snr_df=test_detection[
                "by_class_snr"
            ],
            value_column=(
                "predicted_fault_rate"
            ),
            title=(
                "测试集不同类别与SNR的"
                "异常判定率"
            ),
            colorbar_label=(
                "异常判定率（%）"
            ),
            file_name=(
                "10_detection_rate_class_snr_heatmap.png"
            ),
            percentage=True
        )
    )

    plot_paths.append(
        plot_feature_residual_heatmap(
            feature_df
        )
    )

    plot_paths.append(
        plot_top_discriminative_features(
            discriminative_df,
            top_n=15
        )
    )

    plot_paths.append(
        plot_score_cdf(
            test_results
        )
    )

    plot_paths.append(
        plot_latent_residual_scatter(
            test_results
        )
    )

    plot_paths.append(
        plot_per_snr_roc(
            test_results
        )
    )

    plot_paths.append(
        plot_per_snr_pr(
            test_results
        )
    )

    plot_paths.extend(
        plot_representative_residuals(
            test_results
        )
    )

    plot_paths.append(
        plot_normal_false_positive_rate(
            test_detection[
                "by_class_snr"
            ]
        )
    )

    tsne_paths, tsne_path = (
        create_dual_channel_tsne(
            test_results
        )
    )

    plot_paths.extend(
        tsne_paths
    )

    summary_path, config_path = (
        save_summary_and_config(
            primary_threshold=(
                primary_threshold
            ),
            validation_detection=(
                validation_detection
            ),
            test_detection=(
                test_detection
            ),
            dual_channel_path=(
                dual_channel_path
            ),
            metrics_path=metrics_path,
            threshold_path=(
                threshold_path
            ),
            tsne_path=tsne_path,
            plot_paths=plot_paths,
            device=device
        )
    )

    print("\n" + "=" * 80)
    print("第八步执行完成")
    print("=" * 80)

    print(
        f"推理设备：{device}"
    )

    print(
        f"主异常阈值："
        f"{primary_threshold:.10f}"
    )

    print("\n核心输出文件：")
    print(
        f"1. {dual_channel_path}"
    )
    print(
        f"2. {threshold_path}"
    )
    print(
        f"3. {metrics_path}"
    )
    print(
        f"4. {summary_path}"
    )
    print(
        f"5. {config_path}"
    )

    if tsne_path is not None:
        print(
            f"6. {tsne_path}"
        )

    print(
        f"\n共生成图像："
        f"{len(plot_paths)}张"
    )

    for index, path in enumerate(
        plot_paths,
        start=1
    ):
        print(
            f"{index}. {path}"
        )

    print(
        "\n下一步将使用："
    )

    print(
        "32维潜在特征通道 + "
        "60维正常流形残差通道"
    )

    print(
        "训练双通道14分类故障诊断模型。"
    )


if __name__ == "__main__":
    main()