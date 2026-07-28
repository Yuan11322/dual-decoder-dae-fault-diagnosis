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


# ============================================================
# 1. 路径配置
# ============================================================

STANDARDIZED_DATA_PATH = (
    r"C:\Users\袁泽宇\Desktop\denoising_ae_stage3"
    r"\standardized_multisnr_data.npz"
)

SCALER_PATH = (
    r"C:\Users\袁泽宇\Desktop\denoising_ae_stage3"
    r"\denoising_scaler.npz"
)

PAIR_INDEX_PATH = (
    r"C:\Users\袁泽宇\Desktop\denoising_ae_stage4"
    r"\denoising_pair_indices.npz"
)

BEST_MODEL_PATH = (
    r"C:\Users\袁泽宇\Desktop\denoising_ae_stage5_training"
    r"\best_denoising_autoencoder.pth"
)

OUTPUT_DIR = (
    r"C:\Users\袁泽宇\Desktop\denoising_ae_stage6_test"
)

PLOT_DIR = os.path.join(
    OUTPUT_DIR,
    "plots"
)


# ============================================================
# 2. 模型和测试参数
# ============================================================

INPUT_DIM = 60
LATENT_DIM = 32
DROPOUT = 0.10

BATCH_SIZE = 128
NUM_WORKERS = 0

INPUT_SNRS = [0, 15, 30, 60]
RANDOM_SEED = 42

# 是否生成t-SNE图
RUN_TSNE = True

# 测试集总共只有1400组，可以全部参与t-SNE
MAX_TSNE_SAMPLES = 1400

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
# 4. 随机种子
# ============================================================

def set_random_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)


# ============================================================
# 5. 读取数据
# ============================================================

def load_all_data():

    required_paths = [
        STANDARDIZED_DATA_PATH,
        SCALER_PATH,
        PAIR_INDEX_PATH,
        BEST_MODEL_PATH,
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

    scaler = np.load(
        SCALER_PATH,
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

        "test_pair_base_indices": pair_data[
            "test_pair_base_indices"
        ].astype(np.int64),

        "test_pair_input_snrs": pair_data[
            "test_pair_input_snrs"
        ].astype(np.int64),

        "scaler_mean": scaler[
            "mean"
        ].astype(np.float64),

        "scaler_std": scaler[
            "std"
        ].astype(np.float64),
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

    if len(data["test_indices"]) != 350:
        raise ValueError(
            "测试集基础样本数量不是350。"
        )

    if len(
        data["test_pair_base_indices"]
    ) != 1400:
        raise ValueError(
            "测试集数据对数量不是1400。"
        )

    if len(
        data["test_pair_input_snrs"]
    ) != 1400:
        raise ValueError(
            "测试集输入SNR数量不是1400。"
        )

    if len(data["feature_names"]) != INPUT_DIM:
        raise ValueError(
            "特征名称数量不是60。"
        )

    if len(data["scaler_mean"]) != INPUT_DIM:
        raise ValueError(
            "标准化均值数量不是60。"
        )

    if len(data["scaler_std"]) != INPUT_DIM:
        raise ValueError(
            "标准化标准差数量不是60。"
        )

    print("\n测试数据检查通过：")
    print(
        f"测试集基础样本："
        f"{len(data['test_indices'])}"
    )
    print(
        f"测试集数据对："
        f"{len(data['test_pair_base_indices'])}"
    )

    unique_snrs, counts = np.unique(
        data["test_pair_input_snrs"],
        return_counts=True
    )

    print("\n测试集输入SNR分布：")

    for snr, count in zip(
        unique_snrs,
        counts
    ):
        print(
            f"{int(snr):2d} dB："
            f"{int(count)}"
        )


# ============================================================
# 7. 测试数据集
# ============================================================

class TestDenoisingDataset(Dataset):

    def __init__(self, data):

        super().__init__()

        self.data = data

        self.pair_base_indices = data[
            "test_pair_base_indices"
        ]

        self.pair_input_snrs = data[
            "test_pair_input_snrs"
        ]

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

        x_reference_60 = torch.from_numpy(
            self.data["X_60"][
                base_index
            ].copy()
        ).float()

        return {
            "x_input": x_input,

            "x_target_60": x_target_60,

            "x_reference_60": x_reference_60,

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


def create_test_loader(data):

    dataset = TestDenoisingDataset(
        data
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
# 8. 模型结构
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


class CleanDecoder(nn.Module):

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


class DenoisingAutoencoder(nn.Module):

    def __init__(
        self,
        input_dim=60,
        latent_dim=32,
        dropout=0.1
    ):
        super().__init__()

        self.encoder = DenoisingEncoder(
            input_dim=input_dim,
            latent_dim=latent_dim,
            dropout=dropout
        )

        self.decoder = CleanDecoder(
            latent_dim=latent_dim,
            output_dim=input_dim,
            dropout=dropout
        )

    def encode(self, x):
        return self.encoder(x)

    def decode(self, z):
        return self.decoder(z)

    def forward(self, x):

        z = self.encode(x)

        reconstruction = self.decode(z)

        return reconstruction, z


# ============================================================
# 9. 加载最佳模型
# ============================================================

def load_best_model(device):

    model = DenoisingAutoencoder(
        input_dim=INPUT_DIM,
        latent_dim=LATENT_DIM,
        dropout=DROPOUT
    ).to(device)

    try:
        checkpoint = torch.load(
            BEST_MODEL_PATH,
            map_location=device,
            weights_only=False
        )
    except TypeError:
        checkpoint = torch.load(
            BEST_MODEL_PATH,
            map_location=device
        )

    if "model_state_dict" not in checkpoint:
        raise KeyError(
            "模型文件中没有model_state_dict。"
        )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.eval()

    print("\n最佳模型加载完成：")
    print(
        f"最佳轮次："
        f"{checkpoint.get('epoch', 'unknown')}"
    )
    print(
        f"最佳验证损失："
        f"{checkpoint.get('best_val_loss', 'unknown')}"
    )

    return model, checkpoint


# ============================================================
# 10. 测试集推理
# ============================================================

def evaluate_test_set(
    model,
    loader,
    device
):

    x_input_list = []
    target_list = []
    reconstruction_list = []

    z_input_list = []
    z_reference_list = []

    snr_list = []
    base_id_list = []
    label_14_list = []
    label_4_list = []

    model.eval()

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

            x_reference_60 = batch[
                "x_reference_60"
            ].to(
                device,
                non_blocking=True
            )

            z_input = model.encode(
                x_input
            )

            reconstruction = model.decode(
                z_input
            )

            z_reference_60 = model.encode(
                x_reference_60
            )

            x_input_list.append(
                x_input.cpu().numpy()
            )

            target_list.append(
                x_target_60.cpu().numpy()
            )

            reconstruction_list.append(
                reconstruction.cpu().numpy()
            )

            z_input_list.append(
                z_input.cpu().numpy()
            )

            z_reference_list.append(
                z_reference_60.cpu().numpy()
            )

            snr_list.append(
                batch["input_snr"].numpy()
            )

            base_id_list.append(
                batch["base_sample_id"].numpy()
            )

            label_14_list.append(
                batch["label_14"].numpy()
            )

            label_4_list.append(
                batch["label_4"].numpy()
            )

    results = {
        "x_input": np.concatenate(
            x_input_list,
            axis=0
        ),

        "x_target_60": np.concatenate(
            target_list,
            axis=0
        ),

        "reconstruction": np.concatenate(
            reconstruction_list,
            axis=0
        ),

        "z_input": np.concatenate(
            z_input_list,
            axis=0
        ),

        "z_reference_60": np.concatenate(
            z_reference_list,
            axis=0
        ),

        "input_snr": np.concatenate(
            snr_list,
            axis=0
        ),

        "base_sample_id": np.concatenate(
            base_id_list,
            axis=0
        ),

        "label_14": np.concatenate(
            label_14_list,
            axis=0
        ),

        "label_4": np.concatenate(
            label_4_list,
            axis=0
        ),
    }

    results["input_error"] = (
        results["x_input"]
        - results["x_target_60"]
    )

    results["reconstruction_error"] = (
        results["reconstruction"]
        - results["x_target_60"]
    )

    results["input_sample_mae"] = np.mean(
        np.abs(
            results["input_error"]
        ),
        axis=1
    )

    results["model_sample_mae"] = np.mean(
        np.abs(
            results["reconstruction_error"]
        ),
        axis=1
    )

    results["input_sample_rmse"] = np.sqrt(
        np.mean(
            results["input_error"] ** 2,
            axis=1
        )
    )

    results["model_sample_rmse"] = np.sqrt(
        np.mean(
            results["reconstruction_error"] ** 2,
            axis=1
        )
    )

    results["latent_distance"] = np.linalg.norm(
        results["z_input"]
        - results["z_reference_60"],
        axis=1
    )

    return results


# ============================================================
# 11. 回归指标
# ============================================================

def regression_metrics(
    prediction,
    target
):

    error = prediction - target

    mae = float(
        np.mean(
            np.abs(error)
        )
    )

    rmse = float(
        np.sqrt(
            np.mean(
                error ** 2
            )
        )
    )

    sse = float(
        np.sum(
            error ** 2
        )
    )

    target_mean = float(
        np.mean(target)
    )

    sst = float(
        np.sum(
            (
                target - target_mean
            ) ** 2
        )
    )

    if sst > 0:
        r2 = 1.0 - sse / sst
    else:
        r2 = np.nan

    return {
        "MAE": mae,
        "RMSE": rmse,
        "R2": r2,
    }


# ============================================================
# 12. 分SNR指标
# ============================================================

def calculate_snr_metrics(results):

    records = []

    for snr in INPUT_SNRS:

        mask = (
            results["input_snr"] == snr
        )

        target = results[
            "x_target_60"
        ][mask]

        x_input = results[
            "x_input"
        ][mask]

        reconstruction = results[
            "reconstruction"
        ][mask]

        input_metrics = regression_metrics(
            x_input,
            target
        )

        model_metrics = regression_metrics(
            reconstruction,
            target
        )

        input_mae = input_metrics["MAE"]
        model_mae = model_metrics["MAE"]

        input_rmse = input_metrics["RMSE"]
        model_rmse = model_metrics["RMSE"]

        if input_mae > 1e-12:
            mae_reduction = (
                input_mae - model_mae
            ) / input_mae * 100.0
        else:
            mae_reduction = np.nan

        if input_rmse > 1e-12:
            rmse_reduction = (
                input_rmse - model_rmse
            ) / input_rmse * 100.0
        else:
            rmse_reduction = np.nan

        if snr != 60:
            success_rate = float(
                np.mean(
                    results[
                        "model_sample_mae"
                    ][mask]
                    <
                    results[
                        "input_sample_mae"
                    ][mask]
                )
                * 100.0
            )
        else:
            success_rate = np.nan

        records.append({
            "input_snr": snr,
            "target_snr": 60,
            "sample_count": int(
                np.sum(mask)
            ),

            "input_MAE": input_metrics[
                "MAE"
            ],
            "model_MAE": model_metrics[
                "MAE"
            ],

            "input_RMSE": input_metrics[
                "RMSE"
            ],
            "model_RMSE": model_metrics[
                "RMSE"
            ],

            "input_R2": input_metrics[
                "R2"
            ],
            "model_R2": model_metrics[
                "R2"
            ],

            "MAE_reduction_percent": (
                mae_reduction
            ),

            "RMSE_reduction_percent": (
                rmse_reduction
            ),

            "sample_improvement_rate_percent": (
                success_rate
            ),

            "latent_distance_mean": float(
                np.mean(
                    results[
                        "latent_distance"
                    ][mask]
                )
            ),

            "latent_distance_std": float(
                np.std(
                    results[
                        "latent_distance"
                    ][mask]
                )
            ),
        })

    return pd.DataFrame(records)


# ============================================================
# 13. 按14类和SNR计算指标
# ============================================================

def calculate_class_snr_metrics(
    results
):

    records = []

    for label in range(14):

        for snr in INPUT_SNRS:

            mask = (
                (results["label_14"] == label)
                &
                (results["input_snr"] == snr)
            )

            if not np.any(mask):
                continue

            target = results[
                "x_target_60"
            ][mask]

            x_input = results[
                "x_input"
            ][mask]

            reconstruction = results[
                "reconstruction"
            ][mask]

            input_metrics = regression_metrics(
                x_input,
                target
            )

            model_metrics = regression_metrics(
                reconstruction,
                target
            )

            if input_metrics["MAE"] > 1e-12:
                reduction = (
                    input_metrics["MAE"]
                    - model_metrics["MAE"]
                ) / input_metrics["MAE"] * 100
            else:
                reduction = np.nan

            records.append({
                "label_14": label,

                "label_name": (
                    LABEL_14_NAMES[label]
                ),

                "input_snr": snr,

                "sample_count": int(
                    np.sum(mask)
                ),

                "input_MAE": input_metrics[
                    "MAE"
                ],

                "model_MAE": model_metrics[
                    "MAE"
                ],

                "input_RMSE": input_metrics[
                    "RMSE"
                ],

                "model_RMSE": model_metrics[
                    "RMSE"
                ],

                "model_R2": model_metrics[
                    "R2"
                ],

                "MAE_reduction_percent": (
                    reduction
                ),

                "latent_distance_mean": float(
                    np.mean(
                        results[
                            "latent_distance"
                        ][mask]
                    )
                ),
            })

    return pd.DataFrame(records)


# ============================================================
# 14. 各特征指标
# ============================================================

def calculate_feature_metrics(
    results,
    feature_names,
    scaler_mean,
    scaler_std
):

    standardized_records = []
    original_records = []

    x_input_original = (
        results["x_input"]
        * scaler_std.reshape(1, -1)
        + scaler_mean.reshape(1, -1)
    )

    target_original = (
        results["x_target_60"]
        * scaler_std.reshape(1, -1)
        + scaler_mean.reshape(1, -1)
    )

    reconstruction_original = (
        results["reconstruction"]
        * scaler_std.reshape(1, -1)
        + scaler_mean.reshape(1, -1)
    )

    for snr in INPUT_SNRS:

        mask = (
            results["input_snr"] == snr
        )

        input_error = np.abs(
            results["x_input"][mask]
            - results["x_target_60"][mask]
        )

        model_error = np.abs(
            results["reconstruction"][mask]
            - results["x_target_60"][mask]
        )

        input_error_original = np.abs(
            x_input_original[mask]
            - target_original[mask]
        )

        model_error_original = np.abs(
            reconstruction_original[mask]
            - target_original[mask]
        )

        input_feature_mae = np.mean(
            input_error,
            axis=0
        )

        model_feature_mae = np.mean(
            model_error,
            axis=0
        )

        input_feature_mae_original = np.mean(
            input_error_original,
            axis=0
        )

        model_feature_mae_original = np.mean(
            model_error_original,
            axis=0
        )

        for feature_index, feature_name in enumerate(
            feature_names
        ):

            baseline_value = float(
                input_feature_mae[
                    feature_index
                ]
            )

            model_value = float(
                model_feature_mae[
                    feature_index
                ]
            )

            if baseline_value > 1e-12:
                reduction = (
                    baseline_value - model_value
                ) / baseline_value * 100.0
            else:
                reduction = np.nan

            standardized_records.append({
                "input_snr": snr,
                "feature_index": feature_index,
                "feature_name": feature_name,

                "input_feature_MAE": (
                    baseline_value
                ),

                "model_feature_MAE": (
                    model_value
                ),

                "MAE_reduction_percent": (
                    reduction
                ),
            })

            original_records.append({
                "input_snr": snr,
                "feature_index": feature_index,
                "feature_name": feature_name,

                "input_feature_MAE_original": float(
                    input_feature_mae_original[
                        feature_index
                    ]
                ),

                "model_feature_MAE_original": float(
                    model_feature_mae_original[
                        feature_index
                    ]
                ),
            })

    return (
        pd.DataFrame(
            standardized_records
        ),
        pd.DataFrame(
            original_records
        )
    )


# ============================================================
# 15. 各样本误差表
# ============================================================

def create_sample_metrics(results):

    records = []

    for index in range(
        len(results["input_snr"])
    ):

        input_mae = float(
            results[
                "input_sample_mae"
            ][index]
        )

        model_mae = float(
            results[
                "model_sample_mae"
            ][index]
        )

        if input_mae > 1e-12:
            reduction = (
                input_mae - model_mae
            ) / input_mae * 100.0
        else:
            reduction = np.nan

        label = int(
            results["label_14"][index]
        )

        records.append({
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

            "target_snr": 60,

            "label_14": label,

            "label_name": (
                LABEL_14_NAMES[label]
            ),

            "input_sample_MAE": (
                input_mae
            ),

            "model_sample_MAE": (
                model_mae
            ),

            "input_sample_RMSE": float(
                results[
                    "input_sample_rmse"
                ][index]
            ),

            "model_sample_RMSE": float(
                results[
                    "model_sample_rmse"
                ][index]
            ),

            "MAE_reduction_percent": (
                reduction
            ),

            "latent_distance": float(
                results[
                    "latent_distance"
                ][index]
            ),

            "model_better_than_input": bool(
                model_mae < input_mae
            ),
        })

    return pd.DataFrame(records)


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
# 17. 模型分SNR指标柱状图
# ============================================================

def plot_model_metric(
    metrics_df,
    metric_column,
    ylabel,
    title,
    file_name
):

    figure, axis = plt.subplots(
        figsize=(7, 5)
    )

    labels = [
        f"{int(snr)} dB"
        for snr in metrics_df[
            "input_snr"
        ]
    ]

    values = metrics_df[
        metric_column
    ].to_numpy()

    bars = axis.bar(
        labels,
        values
    )

    axis.set_xlabel(
        "输入信噪比"
    )

    axis.set_ylabel(
        ylabel
    )

    axis.set_title(
        title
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
            f"{value:.4f}",
            ha="center",
            va="bottom",
            fontsize=9
        )

    return save_figure(
        figure,
        file_name
    )


# ============================================================
# 18. 输入与重构误差对比
# ============================================================

def plot_input_model_comparison(
    metrics_df,
    input_column,
    model_column,
    ylabel,
    title,
    file_name
):

    figure, axis = plt.subplots(
        figsize=(8, 5)
    )

    x = np.arange(
        len(metrics_df)
    )

    width = 0.36

    axis.bar(
        x - width / 2,
        metrics_df[input_column],
        width,
        label="原始输入"
    )

    axis.bar(
        x + width / 2,
        metrics_df[model_column],
        width,
        label="模型重构"
    )

    axis.set_xticks(x)

    axis.set_xticklabels([
        f"{int(snr)} dB"
        for snr in metrics_df[
            "input_snr"
        ]
    ])

    axis.set_xlabel(
        "输入信噪比"
    )

    axis.set_ylabel(
        ylabel
    )

    axis.set_title(
        title
    )

    axis.grid(
        axis="y",
        alpha=0.3
    )

    axis.legend()

    return save_figure(
        figure,
        file_name
    )


# ============================================================
# 19. 改善率柱状图
# ============================================================

def plot_reduction_rate(
    metrics_df
):

    current = metrics_df[
        metrics_df[
            "input_snr"
        ] != 60
    ].copy()

    figure, axis = plt.subplots(
        figsize=(7, 5)
    )

    labels = [
        f"{int(snr)} dB"
        for snr in current[
            "input_snr"
        ]
    ]

    values = current[
        "MAE_reduction_percent"
    ].to_numpy()

    bars = axis.bar(
        labels,
        values
    )

    axis.axhline(
        0.0,
        linewidth=1
    )

    axis.set_xlabel(
        "输入信噪比"
    )

    axis.set_ylabel(
        "MAE降低比例（%）"
    )

    axis.set_title(
        "测试集模型去噪后的MAE改善率"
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
            f"{value:.2f}%",
            ha="center",
            va="bottom"
        )

    return save_figure(
        figure,
        "06_mae_reduction_percent.png"
    )


# ============================================================
# 20. 样本改善成功率
# ============================================================

def plot_success_rate(
    metrics_df
):

    current = metrics_df[
        metrics_df[
            "input_snr"
        ] != 60
    ].copy()

    figure, axis = plt.subplots(
        figsize=(7, 5)
    )

    labels = [
        f"{int(snr)} dB"
        for snr in current[
            "input_snr"
        ]
    ]

    values = current[
        "sample_improvement_rate_percent"
    ].to_numpy()

    bars = axis.bar(
        labels,
        values
    )

    axis.set_ylim(
        0,
        105
    )

    axis.set_xlabel(
        "输入信噪比"
    )

    axis.set_ylabel(
        "改善样本占比（%）"
    )

    axis.set_title(
        "模型重构优于原始输入的样本比例"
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
            f"{value:.2f}%",
            ha="center",
            va="bottom"
        )

    return save_figure(
        figure,
        "07_sample_improvement_rate.png"
    )


# ============================================================
# 21. 箱线图
# ============================================================

def plot_boxplot_by_snr(
    values,
    snrs,
    ylabel,
    title,
    file_name
):

    grouped_values = []

    for snr in INPUT_SNRS:
        grouped_values.append(
            values[
                snrs == snr
            ]
        )

    figure, axis = plt.subplots(
        figsize=(8, 5)
    )

    axis.boxplot(
        grouped_values,
        tick_labels=[
            f"{snr} dB"
            for snr in INPUT_SNRS
        ],
        showfliers=False
    )

    axis.set_xlabel(
        "输入信噪比"
    )

    axis.set_ylabel(
        ylabel
    )

    axis.set_title(
        title
    )

    axis.grid(
        axis="y",
        alpha=0.3
    )

    return save_figure(
        figure,
        file_name
    )


# ============================================================
# 22. 特征MAE热力图
# ============================================================

def plot_feature_mae_heatmap(
    feature_df
):

    matrix = np.zeros(
        (
            len(INPUT_SNRS),
            INPUT_DIM
        )
    )

    for row_index, snr in enumerate(
        INPUT_SNRS
    ):

        current = feature_df[
            feature_df[
                "input_snr"
            ] == snr
        ].sort_values(
            "feature_index"
        )

        matrix[row_index] = current[
            "model_feature_MAE"
        ].to_numpy()

    figure, axis = plt.subplots(
        figsize=(14, 4)
    )

    image = axis.imshow(
        matrix,
        aspect="auto"
    )

    axis.set_yticks(
        np.arange(
            len(INPUT_SNRS)
        )
    )

    axis.set_yticklabels([
        f"{snr} dB"
        for snr in INPUT_SNRS
    ])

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

    axis.set_xlabel(
        "特征编号"
    )

    axis.set_ylabel(
        "输入信噪比"
    )

    axis.set_title(
        "测试集不同SNR下各特征重构MAE"
    )

    colorbar = figure.colorbar(
        image,
        ax=axis
    )

    colorbar.set_label(
        "模型重构MAE"
    )

    return save_figure(
        figure,
        "10_feature_mae_heatmap.png"
    )


# ============================================================
# 23. 类别-SNR热力图
# ============================================================

def plot_class_snr_heatmap(
    class_df
):

    matrix = np.zeros(
        (
            14,
            len(INPUT_SNRS)
        )
    )

    for label in range(14):

        for snr_index, snr in enumerate(
            INPUT_SNRS
        ):

            current = class_df[
                (class_df["label_14"] == label)
                &
                (class_df["input_snr"] == snr)
            ]

            if len(current) > 0:
                matrix[
                    label,
                    snr_index
                ] = float(
                    current.iloc[0][
                        "model_MAE"
                    ]
                )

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
        "不同类别和SNR下的模型重构MAE"
    )

    colorbar = figure.colorbar(
        image,
        ax=axis
    )

    colorbar.set_label(
        "模型重构MAE"
    )

    return save_figure(
        figure,
        "11_class_snr_mae_heatmap.png"
    )


# ============================================================
# 24. 各特征输入与重构误差曲线
# ============================================================

def plot_feature_error_comparison(
    feature_df,
    snr
):

    current = feature_df[
        feature_df[
            "input_snr"
        ] == snr
    ].sort_values(
        "feature_index"
    )

    figure, axis = plt.subplots(
        figsize=(12, 5)
    )

    axis.plot(
        current["feature_index"],
        current["input_feature_MAE"],
        label="原始输入MAE"
    )

    axis.plot(
        current["feature_index"],
        current["model_feature_MAE"],
        label="模型重构MAE"
    )

    axis.set_xlabel(
        "特征编号"
    )

    axis.set_ylabel(
        "MAE"
    )

    axis.set_title(
        f"{snr} dB各特征去噪前后误差对比"
    )

    axis.grid(
        alpha=0.3
    )

    axis.legend()

    return save_figure(
        figure,
        f"12_feature_error_comparison_{snr}dB.png"
    )


# ============================================================
# 25. 代表性样本重构图
# ============================================================

def plot_representative_samples(
    results
):

    paths = []

    feature_index = np.arange(
        INPUT_DIM
    )

    for snr in INPUT_SNRS:

        candidate_indices = np.where(
            results[
                "input_snr"
            ] == snr
        )[0]

        current_mae = results[
            "model_sample_mae"
        ][candidate_indices]

        median_mae = np.median(
            current_mae
        )

        selected_local = int(
            np.argmin(
                np.abs(
                    current_mae
                    - median_mae
                )
            )
        )

        selected = int(
            candidate_indices[
                selected_local
            ]
        )

        x_input = results[
            "x_input"
        ][selected]

        target = results[
            "x_target_60"
        ][selected]

        reconstruction = results[
            "reconstruction"
        ][selected]

        base_id = int(
            results[
                "base_sample_id"
            ][selected]
        )

        label = int(
            results[
                "label_14"
            ][selected]
        )

        figure, axis = plt.subplots(
            figsize=(12, 6)
        )

        axis.plot(
            feature_index,
            x_input,
            label=f"{snr} dB输入"
        )

        axis.plot(
            feature_index,
            target,
            label="60 dB目标"
        )

        axis.plot(
            feature_index,
            reconstruction,
            label="模型重构"
        )

        axis.set_xlabel(
            "特征编号"
        )

        axis.set_ylabel(
            "标准化特征值"
        )

        axis.set_title(
            f"{snr} dB测试样本重构对比 "
            f"(Base ID={base_id}, "
            f"类别={LABEL_14_NAMES[label]})"
        )

        axis.grid(
            alpha=0.3
        )

        axis.legend()

        path = save_figure(
            figure,
            f"13_reconstruction_example_{snr}dB.png"
        )

        paths.append(path)

    return paths


# ============================================================
# 26. 0 dB最困难样本
# ============================================================

def plot_worst_0db_sample(
    results
):

    candidate_indices = np.where(
        results["input_snr"] == 0
    )[0]

    worst_local = int(
        np.argmax(
            results[
                "model_sample_mae"
            ][candidate_indices]
        )
    )

    selected = int(
        candidate_indices[
            worst_local
        ]
    )

    feature_index = np.arange(
        INPUT_DIM
    )

    base_id = int(
        results[
            "base_sample_id"
        ][selected]
    )

    label = int(
        results[
            "label_14"
        ][selected]
    )

    figure, axis = plt.subplots(
        figsize=(12, 6)
    )

    axis.plot(
        feature_index,
        results[
            "x_input"
        ][selected],
        label="0 dB输入"
    )

    axis.plot(
        feature_index,
        results[
            "x_target_60"
        ][selected],
        label="60 dB目标"
    )

    axis.plot(
        feature_index,
        results[
            "reconstruction"
        ][selected],
        label="模型重构"
    )

    axis.set_xlabel(
        "特征编号"
    )

    axis.set_ylabel(
        "标准化特征值"
    )

    axis.set_title(
        "0 dB条件下重构误差最大的测试样本 "
        f"(Base ID={base_id}, "
        f"类别={LABEL_14_NAMES[label]})"
    )

    axis.grid(
        alpha=0.3
    )

    axis.legend()

    return save_figure(
        figure,
        "14_worst_reconstruction_0dB.png"
    )


# ============================================================
# 27. 潜在距离与重构误差散点图
# ============================================================

def plot_latent_error_scatter(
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
                "latent_distance"
            ][mask],
            results[
                "model_sample_mae"
            ][mask],
            s=18,
            alpha=0.6,
            label=f"{snr} dB"
        )

    axis.set_xlabel(
        "与60 dB参考表示的潜在距离"
    )

    axis.set_ylabel(
        "样本重构MAE"
    )

    axis.set_title(
        "潜在距离与重构误差关系"
    )

    axis.grid(
        alpha=0.3
    )

    axis.legend()

    return save_figure(
        figure,
        "15_latent_distance_vs_mae.png"
    )


# ============================================================
# 28. 样本MAE累积分布
# ============================================================

def plot_mae_cdf(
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

        values = np.sort(
            results[
                "model_sample_mae"
            ][mask]
        )

        cumulative = np.arange(
            1,
            len(values) + 1
        ) / len(values)

        axis.plot(
            values,
            cumulative,
            label=f"{snr} dB"
        )

    axis.set_xlabel(
        "样本重构MAE"
    )

    axis.set_ylabel(
        "累计比例"
    )

    axis.set_title(
        "不同SNR测试样本重构MAE累积分布"
    )

    axis.grid(
        alpha=0.3
    )

    axis.legend()

    return save_figure(
        figure,
        "16_sample_mae_cdf.png"
    )


# ============================================================
# 29. 0 dB误差最高特征
# ============================================================

def plot_top_error_features(
    feature_df,
    top_n=15
):

    current = feature_df[
        feature_df[
            "input_snr"
        ] == 0
    ].copy()

    current = current.sort_values(
        "model_feature_MAE",
        ascending=False
    ).head(top_n)

    current = current.sort_values(
        "model_feature_MAE",
        ascending=True
    )

    figure, axis = plt.subplots(
        figsize=(9, 6)
    )

    bars = axis.barh(
        current[
            "feature_name"
        ],
        current[
            "model_feature_MAE"
        ]
    )

    axis.set_xlabel(
        "模型重构MAE"
    )

    axis.set_ylabel(
        "特征名称"
    )

    axis.set_title(
        f"0 dB条件下重构误差最高的{top_n}个特征"
    )

    axis.grid(
        axis="x",
        alpha=0.3
    )

    for bar, value in zip(
        bars,
        current[
            "model_feature_MAE"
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
        "17_top_error_features_0dB.png"
    )


# ============================================================
# 30. t-SNE计算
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

    sample_count = len(
        feature_matrix
    )

    perplexity = min(
        TSNE_PERPLEXITY,
        max(
            5,
            (sample_count - 1) // 3
        )
    )

    parameters = inspect.signature(
        TSNE
    ).parameters

    kwargs = {
        "n_components": 2,
        "perplexity": perplexity,
        "learning_rate": "auto",
        "init": "pca",
        "random_state": RANDOM_SEED,
    }

    if "max_iter" in parameters:
        kwargs["max_iter"] = (
            TSNE_ITERATIONS
        )
    else:
        kwargs["n_iter"] = (
            TSNE_ITERATIONS
        )

    model = TSNE(
        **kwargs
    )

    return model.fit_transform(
        feature_matrix
    )


def plot_tsne_by_snr(
    embedding,
    snrs,
    title,
    file_name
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
        title
    )

    axis.legend()

    axis.grid(
        alpha=0.2
    )

    return save_figure(
        figure,
        file_name
    )


def plot_tsne_by_label(
    embedding,
    labels,
    title,
    file_name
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
            s=15,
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
        title
    )

    axis.legend(
        bbox_to_anchor=(
            1.02,
            1.0
        ),
        loc="upper left",
        fontsize=8
    )

    axis.grid(
        alpha=0.2
    )

    return save_figure(
        figure,
        file_name
    )


def create_tsne_results(
    results
):

    if not RUN_TSNE:
        return [], None

    total_count = len(
        results["input_snr"]
    )

    if total_count > MAX_TSNE_SAMPLES:

        rng = np.random.default_rng(
            RANDOM_SEED
        )

        selected_indices = rng.choice(
            total_count,
            size=MAX_TSNE_SAMPLES,
            replace=False
        )

        selected_indices = np.sort(
            selected_indices
        )

    else:
        selected_indices = np.arange(
            total_count
        )

    x_input = results[
        "x_input"
    ][selected_indices]

    z_input = results[
        "z_input"
    ][selected_indices]

    snrs = results[
        "input_snr"
    ][selected_indices]

    labels = results[
        "label_14"
    ][selected_indices]

    base_ids = results[
        "base_sample_id"
    ][selected_indices]

    print(
        f"\nt-SNE样本数量："
        f"{len(selected_indices)}"
    )

    print(
        "正在计算原始60维输入的t-SNE……"
    )

    input_embedding = calculate_tsne(
        x_input
    )

    print(
        "正在计算32维潜在特征的t-SNE……"
    )

    latent_embedding = calculate_tsne(
        z_input
    )

    if (
        input_embedding is None
        or latent_embedding is None
    ):
        return [], None

    paths = []

    paths.append(
        plot_tsne_by_snr(
            embedding=input_embedding,
            snrs=snrs,
            title="测试集60维输入特征t-SNE（按SNR）",
            file_name="18_input_tsne_by_snr.png"
        )
    )

    paths.append(
        plot_tsne_by_snr(
            embedding=latent_embedding,
            snrs=snrs,
            title="测试集32维潜在特征t-SNE（按SNR）",
            file_name="19_latent_tsne_by_snr.png"
        )
    )

    paths.append(
        plot_tsne_by_label(
            embedding=input_embedding,
            labels=labels,
            title="测试集60维输入特征t-SNE（按工况类别）",
            file_name="20_input_tsne_by_class.png"
        )
    )

    paths.append(
        plot_tsne_by_label(
            embedding=latent_embedding,
            labels=labels,
            title="测试集32维潜在特征t-SNE（按工况类别）",
            file_name="21_latent_tsne_by_class.png"
        )
    )

    tsne_path = os.path.join(
        OUTPUT_DIR,
        "test_tsne_embeddings.npz"
    )

    np.savez_compressed(
        tsne_path,

        selected_indices=selected_indices,

        input_embedding=input_embedding,

        latent_embedding=latent_embedding,

        input_snr=snrs,

        label_14=labels,

        base_sample_id=base_ids,
    )

    return paths, tsne_path


# ============================================================
# 31. 保存测试结果
# ============================================================

def save_test_results(
    results,
    snr_metrics_df,
    class_snr_df,
    feature_standardized_df,
    feature_original_df,
    sample_metrics_df
):

    os.makedirs(
        OUTPUT_DIR,
        exist_ok=True
    )

    metrics_path = os.path.join(
        OUTPUT_DIR,
        "test_metrics.xlsx"
    )

    with pd.ExcelWriter(
        metrics_path,
        engine="openpyxl"
    ) as writer:

        snr_metrics_df.to_excel(
            writer,
            sheet_name="分SNR总体指标",
            index=False
        )

        class_snr_df.to_excel(
            writer,
            sheet_name="类别与SNR指标",
            index=False
        )

        feature_standardized_df.to_excel(
            writer,
            sheet_name="标准化特征指标",
            index=False
        )

        feature_original_df.to_excel(
            writer,
            sheet_name="原始量纲特征指标",
            index=False
        )

        sample_metrics_df.to_excel(
            writer,
            sheet_name="各样本指标",
            index=False
        )

    result_path = os.path.join(
        OUTPUT_DIR,
        "test_reconstruction_results.npz"
    )

    np.savez_compressed(
        result_path,

        x_input=results[
            "x_input"
        ],

        x_target_60=results[
            "x_target_60"
        ],

        reconstruction=results[
            "reconstruction"
        ],

        z_input=results[
            "z_input"
        ],

        z_reference_60=results[
            "z_reference_60"
        ],

        input_snr=results[
            "input_snr"
        ],

        base_sample_id=results[
            "base_sample_id"
        ],

        label_14=results[
            "label_14"
        ],

        label_4=results[
            "label_4"
        ],

        input_sample_mae=results[
            "input_sample_mae"
        ],

        model_sample_mae=results[
            "model_sample_mae"
        ],

        input_sample_rmse=results[
            "input_sample_rmse"
        ],

        model_sample_rmse=results[
            "model_sample_rmse"
        ],

        latent_distance=results[
            "latent_distance"
        ],
    )

    return metrics_path, result_path


# ============================================================
# 32. 保存总结和配置
# ============================================================

def save_summary_and_config(
    snr_metrics_df,
    checkpoint,
    device,
    plot_paths,
    tsne_path
):

    summary_path = os.path.join(
        OUTPUT_DIR,
        "test_summary.txt"
    )

    with open(
        summary_path,
        "w",
        encoding="utf-8"
    ) as file:

        file.write(
            "多SNR去噪自编码器独立测试集结果\n"
        )

        file.write(
            "=" * 80 + "\n"
        )

        file.write(
            f"模型文件：{BEST_MODEL_PATH}\n"
        )

        file.write(
            f"训练最佳轮次："
            f"{checkpoint.get('epoch', 'unknown')}\n"
        )

        file.write(
            f"最佳验证损失："
            f"{checkpoint.get('best_val_loss', 'unknown')}\n"
        )

        file.write(
            f"测试设备：{device}\n"
        )

        file.write(
            "测试基础样本数：350\n"
        )

        file.write(
            "测试数据对数：1400\n\n"
        )

        file.write(
            snr_metrics_df.to_string(
                index=False
            )
        )

        file.write("\n")

    config_path = os.path.join(
        OUTPUT_DIR,
        "stage6_config.json"
    )

    config = {
        "standardized_data_path": (
            STANDARDIZED_DATA_PATH
        ),

        "scaler_path": SCALER_PATH,

        "pair_index_path": (
            PAIR_INDEX_PATH
        ),

        "best_model_path": (
            BEST_MODEL_PATH
        ),

        "output_directory": (
            OUTPUT_DIR
        ),

        "device": str(device),

        "input_dim": INPUT_DIM,

        "latent_dim": LATENT_DIM,

        "batch_size": BATCH_SIZE,

        "test_base_sample_count": 350,

        "test_pair_count": 1400,

        "input_snrs": INPUT_SNRS,

        "target_snr": 60,

        "test_augmentation": False,

        "test_set_used_for_training": False,

        "run_tsne": RUN_TSNE,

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
# 33. 主函数
# ============================================================

def main():

    print("=" * 80)
    print("第六步：最佳去噪自编码器独立测试集评价")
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
    # 1. 读取数据
    # --------------------------------------------------------

    print("\n[1/9] 读取测试数据、标准化器和最佳模型")

    data = load_all_data()

    # --------------------------------------------------------
    # 2. 检查数据
    # --------------------------------------------------------

    print("\n[2/9] 检查独立测试集")

    validate_data(
        data
    )

    # --------------------------------------------------------
    # 3. 创建DataLoader
    # --------------------------------------------------------

    print("\n[3/9] 创建测试集DataLoader")

    test_dataset, test_loader = (
        create_test_loader(
            data
        )
    )

    print(
        f"测试数据对："
        f"{len(test_dataset)}"
    )

    print(
        f"测试批次数："
        f"{len(test_loader)}"
    )

    # --------------------------------------------------------
    # 4. 加载模型
    # --------------------------------------------------------

    print("\n[4/9] 加载第139轮最佳模型")

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    print(
        f"测试设备：{device}"
    )

    model, checkpoint = (
        load_best_model(
            device
        )
    )

    # --------------------------------------------------------
    # 5. 测试集推理
    # --------------------------------------------------------

    print("\n[5/9] 执行独立测试集推理")

    results = evaluate_test_set(
        model=model,
        loader=test_loader,
        device=device
    )

    print(
        f"完成测试数据对："
        f"{len(results['input_snr'])}"
    )

    # --------------------------------------------------------
    # 6. 计算指标
    # --------------------------------------------------------

    print("\n[6/9] 计算测试指标")

    snr_metrics_df = (
        calculate_snr_metrics(
            results
        )
    )

    class_snr_df = (
        calculate_class_snr_metrics(
            results
        )
    )

    (
        feature_standardized_df,
        feature_original_df
    ) = calculate_feature_metrics(
        results=results,
        feature_names=data[
            "feature_names"
        ],
        scaler_mean=data[
            "scaler_mean"
        ],
        scaler_std=data[
            "scaler_std"
        ]
    )

    sample_metrics_df = (
        create_sample_metrics(
            results
        )
    )

    print("\n测试集分SNR最终结果：")

    display_columns = [
        "input_snr",
        "sample_count",
        "input_MAE",
        "model_MAE",
        "input_RMSE",
        "model_RMSE",
        "model_R2",
        "MAE_reduction_percent",
        "sample_improvement_rate_percent",
        "latent_distance_mean",
    ]

    print(
        snr_metrics_df[
            display_columns
        ].to_string(
            index=False
        )
    )

    # --------------------------------------------------------
    # 7. 保存数值结果
    # --------------------------------------------------------

    print("\n[7/9] 保存测试结果")

    metrics_path, result_path = (
        save_test_results(
            results=results,
            snr_metrics_df=(
                snr_metrics_df
            ),
            class_snr_df=(
                class_snr_df
            ),
            feature_standardized_df=(
                feature_standardized_df
            ),
            feature_original_df=(
                feature_original_df
            ),
            sample_metrics_df=(
                sample_metrics_df
            )
        )
    )

    # --------------------------------------------------------
    # 8. 绘图
    # --------------------------------------------------------

    print("\n[8/9] 生成独立测试集图像")

    plot_paths = []

    plot_paths.append(
        plot_model_metric(
            metrics_df=snr_metrics_df,
            metric_column="model_MAE",
            ylabel="MAE",
            title="测试集不同输入SNR的模型重构MAE",
            file_name="01_test_model_mae_by_snr.png"
        )
    )

    plot_paths.append(
        plot_model_metric(
            metrics_df=snr_metrics_df,
            metric_column="model_RMSE",
            ylabel="RMSE",
            title="测试集不同输入SNR的模型重构RMSE",
            file_name="02_test_model_rmse_by_snr.png"
        )
    )

    plot_paths.append(
        plot_model_metric(
            metrics_df=snr_metrics_df,
            metric_column="model_R2",
            ylabel=r"$R^2$",
            title=r"测试集不同输入SNR的模型重构 $R^2$",
            file_name="03_test_model_r2_by_snr.png"
        )
    )

    plot_paths.append(
        plot_input_model_comparison(
            metrics_df=snr_metrics_df,
            input_column="input_MAE",
            model_column="model_MAE",
            ylabel="MAE",
            title="测试集去噪前后MAE对比",
            file_name="04_input_vs_model_mae.png"
        )
    )

    plot_paths.append(
        plot_input_model_comparison(
            metrics_df=snr_metrics_df,
            input_column="input_RMSE",
            model_column="model_RMSE",
            ylabel="RMSE",
            title="测试集去噪前后RMSE对比",
            file_name="05_input_vs_model_rmse.png"
        )
    )

    plot_paths.append(
        plot_reduction_rate(
            snr_metrics_df
        )
    )

    plot_paths.append(
        plot_success_rate(
            snr_metrics_df
        )
    )

    plot_paths.append(
        plot_boxplot_by_snr(
            values=results[
                "latent_distance"
            ],
            snrs=results[
                "input_snr"
            ],
            ylabel="潜在欧氏距离",
            title="测试集不同SNR潜在距离分布",
            file_name="08_latent_distance_boxplot.png"
        )
    )

    plot_paths.append(
        plot_boxplot_by_snr(
            values=results[
                "model_sample_mae"
            ],
            snrs=results[
                "input_snr"
            ],
            ylabel="样本重构MAE",
            title="测试集不同SNR样本重构误差分布",
            file_name="09_sample_mae_boxplot.png"
        )
    )

    plot_paths.append(
        plot_feature_mae_heatmap(
            feature_standardized_df
        )
    )

    plot_paths.append(
        plot_class_snr_heatmap(
            class_snr_df
        )
    )

    for snr in [0, 15, 30]:

        plot_paths.append(
            plot_feature_error_comparison(
                feature_df=(
                    feature_standardized_df
                ),
                snr=snr
            )
        )

    plot_paths.extend(
        plot_representative_samples(
            results
        )
    )

    plot_paths.append(
        plot_worst_0db_sample(
            results
        )
    )

    plot_paths.append(
        plot_latent_error_scatter(
            results
        )
    )

    plot_paths.append(
        plot_mae_cdf(
            results
        )
    )

    plot_paths.append(
        plot_top_error_features(
            feature_standardized_df,
            top_n=15
        )
    )

    tsne_paths, tsne_path = (
        create_tsne_results(
            results
        )
    )

    plot_paths.extend(
        tsne_paths
    )

    # --------------------------------------------------------
    # 9. 保存配置
    # --------------------------------------------------------

    print("\n[9/9] 保存测试总结和配置")

    summary_path, config_path = (
        save_summary_and_config(
            snr_metrics_df=(
                snr_metrics_df
            ),
            checkpoint=checkpoint,
            device=device,
            plot_paths=plot_paths,
            tsne_path=tsne_path
        )
    )

    print("\n" + "=" * 80)
    print("第六步执行完成")
    print("=" * 80)

    print(
        f"测试设备：{device}"
    )

    print(
        f"测试基础样本："
        f"{len(data['test_indices'])}"
    )

    print(
        f"测试数据对："
        f"{len(test_dataset)}"
    )

    print("\n主要结果文件：")
    print(f"1. {metrics_path}")
    print(f"2. {result_path}")
    print(f"3. {summary_path}")
    print(f"4. {config_path}")

    if tsne_path is not None:
        print(
            f"5. {tsne_path}"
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
        "\n至此，去噪自编码器的"
        "数据准备、训练、验证和独立测试已经完成。"
    )


if __name__ == "__main__":
    main()