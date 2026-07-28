import os
import json
import copy
import random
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
    r"C:\Users\袁泽宇\Desktop\1denoising_ae_stage3"
    r"\standardized_multisnr_data.npz"
)

PAIR_INDEX_PATH = (
    r"C:\Users\袁泽宇\Desktop\1denoising_ae_stage4"
    r"\denoising_pair_indices.npz"
)

OUTPUT_DIR = (
    r"C:\Users\袁泽宇\Desktop\denoising_ae_stage5_training"
)

PLOT_DIR_ZH = os.path.join(OUTPUT_DIR, "plots_zh")
PLOT_DIR_EN = os.path.join(OUTPUT_DIR, "plots_en")


# ============================================================
# 2. 模型和训练参数
# ============================================================

INPUT_DIM = 60
LATENT_DIM = 32

BATCH_SIZE = 128
NUM_EPOCHS = 150

LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-4

DROPOUT = 0.10
HUBER_DELTA = 1.0

LAMBDA_CONSISTENCY = 0.10

# 早停参数
EARLY_STOPPING_PATIENCE = 20
MIN_IMPROVEMENT = 1e-6

# 学习率调度参数
SCHEDULER_FACTOR = 0.5
SCHEDULER_PATIENCE = 7
MIN_LEARNING_RATE = 1e-6

# 训练集60 dB输入随机污染
AUGMENT_TRAIN_60DB = True
MASK_PROBABILITY = 0.10
GAUSSIAN_NOISE_STD = 0.02

NUM_WORKERS = 0
RANDOM_SEED = 42

INPUT_SNRS = [0, 15, 30, 60]


# ============================================================
# 3. 绘图设置
# ============================================================

plt.rcParams["font.sans-serif"] = [
    "SimHei",
    "Microsoft YaHei",
    "Arial Unicode MS"
]

plt.rcParams["axes.unicode_minus"] = False

warnings.filterwarnings(
    "ignore",
    category=UserWarning,
    module="matplotlib"
)

plt.rcParams["figure.dpi"] = 150
plt.rcParams["savefig.dpi"] = 300


def ensure_plot_dirs():
    os.makedirs(PLOT_DIR_ZH, exist_ok=True)
    os.makedirs(PLOT_DIR_EN, exist_ok=True)


def get_plot_dir(lang):
    return PLOT_DIR_ZH if lang == "zh" else PLOT_DIR_EN


def finalize_and_save(figure, file_name, lang):
    save_path = os.path.join(get_plot_dir(lang), file_name)
    figure.tight_layout()
    figure.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(figure)
    return save_path
# ============================================================
# 4. 设置随机种子
# ============================================================

def set_random_seed(seed):
    """
    固定随机种子，增强实验可重复性。
    """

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

def load_data():
    """
    读取第三步标准化数据和第四步数据对索引。
    """

    if not os.path.exists(STANDARDIZED_DATA_PATH):
        raise FileNotFoundError(
            f"找不到标准化数据：\n"
            f"{STANDARDIZED_DATA_PATH}"
        )

    if not os.path.exists(PAIR_INDEX_PATH):
        raise FileNotFoundError(
            f"找不到数据对索引：\n"
            f"{PAIR_INDEX_PATH}"
        )

    standardized = np.load(
        STANDARDIZED_DATA_PATH,
        allow_pickle=True
    )

    pair_data = np.load(
        PAIR_INDEX_PATH,
        allow_pickle=True
    )

    required_standardized_keys = [
        "X_60_scaled",
        "X_30_scaled",
        "X_15_scaled",
        "X_0_scaled",
        "train_indices",
        "val_indices",
        "test_indices",
        "label_14",
        "label_4",
        "base_sample_id",
        "feature_names",
    ]

    required_pair_keys = [
        "train_pair_base_indices",
        "train_pair_input_snrs",
        "val_pair_base_indices",
        "val_pair_input_snrs",
        "test_pair_base_indices",
        "test_pair_input_snrs",
    ]

    missing_standardized_keys = [
        key
        for key in required_standardized_keys
        if key not in standardized.files
    ]

    missing_pair_keys = [
        key
        for key in required_pair_keys
        if key not in pair_data.files
    ]

    if missing_standardized_keys:
        raise KeyError(
            "标准化数据缺少变量："
            f"{missing_standardized_keys}"
        )

    if missing_pair_keys:
        raise KeyError(
            "数据对索引缺少变量："
            f"{missing_pair_keys}"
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
# 6. 检查数据
# ============================================================

def validate_data(data):
    """
    检查数据形状、数据对数量和有效性。
    """

    feature_keys = [
        "X_60",
        "X_30",
        "X_15",
        "X_0",
    ]

    for key in feature_keys:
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
        "val": 1400,
        "test": 1400,
    }

    actual_pair_counts = {
        "train": len(
            data["train_pair_base_indices"]
        ),
        "val": len(
            data["val_pair_base_indices"]
        ),
        "test": len(
            data["test_pair_base_indices"]
        ),
    }

    for split_name in expected_pair_counts:
        if (
            actual_pair_counts[split_name]
            != expected_pair_counts[split_name]
        ):
            raise ValueError(
                f"{split_name}数据对数量错误："
                f"{actual_pair_counts[split_name]}"
            )

    print("\n数据对数量检查通过：")
    print(
        f"训练集：{actual_pair_counts['train']}"
    )
    print(
        f"验证集：{actual_pair_counts['val']}"
    )
    print(
        f"测试集：{actual_pair_counts['test']}"
    )

    print(
        "\n注意：本步骤只使用训练集和验证集，"
        "测试集暂不进入模型。"
    )


# ============================================================
# 7. 随机污染
# ============================================================

def apply_random_corruption(
    x,
    mask_probability,
    gaussian_noise_std
):
    """
    对训练集60 dB输入添加随机污染。

    目标和参考60 dB特征保持不变。
    """

    corrupted = x.clone()

    if gaussian_noise_std > 0:
        noise = (
            torch.randn_like(corrupted)
            * gaussian_noise_std
        )

        corrupted = corrupted + noise

    if mask_probability > 0:
        mask = (
            torch.rand_like(corrupted)
            < mask_probability
        )

        corrupted[mask] = 0.0

    return corrupted


# ============================================================
# 8. Dataset
# ============================================================

class DenoisingPairDataset(Dataset):
    """
    多SNR输入到60 dB目标的数据集。
    """

    def __init__(
        self,
        data,
        pair_base_indices,
        pair_input_snrs,
        training=False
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

        self.training = training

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

        if (
            self.training
            and AUGMENT_TRAIN_60DB
            and input_snr == 60
        ):
            x_input = apply_random_corruption(
                x=x_input,
                mask_probability=(
                    MASK_PROBABILITY
                ),
                gaussian_noise_std=(
                    GAUSSIAN_NOISE_STD
                )
            )

        return {
            "x_input": x_input,

            "x_target_60": x_target_60,

            "x_reference_60": (
                x_reference_60
            ),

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
        }


# ============================================================
# 9. 创建DataLoader
# ============================================================

def create_dataloaders(data):
    """
    创建训练和验证DataLoader。
    """

    train_dataset = DenoisingPairDataset(
        data=data,
        pair_base_indices=data[
            "train_pair_base_indices"
        ],
        pair_input_snrs=data[
            "train_pair_input_snrs"
        ],
        training=True
    )

    val_dataset = DenoisingPairDataset(
        data=data,
        pair_base_indices=data[
            "val_pair_base_indices"
        ],
        pair_input_snrs=data[
            "val_pair_input_snrs"
        ],
        training=False
    )

    generator = torch.Generator()
    generator.manual_seed(RANDOM_SEED)

    pin_memory = torch.cuda.is_available()

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=NUM_WORKERS,
        pin_memory=pin_memory,
        drop_last=False,
        generator=generator
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=pin_memory,
        drop_last=False
    )

    return (
        train_dataset,
        val_dataset,
        train_loader,
        val_loader
    )


# ============================================================
# 10. 编码器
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


# ============================================================
# 11. 通用去噪解码器
# ============================================================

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


# ============================================================
# 12. 完整去噪自编码器
# ============================================================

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
# 13. 模型信息
# ============================================================

def count_trainable_parameters(model):
    """
    统计可训练参数数量。
    """

    return sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad
    )


def save_model_summary(model, device):
    """
    保存模型结构与参数量。
    """

    summary_path = os.path.join(
        OUTPUT_DIR,
        "model_summary.txt"
    )

    parameter_count = count_trainable_parameters(
        model
    )

    with open(
        summary_path,
        "w",
        encoding="utf-8"
    ) as file:

        file.write(
            "去噪自编码器模型结构\n"
        )

        file.write(
            "=" * 80 + "\n"
        )

        file.write(
            str(model)
        )

        file.write(
            "\n\n"
        )

        file.write(
            f"输入维度：{INPUT_DIM}\n"
        )

        file.write(
            f"潜在维度：{LATENT_DIM}\n"
        )

        file.write(
            f"可训练参数数量："
            f"{parameter_count}\n"
        )

        file.write(
            f"训练设备：{device}\n"
        )

    return summary_path


# ============================================================
# 14. 单轮训练
# ============================================================

def train_one_epoch(
    model,
    loader,
    optimizer,
    denoising_criterion,
    consistency_criterion,
    device
):
    """
    完成一个训练轮次。
    """

    model.train()

    total_sample_count = 0

    total_loss_sum = 0.0
    denoising_loss_sum = 0.0
    consistency_loss_sum = 0.0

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

        batch_size = x_input.size(0)

        optimizer.zero_grad(
            set_to_none=True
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

        denoising_loss = denoising_criterion(
            reconstruction,
            x_target_60
        )

        consistency_loss = consistency_criterion(
            z_input,
            z_reference_60
        )

        total_loss = (
            denoising_loss
            + LAMBDA_CONSISTENCY
            * consistency_loss
        )

        total_loss.backward()

        optimizer.step()

        total_sample_count += batch_size

        total_loss_sum += (
            total_loss.item()
            * batch_size
        )

        denoising_loss_sum += (
            denoising_loss.item()
            * batch_size
        )

        consistency_loss_sum += (
            consistency_loss.item()
            * batch_size
        )

    return {
        "total_loss": (
            total_loss_sum
            / total_sample_count
        ),

        "denoising_loss": (
            denoising_loss_sum
            / total_sample_count
        ),

        "consistency_loss": (
            consistency_loss_sum
            / total_sample_count
        ),
    }


# ============================================================
# 15. 单轮验证
# ============================================================

def validate_one_epoch(
    model,
    loader,
    denoising_criterion,
    consistency_criterion,
    device
):
    """
    验证阶段不更新参数，不进行随机增强。
    """

    model.eval()

    total_sample_count = 0

    total_loss_sum = 0.0
    denoising_loss_sum = 0.0
    consistency_loss_sum = 0.0

    latent_distance_sum = {
        snr: 0.0
        for snr in INPUT_SNRS
    }

    latent_distance_count = {
        snr: 0
        for snr in INPUT_SNRS
    }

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

            input_snr = batch[
                "input_snr"
            ].to(
                device,
                non_blocking=True
            )

            batch_size = x_input.size(0)

            z_input = model.encode(
                x_input
            )

            reconstruction = model.decode(
                z_input
            )

            z_reference_60 = model.encode(
                x_reference_60
            )

            denoising_loss = denoising_criterion(
                reconstruction,
                x_target_60
            )

            consistency_loss = consistency_criterion(
                z_input,
                z_reference_60
            )

            total_loss = (
                denoising_loss
                + LAMBDA_CONSISTENCY
                * consistency_loss
            )

            latent_distance = torch.linalg.vector_norm(
                z_input - z_reference_60,
                ord=2,
                dim=1
            )

            total_sample_count += batch_size

            total_loss_sum += (
                total_loss.item()
                * batch_size
            )

            denoising_loss_sum += (
                denoising_loss.item()
                * batch_size
            )

            consistency_loss_sum += (
                consistency_loss.item()
                * batch_size
            )

            for snr in INPUT_SNRS:

                snr_mask = (
                    input_snr == snr
                )

                snr_count = int(
                    snr_mask.sum().item()
                )

                if snr_count > 0:
                    latent_distance_sum[snr] += float(
                        latent_distance[
                            snr_mask
                        ].sum().item()
                    )

                    latent_distance_count[snr] += (
                        snr_count
                    )

    average_latent_distance = {}

    for snr in INPUT_SNRS:

        if latent_distance_count[snr] > 0:
            average_latent_distance[snr] = (
                latent_distance_sum[snr]
                / latent_distance_count[snr]
            )
        else:
            average_latent_distance[snr] = (
                np.nan
            )

    return {
        "total_loss": (
            total_loss_sum
            / total_sample_count
        ),

        "denoising_loss": (
            denoising_loss_sum
            / total_sample_count
        ),

        "consistency_loss": (
            consistency_loss_sum
            / total_sample_count
        ),

        "latent_distance": (
            average_latent_distance
        ),
    }


# ============================================================
# 16. 保存最佳模型
# ============================================================

def save_best_checkpoint(
    model,
    optimizer,
    scheduler,
    epoch,
    val_loss,
    feature_names
):
    """
    保存当前最佳完整模型。
    """

    checkpoint_path = os.path.join(
        OUTPUT_DIR,
        "best_denoising_autoencoder.pth"
    )

    checkpoint = {
        "epoch": epoch,

        "model_state_dict": (
            model.state_dict()
        ),

        "encoder_state_dict": (
            model.encoder.state_dict()
        ),

        "decoder_state_dict": (
            model.decoder.state_dict()
        ),

        "optimizer_state_dict": (
            optimizer.state_dict()
        ),

        "scheduler_state_dict": (
            scheduler.state_dict()
        ),

        "best_val_loss": val_loss,

        "input_dim": INPUT_DIM,
        "latent_dim": LATENT_DIM,
        "dropout": DROPOUT,

        "lambda_consistency": (
            LAMBDA_CONSISTENCY
        ),

        "huber_delta": HUBER_DELTA,

        "feature_names": list(
            feature_names
        ),
    }

    torch.save(
        checkpoint,
        checkpoint_path
    )

    return checkpoint_path


# ============================================================
# 17. 正式训练
# ============================================================

def train_model(
    model,
    train_loader,
    val_loader,
    device,
    feature_names
):
    """
    训练模型并根据验证集总损失保存最佳模型。
    """

    denoising_criterion = nn.HuberLoss(
        delta=HUBER_DELTA,
        reduction="mean"
    )

    consistency_criterion = nn.MSELoss(
        reduction="mean"
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY
    )

    scheduler = (
        torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode="min",
            factor=SCHEDULER_FACTOR,
            patience=SCHEDULER_PATIENCE,
            min_lr=MIN_LEARNING_RATE
        )
    )

    history = []

    best_val_loss = np.inf
    best_epoch = 0

    early_stopping_counter = 0

    best_state_dict = None
    best_checkpoint_path = None

    history_csv_path = os.path.join(
        OUTPUT_DIR,
        "training_history.csv"
    )

    print("\n开始训练：")
    print(
        f"最多训练轮数：{NUM_EPOCHS}"
    )
    print(
        f"早停耐心值：{EARLY_STOPPING_PATIENCE}"
    )
    print(
        f"一致性损失权重：{LAMBDA_CONSISTENCY}"
    )

    for epoch in range(
        1,
        NUM_EPOCHS + 1
    ):

        current_lr = optimizer.param_groups[
            0
        ]["lr"]

        train_result = train_one_epoch(
            model=model,
            loader=train_loader,
            optimizer=optimizer,
            denoising_criterion=(
                denoising_criterion
            ),
            consistency_criterion=(
                consistency_criterion
            ),
            device=device
        )

        val_result = validate_one_epoch(
            model=model,
            loader=val_loader,
            denoising_criterion=(
                denoising_criterion
            ),
            consistency_criterion=(
                consistency_criterion
            ),
            device=device
        )

        row = {
            "epoch": epoch,

            "learning_rate": current_lr,

            "train_total_loss": (
                train_result["total_loss"]
            ),

            "train_denoising_loss": (
                train_result[
                    "denoising_loss"
                ]
            ),

            "train_consistency_loss": (
                train_result[
                    "consistency_loss"
                ]
            ),

            "val_total_loss": (
                val_result["total_loss"]
            ),

            "val_denoising_loss": (
                val_result[
                    "denoising_loss"
                ]
            ),

            "val_consistency_loss": (
                val_result[
                    "consistency_loss"
                ]
            ),

            "val_latent_distance_0dB": (
                val_result[
                    "latent_distance"
                ][0]
            ),

            "val_latent_distance_15dB": (
                val_result[
                    "latent_distance"
                ][15]
            ),

            "val_latent_distance_30dB": (
                val_result[
                    "latent_distance"
                ][30]
            ),

            "val_latent_distance_60dB": (
                val_result[
                    "latent_distance"
                ][60]
            ),
        }

        history.append(row)

        history_df = pd.DataFrame(
            history
        )

        history_df.to_csv(
            history_csv_path,
            index=False,
            encoding="utf-8-sig"
        )

        print(
            f"Epoch [{epoch:03d}/{NUM_EPOCHS}] "
            f"LR={current_lr:.2e} | "
            f"Train={train_result['total_loss']:.6f} | "
            f"Val={val_result['total_loss']:.6f} | "
            f"Den={val_result['denoising_loss']:.6f} | "
            f"Con={val_result['consistency_loss']:.6f}"
        )

        scheduler.step(
            val_result["total_loss"]
        )

        improved = (
            val_result["total_loss"]
            < best_val_loss - MIN_IMPROVEMENT
        )

        if improved:

            best_val_loss = (
                val_result["total_loss"]
            )

            best_epoch = epoch

            early_stopping_counter = 0

            best_state_dict = copy.deepcopy(
                model.state_dict()
            )

            best_checkpoint_path = (
                save_best_checkpoint(
                    model=model,
                    optimizer=optimizer,
                    scheduler=scheduler,
                    epoch=epoch,
                    val_loss=best_val_loss,
                    feature_names=feature_names
                )
            )

            print(
                "  → 验证损失下降，"
                "已保存最佳模型。"
            )

        else:

            early_stopping_counter += 1

            print(
                "  → 验证损失未下降，"
                f"早停计数："
                f"{early_stopping_counter}/"
                f"{EARLY_STOPPING_PATIENCE}"
            )

        if (
            early_stopping_counter
            >= EARLY_STOPPING_PATIENCE
        ):
            print(
                "\n触发早停：验证损失连续"
                f"{EARLY_STOPPING_PATIENCE}"
                "轮未改善。"
            )
            break

    if best_state_dict is None:
        raise RuntimeError(
            "训练过程中没有保存到有效模型。"
        )

    model.load_state_dict(
        best_state_dict
    )

    print("\n训练完成：")
    print(f"最佳轮次：{best_epoch}")
    print(
        f"最佳验证总损失："
        f"{best_val_loss:.8f}"
    )

    return {
        "history": pd.DataFrame(history),
        "best_epoch": best_epoch,
        "best_val_loss": best_val_loss,
        "best_checkpoint_path": (
            best_checkpoint_path
        ),
    }


# ============================================================
# 18. 保存独立编码器和解码器
# ============================================================

def save_separate_model_parts(
    model,
    best_epoch,
    best_val_loss,
    feature_names
):
    """
    单独保存编码器和通用去噪解码器。
    """

    encoder_path = os.path.join(
        OUTPUT_DIR,
        "best_encoder.pth"
    )

    decoder_path = os.path.join(
        OUTPUT_DIR,
        "best_clean_decoder.pth"
    )

    torch.save(
        {
            "encoder_state_dict": (
                model.encoder.state_dict()
            ),

            "input_dim": INPUT_DIM,
            "latent_dim": LATENT_DIM,

            "feature_names": list(
                feature_names
            ),

            "best_epoch": best_epoch,

            "best_val_loss": (
                best_val_loss
            ),
        },
        encoder_path
    )

    torch.save(
        {
            "decoder_state_dict": (
                model.decoder.state_dict()
            ),

            "latent_dim": LATENT_DIM,
            "output_dim": INPUT_DIM,

            "feature_names": list(
                feature_names
            ),

            "best_epoch": best_epoch,

            "best_val_loss": (
                best_val_loss
            ),
        },
        decoder_path
    )

    return encoder_path, decoder_path


# ============================================================
# 19. 最佳模型验证集推理
# ============================================================

def evaluate_validation_set(
    model,
    val_loader,
    device
):
    """
    使用最佳模型获取验证集全部重构结果。
    """

    model.eval()

    input_list = []
    target_list = []
    reconstruction_list = []

    z_input_list = []
    z_reference_list = []

    snr_list = []
    base_id_list = []
    label_list = []

    with torch.no_grad():

        for batch in val_loader:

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

            z_reference = model.encode(
                x_reference_60
            )

            input_list.append(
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
                z_reference.cpu().numpy()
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

            label_list.append(
                batch[
                    "label_14"
                ].numpy()
            )

    results = {
        "x_input": np.concatenate(
            input_list,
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
            label_list,
            axis=0
        ),
    }

    results["latent_distance"] = np.linalg.norm(
        results["z_input"]
        - results["z_reference_60"],
        axis=1
    )

    results["sample_mae"] = np.mean(
        np.abs(
            results["reconstruction"]
            - results["x_target_60"]
        ),
        axis=1
    )

    results["sample_rmse"] = np.sqrt(
        np.mean(
            (
                results["reconstruction"]
                - results["x_target_60"]
            ) ** 2,
            axis=1
        )
    )

    return results


# ============================================================
# 20. 计算分SNR指标
# ============================================================

def calculate_validation_metrics(
    results,
    feature_names
):
    """
    分别计算0、15、30、60 dB验证指标。
    """

    metric_records = []
    feature_mae_records = []
    sample_error_records = []

    for snr in INPUT_SNRS:

        mask = (
            results["input_snr"] == snr
        )

        target = results[
            "x_target_60"
        ][mask]

        reconstruction = results[
            "reconstruction"
        ][mask]

        error = (
            reconstruction - target
        )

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

        target_mean = np.mean(
            target
        )

        sse = np.sum(
            error ** 2
        )

        sst = np.sum(
            (
                target - target_mean
            ) ** 2
        )

        if sst > 0:
            r2 = float(
                1.0 - sse / sst
            )
        else:
            r2 = np.nan

        latent_values = results[
            "latent_distance"
        ][mask]

        metric_records.append({
            "input_snr": snr,
            "target_snr": 60,
            "sample_count": int(
                mask.sum()
            ),
            "MAE": mae,
            "RMSE": rmse,
            "R2": r2,
            "latent_distance_mean": float(
                np.mean(latent_values)
            ),
            "latent_distance_std": float(
                np.std(latent_values)
            ),
        })

        feature_mae = np.mean(
            np.abs(error),
            axis=0
        )

        for feature_index, feature_name in enumerate(
            feature_names
        ):
            feature_mae_records.append({
                "input_snr": snr,
                "feature_index": feature_index,
                "feature_name": feature_name,
                "feature_MAE": float(
                    feature_mae[
                        feature_index
                    ]
                ),
            })

    for index in range(
        len(results["input_snr"])
    ):
        sample_error_records.append({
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
            "label_14": int(
                results[
                    "label_14"
                ][index]
            ),
            "sample_MAE": float(
                results[
                    "sample_mae"
                ][index]
            ),
            "sample_RMSE": float(
                results[
                    "sample_rmse"
                ][index]
            ),
            "latent_distance": float(
                results[
                    "latent_distance"
                ][index]
            ),
        })

    return (
        pd.DataFrame(metric_records),
        pd.DataFrame(feature_mae_records),
        pd.DataFrame(sample_error_records)
    )


# ============================================================
# 21. 绘图：训练总览（总损失 + 学习率）
# ============================================================

def plot_training_overview(history, best_epoch, best_val_loss):
    output_paths = []

    for lang in ["zh", "en"]:
        figure, ax1 = plt.subplots(figsize=(10, 6))

        if lang == "zh":
            title = "去噪自编码器训练总览"
            x_label = "训练轮次"
            y1_label = "总损失"
            y2_label = "学习率"
            train_label = "训练总损失"
            val_label = "验证总损失"
            lr_label = "学习率"
            best_label = f"最佳轮次={best_epoch}\n最佳验证损失={best_val_loss:.6f}"
        else:
            title = "Training Overview of Denoising Autoencoder"
            x_label = "Epoch"
            y1_label = "Total Loss"
            y2_label = "Learning Rate"
            train_label = "Train Total Loss"
            val_label = "Validation Total Loss"
            lr_label = "Learning Rate"
            best_label = f"Best Epoch={best_epoch}\nBest Val Loss={best_val_loss:.6f}"

        ax1.plot(
            history["epoch"],
            history["train_total_loss"],
            linewidth=2.0,
            label=train_label
        )
        ax1.plot(
            history["epoch"],
            history["val_total_loss"],
            linewidth=2.0,
            linestyle="--",
            label=val_label
        )
        ax1.set_xlabel(x_label)
        ax1.set_ylabel(y1_label)
        ax1.grid(alpha=0.3)

        ax1.axvline(
            best_epoch,
            linestyle=":",
            linewidth=1.5
        )
        ax1.scatter(
            [best_epoch],
            [best_val_loss],
            s=50,
            zorder=5
        )
        ax1.text(
            best_epoch,
            best_val_loss,
            "  " + best_label,
            fontsize=9,
            va="bottom"
        )

        ax2 = ax1.twinx()
        ax2.plot(
            history["epoch"],
            history["learning_rate"],
            linewidth=1.8,
            linestyle="-.",
            label=lr_label
        )
        ax2.set_ylabel(y2_label)
        ax2.ticklabel_format(axis="y", style="scientific", scilimits=(0, 0))

        lines1, labels1 = ax1.get_legend_handles_labels()
        lines2, labels2 = ax2.get_legend_handles_labels()
        ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper right")

        ax1.set_title(title)

        output_paths.append(
            finalize_and_save(
                figure,
                "01_training_overview.png",
                lang
            )
        )

    return output_paths


# ============================================================
# 22. 绘图：损失分量（去噪损失 + 一致性损失，双纵轴）
# ============================================================

def plot_loss_components_enhanced(history, best_epoch):
    output_paths = []

    for lang in ["zh", "en"]:
        figure, ax1 = plt.subplots(figsize=(10, 6))

        if lang == "zh":
            title = "去噪损失与潜在一致性损失变化"
            x_label = "训练轮次"
            y1_label = "去噪重构损失"
            y2_label = "一致性损失"
            train_den_label = "训练去噪损失"
            val_den_label = "验证去噪损失"
            train_con_label = "训练一致性损失"
            val_con_label = "验证一致性损失"
        else:
            title = "Denoising Loss and Latent Consistency Loss"
            x_label = "Epoch"
            y1_label = "Denoising Reconstruction Loss"
            y2_label = "Consistency Loss"
            train_den_label = "Train Denoising Loss"
            val_den_label = "Validation Denoising Loss"
            train_con_label = "Train Consistency Loss"
            val_con_label = "Validation Consistency Loss"

        ax1.plot(
            history["epoch"],
            history["train_denoising_loss"],
            linewidth=2.0,
            label=train_den_label
        )
        ax1.plot(
            history["epoch"],
            history["val_denoising_loss"],
            linewidth=2.0,
            linestyle="--",
            label=val_den_label
        )
        ax1.set_xlabel(x_label)
        ax1.set_ylabel(y1_label)
        ax1.grid(alpha=0.3)

        ax2 = ax1.twinx()
        ax2.plot(
            history["epoch"],
            history["train_consistency_loss"],
            linewidth=1.8,
            label=train_con_label
        )
        ax2.plot(
            history["epoch"],
            history["val_consistency_loss"],
            linewidth=1.8,
            linestyle="--",
            label=val_con_label
        )
        ax2.set_ylabel(y2_label)

        ax1.axvline(best_epoch, linestyle=":", linewidth=1.5)

        lines1, labels1 = ax1.get_legend_handles_labels()
        lines2, labels2 = ax2.get_legend_handles_labels()
        ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper right")

        ax1.set_title(title)

        output_paths.append(
            finalize_and_save(
                figure,
                "02_loss_components_dual_axis.png",
                lang
            )
        )

    return output_paths


# ============================================================
# 23. 绘图：潜在距离历史 + 验证总损失
# ============================================================

def plot_latent_distance_history_enhanced(history, best_epoch):
    output_paths = []

    for lang in ["zh", "en"]:
        figure, ax1 = plt.subplots(figsize=(10, 6))

        if lang == "zh":
            title = "不同输入SNR潜在距离变化及验证总损失"
            x_label = "训练轮次"
            y1_label = "平均潜在距离"
            y2_label = "验证总损失"
            val_loss_label = "验证总损失"
        else:
            title = "Latent Distance Evolution and Validation Total Loss"
            x_label = "Epoch"
            y1_label = "Mean Latent Distance"
            y2_label = "Validation Total Loss"
            val_loss_label = "Validation Total Loss"

        for snr in INPUT_SNRS:
            ax1.plot(
                history["epoch"],
                history[f"val_latent_distance_{snr}dB"],
                linewidth=2.0,
                label=f"{snr} dB"
            )

        ax1.set_xlabel(x_label)
        ax1.set_ylabel(y1_label)
        ax1.grid(alpha=0.3)

        ax2 = ax1.twinx()
        ax2.plot(
            history["epoch"],
            history["val_total_loss"],
            linewidth=2.0,
            linestyle="--",
            label=val_loss_label
        )
        ax2.set_ylabel(y2_label)

        ax1.axvline(best_epoch, linestyle=":", linewidth=1.5)

        lines1, labels1 = ax1.get_legend_handles_labels()
        lines2, labels2 = ax2.get_legend_handles_labels()
        ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper right")

        ax1.set_title(title)

        output_paths.append(
            finalize_and_save(
                figure,
                "03_latent_distance_and_val_loss.png",
                lang
            )
        )

    return output_paths


# ============================================================
# 24. 绘图：验证集综合指标（柱状图 + 折线图）
# ============================================================

def plot_validation_metrics_combo(metrics_df):
    output_paths = []

    snr_labels = [f"{int(s)} dB" for s in metrics_df["input_snr"]]
    x = np.arange(len(snr_labels))
    width = 0.28

    mae_values = metrics_df["MAE"].to_numpy()
    rmse_values = metrics_df["RMSE"].to_numpy()
    r2_values = metrics_df["R2"].to_numpy()
    latent_values = metrics_df["latent_distance_mean"].to_numpy()

    for lang in ["zh", "en"]:
        figure, ax1 = plt.subplots(figsize=(10, 6))

        if lang == "zh":
            title = "验证集不同输入SNR下的综合性能指标"
            x_label = "输入信噪比"
            y1_label = "误差指标"
            y2_label = "R² / 平均潜在距离"
            mae_label = "MAE"
            rmse_label = "RMSE"
            r2_label = "R²"
            latent_label = "平均潜在距离"
        else:
            title = "Comprehensive Validation Metrics under Different Input SNRs"
            x_label = "Input SNR"
            y1_label = "Error Metrics"
            y2_label = "R² / Mean Latent Distance"
            mae_label = "MAE"
            rmse_label = "RMSE"
            r2_label = "R²"
            latent_label = "Mean Latent Distance"

        bars1 = ax1.bar(
            x - width / 2,
            mae_values,
            width=width,
            label=mae_label
        )
        bars2 = ax1.bar(
            x + width / 2,
            rmse_values,
            width=width,
            label=rmse_label
        )

        ax1.set_xlabel(x_label)
        ax1.set_ylabel(y1_label)
        ax1.set_xticks(x)
        ax1.set_xticklabels(snr_labels)
        ax1.grid(axis="y", alpha=0.3)

        ax2 = ax1.twinx()
        ax2.plot(
            x,
            r2_values,
            marker="o",
            linewidth=2.0,
            label=r2_label
        )
        ax2.plot(
            x,
            latent_values,
            marker="s",
            linewidth=2.0,
            linestyle="--",
            label=latent_label
        )
        ax2.set_ylabel(y2_label)

        for bars in [bars1, bars2]:
            for bar in bars:
                h = bar.get_height()
                ax1.text(
                    bar.get_x() + bar.get_width() / 2,
                    h,
                    f"{h:.4f}",
                    ha="center",
                    va="bottom",
                    fontsize=8
                )

        for xi, yi in zip(x, r2_values):
            ax2.text(xi, yi, f"{yi:.4f}", fontsize=8, ha="center", va="bottom")

        for xi, yi in zip(x, latent_values):
            ax2.text(xi, yi, f"{yi:.4f}", fontsize=8, ha="center", va="top")

        lines1, labels1 = ax1.get_legend_handles_labels()
        lines2, labels2 = ax2.get_legend_handles_labels()
        ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper center", ncol=4)

        ax1.set_title(title)

        output_paths.append(
            finalize_and_save(
                figure,
                "04_validation_metrics_combo.png",
                lang
            )
        )

    return output_paths


# ============================================================
# 25. 绘图：潜在距离分布（箱线图 + 均值折线）
# ============================================================

def plot_latent_distance_distribution(results):
    output_paths = []

    grouped_values = []
    means = []

    for snr in INPUT_SNRS:
        mask = results["input_snr"] == snr
        vals = results["latent_distance"][mask]
        grouped_values.append(vals)
        means.append(np.mean(vals))

    x = np.arange(1, len(INPUT_SNRS) + 1)

    for lang in ["zh", "en"]:
        figure, axis = plt.subplots(figsize=(9, 6))

        axis.boxplot(
            grouped_values,
            tick_labels=[f"{snr} dB" for snr in INPUT_SNRS],
            showfliers=False,
            patch_artist=False
        )

        axis.plot(
            x,
            means,
            marker="o",
            linewidth=2.0,
            label="均值" if lang == "zh" else "Mean"
        )

        if lang == "zh":
            axis.set_title("不同输入SNR下潜在距离分布")
            axis.set_xlabel("输入信噪比")
            axis.set_ylabel("潜在欧氏距离")
        else:
            axis.set_title("Distribution of Latent Distances under Different Input SNRs")
            axis.set_xlabel("Input SNR")
            axis.set_ylabel("Latent Euclidean Distance")

        axis.grid(axis="y", alpha=0.3)
        axis.legend()

        for xi, yi in zip(x, means):
            axis.text(xi, yi, f"{yi:.4f}", ha="center", va="bottom", fontsize=8)

        output_paths.append(
            finalize_and_save(
                figure,
                "05_latent_distance_distribution.png",
                lang
            )
        )

    return output_paths


# ============================================================
# 26. 绘图：各特征MAE热力图
# ============================================================

def plot_feature_mae_heatmap_enhanced(feature_mae_df, feature_names):
    output_paths = []

    matrix = np.zeros((len(INPUT_SNRS), INPUT_DIM), dtype=np.float64)

    for row_index, snr in enumerate(INPUT_SNRS):
        current = feature_mae_df[
            feature_mae_df["input_snr"] == snr
        ].sort_values("feature_index")

        matrix[row_index] = current["feature_MAE"].to_numpy()

    tick_step = 4
    tick_positions = np.arange(0, INPUT_DIM, tick_step)
    tick_labels = [str(feature_names[i]) for i in tick_positions]

    for lang in ["zh", "en"]:
        figure, axis = plt.subplots(figsize=(15, 4.8))

        image = axis.imshow(matrix, aspect="auto")

        axis.set_yticks(np.arange(len(INPUT_SNRS)))
        axis.set_yticklabels([f"{snr} dB" for snr in INPUT_SNRS])

        axis.set_xticks(tick_positions)
        axis.set_xticklabels(tick_labels, rotation=45, ha="right")

        if lang == "zh":
            axis.set_title("不同SNR下各输入特征的重构MAE热力图")
            axis.set_xlabel("输入特征")
            axis.set_ylabel("输入信噪比")
            cbar_label = "特征MAE"
        else:
            axis.set_title("Heatmap of Reconstruction MAE for Input Features under Different SNRs")
            axis.set_xlabel("Input Feature")
            axis.set_ylabel("Input SNR")
            cbar_label = "Feature MAE"

        cbar = figure.colorbar(image, ax=axis)
        cbar.set_label(cbar_label)

        output_paths.append(
            finalize_and_save(
                figure,
                "06_feature_mae_heatmap.png",
                lang
            )
        )

    return output_paths


# ============================================================
# 27. 绘图：代表性样本重构图
# ============================================================

def plot_representative_reconstructions_enhanced(results):
    output_paths = []

    feature_index = np.arange(INPUT_DIM)

    for snr in INPUT_SNRS:
        mask_indices = np.where(results["input_snr"] == snr)[0]

        current_mae = results["sample_mae"][mask_indices]
        median_mae = np.median(current_mae)

        local_index = int(np.argmin(np.abs(current_mae - median_mae)))
        selected_index = int(mask_indices[local_index])

        x_input = results["x_input"][selected_index]
        target = results["x_target_60"][selected_index]
        reconstruction = results["reconstruction"][selected_index]

        base_id = int(results["base_sample_id"][selected_index])
        sample_mae = float(results["sample_mae"][selected_index])
        sample_rmse = float(results["sample_rmse"][selected_index])
        latent_distance = float(results["latent_distance"][selected_index])

        input_abs_error = np.abs(x_input - target)
        recon_abs_error = np.abs(reconstruction - target)

        for lang in ["zh", "en"]:
            figure, axes = plt.subplots(2, 1, figsize=(12, 8), sharex=True)

            if lang == "zh":
                title_1 = (
                    f"{snr} dB代表性样本重构对比 "
                    f"(Base ID={base_id}, MAE={sample_mae:.4f}, "
                    f"RMSE={sample_rmse:.4f}, Latent={latent_distance:.4f})"
                )
                label_input = f"{snr} dB输入"
                label_target = "60 dB目标"
                label_recon = "模型重构"
                label_err1 = "输入绝对误差"
                label_err2 = "重构绝对误差"
                x_label = "特征编号"
                y1_label = "标准化特征值"
                y2_label = "绝对误差"
            else:
                title_1 = (
                    f"Representative Reconstruction at {snr} dB "
                    f"(Base ID={base_id}, MAE={sample_mae:.4f}, "
                    f"RMSE={sample_rmse:.4f}, Latent={latent_distance:.4f})"
                )
                label_input = f"{snr} dB Input"
                label_target = "60 dB Target"
                label_recon = "Model Reconstruction"
                label_err1 = "Input Absolute Error"
                label_err2 = "Reconstruction Absolute Error"
                x_label = "Feature Index"
                y1_label = "Standardized Feature Value"
                y2_label = "Absolute Error"

            axes[0].plot(feature_index, x_input, linewidth=1.8, label=label_input)
            axes[0].plot(feature_index, target, linewidth=1.8, label=label_target)
            axes[0].plot(feature_index, reconstruction, linewidth=1.8, linestyle="--", label=label_recon)
            axes[0].set_ylabel(y1_label)
            axes[0].set_title(title_1)
            axes[0].grid(alpha=0.3)
            axes[0].legend()

            axes[1].plot(feature_index, input_abs_error, linewidth=1.8, label=label_err1)
            axes[1].plot(feature_index, recon_abs_error, linewidth=1.8, linestyle="--", label=label_err2)
            axes[1].set_xlabel(x_label)
            axes[1].set_ylabel(y2_label)
            axes[1].grid(alpha=0.3)
            axes[1].legend()

            file_name = f"07_reconstruction_example_{snr}dB.png"
            output_paths.append(
                finalize_and_save(
                    figure,
                    file_name,
                    lang
                )
            )

    return output_paths


# ============================================================
# 29. 保存验证结果
# ============================================================

def save_validation_results(
    results,
    metrics_df,
    feature_mae_df,
    sample_error_df
):
    """
    保存验证集指标和完整重构结果。
    """

    metrics_excel_path = os.path.join(
        OUTPUT_DIR,
        "validation_metrics.xlsx"
    )

    with pd.ExcelWriter(
        metrics_excel_path,
        engine="openpyxl"
    ) as writer:

        metrics_df.to_excel(
            writer,
            sheet_name="分SNR指标",
            index=False
        )

        feature_mae_df.to_excel(
            writer,
            sheet_name="各特征MAE",
            index=False
        )

        sample_error_df.to_excel(
            writer,
            sheet_name="各样本误差",
            index=False
        )

    result_npz_path = os.path.join(
        OUTPUT_DIR,
        "validation_reconstruction_results.npz"
    )

    np.savez_compressed(
        result_npz_path,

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

        latent_distance=results[
            "latent_distance"
        ],

        sample_mae=results[
            "sample_mae"
        ],

        sample_rmse=results[
            "sample_rmse"
        ],
    )

    return (
        metrics_excel_path,
        result_npz_path
    )


# ============================================================
# 30. 保存配置
# ============================================================

def save_training_config(
    device,
    parameter_count,
    best_epoch,
    best_val_loss
):
    """
    保存本次训练参数。
    """

    config_path = os.path.join(
        OUTPUT_DIR,
        "stage5_config.json"
    )

    config = {
        "standardized_data_path": (
            STANDARDIZED_DATA_PATH
        ),

        "pair_index_path": (
            PAIR_INDEX_PATH
        ),

        "device": str(device),

        "input_dim": INPUT_DIM,
        "latent_dim": LATENT_DIM,

        "trainable_parameter_count": (
            int(parameter_count)
        ),

        "batch_size": BATCH_SIZE,
        "maximum_epochs": NUM_EPOCHS,

        "learning_rate": (
            LEARNING_RATE
        ),

        "weight_decay": (
            WEIGHT_DECAY
        ),

        "dropout": DROPOUT,

        "huber_delta": HUBER_DELTA,

        "lambda_consistency": (
            LAMBDA_CONSISTENCY
        ),

        "scheduler": (
            "ReduceLROnPlateau"
        ),

        "scheduler_factor": (
            SCHEDULER_FACTOR
        ),

        "scheduler_patience": (
            SCHEDULER_PATIENCE
        ),

        "early_stopping_patience": (
            EARLY_STOPPING_PATIENCE
        ),

        "mask_probability": (
            MASK_PROBABILITY
        ),

        "gaussian_noise_std": (
            GAUSSIAN_NOISE_STD
        ),

        "best_epoch": int(
            best_epoch
        ),

        "best_val_loss": float(
            best_val_loss
        ),

        "test_set_used": False,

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

    return config_path


# ============================================================
# 31. 主函数
# ============================================================

def main():

    print("=" * 80)
    print("第五步：训练多SNR去噪自编码器")
    print("=" * 80)

    set_random_seed(
        RANDOM_SEED
    )

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    ensure_plot_dirs()

    # --------------------------------------------------------
    # 1. 读取和检查数据
    # --------------------------------------------------------

    print("\n[1/8] 读取第三步和第四步结果")

    data = load_data()

    print("\n[2/8] 检查数据结构")

    validate_data(
        data
    )

    # --------------------------------------------------------
    # 2. 创建DataLoader
    # --------------------------------------------------------

    print("\n[3/8] 创建训练与验证DataLoader")

    (
        train_dataset,
        val_dataset,
        train_loader,
        val_loader
    ) = create_dataloaders(
        data
    )

    print(
        f"训练集数据对：{len(train_dataset)}"
    )

    print(
        f"验证集数据对：{len(val_dataset)}"
    )

    print(
        f"训练批次数：{len(train_loader)}"
    )

    print(
        f"验证批次数：{len(val_loader)}"
    )

    # --------------------------------------------------------
    # 3. 创建模型
    # --------------------------------------------------------

    print("\n[4/8] 创建去噪自编码器")

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    model = DenoisingAutoencoder(
        input_dim=INPUT_DIM,
        latent_dim=LATENT_DIM,
        dropout=DROPOUT
    ).to(device)

    parameter_count = (
        count_trainable_parameters(
            model
        )
    )

    print(f"训练设备：{device}")
    print(
        f"可训练参数数量：{parameter_count}"
    )

    print("\n模型结构：")
    print(model)

    summary_path = save_model_summary(
        model,
        device
    )

    # --------------------------------------------------------
    # 4. 训练
    # --------------------------------------------------------

    print("\n[5/8] 开始模型训练")

    training_result = train_model(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        device=device,
        feature_names=data[
            "feature_names"
        ]
    )

    history = training_result[
        "history"
    ]

    best_epoch = training_result[
        "best_epoch"
    ]

    best_val_loss = training_result[
        "best_val_loss"
    ]

    encoder_path, decoder_path = (
        save_separate_model_parts(
            model=model,
            best_epoch=best_epoch,
            best_val_loss=best_val_loss,
            feature_names=data[
                "feature_names"
            ]
        )
    )

    # --------------------------------------------------------
    # 5. 绘制训练曲线
    # --------------------------------------------------------

    print("\n[6/8] 生成训练过程图")

    plot_paths = []

    plot_paths.extend(
        plot_training_overview(
            history=history,
            best_epoch=best_epoch,
            best_val_loss=best_val_loss
        )
    )

    plot_paths.extend(
        plot_loss_components_enhanced(
            history=history,
            best_epoch=best_epoch
        )
    )

    plot_paths.extend(
        plot_latent_distance_history_enhanced(
            history=history,
            best_epoch=best_epoch
        )
    )

    # --------------------------------------------------------
    # 6. 最佳模型验证
    # --------------------------------------------------------

    print("\n[7/8] 使用最佳模型评估验证集")

    validation_results = (
        evaluate_validation_set(
            model=model,
            val_loader=val_loader,
            device=device
        )
    )

    (
        metrics_df,
        feature_mae_df,
        sample_error_df
    ) = calculate_validation_metrics(
        results=validation_results,
        feature_names=data[
            "feature_names"
        ]
    )

    print("\n验证集分SNR结果：")
    print(
        metrics_df.to_string(
            index=False
        )
    )

    metrics_excel_path, result_npz_path = (
        save_validation_results(
            results=validation_results,
            metrics_df=metrics_df,
            feature_mae_df=(
                feature_mae_df
            ),
            sample_error_df=(
                sample_error_df
            )
        )
    )

    # --------------------------------------------------------
    # 7. 验证集性能图
    # --------------------------------------------------------

    plot_paths.extend(
        plot_validation_metrics_combo(
            metrics_df=metrics_df
        )
    )

    plot_paths.extend(
        plot_latent_distance_distribution(
            validation_results
        )
    )

    plot_paths.extend(
        plot_feature_mae_heatmap_enhanced(
            feature_mae_df=feature_mae_df,
            feature_names=data["feature_names"]
        )
    )

    plot_paths.extend(
        plot_representative_reconstructions_enhanced(
            validation_results
        )
    )

    # --------------------------------------------------------
    # 8. 保存配置
    # --------------------------------------------------------

    print("\n[8/8] 保存训练配置和结果")

    config_path = save_training_config(
        device=device,
        parameter_count=parameter_count,
        best_epoch=best_epoch,
        best_val_loss=best_val_loss
    )

    print("\n" + "=" * 80)
    print("第五步执行完成")
    print("=" * 80)

    print(f"训练设备：{device}")
    print(f"最佳轮次：{best_epoch}")
    print(
        f"最佳验证总损失："
        f"{best_val_loss:.8f}"
    )

    print("\n模型文件：")
    print(
        "1. "
        f"{training_result['best_checkpoint_path']}"
    )
    print(f"2. {encoder_path}")
    print(f"3. {decoder_path}")

    print("\n训练与验证结果：")
    print(
        f"4. {os.path.join(OUTPUT_DIR, 'training_history.csv')}"
    )
    print(f"5. {metrics_excel_path}")
    print(f"6. {result_npz_path}")
    print(f"7. {summary_path}")
    print(f"8. {config_path}")

    print("\n生成图像：")

    for index, path in enumerate(
        plot_paths,
        start=1
    ):
        print(
            f"{index}. {path}"
        )

    print("\n本步骤未使用测试集。")
    print(
        "下一步将加载最佳模型，"
        "对独立测试集进行最终评价和完整绘图。"
    )


if __name__ == "__main__":
    main()