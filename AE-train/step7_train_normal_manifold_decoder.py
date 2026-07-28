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
    r"C:\Users\袁泽宇\Desktop\denoising_ae_stage3"
    r"\standardized_multisnr_data.npz"
)

BEST_DENOISING_AE_PATH = (
    r"C:\Users\袁泽宇\Desktop\denoising_ae_stage5_training"
    r"\best_denoising_autoencoder.pth"
)

OUTPUT_DIR = (
    r"C:\Users\袁泽宇\Desktop\normal_manifold_stage7"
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

NORMAL_LABEL = 0

INPUT_SNRS = [0, 15, 30, 60]
TARGET_SNR = 60

BATCH_SIZE = 64
NUM_EPOCHS = 200

LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-4

DROPOUT = 0.10
HUBER_DELTA = 1.0

EARLY_STOPPING_PATIENCE = 25
MIN_IMPROVEMENT = 1e-6

SCHEDULER_FACTOR = 0.5
SCHEDULER_PATIENCE = 8
MIN_LEARNING_RATE = 1e-6

NUM_WORKERS = 0
RANDOM_SEED = 42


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
# 5. 读取标准化数据
# ============================================================

def load_standardized_data():

    if not os.path.exists(STANDARDIZED_DATA_PATH):
        raise FileNotFoundError(
            f"找不到标准化数据：\n"
            f"{STANDARDIZED_DATA_PATH}"
        )

    if not os.path.exists(BEST_DENOISING_AE_PATH):
        raise FileNotFoundError(
            f"找不到最佳去噪自编码器：\n"
            f"{BEST_DENOISING_AE_PATH}"
        )

    data = np.load(
        STANDARDIZED_DATA_PATH,
        allow_pickle=True
    )

    required_keys = [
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

    missing_keys = [
        key
        for key in required_keys
        if key not in data.files
    ]

    if missing_keys:
        raise KeyError(
            f"标准化数据缺少变量：{missing_keys}"
        )

    result = {
        "X_60": data[
            "X_60_scaled"
        ].astype(np.float32),

        "X_30": data[
            "X_30_scaled"
        ].astype(np.float32),

        "X_15": data[
            "X_15_scaled"
        ].astype(np.float32),

        "X_0": data[
            "X_0_scaled"
        ].astype(np.float32),

        "train_indices": data[
            "train_indices"
        ].astype(np.int64),

        "val_indices": data[
            "val_indices"
        ].astype(np.int64),

        "test_indices": data[
            "test_indices"
        ].astype(np.int64),

        "label_14": data[
            "label_14"
        ].astype(np.int64),

        "label_4": data[
            "label_4"
        ].astype(np.int64),

        "base_sample_id": data[
            "base_sample_id"
        ].astype(np.int64),

        "feature_names": data[
            "feature_names"
        ].astype(str),
    }

    return result


# ============================================================
# 6. 数据检查
# ============================================================

def validate_data(data):

    print("四组标准化特征：")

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

    if len(data["label_14"]) != 3500:
        raise ValueError(
            "label_14数量不是3500。"
        )

    if len(data["feature_names"]) != INPUT_DIM:
        raise ValueError(
            "特征名称数量不是60。"
        )

    train_normal_indices = data[
        "train_indices"
    ][
        data["label_14"][
            data["train_indices"]
        ] == NORMAL_LABEL
    ]

    val_normal_indices = data[
        "val_indices"
    ][
        data["label_14"][
            data["val_indices"]
        ] == NORMAL_LABEL
    ]

    test_normal_indices = data[
        "test_indices"
    ][
        data["label_14"][
            data["test_indices"]
        ] == NORMAL_LABEL
    ]

    print("\n正常基础样本数量：")
    print(
        f"训练集：{len(train_normal_indices)}"
    )
    print(
        f"验证集：{len(val_normal_indices)}"
    )
    print(
        f"测试集：{len(test_normal_indices)}"
    )

    if len(train_normal_indices) != 200:
        raise ValueError(
            "训练集正常基础样本数量不是200。"
        )

    if len(val_normal_indices) != 25:
        raise ValueError(
            "验证集正常基础样本数量不是25。"
        )

    if len(test_normal_indices) != 25:
        raise ValueError(
            "测试集正常基础样本数量不是25。"
        )

    return (
        train_normal_indices,
        val_normal_indices,
        test_normal_indices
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
# 8. 加载预训练编码器和通用解码器
# ============================================================

def load_pretrained_models(device):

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

    try:
        checkpoint = torch.load(
            BEST_DENOISING_AE_PATH,
            map_location=device,
            weights_only=False
        )
    except TypeError:
        checkpoint = torch.load(
            BEST_DENOISING_AE_PATH,
            map_location=device
        )

    if "encoder_state_dict" not in checkpoint:
        raise KeyError(
            "最佳模型中缺少encoder_state_dict。"
        )

    if "decoder_state_dict" not in checkpoint:
        raise KeyError(
            "最佳模型中缺少decoder_state_dict。"
        )

    encoder.load_state_dict(
        checkpoint["encoder_state_dict"]
    )

    clean_decoder.load_state_dict(
        checkpoint["decoder_state_dict"]
    )

    # 冻结共享编码器
    for parameter in encoder.parameters():
        parameter.requires_grad = False

    # 通用解码器仅用于对比
    for parameter in clean_decoder.parameters():
        parameter.requires_grad = False

    encoder.eval()
    clean_decoder.eval()

    print("\n预训练模型加载完成：")
    print(
        f"去噪自编码器最佳轮次："
        f"{checkpoint.get('epoch', 'unknown')}"
    )
    print(
        f"最佳验证损失："
        f"{checkpoint.get('best_val_loss', 'unknown')}"
    )
    print("共享编码器已冻结。")
    print("通用去噪解码器只用于对比，不参与训练。")

    return encoder, clean_decoder, checkpoint


# ============================================================
# 9. 正常样本Dataset
# ============================================================

class NormalManifoldDataset(Dataset):

    def __init__(
        self,
        data,
        normal_base_indices
    ):
        super().__init__()

        normal_base_indices = np.asarray(
            normal_base_indices,
            dtype=np.int64
        )

        self.data = data

        self.pair_base_indices = np.repeat(
            normal_base_indices,
            len(INPUT_SNRS)
        )

        self.pair_input_snrs = np.tile(
            np.array(
                INPUT_SNRS,
                dtype=np.int64
            ),
            len(normal_base_indices)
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
        }


# ============================================================
# 10. 创建DataLoader
# ============================================================

def create_dataloaders(
    data,
    train_normal_indices,
    val_normal_indices
):

    train_dataset = NormalManifoldDataset(
        data=data,
        normal_base_indices=train_normal_indices
    )

    val_dataset = NormalManifoldDataset(
        data=data,
        normal_base_indices=val_normal_indices
    )

    generator = torch.Generator()

    generator.manual_seed(
        RANDOM_SEED
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=NUM_WORKERS,
        pin_memory=torch.cuda.is_available(),
        drop_last=False,
        generator=generator
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=torch.cuda.is_available(),
        drop_last=False
    )

    return (
        train_dataset,
        val_dataset,
        train_loader,
        val_loader
    )


# ============================================================
# 11. 单轮训练
# ============================================================

def train_one_epoch(
    encoder,
    normal_decoder,
    loader,
    optimizer,
    criterion,
    device
):

    encoder.eval()
    normal_decoder.train()

    total_loss = 0.0
    total_count = 0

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

        optimizer.zero_grad(
            set_to_none=True
        )

        # 编码器冻结，不建立梯度图
        with torch.no_grad():
            z = encoder(
                x_input
            )

        reconstruction = normal_decoder(
            z
        )

        loss = criterion(
            reconstruction,
            x_target_60
        )

        loss.backward()

        optimizer.step()

        batch_size = x_input.size(0)

        total_loss += (
            loss.item() * batch_size
        )

        total_count += batch_size

    return total_loss / total_count


# ============================================================
# 12. 单轮验证
# ============================================================

def validate_one_epoch(
    encoder,
    normal_decoder,
    loader,
    criterion,
    device
):

    encoder.eval()
    normal_decoder.eval()

    total_loss = 0.0
    total_count = 0

    snr_loss_sum = {
        snr: 0.0
        for snr in INPUT_SNRS
    }

    snr_count = {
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

            input_snr = batch[
                "input_snr"
            ].to(
                device,
                non_blocking=True
            )

            z = encoder(
                x_input
            )

            reconstruction = normal_decoder(
                z
            )

            loss = criterion(
                reconstruction,
                x_target_60
            )

            batch_size = x_input.size(0)

            total_loss += (
                loss.item() * batch_size
            )

            total_count += batch_size

            sample_loss = torch.mean(
                torch.abs(
                    reconstruction
                    - x_target_60
                ),
                dim=1
            )

            for snr in INPUT_SNRS:

                mask = (
                    input_snr == snr
                )

                count = int(
                    mask.sum().item()
                )

                if count > 0:
                    snr_loss_sum[snr] += float(
                        sample_loss[
                            mask
                        ].sum().item()
                    )

                    snr_count[snr] += count

    snr_mae = {}

    for snr in INPUT_SNRS:

        if snr_count[snr] > 0:
            snr_mae[snr] = (
                snr_loss_sum[snr]
                / snr_count[snr]
            )
        else:
            snr_mae[snr] = np.nan

    return {
        "loss": total_loss / total_count,
        "snr_mae": snr_mae,
    }


# ============================================================
# 13. 保存最佳正常流形解码器
# ============================================================

def save_best_model(
    encoder,
    normal_decoder,
    optimizer,
    scheduler,
    epoch,
    val_loss,
    feature_names
):

    standalone_path = os.path.join(
        OUTPUT_DIR,
        "best_normal_manifold_decoder.pth"
    )

    combined_path = os.path.join(
        OUTPUT_DIR,
        "best_normal_manifold_model.pth"
    )

    torch.save(
        {
            "normal_decoder_state_dict": (
                normal_decoder.state_dict()
            ),

            "latent_dim": LATENT_DIM,
            "output_dim": INPUT_DIM,
            "dropout": DROPOUT,

            "best_epoch": epoch,
            "best_val_loss": val_loss,

            "feature_names": list(
                feature_names
            ),
        },
        standalone_path
    )

    torch.save(
        {
            "encoder_state_dict": (
                encoder.state_dict()
            ),

            "normal_decoder_state_dict": (
                normal_decoder.state_dict()
            ),

            "optimizer_state_dict": (
                optimizer.state_dict()
            ),

            "scheduler_state_dict": (
                scheduler.state_dict()
            ),

            "input_dim": INPUT_DIM,
            "latent_dim": LATENT_DIM,
            "dropout": DROPOUT,

            "best_epoch": epoch,
            "best_val_loss": val_loss,

            "normal_label": NORMAL_LABEL,

            "feature_names": list(
                feature_names
            ),
        },
        combined_path
    )

    return standalone_path, combined_path


# ============================================================
# 14. 正式训练
# ============================================================

def train_normal_decoder(
    encoder,
    normal_decoder,
    train_loader,
    val_loader,
    device,
    feature_names
):

    criterion = nn.HuberLoss(
        delta=HUBER_DELTA,
        reduction="mean"
    )

    optimizer = torch.optim.AdamW(
        normal_decoder.parameters(),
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

    best_val_loss = np.inf
    best_epoch = 0

    best_decoder_state = None

    early_stopping_counter = 0

    history = []

    standalone_path = None
    combined_path = None

    history_path = os.path.join(
        OUTPUT_DIR,
        "training_history.csv"
    )

    print("\n开始训练正常流形解码器：")
    print(
        f"最多训练轮数：{NUM_EPOCHS}"
    )
    print(
        f"早停耐心值："
        f"{EARLY_STOPPING_PATIENCE}"
    )

    for epoch in range(
        1,
        NUM_EPOCHS + 1
    ):

        current_lr = optimizer.param_groups[
            0
        ]["lr"]

        train_loss = train_one_epoch(
            encoder=encoder,
            normal_decoder=normal_decoder,
            loader=train_loader,
            optimizer=optimizer,
            criterion=criterion,
            device=device
        )

        val_result = validate_one_epoch(
            encoder=encoder,
            normal_decoder=normal_decoder,
            loader=val_loader,
            criterion=criterion,
            device=device
        )

        val_loss = val_result[
            "loss"
        ]

        row = {
            "epoch": epoch,

            "learning_rate": current_lr,

            "train_loss": train_loss,

            "val_loss": val_loss,

            "val_mae_0dB": (
                val_result["snr_mae"][0]
            ),

            "val_mae_15dB": (
                val_result["snr_mae"][15]
            ),

            "val_mae_30dB": (
                val_result["snr_mae"][30]
            ),

            "val_mae_60dB": (
                val_result["snr_mae"][60]
            ),
        }

        history.append(row)

        pd.DataFrame(
            history
        ).to_csv(
            history_path,
            index=False,
            encoding="utf-8-sig"
        )

        print(
            f"Epoch [{epoch:03d}/{NUM_EPOCHS}] "
            f"LR={current_lr:.2e} | "
            f"Train={train_loss:.6f} | "
            f"Val={val_loss:.6f}"
        )

        scheduler.step(
            val_loss
        )

        improved = (
            val_loss
            < best_val_loss - MIN_IMPROVEMENT
        )

        if improved:

            best_val_loss = val_loss
            best_epoch = epoch

            best_decoder_state = copy.deepcopy(
                normal_decoder.state_dict()
            )

            early_stopping_counter = 0

            (
                standalone_path,
                combined_path
            ) = save_best_model(
                encoder=encoder,
                normal_decoder=normal_decoder,
                optimizer=optimizer,
                scheduler=scheduler,
                epoch=epoch,
                val_loss=val_loss,
                feature_names=feature_names
            )

            print(
                "  → 验证损失下降，"
                "已保存最佳正常流形解码器。"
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
                "\n触发早停。"
            )
            break

    if best_decoder_state is None:
        raise RuntimeError(
            "没有保存到有效模型。"
        )

    normal_decoder.load_state_dict(
        best_decoder_state
    )

    print("\n正常流形解码器训练完成：")
    print(f"最佳轮次：{best_epoch}")
    print(
        f"最佳验证损失："
        f"{best_val_loss:.8f}"
    )

    return {
        "history": pd.DataFrame(history),
        "best_epoch": best_epoch,
        "best_val_loss": best_val_loss,
        "standalone_path": standalone_path,
        "combined_path": combined_path,
    }


# ============================================================
# 15. 验证集推理
# ============================================================

def evaluate_validation_set(
    encoder,
    clean_decoder,
    normal_decoder,
    val_loader,
    device
):

    encoder.eval()
    clean_decoder.eval()
    normal_decoder.eval()

    input_list = []
    target_list = []

    clean_reconstruction_list = []
    normal_reconstruction_list = []

    latent_list = []
    snr_list = []
    base_id_list = []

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

            z = encoder(
                x_input
            )

            clean_reconstruction = clean_decoder(
                z
            )

            normal_reconstruction = normal_decoder(
                z
            )

            input_list.append(
                x_input.cpu().numpy()
            )

            target_list.append(
                x_target_60.cpu().numpy()
            )

            clean_reconstruction_list.append(
                clean_reconstruction.cpu().numpy()
            )

            normal_reconstruction_list.append(
                normal_reconstruction.cpu().numpy()
            )

            latent_list.append(
                z.cpu().numpy()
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

    results = {
        "x_input": np.concatenate(
            input_list,
            axis=0
        ),

        "x_target_60": np.concatenate(
            target_list,
            axis=0
        ),

        "clean_reconstruction": np.concatenate(
            clean_reconstruction_list,
            axis=0
        ),

        "normal_reconstruction": np.concatenate(
            normal_reconstruction_list,
            axis=0
        ),

        "latent": np.concatenate(
            latent_list,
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
    }

    results["normal_residual"] = (
        results["x_target_60"]
        - results["normal_reconstruction"]
    )

    results["normal_sample_mae"] = np.mean(
        np.abs(
            results["normal_residual"]
        ),
        axis=1
    )

    results["clean_sample_mae"] = np.mean(
        np.abs(
            results["x_target_60"]
            - results["clean_reconstruction"]
        ),
        axis=1
    )

    results["input_sample_mae"] = np.mean(
        np.abs(
            results["x_target_60"]
            - results["x_input"]
        ),
        axis=1
    )

    return results


# ============================================================
# 16. 回归指标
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
# 17. 计算验证指标
# ============================================================

def calculate_validation_metrics(
    results,
    feature_names
):

    metric_records = []
    feature_records = []
    sample_records = []

    for snr in INPUT_SNRS:

        mask = (
            results["input_snr"] == snr
        )

        target = results[
            "x_target_60"
        ][mask]

        input_features = results[
            "x_input"
        ][mask]

        clean_features = results[
            "clean_reconstruction"
        ][mask]

        normal_features = results[
            "normal_reconstruction"
        ][mask]

        input_metrics = regression_metrics(
            input_features,
            target
        )

        clean_metrics = regression_metrics(
            clean_features,
            target
        )

        normal_metrics = regression_metrics(
            normal_features,
            target
        )

        metric_records.append({
            "input_snr": snr,
            "target_snr": TARGET_SNR,
            "sample_count": int(
                np.sum(mask)
            ),

            "input_MAE": input_metrics[
                "MAE"
            ],
            "clean_decoder_MAE": clean_metrics[
                "MAE"
            ],
            "normal_decoder_MAE": normal_metrics[
                "MAE"
            ],

            "input_RMSE": input_metrics[
                "RMSE"
            ],
            "clean_decoder_RMSE": clean_metrics[
                "RMSE"
            ],
            "normal_decoder_RMSE": normal_metrics[
                "RMSE"
            ],

            "clean_decoder_R2": clean_metrics[
                "R2"
            ],
            "normal_decoder_R2": normal_metrics[
                "R2"
            ],
        })

        input_feature_mae = np.mean(
            np.abs(
                input_features - target
            ),
            axis=0
        )

        clean_feature_mae = np.mean(
            np.abs(
                clean_features - target
            ),
            axis=0
        )

        normal_feature_mae = np.mean(
            np.abs(
                normal_features - target
            ),
            axis=0
        )

        for feature_index, feature_name in enumerate(
            feature_names
        ):
            feature_records.append({
                "input_snr": snr,

                "feature_index": feature_index,

                "feature_name": feature_name,

                "input_feature_MAE": float(
                    input_feature_mae[
                        feature_index
                    ]
                ),

                "clean_decoder_feature_MAE": float(
                    clean_feature_mae[
                        feature_index
                    ]
                ),

                "normal_decoder_feature_MAE": float(
                    normal_feature_mae[
                        feature_index
                    ]
                ),
            })

    for index in range(
        len(results["input_snr"])
    ):
        sample_records.append({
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

            "input_sample_MAE": float(
                results[
                    "input_sample_mae"
                ][index]
            ),

            "clean_decoder_sample_MAE": float(
                results[
                    "clean_sample_mae"
                ][index]
            ),

            "normal_decoder_sample_MAE": float(
                results[
                    "normal_sample_mae"
                ][index]
            ),
        })

    return (
        pd.DataFrame(metric_records),
        pd.DataFrame(feature_records),
        pd.DataFrame(sample_records)
    )


# ============================================================
# 18. 图像保存函数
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
# 19. 损失曲线
# ============================================================

def plot_loss_curve(history):

    figure, axis = plt.subplots(
        figsize=(8, 5)
    )

    axis.plot(
        history["epoch"],
        history["train_loss"],
        label="训练损失"
    )

    axis.plot(
        history["epoch"],
        history["val_loss"],
        label="验证损失"
    )

    axis.set_xlabel(
        "训练轮次"
    )

    axis.set_ylabel(
        "Huber损失"
    )

    axis.set_title(
        "正常流形解码器训练与验证损失"
    )

    axis.grid(
        alpha=0.3
    )

    axis.legend()

    return save_figure(
        figure,
        "01_normal_decoder_loss_curve.png"
    )


# ============================================================
# 20. 学习率曲线
# ============================================================

def plot_learning_rate(history):

    figure, axis = plt.subplots(
        figsize=(8, 5)
    )

    axis.plot(
        history["epoch"],
        history["learning_rate"]
    )

    axis.set_xlabel(
        "训练轮次"
    )

    axis.set_ylabel(
        "学习率"
    )

    axis.set_title(
        "正常流形解码器学习率变化"
    )

    axis.grid(
        alpha=0.3
    )

    axis.ticklabel_format(
        axis="y",
        style="scientific",
        scilimits=(0, 0)
    )

    return save_figure(
        figure,
        "02_learning_rate_curve.png"
    )


# ============================================================
# 21. 验证集各SNR MAE变化
# ============================================================

def plot_snr_mae_history(history):

    figure, axis = plt.subplots(
        figsize=(9, 5)
    )

    for snr in INPUT_SNRS:

        axis.plot(
            history["epoch"],
            history[
                f"val_mae_{snr}dB"
            ],
            label=f"{snr} dB"
        )

    axis.set_xlabel(
        "训练轮次"
    )

    axis.set_ylabel(
        "验证集MAE"
    )

    axis.set_title(
        "不同输入SNR正常样本验证MAE"
    )

    axis.grid(
        alpha=0.3
    )

    axis.legend()

    return save_figure(
        figure,
        "03_validation_mae_history_by_snr.png"
    )


# ============================================================
# 22. 三种结果分组柱状图
# ============================================================

def plot_three_way_metric(
    metrics_df,
    input_column,
    clean_column,
    normal_column,
    ylabel,
    title,
    file_name
):

    figure, axis = plt.subplots(
        figsize=(9, 5)
    )

    x = np.arange(
        len(metrics_df)
    )

    width = 0.25

    axis.bar(
        x - width,
        metrics_df[input_column],
        width,
        label="原始输入"
    )

    axis.bar(
        x,
        metrics_df[clean_column],
        width,
        label="通用去噪解码器"
    )

    axis.bar(
        x + width,
        metrics_df[normal_column],
        width,
        label="正常流形解码器"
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
# 23. R2对比图
# ============================================================

def plot_r2_comparison(
    metrics_df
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
        metrics_df[
            "clean_decoder_R2"
        ],
        width,
        label="通用去噪解码器"
    )

    axis.bar(
        x + width / 2,
        metrics_df[
            "normal_decoder_R2"
        ],
        width,
        label="正常流形解码器"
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
        r"$R^2$"
    )

    axis.set_title(
        r"正常验证样本两种解码器重构 $R^2$"
    )

    axis.grid(
        axis="y",
        alpha=0.3
    )

    axis.legend()

    return save_figure(
        figure,
        "06_decoder_r2_comparison.png"
    )


# ============================================================
# 24. 正常样本残差箱线图
# ============================================================

def plot_normal_residual_boxplot(
    results
):

    values = []

    for snr in INPUT_SNRS:

        mask = (
            results[
                "input_snr"
            ] == snr
        )

        values.append(
            results[
                "normal_sample_mae"
            ][mask]
        )

    figure, axis = plt.subplots(
        figsize=(8, 5)
    )

    axis.boxplot(
        values,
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
        "正常样本重构MAE"
    )

    axis.set_title(
        "不同SNR正常样本的正常流形重构误差"
    )

    axis.grid(
        axis="y",
        alpha=0.3
    )

    return save_figure(
        figure,
        "07_normal_residual_boxplot.png"
    )


# ============================================================
# 25. 特征MAE热力图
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
            "normal_decoder_feature_MAE"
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
        "正常流形解码器各特征重构MAE"
    )

    colorbar = figure.colorbar(
        image,
        ax=axis
    )

    colorbar.set_label(
        "特征MAE"
    )

    return save_figure(
        figure,
        "08_normal_feature_mae_heatmap.png"
    )


# ============================================================
# 26. 代表性正常样本重构图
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
            "normal_sample_mae"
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

        base_id = int(
            results[
                "base_sample_id"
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
            label=f"{snr} dB输入"
        )

        axis.plot(
            feature_index,
            results[
                "x_target_60"
            ][selected],
            label="60 dB正常目标"
        )

        axis.plot(
            feature_index,
            results[
                "normal_reconstruction"
            ][selected],
            label="正常流形重构"
        )

        axis.set_xlabel(
            "特征编号"
        )

        axis.set_ylabel(
            "标准化特征值"
        )

        axis.set_title(
            f"{snr} dB正常样本流形重构 "
            f"(Base ID={base_id})"
        )

        axis.grid(
            alpha=0.3
        )

        axis.legend()

        path = save_figure(
            figure,
            f"09_normal_reconstruction_example_{snr}dB.png"
        )

        paths.append(path)

    return paths


# ============================================================
# 27. 正常残差CDF
# ============================================================

def plot_normal_residual_cdf(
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
                "normal_sample_mae"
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
        "正常样本重构MAE"
    )

    axis.set_ylabel(
        "累计比例"
    )

    axis.set_title(
        "不同SNR正常样本重构误差累积分布"
    )

    axis.grid(
        alpha=0.3
    )

    axis.legend()

    return save_figure(
        figure,
        "13_normal_residual_cdf.png"
    )


# ============================================================
# 28. 保存验证结果
# ============================================================

def save_validation_results(
    results,
    metrics_df,
    feature_df,
    sample_df
):

    metrics_path = os.path.join(
        OUTPUT_DIR,
        "normal_validation_metrics.xlsx"
    )

    with pd.ExcelWriter(
        metrics_path,
        engine="openpyxl"
    ) as writer:

        metrics_df.to_excel(
            writer,
            sheet_name="分SNR总体指标",
            index=False
        )

        feature_df.to_excel(
            writer,
            sheet_name="各特征指标",
            index=False
        )

        sample_df.to_excel(
            writer,
            sheet_name="各正常样本指标",
            index=False
        )

    result_path = os.path.join(
        OUTPUT_DIR,
        "normal_validation_results.npz"
    )

    np.savez_compressed(
        result_path,

        x_input=results[
            "x_input"
        ],

        x_target_60=results[
            "x_target_60"
        ],

        clean_reconstruction=results[
            "clean_reconstruction"
        ],

        normal_reconstruction=results[
            "normal_reconstruction"
        ],

        normal_residual=results[
            "normal_residual"
        ],

        normal_sample_mae=results[
            "normal_sample_mae"
        ],

        clean_sample_mae=results[
            "clean_sample_mae"
        ],

        input_sample_mae=results[
            "input_sample_mae"
        ],

        latent=results[
            "latent"
        ],

        input_snr=results[
            "input_snr"
        ],

        base_sample_id=results[
            "base_sample_id"
        ],
    )

    return metrics_path, result_path


# ============================================================
# 29. 保存模型说明与配置
# ============================================================

def save_summary_and_config(
    device,
    training_result,
    train_dataset,
    val_dataset,
    test_normal_indices,
    checkpoint
):

    summary_path = os.path.join(
        OUTPUT_DIR,
        "normal_manifold_summary.txt"
    )

    with open(
        summary_path,
        "w",
        encoding="utf-8"
    ) as file:

        file.write(
            "正常流形解码器训练说明\n"
        )

        file.write(
            "=" * 80 + "\n"
        )

        file.write(
            f"预训练去噪模型："
            f"{BEST_DENOISING_AE_PATH}\n"
        )

        file.write(
            f"预训练模型最佳轮次："
            f"{checkpoint.get('epoch', 'unknown')}\n"
        )

        file.write(
            "共享编码器：冻结\n"
        )

        file.write(
            "训练类别：Normal，label=0\n"
        )

        file.write(
            f"训练数据对："
            f"{len(train_dataset)}\n"
        )

        file.write(
            f"验证数据对："
            f"{len(val_dataset)}\n"
        )

        file.write(
            f"测试正常基础样本："
            f"{len(test_normal_indices)}，暂未使用\n"
        )

        file.write(
            f"正常流形解码器最佳轮次："
            f"{training_result['best_epoch']}\n"
        )

        file.write(
            f"最佳验证损失："
            f"{training_result['best_val_loss']}\n"
        )

        file.write(
            f"训练设备：{device}\n"
        )

    config_path = os.path.join(
        OUTPUT_DIR,
        "stage7_config.json"
    )

    config = {
        "standardized_data_path": (
            STANDARDIZED_DATA_PATH
        ),

        "pretrained_denoising_ae_path": (
            BEST_DENOISING_AE_PATH
        ),

        "output_directory": OUTPUT_DIR,

        "device": str(device),

        "normal_label": NORMAL_LABEL,

        "input_snrs": INPUT_SNRS,

        "target_snr": TARGET_SNR,

        "input_dim": INPUT_DIM,

        "latent_dim": LATENT_DIM,

        "encoder_frozen": True,

        "normal_decoder_structure": (
            "32 -> 64 -> 128 -> 60"
        ),

        "training_base_sample_count": (
            len(train_dataset)
            // len(INPUT_SNRS)
        ),

        "validation_base_sample_count": (
            len(val_dataset)
            // len(INPUT_SNRS)
        ),

        "training_pair_count": (
            len(train_dataset)
        ),

        "validation_pair_count": (
            len(val_dataset)
        ),

        "test_normal_base_sample_count": (
            len(test_normal_indices)
        ),

        "test_set_used": False,

        "batch_size": BATCH_SIZE,

        "maximum_epochs": NUM_EPOCHS,

        "learning_rate": LEARNING_RATE,

        "weight_decay": WEIGHT_DECAY,

        "huber_delta": HUBER_DELTA,

        "dropout": DROPOUT,

        "best_epoch": int(
            training_result[
                "best_epoch"
            ]
        ),

        "best_val_loss": float(
            training_result[
                "best_val_loss"
            ]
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
# 30. 主函数
# ============================================================

def main():

    print("=" * 80)
    print("第七步：冻结共享编码器并训练正常流形解码器")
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

    print("\n[1/8] 读取标准化数据")

    data = load_standardized_data()

    # --------------------------------------------------------
    # 2. 检查正常样本
    # --------------------------------------------------------

    print("\n[2/8] 检查数据并提取正常样本")

    (
        train_normal_indices,
        val_normal_indices,
        test_normal_indices
    ) = validate_data(
        data
    )

    # --------------------------------------------------------
    # 3. 加载共享编码器
    # --------------------------------------------------------

    print("\n[3/8] 加载并冻结共享去噪编码器")

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    print(
        f"训练设备：{device}"
    )

    (
        encoder,
        clean_decoder,
        pretrained_checkpoint
    ) = load_pretrained_models(
        device
    )

    # --------------------------------------------------------
    # 4. 创建Dataset和DataLoader
    # --------------------------------------------------------

    print("\n[4/8] 创建正常流形训练数据")

    (
        train_dataset,
        val_dataset,
        train_loader,
        val_loader
    ) = create_dataloaders(
        data=data,
        train_normal_indices=(
            train_normal_indices
        ),
        val_normal_indices=(
            val_normal_indices
        )
    )

    print(
        f"训练正常数据对："
        f"{len(train_dataset)}"
    )

    print(
        f"验证正常数据对："
        f"{len(val_dataset)}"
    )

    print(
        f"训练批次数："
        f"{len(train_loader)}"
    )

    print(
        f"验证批次数："
        f"{len(val_loader)}"
    )

    # --------------------------------------------------------
    # 5. 创建正常流形解码器
    # --------------------------------------------------------

    print("\n[5/8] 创建正常流形解码器")

    normal_decoder = Decoder(
        latent_dim=LATENT_DIM,
        output_dim=INPUT_DIM,
        dropout=DROPOUT
    ).to(device)

    trainable_parameters = sum(
        parameter.numel()
        for parameter in normal_decoder.parameters()
        if parameter.requires_grad
    )

    print(
        f"正常流形解码器可训练参数："
        f"{trainable_parameters}"
    )

    print(normal_decoder)

    # --------------------------------------------------------
    # 6. 训练正常流形解码器
    # --------------------------------------------------------

    print("\n[6/8] 开始训练正常流形解码器")

    training_result = train_normal_decoder(
        encoder=encoder,
        normal_decoder=normal_decoder,
        train_loader=train_loader,
        val_loader=val_loader,
        device=device,
        feature_names=data[
            "feature_names"
        ]
    )

    # --------------------------------------------------------
    # 7. 验证集评价和绘图
    # --------------------------------------------------------

    print("\n[7/8] 验证正常流形重构性能")

    results = evaluate_validation_set(
        encoder=encoder,
        clean_decoder=clean_decoder,
        normal_decoder=normal_decoder,
        val_loader=val_loader,
        device=device
    )

    (
        metrics_df,
        feature_df,
        sample_df
    ) = calculate_validation_metrics(
        results=results,
        feature_names=data[
            "feature_names"
        ]
    )

    print("\n正常验证集分SNR结果：")

    print(
        metrics_df.to_string(
            index=False
        )
    )

    metrics_path, result_path = (
        save_validation_results(
            results=results,
            metrics_df=metrics_df,
            feature_df=feature_df,
            sample_df=sample_df
        )
    )

    plot_paths = []

    plot_paths.append(
        plot_loss_curve(
            training_result[
                "history"
            ]
        )
    )

    plot_paths.append(
        plot_learning_rate(
            training_result[
                "history"
            ]
        )
    )

    plot_paths.append(
        plot_snr_mae_history(
            training_result[
                "history"
            ]
        )
    )

    plot_paths.append(
        plot_three_way_metric(
            metrics_df=metrics_df,
            input_column="input_MAE",
            clean_column="clean_decoder_MAE",
            normal_column="normal_decoder_MAE",
            ylabel="MAE",
            title="正常验证样本去噪前后MAE对比",
            file_name="04_decoder_mae_comparison.png"
        )
    )

    plot_paths.append(
        plot_three_way_metric(
            metrics_df=metrics_df,
            input_column="input_RMSE",
            clean_column="clean_decoder_RMSE",
            normal_column="normal_decoder_RMSE",
            ylabel="RMSE",
            title="正常验证样本去噪前后RMSE对比",
            file_name="05_decoder_rmse_comparison.png"
        )
    )

    plot_paths.append(
        plot_r2_comparison(
            metrics_df
        )
    )

    plot_paths.append(
        plot_normal_residual_boxplot(
            results
        )
    )

    plot_paths.append(
        plot_feature_mae_heatmap(
            feature_df
        )
    )

    plot_paths.extend(
        plot_representative_samples(
            results
        )
    )

    plot_paths.append(
        plot_normal_residual_cdf(
            results
        )
    )

    # --------------------------------------------------------
    # 8. 保存总结
    # --------------------------------------------------------

    print("\n[8/8] 保存正常流形模型和实验配置")

    summary_path, config_path = (
        save_summary_and_config(
            device=device,
            training_result=training_result,
            train_dataset=train_dataset,
            val_dataset=val_dataset,
            test_normal_indices=(
                test_normal_indices
            ),
            checkpoint=(
                pretrained_checkpoint
            )
        )
    )

    print("\n" + "=" * 80)
    print("第七步执行完成")
    print("=" * 80)

    print(
        f"训练设备：{device}"
    )

    print(
        f"最佳轮次："
        f"{training_result['best_epoch']}"
    )

    print(
        f"最佳验证损失："
        f"{training_result['best_val_loss']:.8f}"
    )

    print("\n模型文件：")
    print(
        "1. "
        f"{training_result['standalone_path']}"
    )
    print(
        "2. "
        f"{training_result['combined_path']}"
    )

    print("\n结果文件：")
    print(f"3. {metrics_path}")
    print(f"4. {result_path}")
    print(
        "5. "
        f"{os.path.join(OUTPUT_DIR, 'training_history.csv')}"
    )
    print(f"6. {summary_path}")
    print(f"7. {config_path}")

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
        "\n本步骤未使用测试集。"
    )

    print(
        "下一步将使用冻结编码器和正常流形解码器，"
        "为正常与全部故障样本生成正常流形重构及残差，"
        "分析正常—故障残差间隙并确定异常阈值。"
    )


if __name__ == "__main__":
    main()