import os
import json
import random
import numpy as np
import pandas as pd

import torch
from torch.utils.data import Dataset, DataLoader


# ============================================================
# 1. 路径配置
# ============================================================

# 第三步生成的标准化多SNR数据
STANDARDIZED_DATA_PATH = (
    r"C:\Users\袁泽宇\Desktop\denoising_ae_stage3"
    r"\standardized_multisnr_data.npz"
)

# 第四步输出文件夹
OUTPUT_DIR = (
    r"C:\Users\袁泽宇\Desktop\denoising_ae_stage4"
)


# ============================================================
# 2. 数据对配置
# ============================================================

# 每一个基础样本构造4种输入SNR
INPUT_SNRS = [0, 15, 30, 60]

# 所有输入均以同一个基础样本的60 dB特征作为目标
TARGET_SNR = 60

RANDOM_SEED = 42

BATCH_SIZE = 128

# Windows下先使用0最稳定
NUM_WORKERS = 0

# 是否在训练阶段对60 dB输入进行随机污染
AUGMENT_TRAIN_60DB = True

# 随机掩码比例
MASK_PROBABILITY = 0.10

# 高斯噪声标准差
GAUSSIAN_NOISE_STD = 0.02

EXPECTED_SAMPLE_COUNT = 3500
EXPECTED_FEATURE_DIM = 60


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
# 3. 随机种子
# ============================================================

def set_random_seed(seed):
    """
    设置Python、NumPy和PyTorch随机种子。
    """

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)


# ============================================================
# 4. 读取标准化数据
# ============================================================

def load_standardized_data():
    """
    读取第三步保存的标准化数据。
    """

    if not os.path.exists(STANDARDIZED_DATA_PATH):
        raise FileNotFoundError(
            f"找不到第三步标准化数据：\n"
            f"{STANDARDIZED_DATA_PATH}"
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
            f"标准化NPZ文件缺少以下变量："
            f"{missing_keys}"
        )

    result = {
        "X_60": data["X_60_scaled"].astype(
            np.float32
        ),
        "X_30": data["X_30_scaled"].astype(
            np.float32
        ),
        "X_15": data["X_15_scaled"].astype(
            np.float32
        ),
        "X_0": data["X_0_scaled"].astype(
            np.float32
        ),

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
# 5. 数据结构检查
# ============================================================

def validate_data(data):
    """
    检查标准化特征、索引和标签。
    """

    feature_keys = [
        "X_60",
        "X_30",
        "X_15",
        "X_0",
    ]

    sample_counts = []

    for key in feature_keys:
        array = data[key]

        if array.ndim != 2:
            raise ValueError(
                f"{key}不是二维矩阵：{array.shape}"
            )

        if array.shape[1] != EXPECTED_FEATURE_DIM:
            raise ValueError(
                f"{key}特征维度不是60：{array.shape}"
            )

        if np.isnan(array).any():
            raise ValueError(
                f"{key}中存在NaN。"
            )

        if np.isinf(array).any():
            raise ValueError(
                f"{key}中存在无穷大。"
            )

        sample_counts.append(
            array.shape[0]
        )

        print(f"{key}：{array.shape}")

    if len(set(sample_counts)) != 1:
        raise ValueError(
            "四组SNR特征的样本数量不一致。"
        )

    sample_count = sample_counts[0]

    if sample_count != EXPECTED_SAMPLE_COUNT:
        print(
            f"提示：预期3500个样本，"
            f"实际为{sample_count}个。"
        )

    if len(data["label_14"]) != sample_count:
        raise ValueError(
            "label_14长度与特征矩阵不一致。"
        )

    if len(data["label_4"]) != sample_count:
        raise ValueError(
            "label_4长度与特征矩阵不一致。"
        )

    if len(data["base_sample_id"]) != sample_count:
        raise ValueError(
            "base_sample_id长度与特征矩阵不一致。"
        )

    if len(data["feature_names"]) != EXPECTED_FEATURE_DIM:
        raise ValueError(
            "feature_names数量不是60。"
        )

    train_indices = data["train_indices"]
    val_indices = data["val_indices"]
    test_indices = data["test_indices"]

    train_set = set(train_indices.tolist())
    val_set = set(val_indices.tolist())
    test_set = set(test_indices.tolist())

    if train_set & val_set:
        raise ValueError(
            "训练集与验证集存在重复样本。"
        )

    if train_set & test_set:
        raise ValueError(
            "训练集与测试集存在重复样本。"
        )

    if val_set & test_set:
        raise ValueError(
            "验证集与测试集存在重复样本。"
        )

    combined_set = (
        train_set
        | val_set
        | test_set
    )

    if combined_set != set(range(sample_count)):
        raise ValueError(
            "数据划分存在遗漏。"
        )

    print("\n数据结构检查通过：")
    print(f"训练集基础样本：{len(train_indices)}")
    print(f"验证集基础样本：{len(val_indices)}")
    print(f"测试集基础样本：{len(test_indices)}")

    return sample_count


# ============================================================
# 6. 构造数据对索引
# ============================================================

def build_pair_indices(base_indices):
    """
    为每个基础样本构造4组输入SNR。

    例如基础样本100构造：

        100, 0 dB
        100, 15 dB
        100, 30 dB
        100, 60 dB
    """

    base_indices = np.asarray(
        base_indices,
        dtype=np.int64
    )

    pair_base_indices = np.repeat(
        base_indices,
        len(INPUT_SNRS)
    )

    pair_input_snrs = np.tile(
        np.array(
            INPUT_SNRS,
            dtype=np.int64
        ),
        len(base_indices)
    )

    return (
        pair_base_indices,
        pair_input_snrs
    )


# ============================================================
# 7. 随机污染函数
# ============================================================

def apply_random_corruption(
    x,
    mask_probability=0.10,
    gaussian_noise_std=0.02
):
    """
    对标准化后的60 dB输入进行随机污染。

    污染只作用于模型输入，不作用于：
        1. 60 dB目标；
        2. 60 dB参考特征。

    顺序：
        1. 添加小幅高斯噪声；
        2. 随机将部分特征设为0。
    """

    corrupted = x.clone()

    if gaussian_noise_std > 0:
        noise = torch.randn_like(
            corrupted
        ) * gaussian_noise_std

        corrupted = corrupted + noise

    if mask_probability > 0:
        mask = (
            torch.rand_like(corrupted)
            < mask_probability
        )

        corrupted[mask] = 0.0

    return corrupted


# ============================================================
# 8. PyTorch Dataset
# ============================================================

class DenoisingPairDataset(Dataset):
    """
    多SNR到60 dB的去噪数据集。

    每次返回：
        x_input
        x_target_60
        x_reference_60
        base_sample_id
        input_snr
        label_14
        label_4
    """

    def __init__(
        self,
        data,
        base_indices,
        training=False,
        augment_train_60db=False,
        mask_probability=0.10,
        gaussian_noise_std=0.02
    ):
        super().__init__()

        self.data = data

        self.training = training

        self.augment_train_60db = (
            augment_train_60db
        )

        self.mask_probability = (
            mask_probability
        )

        self.gaussian_noise_std = (
            gaussian_noise_std
        )

        (
            self.pair_base_indices,
            self.pair_input_snrs
        ) = build_pair_indices(
            base_indices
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

    def __getitem__(self, pair_index):
        base_index = int(
            self.pair_base_indices[pair_index]
        )

        input_snr = int(
            self.pair_input_snrs[pair_index]
        )

        # 当前SNR输入
        x_input = torch.from_numpy(
            self.feature_by_snr[
                input_snr
            ][base_index].copy()
        ).float()

        # 60 dB重构目标
        x_target_60 = torch.from_numpy(
            self.data["X_60"][
                base_index
            ].copy()
        ).float()

        # 用于潜在一致性损失的60 dB参考输入
        x_reference_60 = torch.from_numpy(
            self.data["X_60"][
                base_index
            ].copy()
        ).float()

        # 只在训练阶段污染60 dB输入
        if (
            self.training
            and self.augment_train_60db
            and input_snr == 60
        ):
            x_input = apply_random_corruption(
                x=x_input,
                mask_probability=(
                    self.mask_probability
                ),
                gaussian_noise_std=(
                    self.gaussian_noise_std
                )
            )

        return {
            "x_input": x_input,

            "x_target_60": x_target_60,

            "x_reference_60": (
                x_reference_60
            ),

            "base_sample_id": torch.tensor(
                base_index,
                dtype=torch.long
            ),

            "input_snr": torch.tensor(
                input_snr,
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


# ============================================================
# 9. 创建Dataset和DataLoader
# ============================================================

def create_datasets(data):
    """
    创建训练、验证和测试数据集。
    """

    train_dataset = DenoisingPairDataset(
        data=data,
        base_indices=data["train_indices"],
        training=True,
        augment_train_60db=(
            AUGMENT_TRAIN_60DB
        ),
        mask_probability=(
            MASK_PROBABILITY
        ),
        gaussian_noise_std=(
            GAUSSIAN_NOISE_STD
        )
    )

    val_dataset = DenoisingPairDataset(
        data=data,
        base_indices=data["val_indices"],
        training=False,
        augment_train_60db=False
    )

    test_dataset = DenoisingPairDataset(
        data=data,
        base_indices=data["test_indices"],
        training=False,
        augment_train_60db=False
    )

    return (
        train_dataset,
        val_dataset,
        test_dataset
    )


def create_dataloaders(
    train_dataset,
    val_dataset,
    test_dataset
):
    """
    创建PyTorch DataLoader。
    """

    generator = torch.Generator()

    generator.manual_seed(
        RANDOM_SEED
    )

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

    test_loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=pin_memory,
        drop_last=False
    )

    return (
        train_loader,
        val_loader,
        test_loader
    )


# ============================================================
# 10. 检查数据对
# ============================================================

def validate_pair_datasets(
    train_dataset,
    val_dataset,
    test_dataset
):
    """
    检查数据对数量和增强逻辑。
    """

    expected_train_pairs = (
        len(train_dataset.pair_base_indices)
    )

    print("\n数据对数量：")
    print(f"训练集：{len(train_dataset)}")
    print(f"验证集：{len(val_dataset)}")
    print(f"测试集：{len(test_dataset)}")

    if len(train_dataset) != 11200:
        raise ValueError(
            f"训练集数据对数量不是11200，"
            f"实际为{expected_train_pairs}。"
        )

    if len(val_dataset) != 1400:
        raise ValueError(
            f"验证集数据对数量不是1400，"
            f"实际为{len(val_dataset)}。"
        )

    if len(test_dataset) != 1400:
        raise ValueError(
            f"测试集数据对数量不是1400，"
            f"实际为{len(test_dataset)}。"
        )

    # --------------------------------------------------------
    # 检查目标与参考60 dB是否一致
    # --------------------------------------------------------

    sample_item = train_dataset[0]

    if not torch.allclose(
        sample_item["x_target_60"],
        sample_item["x_reference_60"]
    ):
        raise ValueError(
            "60 dB目标和60 dB参考数据不一致。"
        )

    # --------------------------------------------------------
    # 验证集60 dB输入必须等于60 dB目标
    # 因为验证阶段不进行随机增强
    # --------------------------------------------------------

    val_60_positions = np.where(
        val_dataset.pair_input_snrs == 60
    )[0]

    val_60_item = val_dataset[
        int(val_60_positions[0])
    ]

    if not torch.allclose(
        val_60_item["x_input"],
        val_60_item["x_target_60"]
    ):
        raise ValueError(
            "验证集60 dB输入被错误地进行了增强。"
        )

    print(
        "验证集60 dB输入检查通过："
        "输入与目标完全一致。"
    )

    # --------------------------------------------------------
    # 训练集60 dB输入应当经过随机污染
    # --------------------------------------------------------

    train_60_positions = np.where(
        train_dataset.pair_input_snrs == 60
    )[0]

    train_60_item = train_dataset[
        int(train_60_positions[0])
    ]

    difference = torch.mean(
        torch.abs(
            train_60_item["x_input"]
            - train_60_item["x_target_60"]
        )
    ).item()

    print(
        "训练集60 dB污染检查："
        f"输入与目标平均绝对差={difference:.8f}"
    )

    if (
        AUGMENT_TRAIN_60DB
        and difference == 0
    ):
        print(
            "警告：本次随机污染没有产生差异，"
            "可以再次运行检查。"
        )

    print("数据对结构检查通过。")


def inspect_first_batch(train_loader):
    """
    检查DataLoader输出的第一个批次。
    """

    batch = next(
        iter(train_loader)
    )

    print("\n第一个训练批次：")

    print(
        f"x_input："
        f"{tuple(batch['x_input'].shape)}"
    )

    print(
        f"x_target_60："
        f"{tuple(batch['x_target_60'].shape)}"
    )

    print(
        f"x_reference_60："
        f"{tuple(batch['x_reference_60'].shape)}"
    )

    print(
        f"base_sample_id："
        f"{tuple(batch['base_sample_id'].shape)}"
    )

    print(
        f"input_snr："
        f"{tuple(batch['input_snr'].shape)}"
    )

    print(
        f"label_14："
        f"{tuple(batch['label_14'].shape)}"
    )

    print(
        f"label_4："
        f"{tuple(batch['label_4'].shape)}"
    )

    print(
        "该批次输入SNR分布："
    )

    unique_snr, counts = torch.unique(
        batch["input_snr"],
        return_counts=True
    )

    for snr, count in zip(
        unique_snr.tolist(),
        counts.tolist()
    ):
        print(
            f"{snr:2d} dB：{count}"
        )


# ============================================================
# 11. 构造审计表
# ============================================================

def create_pair_metadata(
    data,
    split_name,
    dataset
):
    """
    生成每组数据对的明细。
    """

    pair_base_indices = (
        dataset.pair_base_indices
    )

    pair_input_snrs = (
        dataset.pair_input_snrs
    )

    records = []

    for pair_index in range(
        len(dataset)
    ):
        base_index = int(
            pair_base_indices[pair_index]
        )

        input_snr = int(
            pair_input_snrs[pair_index]
        )

        label_14 = int(
            data["label_14"][base_index]
        )

        label_4 = int(
            data["label_4"][base_index]
        )

        records.append({
            "split": split_name,
            "pair_index_in_split": pair_index,
            "Base_Sample_ID": base_index,
            "input_snr": input_snr,
            "target_snr": TARGET_SNR,
            "label_14": label_14,
            "label_14_name": (
                LABEL_14_NAMES[label_14]
            ),
            "label_4": label_4,
            "label_4_name": (
                LABEL_4_NAMES[label_4]
            ),
            "random_augmentation": (
                split_name == "train"
                and input_snr == 60
                and AUGMENT_TRAIN_60DB
            ),
        })

    return pd.DataFrame(
        records
    )


def create_summary_tables(
    train_metadata,
    val_metadata,
    test_metadata
):
    """
    生成数据对总体统计。
    """

    all_metadata = pd.concat(
        [
            train_metadata,
            val_metadata,
            test_metadata,
        ],
        ignore_index=True
    )

    split_summary = (
        all_metadata
        .groupby("split")
        .agg(
            pair_count=(
                "pair_index_in_split",
                "count"
            ),
            base_sample_count=(
                "Base_Sample_ID",
                "nunique"
            )
        )
        .reset_index()
    )

    snr_summary = (
        all_metadata
        .groupby(
            [
                "split",
                "input_snr"
            ]
        )
        .size()
        .reset_index(
            name="pair_count"
        )
    )

    class_summary = (
        all_metadata
        .groupby(
            [
                "split",
                "label_14",
                "label_14_name"
            ]
        )
        .size()
        .reset_index(
            name="pair_count"
        )
    )

    return (
        all_metadata,
        split_summary,
        snr_summary,
        class_summary
    )


# ============================================================
# 12. 保存结果
# ============================================================

def save_results(
    data,
    train_dataset,
    val_dataset,
    test_dataset,
    all_metadata,
    split_summary,
    snr_summary,
    class_summary
):
    """
    保存数据对索引、明细和配置。
    """

    os.makedirs(
        OUTPUT_DIR,
        exist_ok=True
    )

    # --------------------------------------------------------
    # 12.1 保存数据对索引
    # --------------------------------------------------------

    pair_index_path = os.path.join(
        OUTPUT_DIR,
        "denoising_pair_indices.npz"
    )

    np.savez_compressed(
        pair_index_path,

        train_pair_base_indices=(
            train_dataset.pair_base_indices
        ),

        train_pair_input_snrs=(
            train_dataset.pair_input_snrs
        ),

        val_pair_base_indices=(
            val_dataset.pair_base_indices
        ),

        val_pair_input_snrs=(
            val_dataset.pair_input_snrs
        ),

        test_pair_base_indices=(
            test_dataset.pair_base_indices
        ),

        test_pair_input_snrs=(
            test_dataset.pair_input_snrs
        ),

        input_snrs=np.array(
            INPUT_SNRS,
            dtype=np.int64
        ),

        target_snr=np.array(
            [TARGET_SNR],
            dtype=np.int64
        ),

        feature_names=data[
            "feature_names"
        ].astype(str),
    )

    # --------------------------------------------------------
    # 12.2 保存全部数据对明细
    # --------------------------------------------------------

    metadata_path = os.path.join(
        OUTPUT_DIR,
        "denoising_pair_metadata.csv"
    )

    all_metadata.to_csv(
        metadata_path,
        index=False,
        encoding="utf-8-sig"
    )

    # --------------------------------------------------------
    # 12.3 保存审计Excel
    # --------------------------------------------------------

    audit_path = os.path.join(
        OUTPUT_DIR,
        "denoising_pair_audit.xlsx"
    )

    with pd.ExcelWriter(
        audit_path,
        engine="openpyxl"
    ) as writer:

        split_summary.to_excel(
            writer,
            sheet_name="数据集概况",
            index=False
        )

        snr_summary.to_excel(
            writer,
            sheet_name="输入SNR分布",
            index=False
        )

        class_summary.to_excel(
            writer,
            sheet_name="14分类数据对分布",
            index=False
        )

        all_metadata.to_excel(
            writer,
            sheet_name="全部数据对",
            index=False
        )

    # --------------------------------------------------------
    # 12.4 保存配置
    # --------------------------------------------------------

    config_path = os.path.join(
        OUTPUT_DIR,
        "stage4_config.json"
    )

    config = {
        "standardized_data_path": (
            STANDARDIZED_DATA_PATH
        ),
        "input_snrs": INPUT_SNRS,
        "target_snr": TARGET_SNR,
        "train_base_sample_count": int(
            len(data["train_indices"])
        ),
        "validation_base_sample_count": int(
            len(data["val_indices"])
        ),
        "test_base_sample_count": int(
            len(data["test_indices"])
        ),
        "train_pair_count": int(
            len(train_dataset)
        ),
        "validation_pair_count": int(
            len(val_dataset)
        ),
        "test_pair_count": int(
            len(test_dataset)
        ),
        "batch_size": BATCH_SIZE,
        "num_workers": NUM_WORKERS,
        "random_seed": RANDOM_SEED,
        "train_60db_augmentation": (
            AUGMENT_TRAIN_60DB
        ),
        "mask_probability": (
            MASK_PROBABILITY
        ),
        "gaussian_noise_std": (
            GAUSSIAN_NOISE_STD
        ),
        "augmentation_scope": (
            "Only training 60 dB input. "
            "Targets and references are unchanged."
        ),
        "validation_augmentation": False,
        "test_augmentation": False,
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

    return {
        "pair_index_path": pair_index_path,
        "metadata_path": metadata_path,
        "audit_path": audit_path,
        "config_path": config_path,
    }


# ============================================================
# 13. 主函数
# ============================================================

def main():

    print("=" * 80)
    print("第四步：构造多SNR到60 dB去噪数据对和DataLoader")
    print("=" * 80)

    set_random_seed(
        RANDOM_SEED
    )

    os.makedirs(
        OUTPUT_DIR,
        exist_ok=True
    )

    # --------------------------------------------------------
    # 1. 读取标准化数据
    # --------------------------------------------------------

    print("\n[1/7] 读取第三步标准化数据")

    data = load_standardized_data()

    # --------------------------------------------------------
    # 2. 检查数据
    # --------------------------------------------------------

    print("\n[2/7] 检查标准化特征和划分索引")

    validate_data(
        data
    )

    # --------------------------------------------------------
    # 3. 创建Dataset
    # --------------------------------------------------------

    print("\n[3/7] 构造训练、验证和测试数据对")

    (
        train_dataset,
        val_dataset,
        test_dataset
    ) = create_datasets(
        data
    )

    # --------------------------------------------------------
    # 4. 检查数据对
    # --------------------------------------------------------

    print("\n[4/7] 检查数据对结构和随机增强")

    validate_pair_datasets(
        train_dataset,
        val_dataset,
        test_dataset
    )

    # --------------------------------------------------------
    # 5. 创建DataLoader
    # --------------------------------------------------------

    print("\n[5/7] 创建PyTorch DataLoader")

    (
        train_loader,
        val_loader,
        test_loader
    ) = create_dataloaders(
        train_dataset,
        val_dataset,
        test_dataset
    )

    print(
        f"训练批次数：{len(train_loader)}"
    )

    print(
        f"验证批次数：{len(val_loader)}"
    )

    print(
        f"测试批次数：{len(test_loader)}"
    )

    inspect_first_batch(
        train_loader
    )

    # --------------------------------------------------------
    # 6. 生成审计表
    # --------------------------------------------------------

    print("\n[6/7] 生成数据对统计信息")

    train_metadata = create_pair_metadata(
        data=data,
        split_name="train",
        dataset=train_dataset
    )

    val_metadata = create_pair_metadata(
        data=data,
        split_name="validation",
        dataset=val_dataset
    )

    test_metadata = create_pair_metadata(
        data=data,
        split_name="test",
        dataset=test_dataset
    )

    (
        all_metadata,
        split_summary,
        snr_summary,
        class_summary
    ) = create_summary_tables(
        train_metadata,
        val_metadata,
        test_metadata
    )

    print("\n数据集概况：")
    print(
        split_summary.to_string(
            index=False
        )
    )

    print("\n输入SNR分布：")
    print(
        snr_summary.to_string(
            index=False
        )
    )

    # --------------------------------------------------------
    # 7. 保存结果
    # --------------------------------------------------------

    print("\n[7/7] 保存第四步结果")

    output_paths = save_results(
        data=data,
        train_dataset=train_dataset,
        val_dataset=val_dataset,
        test_dataset=test_dataset,
        all_metadata=all_metadata,
        split_summary=split_summary,
        snr_summary=snr_summary,
        class_summary=class_summary
    )

    print("\n" + "=" * 80)
    print("第四步执行完成")
    print("=" * 80)

    print(
        f"训练集数据对："
        f"{len(train_dataset)}"
    )

    print(
        f"验证集数据对："
        f"{len(val_dataset)}"
    )

    print(
        f"测试集数据对："
        f"{len(test_dataset)}"
    )

    print("\n输入和目标：")
    print("0 dB  → 60 dB")
    print("15 dB → 60 dB")
    print("30 dB → 60 dB")
    print("60 dB → 60 dB")

    print("\n训练阶段60 dB增强：")
    print(
        f"随机掩码概率："
        f"{MASK_PROBABILITY}"
    )

    print(
        f"高斯噪声标准差："
        f"{GAUSSIAN_NOISE_STD}"
    )

    print(
        "验证集和测试集："
        "不进行随机增强"
    )

    print("\n输出文件：")

    for number, path in enumerate(
        output_paths.values(),
        start=1
    ):
        print(f"{number}. {path}")

    print("\n当前仍未进行：")
    print("1. 建立60→128→64→32编码器")
    print("2. 建立32→64→128→60解码器")
    print("3. 计算Huber去噪重构损失")
    print("4. 计算潜在一致性损失")
    print("5. 训练去噪自编码器")


if __name__ == "__main__":
    main()