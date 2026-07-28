import os
import json
import numpy as np
import pandas as pd


# ============================================================
# 1. 路径配置
# ============================================================

# 第一步生成的多SNR特征
STAGE1_DATA_PATH = (
    r"C:\Users\袁泽宇\Desktop\denoising_ae_stage1"
    r"\prepared_multisnr_data.npz"
)

# 第二步生成的数据划分索引和标签
STAGE2_SPLIT_PATH = (
    r"C:\Users\袁泽宇\Desktop\denoising_ae_stage2"
    r"\split_indices.npz"
)

# 第三步输出目录
OUTPUT_DIR = (
    r"C:\Users\袁泽宇\Desktop\denoising_ae_stage3"
)


# ============================================================
# 2. 参数配置
# ============================================================

# 防止标准差为0时除零
EPSILON = 1e-8

EXPECTED_SAMPLE_COUNT = 3500
EXPECTED_FEATURE_DIM = 60


# ============================================================
# 3. 读取数据
# ============================================================

def load_stage1_data():
    """
    读取第一步生成的四组SNR特征。
    """

    if not os.path.exists(STAGE1_DATA_PATH):
        raise FileNotFoundError(
            f"找不到第一步数据文件：\n{STAGE1_DATA_PATH}"
        )

    data = np.load(
        STAGE1_DATA_PATH,
        allow_pickle=True
    )

    required_keys = [
        "X_60",
        "X_30",
        "X_15",
        "X_0",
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
            f"第一步NPZ文件缺少以下变量：{missing_keys}"
        )

    result = {
        "X_60": data["X_60"].astype(np.float64),
        "X_30": data["X_30"].astype(np.float64),
        "X_15": data["X_15"].astype(np.float64),
        "X_0": data["X_0"].astype(np.float64),
        "base_sample_id": data["base_sample_id"].astype(np.int64),
        "feature_names": data["feature_names"].astype(str),
    }

    return result


def load_stage2_data():
    """
    读取第二步保存的训练、验证和测试索引。
    """

    if not os.path.exists(STAGE2_SPLIT_PATH):
        raise FileNotFoundError(
            f"找不到第二步划分文件：\n{STAGE2_SPLIT_PATH}"
        )

    data = np.load(
        STAGE2_SPLIT_PATH,
        allow_pickle=True
    )

    required_keys = [
        "train_indices",
        "val_indices",
        "test_indices",
        "label_14",
        "label_4",
    ]

    missing_keys = [
        key
        for key in required_keys
        if key not in data.files
    ]

    if missing_keys:
        raise KeyError(
            f"第二步NPZ文件缺少以下变量：{missing_keys}"
        )

    result = {
        "train_indices": data["train_indices"].astype(np.int64),
        "val_indices": data["val_indices"].astype(np.int64),
        "test_indices": data["test_indices"].astype(np.int64),
        "label_14": data["label_14"].astype(np.int64),
        "label_4": data["label_4"].astype(np.int64),
    }

    return result


# ============================================================
# 4. 数据检查
# ============================================================

def check_feature_arrays(stage1_data):
    """
    检查四组特征矩阵的形状和有效性。
    """

    feature_keys = [
        "X_60",
        "X_30",
        "X_15",
        "X_0",
    ]

    shapes = {}

    for key in feature_keys:
        array = stage1_data[key]

        if array.ndim != 2:
            raise ValueError(
                f"{key}应为二维矩阵，当前形状为：{array.shape}"
            )

        if array.shape[1] != EXPECTED_FEATURE_DIM:
            raise ValueError(
                f"{key}的特征维度不是60，"
                f"当前形状为：{array.shape}"
            )

        if np.isnan(array).any():
            raise ValueError(
                f"{key}中存在NaN。"
            )

        if np.isinf(array).any():
            raise ValueError(
                f"{key}中存在无穷大。"
            )

        shapes[key] = array.shape

    sample_counts = [
        shape[0]
        for shape in shapes.values()
    ]

    if len(set(sample_counts)) != 1:
        raise ValueError(
            f"四个SNR矩阵样本数量不一致：{shapes}"
        )

    sample_count = sample_counts[0]

    if sample_count != EXPECTED_SAMPLE_COUNT:
        print(
            f"提示：预计样本数量为{EXPECTED_SAMPLE_COUNT}，"
            f"实际读取到{sample_count}。"
        )

    if len(stage1_data["feature_names"]) != EXPECTED_FEATURE_DIM:
        raise ValueError(
            "特征名称数量与60维特征不一致。"
        )

    if len(stage1_data["base_sample_id"]) != sample_count:
        raise ValueError(
            "Base_Sample_ID数量与特征矩阵不一致。"
        )

    print("四组特征矩阵检查通过：")

    for key in feature_keys:
        print(f"{key}：{stage1_data[key].shape}")

    return sample_count


def check_split_indices(stage2_data, sample_count):
    """
    检查训练、验证和测试索引是否重复或遗漏。
    """

    train_indices = stage2_data["train_indices"]
    val_indices = stage2_data["val_indices"]
    test_indices = stage2_data["test_indices"]

    for name, indices in [
        ("train_indices", train_indices),
        ("val_indices", val_indices),
        ("test_indices", test_indices),
    ]:
        if indices.ndim != 1:
            raise ValueError(
                f"{name}应为一维数组。"
            )

        if len(indices) == 0:
            raise ValueError(
                f"{name}为空。"
            )

        if np.min(indices) < 0:
            raise ValueError(
                f"{name}中存在负数索引。"
            )

        if np.max(indices) >= sample_count:
            raise ValueError(
                f"{name}中存在超过样本范围的索引。"
            )

        if len(np.unique(indices)) != len(indices):
            raise ValueError(
                f"{name}内部存在重复索引。"
            )

    train_set = set(train_indices.tolist())
    val_set = set(val_indices.tolist())
    test_set = set(test_indices.tolist())

    if train_set & val_set:
        raise ValueError(
            "训练集与验证集存在重复索引。"
        )

    if train_set & test_set:
        raise ValueError(
            "训练集与测试集存在重复索引。"
        )

    if val_set & test_set:
        raise ValueError(
            "验证集与测试集存在重复索引。"
        )

    combined_set = train_set | val_set | test_set
    expected_set = set(range(sample_count))

    if combined_set != expected_set:
        missing_indices = sorted(
            expected_set - combined_set
        )

        raise ValueError(
            f"数据划分存在遗漏，遗漏索引示例："
            f"{missing_indices[:20]}"
        )

    if len(stage2_data["label_14"]) != sample_count:
        raise ValueError(
            "label_14长度与样本数量不一致。"
        )

    if len(stage2_data["label_4"]) != sample_count:
        raise ValueError(
            "label_4长度与样本数量不一致。"
        )

    print("数据划分检查通过：")
    print(f"训练集：{len(train_indices)}")
    print(f"验证集：{len(val_indices)}")
    print(f"测试集：{len(test_indices)}")
    print("三个子集无重复、无遗漏。")


# ============================================================
# 5. 拟合标准化器
# ============================================================

def fit_standardizer(x_train_60):
    """
    只使用训练集60 dB特征计算均值和标准差。

    均值：
        mean[j] = 训练集第j个特征的均值

    标准差：
        std[j] = 训练集第j个特征的总体标准差
    """

    mean = np.mean(
        x_train_60,
        axis=0
    )

    std_original = np.std(
        x_train_60,
        axis=0,
        ddof=0
    )

    small_std_mask = std_original < EPSILON

    # 标准差接近0的特征设置为1，避免除零
    std_used = std_original.copy()
    std_used[small_std_mask] = 1.0

    if np.isnan(mean).any():
        raise ValueError(
            "拟合得到的均值中存在NaN。"
        )

    if np.isnan(std_original).any():
        raise ValueError(
            "拟合得到的标准差中存在NaN。"
        )

    print("\n标准化器拟合完成：")
    print(f"拟合样本数：{len(x_train_60)}")
    print(f"特征维度：{x_train_60.shape[1]}")
    print(
        f"标准差小于{EPSILON}的特征数量："
        f"{int(small_std_mask.sum())}"
    )

    return (
        mean,
        std_original,
        std_used,
        small_std_mask
    )


def standardize(array, mean, std_used):
    """
    使用统一均值和标准差完成Z-score标准化。
    """

    scaled = (
        array - mean.reshape(1, -1)
    ) / std_used.reshape(1, -1)

    scaled = scaled.astype(
        np.float32
    )

    if np.isnan(scaled).any():
        raise ValueError(
            "标准化结果中存在NaN。"
        )

    if np.isinf(scaled).any():
        raise ValueError(
            "标准化结果中存在无穷大。"
        )

    return scaled


# ============================================================
# 6. 标准化结果检查
# ============================================================

def check_train_60_standardization(
    x_train_60_scaled,
    small_std_mask
):
    """
    检查训练集60 dB标准化后的均值和标准差。
    """

    scaled_mean = np.mean(
        x_train_60_scaled,
        axis=0
    )

    scaled_std = np.std(
        x_train_60_scaled,
        axis=0,
        ddof=0
    )

    valid_mask = ~small_std_mask

    if np.any(valid_mask):
        max_abs_mean = float(
            np.max(
                np.abs(
                    scaled_mean[valid_mask]
                )
            )
        )

        max_abs_std_error = float(
            np.max(
                np.abs(
                    scaled_std[valid_mask] - 1.0
                )
            )
        )
    else:
        max_abs_mean = 0.0
        max_abs_std_error = 0.0

    print("\n训练集60 dB标准化检查：")
    print(
        f"各有效特征均值绝对值的最大值："
        f"{max_abs_mean:.10f}"
    )
    print(
        f"各有效特征标准差与1之差的最大值："
        f"{max_abs_std_error:.10f}"
    )

    if max_abs_mean > 1e-4:
        print(
            "警告：标准化后部分特征均值偏离0较大。"
        )

    if max_abs_std_error > 1e-4:
        print(
            "警告：标准化后部分特征标准差偏离1较大。"
        )

    return (
        scaled_mean,
        scaled_std,
        max_abs_mean,
        max_abs_std_error
    )


# ============================================================
# 7. 构造审计统计表
# ============================================================

def create_scaler_parameter_table(
    feature_names,
    mean,
    std_original,
    std_used,
    small_std_mask,
    scaled_train_mean,
    scaled_train_std
):
    """
    生成每个特征的标准化参数表。
    """

    records = []

    for feature_index, feature_name in enumerate(
        feature_names
    ):
        records.append({
            "feature_index": feature_index,
            "feature_name": feature_name,
            "train_60_mean": float(
                mean[feature_index]
            ),
            "train_60_std_original": float(
                std_original[feature_index]
            ),
            "std_used": float(
                std_used[feature_index]
            ),
            "near_zero_std": bool(
                small_std_mask[feature_index]
            ),
            "scaled_train_60_mean": float(
                scaled_train_mean[feature_index]
            ),
            "scaled_train_60_std": float(
                scaled_train_std[feature_index]
            ),
        })

    return pd.DataFrame(
        records
    )


def calculate_split_summary(
    scaled_arrays,
    train_indices,
    val_indices,
    test_indices
):
    """
    统计每个SNR和每个数据子集的标准化数据概况。
    """

    split_dict = {
        "train": train_indices,
        "validation": val_indices,
        "test": test_indices,
        "all": np.concatenate([
            train_indices,
            val_indices,
            test_indices
        ]),
    }

    records = []

    for snr_name, array in scaled_arrays.items():

        for split_name, indices in split_dict.items():
            subset = array[indices]

            records.append({
                "SNR": snr_name,
                "split": split_name,
                "sample_count": len(subset),
                "feature_dimension": subset.shape[1],
                "global_mean": float(
                    np.mean(subset)
                ),
                "global_std": float(
                    np.std(subset)
                ),
                "minimum": float(
                    np.min(subset)
                ),
                "maximum": float(
                    np.max(subset)
                ),
                "absolute_mean": float(
                    np.mean(np.abs(subset))
                ),
                "NaN_count": int(
                    np.isnan(subset).sum()
                ),
                "Inf_count": int(
                    np.isinf(subset).sum()
                ),
            })

    return pd.DataFrame(
        records
    )


def create_per_feature_statistics(
    scaled_arrays,
    feature_names,
    train_indices,
    val_indices,
    test_indices
):
    """
    生成各SNR、各子集、各特征的统计信息。
    """

    split_dict = {
        "train": train_indices,
        "validation": val_indices,
        "test": test_indices,
    }

    records = []

    for snr_name, array in scaled_arrays.items():

        for split_name, indices in split_dict.items():

            subset = array[indices]

            feature_mean = np.mean(
                subset,
                axis=0
            )

            feature_std = np.std(
                subset,
                axis=0,
                ddof=0
            )

            feature_min = np.min(
                subset,
                axis=0
            )

            feature_max = np.max(
                subset,
                axis=0
            )

            for feature_index, feature_name in enumerate(
                feature_names
            ):
                records.append({
                    "SNR": snr_name,
                    "split": split_name,
                    "feature_index": feature_index,
                    "feature_name": feature_name,
                    "mean": float(
                        feature_mean[feature_index]
                    ),
                    "std": float(
                        feature_std[feature_index]
                    ),
                    "minimum": float(
                        feature_min[feature_index]
                    ),
                    "maximum": float(
                        feature_max[feature_index]
                    ),
                })

    return pd.DataFrame(
        records
    )


# ============================================================
# 8. 保存结果
# ============================================================

def save_results(
    stage1_data,
    stage2_data,
    scaled_arrays,
    mean,
    std_original,
    std_used,
    small_std_mask,
    scaler_parameter_df,
    split_summary_df,
    per_feature_statistics_df,
    max_abs_mean,
    max_abs_std_error
):
    """
    保存标准化器、标准化特征和审计结果。
    """

    os.makedirs(
        OUTPUT_DIR,
        exist_ok=True
    )

    feature_names = stage1_data[
        "feature_names"
    ]

    # --------------------------------------------------------
    # 8.1 保存标准化器
    # --------------------------------------------------------

    scaler_path = os.path.join(
        OUTPUT_DIR,
        "denoising_scaler.npz"
    )

    np.savez_compressed(
        scaler_path,

        mean=mean.astype(np.float64),

        std=std_used.astype(np.float64),

        std_original=std_original.astype(np.float64),

        near_zero_std_mask=small_std_mask.astype(bool),

        feature_names=feature_names.astype(str),

        epsilon=np.array(
            [EPSILON],
            dtype=np.float64
        ),

        fit_snr=np.array(
            [60],
            dtype=np.int64
        ),

        fit_split=np.array(
            ["train"],
            dtype=str
        ),

        train_indices=stage2_data[
            "train_indices"
        ],
    )

    # --------------------------------------------------------
    # 8.2 保存标准化后的四组完整特征
    # --------------------------------------------------------

    standardized_data_path = os.path.join(
        OUTPUT_DIR,
        "standardized_multisnr_data.npz"
    )

    np.savez_compressed(
        standardized_data_path,

        X_60_scaled=scaled_arrays[
            "60dB"
        ],

        X_30_scaled=scaled_arrays[
            "30dB"
        ],

        X_15_scaled=scaled_arrays[
            "15dB"
        ],

        X_0_scaled=scaled_arrays[
            "0dB"
        ],

        train_indices=stage2_data[
            "train_indices"
        ],

        val_indices=stage2_data[
            "val_indices"
        ],

        test_indices=stage2_data[
            "test_indices"
        ],

        label_14=stage2_data[
            "label_14"
        ],

        label_4=stage2_data[
            "label_4"
        ],

        base_sample_id=stage1_data[
            "base_sample_id"
        ],

        feature_names=feature_names.astype(str),
    )

    # --------------------------------------------------------
    # 8.3 保存审计Excel
    # --------------------------------------------------------

    audit_excel_path = os.path.join(
        OUTPUT_DIR,
        "standardization_audit.xlsx"
    )

    try:
        with pd.ExcelWriter(
            audit_excel_path,
            engine="openpyxl"
        ) as writer:

            scaler_parameter_df.to_excel(
                writer,
                sheet_name="标准化参数",
                index=False
            )

            split_summary_df.to_excel(
                writer,
                sheet_name="整体统计",
                index=False
            )

            per_feature_statistics_df.to_excel(
                writer,
                sheet_name="各特征统计",
                index=False
            )

    except ImportError:
        print(
            "未安装openpyxl，无法生成Excel文件。"
        )

        scaler_parameter_df.to_csv(
            os.path.join(
                OUTPUT_DIR,
                "scaler_parameters.csv"
            ),
            index=False,
            encoding="utf-8-sig"
        )

        split_summary_df.to_csv(
            os.path.join(
                OUTPUT_DIR,
                "standardization_summary.csv"
            ),
            index=False,
            encoding="utf-8-sig"
        )

        per_feature_statistics_df.to_csv(
            os.path.join(
                OUTPUT_DIR,
                "per_feature_statistics.csv"
            ),
            index=False,
            encoding="utf-8-sig"
        )

    # --------------------------------------------------------
    # 8.4 保存JSON配置
    # --------------------------------------------------------

    config_path = os.path.join(
        OUTPUT_DIR,
        "stage3_config.json"
    )

    config = {
        "stage1_data_path": STAGE1_DATA_PATH,
        "stage2_split_path": STAGE2_SPLIT_PATH,
        "sample_count": int(
            scaled_arrays["60dB"].shape[0]
        ),
        "feature_dimension": int(
            scaled_arrays["60dB"].shape[1]
        ),
        "scaler_fit_data": (
            "60 dB training samples only"
        ),
        "train_sample_count": int(
            len(stage2_data["train_indices"])
        ),
        "validation_sample_count": int(
            len(stage2_data["val_indices"])
        ),
        "test_sample_count": int(
            len(stage2_data["test_indices"])
        ),
        "epsilon": EPSILON,
        "near_zero_std_feature_count": int(
            small_std_mask.sum()
        ),
        "train_60_scaled_max_abs_feature_mean": (
            max_abs_mean
        ),
        "train_60_scaled_max_abs_std_error": (
            max_abs_std_error
        ),
        "standardization_formula": (
            "x_scaled = (x - mean_train_60) / std_train_60"
        ),
        "same_scaler_for_all_snr": True,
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
        "scaler_path": scaler_path,
        "standardized_data_path": standardized_data_path,
        "audit_excel_path": audit_excel_path,
        "config_path": config_path,
    }


# ============================================================
# 9. 主函数
# ============================================================

def main():

    print("=" * 80)
    print("第三步：使用训练集60 dB数据拟合统一标准化器")
    print("=" * 80)

    os.makedirs(
        OUTPUT_DIR,
        exist_ok=True
    )

    # --------------------------------------------------------
    # 1. 读取数据
    # --------------------------------------------------------

    print("\n[1/7] 读取第一步和第二步结果")

    stage1_data = load_stage1_data()
    stage2_data = load_stage2_data()

    # --------------------------------------------------------
    # 2. 检查数据
    # --------------------------------------------------------

    print("\n[2/7] 检查特征矩阵和数据划分")

    sample_count = check_feature_arrays(
        stage1_data
    )

    check_split_indices(
        stage2_data,
        sample_count
    )

    # --------------------------------------------------------
    # 3. 提取训练集60 dB数据
    # --------------------------------------------------------

    print("\n[3/7] 提取训练集60 dB特征")

    train_indices = stage2_data[
        "train_indices"
    ]

    val_indices = stage2_data[
        "val_indices"
    ]

    test_indices = stage2_data[
        "test_indices"
    ]

    x_train_60 = stage1_data[
        "X_60"
    ][train_indices]

    print(
        f"用于拟合标准化器的数据形状："
        f"{x_train_60.shape}"
    )

    print(
        "拟合数据来源：仅训练集60 dB特征"
    )

    # --------------------------------------------------------
    # 4. 拟合标准化器
    # --------------------------------------------------------

    print("\n[4/7] 拟合均值和标准差")

    (
        mean,
        std_original,
        std_used,
        small_std_mask
    ) = fit_standardizer(
        x_train_60
    )

    # --------------------------------------------------------
    # 5. 统一标准化四组数据
    # --------------------------------------------------------

    print("\n[5/7] 使用同一套参数标准化四组SNR数据")

    scaled_arrays = {
        "60dB": standardize(
            stage1_data["X_60"],
            mean,
            std_used
        ),

        "30dB": standardize(
            stage1_data["X_30"],
            mean,
            std_used
        ),

        "15dB": standardize(
            stage1_data["X_15"],
            mean,
            std_used
        ),

        "0dB": standardize(
            stage1_data["X_0"],
            mean,
            std_used
        ),
    }

    for snr_name, array in scaled_arrays.items():
        print(
            f"{snr_name}标准化后形状："
            f"{array.shape}"
        )

    # --------------------------------------------------------
    # 6. 检查标准化结果
    # --------------------------------------------------------

    print("\n[6/7] 检查标准化结果")

    x_train_60_scaled = scaled_arrays[
        "60dB"
    ][train_indices]

    (
        scaled_train_mean,
        scaled_train_std,
        max_abs_mean,
        max_abs_std_error
    ) = check_train_60_standardization(
        x_train_60_scaled,
        small_std_mask
    )

    scaler_parameter_df = create_scaler_parameter_table(
        feature_names=stage1_data[
            "feature_names"
        ],
        mean=mean,
        std_original=std_original,
        std_used=std_used,
        small_std_mask=small_std_mask,
        scaled_train_mean=scaled_train_mean,
        scaled_train_std=scaled_train_std
    )

    split_summary_df = calculate_split_summary(
        scaled_arrays=scaled_arrays,
        train_indices=train_indices,
        val_indices=val_indices,
        test_indices=test_indices
    )

    per_feature_statistics_df = (
        create_per_feature_statistics(
            scaled_arrays=scaled_arrays,
            feature_names=stage1_data[
                "feature_names"
            ],
            train_indices=train_indices,
            val_indices=val_indices,
            test_indices=test_indices
        )
    )

    # --------------------------------------------------------
    # 7. 保存
    # --------------------------------------------------------

    print("\n[7/7] 保存第三步结果")

    output_paths = save_results(
        stage1_data=stage1_data,
        stage2_data=stage2_data,
        scaled_arrays=scaled_arrays,
        mean=mean,
        std_original=std_original,
        std_used=std_used,
        small_std_mask=small_std_mask,
        scaler_parameter_df=scaler_parameter_df,
        split_summary_df=split_summary_df,
        per_feature_statistics_df=(
            per_feature_statistics_df
        ),
        max_abs_mean=max_abs_mean,
        max_abs_std_error=max_abs_std_error
    )

    print("\n" + "=" * 80)
    print("第三步执行完成")
    print("=" * 80)

    print(
        f"标准化器拟合样本："
        f"{len(train_indices)}个训练集60 dB样本"
    )

    print(
        f"四组标准化矩阵形状："
        f"{scaled_arrays['60dB'].shape}"
    )

    print(
        f"训练集60 dB标准化后最大均值误差："
        f"{max_abs_mean:.10f}"
    )

    print(
        f"训练集60 dB标准化后最大标准差误差："
        f"{max_abs_std_error:.10f}"
    )

    print("\n输出文件：")

    for number, path in enumerate(
        output_paths.values(),
        start=1
    ):
        print(f"{number}. {path}")

    print("\n当前仍未进行：")
    print("1. 构造0、15、30、60 dB到60 dB的数据对")
    print("2. 对60 dB输入添加随机污染增强")
    print("3. 创建PyTorch Dataset和DataLoader")
    print("4. 训练去噪自编码器")


if __name__ == "__main__":
    main()