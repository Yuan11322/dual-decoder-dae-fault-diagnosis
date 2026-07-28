import os
import json
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split


# ============================================================
# 1. 路径配置
# ============================================================

STAGE1_DIR = r"C:\Users\袁泽宇\Desktop\denoising_ae_stage1"

PREPARED_DATA_PATH = os.path.join(
    STAGE1_DIR,
    "prepared_multisnr_data.npz"
)

CONDITION_TABLE_PATH = os.path.join(
    STAGE1_DIR,
    "base_condition_table.csv"
)

OUTPUT_DIR = r"C:\Users\袁泽宇\Desktop\denoising_ae_stage2"


# ============================================================
# 2. 数据划分参数
# ============================================================

RANDOM_SEED = 42

TRAIN_RATIO = 0.80
VAL_RATIO = 0.10
TEST_RATIO = 0.10

RTOL = 1e-7
ATOL = 1e-10


# ============================================================
# 3. 用于构造14分类标签的字段
# ============================================================

TARGET_COLUMNS = (
    ["DP"]
    + [f"fcomp{i}" for i in range(1, 7)]
    + [f"fcomb{i}" for i in range(1, 7)]
)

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
# 4. 读取第一步数据
# ============================================================

def load_stage1_data():
    """读取第一步生成的NPZ数据和基础工况表。"""

    if not os.path.exists(PREPARED_DATA_PATH):
        raise FileNotFoundError(
            f"找不到第一步NPZ文件：\n{PREPARED_DATA_PATH}"
        )

    if not os.path.exists(CONDITION_TABLE_PATH):
        raise FileNotFoundError(
            f"找不到基础工况表：\n{CONDITION_TABLE_PATH}"
        )

    npz_data = np.load(
        PREPARED_DATA_PATH,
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
        if key not in npz_data.files
    ]

    if missing_keys:
        raise KeyError(
            f"第一步NPZ文件缺少：{missing_keys}"
        )

    stage1_data = {
        key: npz_data[key]
        for key in required_keys
    }

    condition_df = pd.read_csv(
        CONDITION_TABLE_PATH,
        encoding="utf-8-sig"
    )

    return stage1_data, condition_df


# ============================================================
# 5. 检查输入数据
# ============================================================

def validate_input_data(stage1_data, condition_df):
    """检查四组SNR矩阵和工况表是否一致。"""

    snr_names = [
        "X_60",
        "X_30",
        "X_15",
        "X_0",
    ]

    sample_counts = []

    for name in snr_names:
        array = stage1_data[name]

        if array.ndim != 2:
            raise ValueError(
                f"{name}不是二维矩阵：{array.shape}"
            )

        if array.shape[1] != 60:
            raise ValueError(
                f"{name}特征维度不是60：{array.shape}"
            )

        sample_counts.append(
            array.shape[0]
        )

        print(f"{name}：{array.shape}")

    if len(set(sample_counts)) != 1:
        raise ValueError(
            "四个SNR矩阵样本数量不一致。"
        )

    sample_count = sample_counts[0]

    if len(condition_df) != sample_count:
        raise ValueError(
            f"工况表样本数为{len(condition_df)}，"
            f"特征矩阵样本数为{sample_count}。"
        )

    if len(stage1_data["base_sample_id"]) != sample_count:
        raise ValueError(
            "Base_Sample_ID数量与特征矩阵不一致。"
        )

    missing_columns = [
        column
        for column in TARGET_COLUMNS
        if column not in condition_df.columns
    ]

    if missing_columns:
        raise KeyError(
            f"基础工况表缺少字段：{missing_columns}"
        )

    print(f"基础样本数量：{sample_count}")
    print(f"工况表形状：{condition_df.shape}")

    return sample_count


# ============================================================
# 6. 分析13个标签字段的编码规律
# ============================================================

def analyze_target_encoding(condition_df):
    """分析DP、fcomp、fcomb字段的零值和非零值分布。"""

    target_data = (
        condition_df[TARGET_COLUMNS]
        .apply(pd.to_numeric, errors="coerce")
        .to_numpy(dtype=np.float64)
    )

    if np.isnan(target_data).any():
        nan_positions = np.argwhere(
            np.isnan(target_data)
        )

        print("前10个NaN位置：")

        for row_index, column_index in nan_positions[:10]:
            print(
                f"行={row_index}，"
                f"字段={TARGET_COLUMNS[column_index]}"
            )

        raise ValueError(
            "13个标签字段中存在无法转换为数值的内容。"
        )

    nonzero_mask = ~np.isclose(
        target_data,
        0.0,
        rtol=RTOL,
        atol=ATOL
    )

    nonzero_count_per_row = nonzero_mask.sum(
        axis=1
    )

    print("\n每个字段的零值与非零值数量：")

    field_records = []

    for column_index, column_name in enumerate(
        TARGET_COLUMNS
    ):
        nonzero_count = int(
            nonzero_mask[:, column_index].sum()
        )

        zero_count = int(
            len(target_data) - nonzero_count
        )

        unique_nonzero_values = np.unique(
            target_data[
                nonzero_mask[:, column_index],
                column_index
            ]
        )

        field_records.append({
            "field": column_name,
            "zero_count": zero_count,
            "nonzero_count": nonzero_count,
            "nonzero_unique_count": len(
                unique_nonzero_values
            ),
            "nonzero_min": (
                float(np.min(unique_nonzero_values))
                if len(unique_nonzero_values) > 0
                else np.nan
            ),
            "nonzero_max": (
                float(np.max(unique_nonzero_values))
                if len(unique_nonzero_values) > 0
                else np.nan
            ),
        })

        print(
            f"{column_name:8s}："
            f"零值={zero_count}，"
            f"非零值={nonzero_count}"
        )

    unique_counts, frequencies = np.unique(
        nonzero_count_per_row,
        return_counts=True
    )

    print("\n每行包含的非零标签字段数量：")

    for count, frequency in zip(
        unique_counts,
        frequencies
    ):
        print(
            f"非零字段数量={int(count):2d}："
            f"{int(frequency)}个样本"
        )

    field_statistics_df = pd.DataFrame(
        field_records
    )

    return (
        target_data,
        nonzero_mask,
        nonzero_count_per_row,
        field_statistics_df
    )


# ============================================================
# 7. 构造14分类标签
# ============================================================

def build_14_class_labels(
    target_data,
    nonzero_mask,
    nonzero_count_per_row
):
    """
    数据集实际编码规则：

    13个字段全部非零：
        Normal

    只有1个字段非零：
        该非零字段对应故障类别
    """

    sample_count = len(target_data)

    normal_mask = (
        nonzero_count_per_row == 13
    )

    single_fault_mask = (
        nonzero_count_per_row == 1
    )

    invalid_mask = ~(
        normal_mask | single_fault_mask
    )

    if invalid_mask.any():
        invalid_indices = np.where(
            invalid_mask
        )[0]

        print("\n发现不符合编码规则的样本：")

        for index in invalid_indices[:20]:
            active_columns = [
                TARGET_COLUMNS[column_index]
                for column_index in np.where(
                    nonzero_mask[index]
                )[0]
            ]

            print(
                f"Base_Sample_ID={index}，"
                f"非零字段数量="
                f"{nonzero_count_per_row[index]}，"
                f"字段={active_columns}"
            )

        raise ValueError(
            "存在既不是13字段全部非零，"
            "也不是单字段非零的样本。"
        )

    label_14 = np.zeros(
        sample_count,
        dtype=np.int64
    )

    active_target = np.full(
        sample_count,
        "Normal",
        dtype=object
    )

    active_target_value = np.full(
        sample_count,
        np.nan,
        dtype=np.float64
    )

    encoding_pattern = np.full(
        sample_count,
        "",
        dtype=object
    )

    encoding_pattern[
        normal_mask
    ] = "all_13_nonzero_normal"

    encoding_pattern[
        single_fault_mask
    ] = "single_nonzero_fault"

    # 对单故障样本找出唯一非零字段的位置
    fault_row_indices = np.where(
        single_fault_mask
    )[0]

    fault_column_indices = np.argmax(
        nonzero_mask[single_fault_mask],
        axis=1
    )

    # 第0个字段DP对应标签1
    # 第1个字段fcomp1对应标签2
    # ...
    label_14[fault_row_indices] = (
        fault_column_indices + 1
    )

    for row_index, column_index in zip(
        fault_row_indices,
        fault_column_indices
    ):
        active_target[row_index] = (
            TARGET_COLUMNS[column_index]
        )

        active_target_value[row_index] = (
            target_data[row_index, column_index]
        )

    print("\n标签编码识别结果：")
    print(
        f"正常样本，即13字段全部非零："
        f"{int(normal_mask.sum())}"
    )
    print(
        f"单故障样本，即只有1字段非零："
        f"{int(single_fault_mask.sum())}"
    )

    return {
        "label_14": label_14,
        "active_target": active_target,
        "active_target_value": active_target_value,
        "encoding_pattern": encoding_pattern,
        "normal_mask": normal_mask,
        "single_fault_mask": single_fault_mask,
    }


# ============================================================
# 8. 构造4分类标签
# ============================================================

def build_4_class_labels(label_14):
    """将14分类标签归并为4分类标签。"""

    label_4 = np.zeros_like(
        label_14,
        dtype=np.int64
    )

    # DP
    label_4[label_14 == 1] = 1

    # fcomp1～fcomp6
    label_4[
        (label_14 >= 2)
        & (label_14 <= 7)
    ] = 2

    # fcomb1～fcomb6
    label_4[
        (label_14 >= 8)
        & (label_14 <= 13)
    ] = 3

    return label_4


# ============================================================
# 9. 检查标签分布
# ============================================================

def validate_label_distribution(label_14):
    """检查14个类别是否完整。"""

    unique_labels, class_counts = np.unique(
        label_14,
        return_counts=True
    )

    expected_labels = np.arange(
        14
    )

    print("\n14分类总体分布：")

    for label in expected_labels:
        count = int(
            np.sum(label_14 == label)
        )

        print(
            f"{label:2d} "
            f"{LABEL_14_NAMES[label]:8s}："
            f"{count}"
        )

    if not np.array_equal(
        unique_labels,
        expected_labels
    ):
        raise ValueError(
            f"14分类标签不完整。\n"
            f"实际标签：{unique_labels}"
        )

    if not np.all(class_counts == 250):
        print(
            "\n提示：14个类别并非全部为250个样本，"
            "程序仍会按照实际类别分布进行分层划分。"
        )


# ============================================================
# 10. 分层划分
# ============================================================

def create_stratified_split(label_14):
    """按照14分类标签进行80%、10%、10%分层划分。"""

    all_indices = np.arange(
        len(label_14),
        dtype=np.int64
    )

    train_indices, temp_indices = train_test_split(
        all_indices,
        test_size=0.20,
        random_state=RANDOM_SEED,
        shuffle=True,
        stratify=label_14
    )

    val_indices, test_indices = train_test_split(
        temp_indices,
        test_size=0.50,
        random_state=RANDOM_SEED,
        shuffle=True,
        stratify=label_14[temp_indices]
    )

    train_indices = np.sort(
        train_indices.astype(np.int64)
    )

    val_indices = np.sort(
        val_indices.astype(np.int64)
    )

    test_indices = np.sort(
        test_indices.astype(np.int64)
    )

    return (
        train_indices,
        val_indices,
        test_indices
    )


def validate_split(
    train_indices,
    val_indices,
    test_indices,
    sample_count
):
    """检查三个数据集是否重复或遗漏。"""

    train_set = set(
        train_indices.tolist()
    )

    val_set = set(
        val_indices.tolist()
    )

    test_set = set(
        test_indices.tolist()
    )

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

    combined = (
        train_set
        | val_set
        | test_set
    )

    expected = set(
        range(sample_count)
    )

    if combined != expected:
        raise ValueError(
            "训练集、验证集和测试集存在遗漏。"
        )

    print("\n划分完整性检查通过：")
    print("三个子集无重复、无遗漏。")


# ============================================================
# 11. 生成类别分布表
# ============================================================

def create_distribution_dataframe(
    label_14,
    train_indices,
    val_indices,
    test_indices
):
    """统计总体和各数据子集的类别数量。"""

    split_dict = {
        "total": np.arange(
            len(label_14)
        ),
        "train": train_indices,
        "validation": val_indices,
        "test": test_indices,
    }

    records = []

    for split_name, indices in split_dict.items():
        current_labels = label_14[
            indices
        ]

        for label in range(14):
            count = int(
                np.sum(current_labels == label)
            )

            records.append({
                "split": split_name,
                "label_14": label,
                "label_name": LABEL_14_NAMES[label],
                "sample_count": count,
                "split_total": len(indices),
                "ratio_in_split": (
                    count / len(indices)
                ),
            })

    return pd.DataFrame(
        records
    )


# ============================================================
# 12. 保存结果
# ============================================================

def save_results(
    stage1_data,
    condition_df,
    field_statistics_df,
    nonzero_count_per_row,
    label_result,
    label_4,
    train_indices,
    val_indices,
    test_indices
):
    """保存标签和统一数据划分索引。"""

    os.makedirs(
        OUTPUT_DIR,
        exist_ok=True
    )

    label_14 = label_result[
        "label_14"
    ]

    base_sample_id = stage1_data[
        "base_sample_id"
    ].astype(np.int64)

    # --------------------------------------------------------
    # 保存NPZ核心文件
    # --------------------------------------------------------

    split_npz_path = os.path.join(
        OUTPUT_DIR,
        "split_indices.npz"
    )

    np.savez_compressed(
        split_npz_path,

        train_indices=train_indices,
        val_indices=val_indices,
        test_indices=test_indices,

        label_14=label_14,
        label_4=label_4,

        base_sample_id=base_sample_id,

        label_14_names=np.array(
            LABEL_14_NAMES,
            dtype=str
        ),

        label_4_names=np.array(
            LABEL_4_NAMES,
            dtype=str
        ),

        target_columns=np.array(
            TARGET_COLUMNS,
            dtype=str
        ),

        random_seed=np.array(
            [RANDOM_SEED],
            dtype=np.int64
        )
    )

    # --------------------------------------------------------
    # 每个样本所属子集
    # --------------------------------------------------------

    split_name = np.full(
        len(label_14),
        "",
        dtype=object
    )

    split_name[
        train_indices
    ] = "train"

    split_name[
        val_indices
    ] = "validation"

    split_name[
        test_indices
    ] = "test"

    sample_df = pd.DataFrame({
        "Base_Sample_ID": base_sample_id,

        "label_14": label_14,

        "label_14_name": [
            LABEL_14_NAMES[label]
            for label in label_14
        ],

        "label_4": label_4,

        "label_4_name": [
            LABEL_4_NAMES[label]
            for label in label_4
        ],

        "active_target": label_result[
            "active_target"
        ],

        "active_target_value": label_result[
            "active_target_value"
        ],

        "nonzero_target_count": (
            nonzero_count_per_row
        ),

        "encoding_pattern": label_result[
            "encoding_pattern"
        ],

        "split": split_name,
    })

    sample_csv_path = os.path.join(
        OUTPUT_DIR,
        "sample_labels_and_split.csv"
    )

    sample_df.to_csv(
        sample_csv_path,
        index=False,
        encoding="utf-8-sig"
    )

    # --------------------------------------------------------
    # 标签映射表
    # --------------------------------------------------------

    mapping_records = []

    for label_id, label_name in enumerate(
            LABEL_14_NAMES
    ):
        if label_id == 0:
            label_4_value = 0

        elif label_id == 1:
            label_4_value = 1

        elif 2 <= label_id <= 7:
            label_4_value = 2

        else:
            label_4_value = 3

        mapping_records.append({
            "label_14": label_id,
            "label_14_name": label_name,
            "label_4": label_4_value,
            "label_4_name": LABEL_4_NAMES[
                label_4_value
            ],
        })

    mapping_df = pd.DataFrame(
        mapping_records
    )

    distribution_df = create_distribution_dataframe(
        label_14,
        train_indices,
        val_indices,
        test_indices
    )

    split_summary_df = pd.DataFrame({
        "split": [
            "train",
            "validation",
            "test",
            "total",
        ],
        "base_sample_count": [
            len(train_indices),
            len(val_indices),
            len(test_indices),
            len(label_14),
        ],
        "future_multisnr_pair_count": [
            len(train_indices) * 4,
            len(val_indices) * 4,
            len(test_indices) * 4,
            len(label_14) * 4,
        ],
        "ratio": [
            len(train_indices) / len(label_14),
            len(val_indices) / len(label_14),
            len(test_indices) / len(label_14),
            1.0,
        ],
    })

    # --------------------------------------------------------
    # 保存审计Excel
    # --------------------------------------------------------

    audit_path = os.path.join(
        OUTPUT_DIR,
        "label_and_split_audit.xlsx"
    )

    with pd.ExcelWriter(
        audit_path,
        engine="openpyxl"
    ) as writer:

        field_statistics_df.to_excel(
            writer,
            sheet_name="标签字段统计",
            index=False
        )

        mapping_df.to_excel(
            writer,
            sheet_name="标签映射",
            index=False
        )

        distribution_df.to_excel(
            writer,
            sheet_name="类别分布",
            index=False
        )

        split_summary_df.to_excel(
            writer,
            sheet_name="划分概况",
            index=False
        )

        sample_df.to_excel(
            writer,
            sheet_name="全部样本标签",
            index=False
        )

    # --------------------------------------------------------
    # 保存配置
    # --------------------------------------------------------

    config_path = os.path.join(
        OUTPUT_DIR,
        "stage2_config.json"
    )

    config = {
        "stage1_data_path": PREPARED_DATA_PATH,
        "condition_table_path": CONDITION_TABLE_PATH,
        "sample_count": int(len(label_14)),
        "class_count_14": 14,
        "class_count_4": 4,
        "train_count": int(len(train_indices)),
        "validation_count": int(len(val_indices)),
        "test_count": int(len(test_indices)),
        "random_seed": RANDOM_SEED,
        "target_columns": TARGET_COLUMNS,
        "label_14_names": LABEL_14_NAMES,
        "label_4_names": LABEL_4_NAMES,
        "encoding_rule": {
            "normal": (
                "All 13 target fields are nonzero."
            ),
            "fault": (
                "Exactly one target field is nonzero."
            ),
        },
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
        "split_npz_path": split_npz_path,
        "sample_csv_path": sample_csv_path,
        "audit_path": audit_path,
        "config_path": config_path,
    }


# ============================================================
# 13. 主函数
# ============================================================

def main():

    print("=" * 80)
    print("第二步：识别14分类标签并进行分层划分（修正版）")
    print("=" * 80)

    os.makedirs(
        OUTPUT_DIR,
        exist_ok=True
    )

    # --------------------------------------------------------
    # 1. 读取数据
    # --------------------------------------------------------

    print("\n[1/7] 读取第一步结果")

    stage1_data, condition_df = (
        load_stage1_data()
    )

    # --------------------------------------------------------
    # 2. 检查数据
    # --------------------------------------------------------

    print("\n[2/7] 检查数据结构")

    sample_count = validate_input_data(
        stage1_data,
        condition_df
    )

    # --------------------------------------------------------
    # 3. 分析标签编码
    # --------------------------------------------------------

    print("\n[3/7] 分析13个标签字段的编码规律")

    (
        target_data,
        nonzero_mask,
        nonzero_count_per_row,
        field_statistics_df
    ) = analyze_target_encoding(
        condition_df
    )

    # --------------------------------------------------------
    # 4. 构造标签
    # --------------------------------------------------------

    print("\n[4/7] 构造14分类和4分类标签")

    label_result = build_14_class_labels(
        target_data,
        nonzero_mask,
        nonzero_count_per_row
    )

    label_14 = label_result[
        "label_14"
    ]

    label_4 = build_4_class_labels(
        label_14
    )

    validate_label_distribution(
        label_14
    )

    print("\n4分类总体分布：")

    for label in range(4):
        count = int(
            np.sum(label_4 == label)
        )

        print(
            f"{label} "
            f"{LABEL_4_NAMES[label]:8s}："
            f"{count}"
        )

    # --------------------------------------------------------
    # 5. 分层划分
    # --------------------------------------------------------

    print("\n[5/7] 按14分类标签进行分层划分")

    (
        train_indices,
        val_indices,
        test_indices
    ) = create_stratified_split(
        label_14
    )

    print(
        f"训练集：{len(train_indices)}"
    )

    print(
        f"验证集：{len(val_indices)}"
    )

    print(
        f"测试集：{len(test_indices)}"
    )

    validate_split(
        train_indices,
        val_indices,
        test_indices,
        sample_count
    )

    # --------------------------------------------------------
    # 6. 打印各子集类别数量
    # --------------------------------------------------------

    print("\n[6/7] 检查各子集类别分布")

    distribution_df = create_distribution_dataframe(
        label_14,
        train_indices,
        val_indices,
        test_indices
    )

    pivot_table = distribution_df.pivot(
        index=[
            "label_14",
            "label_name"
        ],
        columns="split",
        values="sample_count"
    )

    print(
        pivot_table.to_string()
    )

    # --------------------------------------------------------
    # 7. 保存
    # --------------------------------------------------------

    print("\n[7/7] 保存第二步结果")

    output_paths = save_results(
        stage1_data=stage1_data,
        condition_df=condition_df,
        field_statistics_df=field_statistics_df,
        nonzero_count_per_row=nonzero_count_per_row,
        label_result=label_result,
        label_4=label_4,
        train_indices=train_indices,
        val_indices=val_indices,
        test_indices=test_indices
    )

    print("\n" + "=" * 80)
    print("第二步执行完成")
    print("=" * 80)

    print(f"基础样本总数：{sample_count}")
    print(f"训练集基础样本：{len(train_indices)}")
    print(f"验证集基础样本：{len(val_indices)}")
    print(f"测试集基础样本：{len(test_indices)}")

    print("\n后续多SNR配对数量：")

    print(
        f"训练集："
        f"{len(train_indices)} × 4 = "
        f"{len(train_indices) * 4}"
    )

    print(
        f"验证集："
        f"{len(val_indices)} × 4 = "
        f"{len(val_indices) * 4}"
    )

    print(
        f"测试集："
        f"{len(test_indices)} × 4 = "
        f"{len(test_indices) * 4}"
    )

    print("\n输出文件：")

    for number, path in enumerate(
        output_paths.values(),
        start=1
    ):
        print(f"{number}. {path}")

    print("\n当前仍未进行：")
    print("1. 使用训练集60 dB特征拟合标准化器")
    print("2. 对四组SNR特征统一标准化")
    print("3. 构造输入到60 dB目标的数据对")
    print("4. 训练去噪自编码器")


if __name__ == "__main__":
    main()