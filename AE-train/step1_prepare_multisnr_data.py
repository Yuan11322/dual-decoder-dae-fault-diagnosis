import os
import json
import numpy as np
import pandas as pd


# ============================================================
# 1. 路径配置
# ============================================================

# 四个CSV所在文件夹
DATA_DIR = r"C:\Users\袁泽宇\Desktop\Diesel Engine Faults Features Dataset (3500-DEFault)"

# 第一步结果保存文件夹
OUTPUT_DIR = r"C:\Users\袁泽宇\Desktop\denoising_ae_stage1"

FILE_PATHS = {
    60: os.path.join(DATA_DIR, "Features_2500RPM_60dB_full.csv"),
    30: os.path.join(DATA_DIR, "Features_2500RPM_30dB_full.csv"),
    15: os.path.join(DATA_DIR, "Features_2500RPM_15dB_full.csv"),
    0: os.path.join(DATA_DIR, "Features_2500RPM_0dB_full.csv"),
}


# ============================================================
# 2. 字段配置
# ============================================================

# ------------------------------------------------------------
# 2.1 工况描述字段
# 这些字段暂时不输入去噪自编码器，
# 但需要保留，用于后续构造4分类、14分类和故障严重程度标签
# ------------------------------------------------------------

FAULT_FLAG_COLUMNS = [
    f"F_k{i}" for i in range(1, 25)
]

DP_COLUMNS = [
    "DP"
]

FCOMP_COLUMNS = [
    f"fcomp{i}" for i in range(1, 7)
]

FCOMB_COLUMNS = [
    f"fcomb{i}" for i in range(1, 7)
]

CONDITION_COLUMNS = (
    FAULT_FLAG_COLUMNS
    + DP_COLUMNS
    + FCOMP_COLUMNS
    + FCOMB_COLUMNS
)


# ------------------------------------------------------------
# 2.2 去噪自编码器使用的60维特征
# ------------------------------------------------------------

MP_COLUMNS = [
    f"Mp_{i}" for i in range(1, 7)
]

MU_COLUMNS = [
    f"mu_{i}" for i in range(1, 7)
]

A_COLUMNS = [
    f"A_k{i}" for i in range(1, 25)
]

P_COLUMNS = [
    f"P_k{i}" for i in range(1, 25)
]

FEATURE_COLUMNS = (
    MP_COLUMNS
    + MU_COLUMNS
    + A_COLUMNS
    + P_COLUMNS
)

EXPECTED_COLUMNS = CONDITION_COLUMNS + FEATURE_COLUMNS


# ============================================================
# 3. 工具函数
# ============================================================

def read_csv_robust(file_path):
    """
    尝试使用多种编码读取CSV。
    """

    encodings = [
        "utf-8-sig",
        "utf-8",
        "gbk",
        "gb18030",
    ]

    last_error = None

    for encoding in encodings:
        try:
            df = pd.read_csv(
                file_path,
                encoding=encoding,
                low_memory=False
            )

            print(f"成功读取：{file_path}")
            print(f"使用编码：{encoding}")

            return df

        except UnicodeDecodeError as error:
            last_error = error

    raise RuntimeError(
        f"无法读取文件：{file_path}\n"
        f"最后一次错误：{last_error}"
    )


def clean_dataframe_columns(df):
    """
    清理列名：
    1. 去掉首尾空格；
    2. 去掉BOM；
    3. 删除Excel或Pandas保存时产生的Unnamed索引列。
    """

    df = df.copy()

    cleaned_columns = []

    for column in df.columns:
        column = str(column)
        column = column.replace("\ufeff", "")
        column = column.strip()
        cleaned_columns.append(column)

    df.columns = cleaned_columns

    unnamed_columns = [
        column
        for column in df.columns
        if column.lower().startswith("unnamed:")
    ]

    if unnamed_columns:
        print(f"删除无效索引列：{unnamed_columns}")
        df = df.drop(columns=unnamed_columns)

    return df


def check_duplicate_columns(df, snr):
    """
    检查是否存在重复列名。
    """

    duplicated = df.columns[df.columns.duplicated()].tolist()

    if duplicated:
        raise ValueError(
            f"{snr} dB文件中存在重复列名：{duplicated}"
        )


def check_required_columns(df, snr):
    """
    检查97个预期字段是否全部存在。
    """

    current_columns = list(df.columns)

    missing_columns = [
        column
        for column in EXPECTED_COLUMNS
        if column not in current_columns
    ]

    extra_columns = [
        column
        for column in current_columns
        if column not in EXPECTED_COLUMNS
    ]

    print(f"\n{snr} dB字段检查：")
    print(f"当前字段数：{len(current_columns)}")
    print(f"预期字段数：{len(EXPECTED_COLUMNS)}")

    if missing_columns:
        print("缺少字段：")
        for column in missing_columns:
            print(f"  - {column}")

    if extra_columns:
        print("发现额外字段：")
        for column in extra_columns:
            print(f"  - {column}")

    if missing_columns:
        print("\n当前文件中的全部列名：")
        for index, column in enumerate(current_columns):
            print(f"{index:3d}: {column}")

        raise ValueError(
            f"{snr} dB文件缺少必要字段，"
            f"请根据上面输出检查真实表头。"
        )


def convert_required_columns_to_numeric(df, snr):
    """
    将97个必要字段转换为数值型。

    无法转换的内容会变成NaN，随后进行统计。
    """

    df = df.copy()

    for column in EXPECTED_COLUMNS:
        original_missing = df[column].isna().sum()

        df[column] = pd.to_numeric(
            df[column],
            errors="coerce"
        )

        converted_missing = df[column].isna().sum()

        new_missing = converted_missing - original_missing

        if new_missing > 0:
            print(
                f"警告：{snr} dB 的 {column} 中有 "
                f"{new_missing} 个单元格无法转换为数值。"
            )

    return df


def get_dataframe_audit(df, snr):
    """
    汇总单个文件的数据质量信息。
    """

    numeric_values = df[EXPECTED_COLUMNS].to_numpy(
        dtype=np.float64
    )

    missing_count = int(
        df[EXPECTED_COLUMNS].isna().sum().sum()
    )

    infinite_count = int(
        np.isinf(numeric_values).sum()
    )

    duplicated_rows = int(
        df.duplicated().sum()
    )

    audit = {
        "SNR_dB": snr,
        "row_count": len(df),
        "column_count": len(df.columns),
        "expected_column_count": len(EXPECTED_COLUMNS),
        "condition_column_count": len(CONDITION_COLUMNS),
        "feature_column_count": len(FEATURE_COLUMNS),
        "missing_cell_count": missing_count,
        "infinite_cell_count": infinite_count,
        "duplicated_row_count": duplicated_rows,
    }

    return audit


def compare_column_order(dataframes):
    """
    检查四个文件的全部列顺序是否一致。
    """

    reference_columns = list(dataframes[60].columns)

    for snr in [30, 15, 0]:
        current_columns = list(dataframes[snr].columns)

        if current_columns != reference_columns:
            print(f"\n警告：{snr} dB 与60 dB文件列顺序不一致。")
            print("程序将按照预先定义的字段顺序提取数据。")
        else:
            print(f"{snr} dB 与60 dB文件列顺序一致。")


def compare_condition_data(reference_df, current_df, snr):
    """
    检查同一行的37个工况字段是否一致。

    对于配对去噪训练：
    第i行的0、15、30、60 dB必须属于同一个基础工况。
    """

    reference = reference_df[CONDITION_COLUMNS].to_numpy(
        dtype=np.float64
    )

    current = current_df[CONDITION_COLUMNS].to_numpy(
        dtype=np.float64
    )

    comparison = np.isclose(
        reference,
        current,
        rtol=1e-7,
        atol=1e-9,
        equal_nan=True
    )

    mismatch_position = np.argwhere(~comparison)

    mismatch_cell_count = int(len(mismatch_position))

    if mismatch_cell_count == 0:
        mismatch_row_count = 0
        max_absolute_difference = 0.0

        print(
            f"{snr} dB 与60 dB的工况字段完全一致，"
            f"可以按照行号配对。"
        )

    else:
        mismatch_rows = np.unique(
            mismatch_position[:, 0]
        )

        mismatch_row_count = int(len(mismatch_rows))

        difference = np.abs(reference - current)

        finite_difference = difference[
            np.isfinite(difference)
        ]

        if finite_difference.size > 0:
            max_absolute_difference = float(
                np.max(finite_difference)
            )
        else:
            max_absolute_difference = np.nan

        print(
            f"\n警告：{snr} dB 与60 dB工况字段不完全一致。"
        )
        print(f"不一致单元格数：{mismatch_cell_count}")
        print(f"涉及基础样本数：{mismatch_row_count}")

        print("前10个不一致位置：")

        for row_index, column_index in mismatch_position[:10]:
            column_name = CONDITION_COLUMNS[column_index]

            reference_value = reference[
                row_index,
                column_index
            ]

            current_value = current[
                row_index,
                column_index
            ]

            print(
                f"行={row_index}, "
                f"字段={column_name}, "
                f"60dB={reference_value}, "
                f"{snr}dB={current_value}"
            )

    result = {
        "compared_with": "60dB",
        "current_snr": snr,
        "mismatch_cell_count": mismatch_cell_count,
        "mismatch_row_count": mismatch_row_count,
        "max_absolute_difference": max_absolute_difference,
    }

    return result


def create_feature_statistics(df, snr):
    """
    计算60维特征的基础统计信息。
    """

    records = []

    for column in FEATURE_COLUMNS:
        values = df[column].to_numpy(
            dtype=np.float64
        )

        finite_values = values[
            np.isfinite(values)
        ]

        if finite_values.size > 0:
            mean_value = float(np.mean(finite_values))
            std_value = float(np.std(finite_values))
            min_value = float(np.min(finite_values))
            max_value = float(np.max(finite_values))
        else:
            mean_value = np.nan
            std_value = np.nan
            min_value = np.nan
            max_value = np.nan

        record = {
            "SNR_dB": snr,
            "feature_name": column,
            "mean": mean_value,
            "std": std_value,
            "min": min_value,
            "max": max_value,
            "missing_count": int(np.isnan(values).sum()),
            "infinite_count": int(np.isinf(values).sum()),
        }

        records.append(record)

    return records


def check_feature_validity(feature_arrays):
    """
    去噪模型不能直接输入NaN或无穷大。
    """

    invalid_information = []

    for snr, array in feature_arrays.items():
        nan_count = int(np.isnan(array).sum())
        inf_count = int(np.isinf(array).sum())

        invalid_information.append({
            "SNR_dB": snr,
            "NaN_count": nan_count,
            "Inf_count": inf_count,
        })

        if nan_count > 0 or inf_count > 0:
            raise ValueError(
                f"{snr} dB的60维特征中存在无效数值："
                f"NaN={nan_count}, Inf={inf_count}。\n"
                f"请先检查原始数据，暂时不要直接填补。"
            )

    return invalid_information


# ============================================================
# 4. 主程序
# ============================================================

def main():

    print("=" * 80)
    print("第一步：多SNR柴油机数据读取、核验与整理")
    print("=" * 80)

    os.makedirs(
        OUTPUT_DIR,
        exist_ok=True
    )

    # --------------------------------------------------------
    # 4.1 检查文件是否存在
    # --------------------------------------------------------

    print("\n[1/8] 检查四个CSV文件")

    for snr, file_path in FILE_PATHS.items():
        if not os.path.exists(file_path):
            raise FileNotFoundError(
                f"找不到{snr} dB文件：\n{file_path}"
            )

        print(f"{snr:2d} dB：{file_path}")

    # --------------------------------------------------------
    # 4.2 读取文件
    # --------------------------------------------------------

    print("\n[2/8] 读取四个CSV文件")

    dataframes = {}

    for snr in [60, 30, 15, 0]:
        df = read_csv_robust(
            FILE_PATHS[snr]
        )

        df = clean_dataframe_columns(df)

        check_duplicate_columns(
            df,
            snr
        )

        check_required_columns(
            df,
            snr
        )

        df = convert_required_columns_to_numeric(
            df,
            snr
        )

        dataframes[snr] = df

        print(
            f"{snr} dB数据形状：{df.shape}"
        )

    # --------------------------------------------------------
    # 4.3 检查四个文件行数
    # --------------------------------------------------------

    print("\n[3/8] 检查四个文件的样本数量")

    row_counts = {
        snr: len(df)
        for snr, df in dataframes.items()
    }

    print(f"各文件行数：{row_counts}")

    unique_row_counts = set(
        row_counts.values()
    )

    if len(unique_row_counts) != 1:
        raise ValueError(
            "四个SNR文件的行数不一致，"
            "无法按照相同行号构造去噪训练对。"
        )

    sample_count = len(
        dataframes[60]
    )

    print(f"基础样本总数：{sample_count}")

    if sample_count != 3500:
        print(
            f"提示：框架预计有3500个基础样本，"
            f"当前实际读取到{sample_count}个。"
        )

    # --------------------------------------------------------
    # 4.4 检查列顺序
    # --------------------------------------------------------

    print("\n[4/8] 检查列名和列顺序")

    compare_column_order(
        dataframes
    )

    # --------------------------------------------------------
    # 4.5 检查同一行是否为同一基础工况
    # --------------------------------------------------------

    print("\n[5/8] 检查不同SNR文件的行配对关系")

    alignment_records = []

    for snr in [30, 15, 0]:
        result = compare_condition_data(
            reference_df=dataframes[60],
            current_df=dataframes[snr],
            snr=snr
        )

        alignment_records.append(
            result
        )

    total_mismatch_rows = sum(
        record["mismatch_row_count"]
        for record in alignment_records
    )

    if total_mismatch_rows > 0:
        raise ValueError(
            "不同SNR文件的工况字段存在不一致，"
            "说明四个文件可能没有按照同一基础样本顺序排列。\n"
            "当前不能直接进行输入—目标配对。"
        )

    # --------------------------------------------------------
    # 4.6 提取60维特征
    # --------------------------------------------------------

    print("\n[6/8] 提取60维有效输入特征")

    feature_arrays = {}

    for snr in [60, 30, 15, 0]:
        feature_arrays[snr] = (
            dataframes[snr][FEATURE_COLUMNS]
            .to_numpy(dtype=np.float32)
        )

        print(
            f"X_{snr}形状："
            f"{feature_arrays[snr].shape}"
        )

    expected_shape = (
        sample_count,
        60
    )

    for snr, array in feature_arrays.items():
        if array.shape != expected_shape:
            raise ValueError(
                f"X_{snr}形状错误：{array.shape}，"
                f"预期为：{expected_shape}"
            )

    invalid_records = check_feature_validity(
        feature_arrays
    )

    # --------------------------------------------------------
    # 4.7 构造基础样本编号和工况信息
    # --------------------------------------------------------

    print("\n[7/8] 构造基础样本编号")

    base_sample_id = np.arange(
        sample_count,
        dtype=np.int64
    )

    condition_array = (
        dataframes[60][CONDITION_COLUMNS]
        .to_numpy(dtype=np.float32)
    )

    condition_table = (
        dataframes[60][CONDITION_COLUMNS]
        .copy()
    )

    condition_table.insert(
        0,
        "Base_Sample_ID",
        base_sample_id
    )

    print(
        f"Base_Sample_ID范围："
        f"{base_sample_id.min()}～{base_sample_id.max()}"
    )

    # --------------------------------------------------------
    # 4.8 保存第一步结果
    # --------------------------------------------------------

    print("\n[8/8] 保存第一步结果")

    npz_path = os.path.join(
        OUTPUT_DIR,
        "prepared_multisnr_data.npz"
    )

    np.savez_compressed(
        npz_path,

        X_60=feature_arrays[60],
        X_30=feature_arrays[30],
        X_15=feature_arrays[15],
        X_0=feature_arrays[0],

        base_sample_id=base_sample_id,

        condition_data=condition_array,
        condition_names=np.array(
            CONDITION_COLUMNS,
            dtype=str
        ),

        feature_names=np.array(
            FEATURE_COLUMNS,
            dtype=str
        ),
    )

    # 保存基础工况信息
    condition_csv_path = os.path.join(
        OUTPUT_DIR,
        "base_condition_table.csv"
    )

    condition_table.to_csv(
        condition_csv_path,
        index=False,
        encoding="utf-8-sig"
    )

    # 保存60维特征名称
    feature_name_path = os.path.join(
        OUTPUT_DIR,
        "feature_names.txt"
    )

    with open(
        feature_name_path,
        "w",
        encoding="utf-8"
    ) as file:
        for index, feature_name in enumerate(
            FEATURE_COLUMNS
        ):
            file.write(
                f"{index:02d}\t{feature_name}\n"
            )

    # 数据质量审计
    audit_records = []

    for snr in [60, 30, 15, 0]:
        audit_records.append(
            get_dataframe_audit(
                dataframes[snr],
                snr
            )
        )

    audit_df = pd.DataFrame(
        audit_records
    )

    alignment_df = pd.DataFrame(
        alignment_records
    )

    invalid_df = pd.DataFrame(
        invalid_records
    )

    feature_statistic_records = []

    for snr in [60, 30, 15, 0]:
        feature_statistic_records.extend(
            create_feature_statistics(
                dataframes[snr],
                snr
            )
        )

    feature_statistics_df = pd.DataFrame(
        feature_statistic_records
    )

    audit_excel_path = os.path.join(
        OUTPUT_DIR,
        "data_audit.xlsx"
    )

    try:
        with pd.ExcelWriter(
            audit_excel_path,
            engine="openpyxl"
        ) as writer:

            audit_df.to_excel(
                writer,
                sheet_name="文件概况",
                index=False
            )

            alignment_df.to_excel(
                writer,
                sheet_name="工况配对检查",
                index=False
            )

            invalid_df.to_excel(
                writer,
                sheet_name="无效数值检查",
                index=False
            )

            feature_statistics_df.to_excel(
                writer,
                sheet_name="特征统计",
                index=False
            )

        print(f"数据审计表：{audit_excel_path}")

    except ImportError:
        print(
            "未安装openpyxl，无法生成Excel审计表。"
        )
        print(
            "可以在PyCharm终端运行："
            "pip install openpyxl"
        )

        audit_df.to_csv(
            os.path.join(
                OUTPUT_DIR,
                "data_audit.csv"
            ),
            index=False,
            encoding="utf-8-sig"
        )

    # 保存配置说明
    config_path = os.path.join(
        OUTPUT_DIR,
        "stage1_config.json"
    )

    config = {
        "sample_count": sample_count,
        "original_column_count": len(EXPECTED_COLUMNS),
        "condition_dimension": len(CONDITION_COLUMNS),
        "feature_dimension": len(FEATURE_COLUMNS),
        "snr_versions": [60, 30, 15, 0],
        "feature_columns": FEATURE_COLUMNS,
        "condition_columns": CONDITION_COLUMNS,
        "output_npz": npz_path,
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

    print("\n" + "=" * 80)
    print("第一步执行完成")
    print("=" * 80)

    print(f"基础样本数量：{sample_count}")
    print(f"工况描述维度：{len(CONDITION_COLUMNS)}")
    print(f"模型输入维度：{len(FEATURE_COLUMNS)}")

    print("\n四组特征矩阵：")
    print(f"X_60：{feature_arrays[60].shape}")
    print(f"X_30：{feature_arrays[30].shape}")
    print(f"X_15：{feature_arrays[15].shape}")
    print(f"X_0 ：{feature_arrays[0].shape}")

    print("\n主要输出文件：")
    print(f"1. {npz_path}")
    print(f"2. {condition_csv_path}")
    print(f"3. {feature_name_path}")
    print(f"4. {audit_excel_path}")
    print(f"5. {config_path}")

    print("\n当前还没有进行：")
    print("1. 4分类和14分类标签构造")
    print("2. 训练集、验证集和测试集划分")
    print("3. 数据标准化")
    print("4. 去噪训练数据对构建")
    print("5. 自编码器训练")


if __name__ == "__main__":
    main()