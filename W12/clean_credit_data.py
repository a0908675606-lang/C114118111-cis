import pandas as pd
import numpy as np
import re

RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)

df = pd.read_csv("credit-dirty.csv")
initial_rows = len(df)
print(f"處理前總列數: {initial_rows}")

# 1. ID 處理：排除空值列與重複列，並轉為字串整數格式
null_id_mask = df["ID"].isna()
print(f"排除 ID 為空值的列數: {int(null_id_mask.sum())}")
df = df[~null_id_mask].copy()

df["ID"] = df["ID"].astype(int).astype(str)

dup_id_mask = df.duplicated(subset=["ID"], keep="first")
print(f"排除 ID 重複的列數: {int(dup_id_mask.sum())}")
df = df[~dup_id_mask].copy()

# 2. 移除敏感與資料外洩欄位（依專案經理 Alex 與法遵規範）
# MARITAL_STATUS 依法遵禁止用於授信決策；LEAK_FUTURE_DEFAULT 為未來資訊外洩
df = df.drop(columns=["MARITAL_STATUS", "LEAK_FUTURE_DEFAULT"])
print("已移除敏感與資料外洩欄位: MARITAL_STATUS, LEAK_FUTURE_DEFAULT")

# 3. AGE 處理：'-1'、'unknown' 及超出 18-100 範圍轉為空值
df["AGE"] = pd.to_numeric(df["AGE"], errors="coerce")
df.loc[(df["AGE"] < 18) | (df["AGE"] > 100), "AGE"] = np.nan
df["AGE"] = df["AGE"].astype("Int64")

# 4. PAY_0 處理：'late' 為已逾期但未記錄月數，依業務暫行假設映射為 1（至少逾期 1 個月）
df["PAY_0"] = df["PAY_0"].replace("late", "1").astype("Int64")

# 5. BILL_AMT1 處理：保留空值（新戶尚未出帳）
df["BILL_AMT1"] = pd.to_numeric(df["BILL_AMT1"], errors="coerce")

# 6. default 確認整數型別
df["default"] = df["default"].astype("Int64")

# 7. signup_at 統一為 ISO-8601 UTC 格式，'not-a-date' 轉空值
def to_iso_utc(val):
    if pd.isna(val):
        return np.nan
    s = str(val).strip()
    if s == "" or s == "not-a-date":
        return np.nan
    if re.match(r"^\d{2}/\d{2}/\d{4}$", s):
        dt = pd.to_datetime(s, format="%m/%d/%Y").tz_localize("Asia/Taipei").tz_convert("UTC")
    else:
        dt = pd.to_datetime(s, utc=True)
    return dt.strftime("%Y-%m-%dT%H:%M:%SZ")

df["signup_at"] = df["signup_at"].apply(to_iso_utc)

final_rows = len(df)
missing_req_rows = int(df[["ID", "PAY_0", "default"]].isna().any(axis=1).sum())
print(f"處理後總列數: {final_rows} (共排除 {initial_rows - final_rows} 筆)")
print(f"QA missing_rate: {missing_req_rows}/{final_rows} = {(missing_req_rows/final_rows)*100:.2f}%")

df.to_csv("credit-clean.csv", index=False)
