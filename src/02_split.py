"""2차시: Train / Valid / Test 나누기 (60/20/20, 층화, random_state=42)."""
import pandas as pd

from common import TARGET, TEST_PATH, TRAIN_PATH, VALID_PATH, load_raw, prepare, split_data

print("[이 스크립트가 하는 일]")
print("1. 원본에 정답(y)과 시·요일·월을 붙인 뒤 60/20/20으로 층화 분할한다.")
print("2. data/train.csv, valid.csv, test.csv 로 저장한다. (test.csv는 최종 판정 때 한 번만 읽는다)")
print("3. 덩어리마다 건수와 인명피해 비율을 출력한다.\n")

train, valid, test = split_data(prepare(load_raw()))

for part, path in [(train, TRAIN_PATH), (valid, VALID_PATH), (test, TEST_PATH)]:
    part.to_csv(path, index=False, encoding="utf-8-sig")

table = pd.DataFrame({
    "건수": [len(train), len(valid), len(test)],
    "인명피해 건수": [train[TARGET].sum(), valid[TARGET].sum(), test[TARGET].sum()],
    "인명피해 비율": [train[TARGET].mean(), valid[TARGET].mean(), test[TARGET].mean()],
}, index=["Train", "Valid", "Test"])
print(table.round(3).to_string())
print(f"\n합계 {table['건수'].sum()}건 (원본 37614건과 같아야 함)")
