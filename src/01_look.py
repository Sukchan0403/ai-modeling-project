"""1차시: 데이터 첫인상 보기 (크기, 기간, 결측, 정답 비율, 열 구분)."""
from common import CAT_FEATURES, LEAK_COLS, load_raw, prepare

print("[이 스크립트가 하는 일]")
print("1. 소방청 화재 원본 CSV를 읽어 크기·기간·결측을 센다.")
print("2. 정답 후보(인명피해·부상·사망 1명 이상)의 건수와 비율을 본다.")
print("3. 특성 열의 범주 수와 누수 열 목록, 유형·장소별 인명피해율을 보여 준다.\n")

raw = load_raw()
df = prepare(raw)

print("=== 크기와 기간 ===")
print(f"행 {raw.shape[0]}건, 열 {raw.shape[1]}개")
print(f"기간: {raw['일시'].min()} ~ {raw['일시'].max()}")
print(f"결측 칸 합계: {raw.isna().sum().sum()}\n")

print("=== 정답 후보 (1명 이상인 화재) ===")
for col in ["인명피해(명)소계", "부상", "사망"]:
    hit = (raw[col] >= 1)
    print(f"{col:<12} {hit.sum():>6}건  비율 {hit.mean():.3f}")
print()

print("=== 특성 열 (신고 시점에 알 수 있음): 범주 수 ===")
for col in CAT_FEATURES:
    print(f"{col:<8} {df[col].nunique()}종")
print()

print("=== 누수 열 (특성으로 쓰지 않음) ===")
print(", ".join(LEAK_COLS))
print()

for col in ["화재유형", "장소대분류"]:
    print(f"=== {col}별 건수와 인명피해율 ===")
    table = df.groupby(col)["y"].agg(건수="size", 인명피해율="mean").sort_values("건수", ascending=False)
    print(table.round(3).to_string())
    print()
