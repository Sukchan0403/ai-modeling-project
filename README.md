# 화재 인명피해 예측 (분류)

인공지능 모델링 2학기 프로젝트. 119 화재 신고 시점 정보만으로 그 화재에서 인명피해가 날지 맞힌다.
질문·결정자·비용은 [`topic_card.md`](topic_card.md), 데이터 설명은 [`data_card.md`](data_card.md).

## 데이터

원본 `data/raw/소방청_연간화재통계_20241231.csv` 는 저장소에 포함되어 있다
(공공데이터포털 [소방청_연간화재통계](https://www.data.go.kr/data/15060386/fileData.do), 이용허락범위 제한 없음).
분할 파일(`data/train.csv` 등)은 스크립트로 다시 만들기 때문에 올리지 않는다.

## 실행 방법

저장소 맨 위 폴더에서 실행한다. Python 3.12.

```bash
pip install -r requirements.txt
python tests/check_common.py   # 공통 모듈 검사 → "모든 검사 통과"
python src/01_look.py          # 데이터 크기·기간·정답 비율
python src/02_split.py         # Train/Valid/Test 분할 → data/*.csv
python src/03_explore.py       # 탐색 그래프 2개 → figures/
python src/04_baselines.py     # 기준선 2개(무작위·사람 규칙) → scoreboard.csv
python src/05_models.py        # 모델 4개 → scoreboard.csv
python src/06_scoreboard_plot.py  # 순위표 막대그래프 → figures/scoreboard_bar.png
python src/07_overfit.py       # 과적합 실험(결정트리 깊이 1~20) → figures/overfit_depth.png
python src/08_threshold.py     # K 1~30% 재현율·정밀도 → figures/threshold_k.png
python src/09_importance.py    # 순열 중요도 → figures/importance.png
python src/10_checks.py        # 누수 실험·시간 분할·5겹 교차검증 (약 15초)
python src/11_final_test.py    # 최종 판정: Test 채점 + 혼동행렬 → figures/confusion_matrix.png
python src/12_report_extras.py # 보고서용 추가 숫자(F1·AUC·임계값·틀린 사례, Valid만 사용)
```

`src/07_overfit.py` 의 결정트리는 깊이만 바꾸고 나머지는 기본값(min_samples_leaf=1)이라, 순위표의 결정트리(min_samples_leaf=20)와 숫자가 다르다.

`data/test.csv` 를 읽는 파일은 `src/11_final_test.py` 하나뿐이다. 최종 판정은 2026-12-04 에 한 번 실행했고, 다시 돌리는 건 숫자 재현 확인용이다(모델을 바꾸는 데 쓰지 않는다).
