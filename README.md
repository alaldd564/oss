# 와인 품종 분류 — 모델 비교와 교차검증

scikit-learn의 Wine 데이터셋(화학 성분 13개로 와인 품종 3종 분류, 178개 샘플)으로 여러 분류 모델을 비교하고, 하이퍼파라미터 튜닝과 교차검증으로 최종 모델을 고르는 실험입니다. 오픈소스SW 수업 과제로 진행했습니다. (2026.06)

## 실험 설계

- 학습 80% / 테스트 20%, 품종 비율을 유지하는 층화 분할 (`random_state=42`)
- 비교 모델: 로지스틱 회귀(표준화 포함 파이프라인), 랜덤 포레스트
- 랜덤 포레스트는 `GridSearchCV`로 `n_estimators`, `max_depth`, `min_samples_split` 탐색
- **모델 선택은 학습 데이터의 5-fold 층화 교차검증 점수로만** 하고, 테스트셋은 마지막 성능 확인에만 사용

## 결과

| 모델 | 5-fold CV 정확도 | 테스트 정확도 |
| --- | ---: | ---: |
| 로지스틱 회귀 | 0.979 | 0.972 |
| 랜덤 포레스트 | 0.979 | 1.000 |
| **랜덤 포레스트 + GridSearch (선택)** | **0.986** | 1.000 |

최적 파라미터: `n_estimators=100`, `max_depth=6`, `min_samples_split=6`

테스트셋이 36개로 작아 정확도 1.000은 운이 섞인 값일 수 있으므로, 모델 간 비교는 교차검증 점수를 기준으로 봅니다.

혼동행렬과 ROC 곡선은 `results/`에 있습니다.

## 실행 방법

```bash
pip install -r requirements.txt
python wine_classification.py --out .                       # 학습·비교·튜닝, 결과와 best_model.pkl 저장
python predict_demo.py --model best_model.pkl --save-plot --plot-roc --out results   # 혼동행렬·ROC 시각화
```

## 개선 기록

- 최종 모델을 테스트 정확도로 고르던 방식을 교차검증 점수 기준으로 바꿔, 테스트셋 정보가 모델 선택에 새어 들어가지 않도록 수정
- 더 이상 권장되지 않는 `datetime.utcnow()`를 시간대 정보가 있는 방식으로 교체
