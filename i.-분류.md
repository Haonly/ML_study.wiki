# 분류(Classification)

## 임계값(Thresholding)

로지스틱 회귀는 확률을 반환합니다. 
반환된 확률을 '있는 그대로' 사용하거나(예: 사용자가 이 광고를 클릭할 확률은 0.00023임) 
이진 값으로 변환하여(예: 이 이메일은 스팸임) 사용할 수 있습니다.

로지스틱 회귀 모형에서 특정 이메일에 관해 0.9995가 반환되면 이 이메일은 스팸일 가능성이 매우 높은 메일로 예측된 것입니다. 
이와 반대로 동일한 로지스틱 회귀 모형에서 예측 점수가 0.0003점인 다른 이메일은 스팸이 아닐 가능성이 높습니다. 

그렇다면 예측 점수가 0.6점인 이메일은 어떨까요? 
로지스틱 회귀 값을 이진 카테고리에 매핑하려면 분류 임계값(결정 임계값이라고도 함)을 정의해야 합니다. 

임계값보다 높은 값은 '스팸'을 나타내고 임계값보다 낮은 값은 '스팸 아님'을 나타냅니다. 
분류 임계값은 항상 0.5여야 한다고 생각하기 쉽지만 임계값은 문제에 따라 달라지므로 값을 조정해야 합니다.

***

**참고**

로지스틱 회귀의 임계값 '조정'은 학습률과 같은 Hyperparameter 조정과 다릅니다. 
어떤 임계값을 선택하는가에 따라 실수로 인해 받는 피해의 양이 달라집니다. 

예를 들어 스팸이 아닌 메일을 스팸으로 잘못 라벨을 지정하면 피해가 매우 큽니다. 
하지만 스팸 메일을 스팸 아님으로 잘못 라벨을 지정하면 불편하긴 하지만 치명적인 피해는 아닙니다.

***

## True vs. False and Positive vs. Negative

분류 모델의 예측 성공률, 즉 라벨과 모델의 분류 사이의 상관관계를 NxN 표로 요약할 수 있습니다. 
혼동행렬의 축 중 하나는 모델이 예측한 라벨이고, 다른 축은 실제 라벨입니다. N은 클래스 수를 나타냅니다. 
이진 분류 문제에서는 N=2입니다.

'늑대 예측' 모델을 에로 발생할 수 있는 4가지 결과를 요약하면 다음과 같이 2x2 혼동행렬(confusion matrix)을 사용해 나타낼 수 있습니다.

![image](https://user-images.githubusercontent.com/34606508/75114049-24c20680-5696-11ea-87af-79a5d0c60313.png)

TP=참 양성(True Positives), FP=허위 양성(False Positives)

FN=허위 음성(False Negatives), TN=참 음성(True Negatives)

## 정확성(Accuracy)

정확성은 분류 모델 평가를 위한 측정항목 중 하나입니다. 
비공식적으로 정확성은 모델의 예측이 얼마나 정확한가를 보여줍니다. 
공식적으로 정확성의 정의는 다음과 같습니다.

![image](https://user-images.githubusercontent.com/34606508/75115935-c18ca000-56a6-11ea-9b9d-9feb2a46bc93.png)

이진 분류에서는 다음과 같이 양성과 음성을 기준으로 정확성을 계산할 수도 있습니다.

![image](https://user-images.githubusercontent.com/34606508/75114008-eaf10000-5695-11ea-9457-a752a098d9f3.png)

예를 들어, 악성으로 분류된 종양(포지티브 클래스)과 양성으로 분류된 종양(네거티브 클래스) 모델 100개가 있다고 했을 때, 정확성을 계산한다면

![image](https://user-images.githubusercontent.com/34606508/75115900-6490ea00-56a6-11ea-8213-6b50a73b7de9.png)

![image](https://user-images.githubusercontent.com/34606508/75114032-0cea8280-5696-11ea-97d9-9c1210f80581.png)

정확성은 0.91 또는 91%(총 100개의 예제 중 정확한 예측 91개)로 나타납니다. 
이는 종양 분류자가 악성 종양을 제대로 식별했음을 의미합니다.

종양 데이터 100개 중 
91개는 양성(참 음성 90개와 허위 양성 1개)이고, 
9개는 악성(참 양성 1개와 허위 음성 8개)입니다.

모델은 양성 종양 91개 중 90개를 양성으로 정확히 식별합니다. 뛰어난 예측 능력입니다. 

하지만 악성 종양 9개 가운데 1개만 악성으로 식별합니다. 
악성 종양 9개 중 8개가 미확진 상태로 남았다는 것은 형편없는 예측 결과입니다.

언뜻 보기에는 91% 정확성이 좋아 보일 수 있지만 이 예제에서 항상 양성으로 예측하는 다른 종양 분류자 모델도 정확히 동일한 정확성(91/100의 정확한 예측)을 달성할 것입니다. 
다시 말해 이 모델은 악성 종양과 양성 종양을 구분하는 예측 능력이 0인 모델과 비교해서 전혀 나을 바가 없다는 것입니다.

이와 같이 **클래스 불균형 데이터 세트(class-imbalanced data set)**를 사용하면 양성 라벨수와 음성 라벨수가 상당히 다르므로 정확성만으로는 모든 것을 평가할 수 없습니다.

***

## 정밀도(Precision)

정밀도는 다음 질문에 답하고자 합니다.

```
양성으로 식별된 사례 중 실제로 양성이었던 사례의 비율은 어느 정도인가요?
```

정밀도는 다음과 같이 정의됩니다.

![image](https://user-images.githubusercontent.com/34606508/75114126-c8abb200-5696-11ea-94b4-460f6e8944c3.png)

정확성의 예시를 다시 가져와본다면,

![image](https://user-images.githubusercontent.com/34606508/75114141-dfea9f80-5696-11ea-9dfa-e7b10f89e1dc.png)

![image](https://user-images.githubusercontent.com/34606508/75114152-f1cc4280-5696-11ea-88d0-34fb7383688f.png)

이 모델의 정밀도는 0.5입니다. 
즉, 이 모델에서 어떤 종양이 악성일 것이라고 평가했을 때, 이 평가가 정확할 확률은 50%입니다.

정밀도가 상대적으로 더 중요한 지표인 경우는 실제 Negative 음성인 데이터의 예측을 Positive 양성으로 잘못 판단하게 되면 큰 영향이 발생하는 경우 : 스팸 메일

***

## 재현율(Recall)

재현율은 다음 질문에 답하고자 합니다.

```
실제 양성 중 정확히 양성이라고 식별된 사례의 비율은 어느 정도인가요?
```

재현율은 다음과 같이 정의됩니다.

![image](https://user-images.githubusercontent.com/34606508/75114172-3eb01900-5697-11ea-93e7-8a0fd76fb8d5.png)

정확성의 예시를 다시 가져와본다면,

![image](https://user-images.githubusercontent.com/34606508/75114141-dfea9f80-5696-11ea-9dfa-e7b10f89e1dc.png)

![image](https://user-images.githubusercontent.com/34606508/75114186-52f41600-5697-11ea-8722-c4f28a72de00.png)

이 모델의 재현율은 0.11입니다. 
즉, 이 모델에서는 모든 악성 종양 중 11%가 정확하게 식별됩니다.

재현율가 상대적으로 더 중요한 지표인 경우는 실제 Positive 양성인 데이터의 예측을 Negative 음성인 잘못 판단하게 되면 큰 영향이 발생하는 경우 : 암 진단, 금융사기 판별

***

## 정밀도 및 재현율 (Precision and Recall) 트레이드 오프 (Trade-off)

모델의 효과를 완전히 평가하려면 정밀도와 재현율을 모두 검사해야 합니다. 

그런데 정밀도와 재현율은 서로 상충하는 관계에 있는 경우가 많습니다. 
즉, 정밀도가 향상되면 대개 재현율이 감소되고 반대의 경우도 마찬가지입니다. 

이메일 분류 모델로 만든 예측 30개를 보여주는 다음 그림에서 이 개념을 살펴보겠습니다. 
분류 임계값 오른쪽에 있는 메일은 '스팸'으로 분류되는 반면 왼쪽에 있는 메일은 '스팸 아님'으로 분류됩니다.

![image](https://user-images.githubusercontent.com/34606508/75114205-8afb5900-5697-11ea-9699-ba3d43d62497.png)

그림에 표시된 결과를 토대로 정밀도와 재현율을 계산해 보겠습니다.

![image](https://user-images.githubusercontent.com/34606508/75114209-9cdcfc00-5697-11ea-9a4e-3f438d4887a2.png)

**정밀도**는 정확하게 분류된 **스팸으로 신고된 이메일**의 비율, 
즉 임계값 선 오른쪽에 있으며 그림에 초록색으로 표시된 점의 비율을 측정합니다.

![image](https://user-images.githubusercontent.com/34606508/75114219-b67e4380-5697-11ea-88fa-1ce6d6660f8b.png)

**재현율**은 정확하게 분류된 **실제 스팸 이메일**의 비율, 
즉 그림에서 임계값 선 오른쪽에 있는 초록색 점의 비율을 측정합니다.

![image](https://user-images.githubusercontent.com/34606508/75114243-ecbbc300-5697-11ea-8caf-aed010d23e59.png)

***

다음 그림은 분류 임계값이 증가하는 것의 효과를 보여줍니다.

![image](https://user-images.githubusercontent.com/34606508/75114256-05c47400-5698-11ea-947a-54360ac9a8fb.png)

허위 양성(FP)수는 감소하지만 허위 음성(FN)수는 증가합니다. 
따라서 정밀도는 증가하는 반면 재현율은 감소합니다.

![image](https://user-images.githubusercontent.com/34606508/75114268-1aa10780-5698-11ea-8593-fe82bbaed605.png)

***

이와 반대로 다음 그림은 원래 위치로부터 분류 임계값이 감소하는 것의 효과를 보여줍니다.

![image](https://user-images.githubusercontent.com/34606508/75114292-42906b00-5698-11ea-8136-8127f154fc28.png)

허위 양성(FP)이 증가하고 허위 음성(FN)은 감소합니다. 
따라서 이번에는 정밀도가 감소하고 재현율이 증가합니다.

![image](https://user-images.githubusercontent.com/34606508/75114300-56d46800-5698-11ea-880b-0b7abc3827e2.png)

***

## F1-Score

F1 score는 정밀도(Precision)와 재현율(Recall)의 조화평균입니다.

![image](https://user-images.githubusercontent.com/34606508/75114662-63a68b00-569b-11ea-90a2-d480059653e9.png)

   * 정밀도와 재현율이 모두 중요한 경우
   * 둘을 따로 볼 경우 Trade-off 관계가 발생하여 판단 어려움
   * 이 경우 둘을 조화평균한 F1-Score 사용

![image](https://user-images.githubusercontent.com/34606508/75114624-f4c93200-569a-11ea-8571-87366d8a76e6.png)

   * F1-Score는 정밀도와 재현율을 동등하게 계산한 경우이며
   * 정밀도에 더 가중치를 주고 싶은경우 β를 1 이상으로 입력
   * 재현율에 더 가중치를 주고 싶은경우 β를 0~1로 입력

출처 : http://seb.kr/w/F1_%EC%8A%A4%EC%BD%94%EC%96%B4

조화평균을 사용하는 이유는 
정밀도와 재현율, 두가지 값 중 어느 한가지 값이라도 극단적으로 낮다면 F1 Score도 낮게 나오고, 
두값 모두 높아야만 F1 Score가 높게 나올 수 있게 하기 위함입니다.

조화평균의 기하학적 의미 :

![image](https://user-images.githubusercontent.com/34606508/75114833-dfed9e00-569c-11ea-9dd4-78c038e0335a.png)

출처 : http://ko.mathteacher.wikidok.net/wp-d/5b822b6e9ec8a5e03ff7b00f/View

***

## ROC 곡선

ROC 곡선(receiver operating characteristic curve 수신자 조작 특성 곡선)은 모든 분류 임계값에서 분류 모델의 성능을 보여주는 그래프입니다. 
이 곡선은 다음 두 매개변수를 표시합니다.

   * 참 양성 비율(TPR)
   * 허위 양성 비율(FPR)

**참 양성 비율(TPR)**은 재현율의 동의어이며, 따라서 다음과 같이 정의됩니다.

![image](https://user-images.githubusercontent.com/34606508/75114857-293ded80-569d-11ea-9852-a470f33a3563.png)

**허위 양성 비율(FPR)**은 다음과 같이 정의됩니다.

![image](https://user-images.githubusercontent.com/34606508/75114862-2f33ce80-569d-11ea-87c7-afd871d7413b.png)

ROC 곡선은 다양한 분류 임계값의 TPR 및 FPR을 나타냅니다. 
분류 임계값을 낮추면 더 많은 항목이 양성으로 분류되므로 거짓양성과 참양성이 모두 증가합니다. 

다음 그림에서는 일반적인 ROC 곡선을 보여줍니다.

![image](https://user-images.githubusercontent.com/34606508/75114895-70c47980-569d-11ea-9fe3-acd5fb38b628.png)

ROC 곡선의 점을 계산하기 위해 분류 임계값이 다른 로지스틱 회귀 모형을 여러 번 평가할 수 있지만 이 방법은 효율적이지 않습니다. 

다행히 이 정보를 제공할 수 있는 효율적인 정렬 기반 알고리즘이 있는데, 이를 AUC라고 합니다.

## AUC: Area Under the ROC Curve (ROC 곡선 아래 영역)

**AUC**는 'ROC 곡선 아래 영역'을 의미합니다. 
즉, AUC는 (0,0)에서 (1,1)까지 전체 ROC 곡선 아래에 있는 전체 2차원 영역을 측정합니다.(적분학을 생각해 보세요)

![image](https://user-images.githubusercontent.com/34606508/75114934-9f425480-569d-11ea-88e9-5aaa651e4cac.png)

AUC는 가능한 모든 분류 임계값에서 성능의 집계 측정값을 제공합니다. 
AUC를 해석하는 한 가지 방법은 모델이 임의의 양성(positive) 예를 임의의 음성(negative) 예보다 더 높게 평가할 확률입니다. 

예를 들어 다음 예에서는 로지스틱 회귀 예측의 오름차순으로 왼쪽에서 오른쪽으로 정렬되어 있습니다.

![image](https://user-images.githubusercontent.com/34606508/75115022-80908d80-569e-11ea-8578-583b9dc98ab6.png)

AUC는 임의의 양성(초록색) 예제가 임의의 음성(빨간색) 예제의 오른쪽에 배치되는 확률을 나타냅니다.

AUC 값의 범위는 0~1입니다. 
예측이 100% 잘못된 모델의 AUC는 0.0이고 예측이 100% 정확한 모델의 AUC는 1.0입니다.

AUC는 다음 두 가지 이유로 이상적입니다.

   * AUC는 **척도 불변(scale-invariant)**입니다. AUC는 절대값이 아니라 예측이 얼마나 잘 평가되는지 측정합니다.
   * AUC는 **분류 임계값 불변(classification-threshold-invariant)**입니다. AUC는 어떤 분류 임계값이 선택되었는지와 상관없이 모델의 예측 품질을 측정합니다.

하지만 이러한 두 이유는 특정 사용 사례에서 AUC의 유용성을 제한할 수 있다는 단점이 있습니다.

   * **척도 불변이 항상 이상적인 것은 아닙니다.** 예를 들어 잘 보정된 확률 결과가 필요한 경우가 있는데 AUC로는 이 정보를 알 수 없습니다.

   * **분류 임계값 불변이 항상 이상적인 것은 아닙니다.** 허위 음성(FN) 비용과 허위 양성(FP) 비용에 큰 차이가 있는 경우 한 가지 유형의 분류 오류를 최소화하는 것은 위험할 수 있습니다. 예를 들어 이메일 스팸 감지를 실행할 때 허위 양성(FP)의 최소화로 인해 허위 음성(FN)이 크게 증가한다고 해도 허위 양성(FP) 최소화를 우선시하고 싶을 수 있습니다. AUC는 이런 유형의 최적화에 유용한 측정항목이 아닙니다.

***

## 예측 편향(Prediction Bias)

로지스틱 회귀 예측은 편향되지 않아야 합니다. 즉, 다음과 같아야 합니다.

```
'예측 평균' ≈ '관찰 평균'
```
**예측 편향**은 두 평균이 서로 얼마나 멀리 떨어져 있는지 측정하는 수량입니다. 즉, 다음과 같습니다.

```
예측 편향 = 예측 평균 - 데이터셋의 라벨들의 평균
```

**Note**: "Prediction bias" is a different quantity than bias (the b in wx + b).

0이 아닌 유의미한 예측 편향은 모델 어딘가에 버그가 있다는 의미입니다. 
이는 양성인 라벨이 발생하는 빈도에 있어서 모델이 잘못되었음을 보여줍니다.

평균적으로 전체 이메일의 1%가 스팸이라고 예를 들어 보겠습니다. 
어떤 이메일에 대해 전혀 모르는 경우 메일의 1%는 스팸일 수 있다고 예측해야 합니다. 마찬가지로 적절한 스팸 모델은 이메일의 1%가 스팸일 수 있다고 평균적으로 예측해야 합니다. 

다시 말해서 각 이메일이 스팸으로 예측될 가능성의 평균을 내면 결과는 1%여야 합니다. 
그런데 모델이 스팸 가능성을 평균 20%로 예측한다면 예측 편향을 드러내는 것으로 결론을 내릴 수 있습니다.

예측 편향이 나타날 수 있는 근본 원인은 다음과 같습니다.

   * 불완전한 특성 세트
   * 노이즈 데이터 세트
   * 결함이 있는 파이프라인
   * 편향된 학습 샘플
   * 지나치게 강한 정규화

예측 편향을 줄이기 위해 모델의 결과를 조정하는 캘리브레이션 레이어(calibration layer)를 추가하여 학습한 모델을 사후 처리하는 방법으로 예측 편향을 수정하고자 할 수 있습니다. 

예를 들어 모델의 편향이 +3%인 경우 평균 예측을 3% 낮추는 캘리브레이션 레이어를 추가할 수 있습니다. 하지만 캘리브레이션 레이어 추가는 다음과 같은 이유로 바람직하지 않습니다.

   * 원인이 아니라 증상만을 수정합니다.
   * 최신 상태로 유지하기 어려운 불안정한 시스템이 구축됩니다.

가능하면 캘리브레이션 레이어를 사용하지 않는 것이 좋습니다. 
캘리브레이션 레이어를 사용하는 프로젝트는 캘리브레이션 레이어를 사용하여 모델의 모든 문제를 수정하기 때문에 이에 대한 의존도가 높아지는 경향이 있습니다. 
결국 캘리브레이션 레이어를 유지 관리하느라 더욱 어려워질 수 있습니다.

**참고:**
```
적절한 모델의 편향은 대개 0에 가깝습니다. 
그러나 예측 편향이 낮다고 해서 모델이 적합하다는 것을 증명하는 것은 아닙니다.
매우 부적절한 모델의 경우에도 예측 편향이 0일 수 있습니다.
예를 들어 모든 예제의 평균 값만 예측하는 모델은 편향이 0이어도 부적합한 모델입니다.
```

## 버케팅 및 예측 편향 (Bucketing and Prediction Bias)

로지스틱 회귀는 0과 1 사이의 값을 예측합니다. 
하지만 라벨이 있는 모든 예제는 정확히 0(예를 들면 '스팸 아님'을 의미함) 또는 정확히 1(예를 들면 '스팸'을 의미함)입니다. 
따라서 예측 편향을 검사할 때 예제 하나만을 토대로 해서는 예측을 정확하게 판단할 수 없습니다. 
예제의 '버킷'을 대상으로 예측 편향을 검사해야 합니다. 
즉, 로지스틱 회귀의 예측 편향은 예제들을 충분히 모아서 예측된 값(예: 0.392)을 관찰된 값(예: 0.394)과 비교할 수 있는 경우에만 의미가 있습니다.

다음 방법으로 버킷을 구성할 수 있습니다.

   * 타겟 예측을 선형으로 분류
   * 분위 형성 (Forming quantiles)

***

다음과 같은 특정 모델의 캘리브레이션 플롯(calibration plot)을 가정해 보겠습니다. 각 점은 값 1,000개의 버킷을 나타냅니다. 

축의 의미는 다음과 같습니다.

   * x축은 모델이 해당 버킷을 예측한 값의 평균을 나타냅니다.
   * y축은 해당 버킷의 데이터 세트에 있는 값의 실제 평균을 나타냅니다.

![image](https://user-images.githubusercontent.com/34606508/75115339-c51d2880-56a0-11ea-866c-3e8f8c50ad41.png)

모델의 일부에서만 예측이 저조한 이유가 무엇일까요? 가능한 몇 가지 이유는 다음과 같습니다.

   * 학습 세트가 데이터 공간의 특정 하위 집합을 충분히 대표하지 않습니다.
   * 데이터 세트의 일부 하위 집합이 다른 하위 집합보다 노이즈가 많습니다.
   * 모델이 지나치게 정규화되어 있습니다. (람다 값을 줄여보세요.)


## 실습 : 로지스틱 회귀

학습 목표:

   * 이전 실습의 주택 가격 중간값 예측 모델을 이진 분류 모델로 재편한다.
   * 이진 분류 문제에서 로지스틱 회귀와 선형 회귀의 효과를 비교한다.

이전 실습과 동일하게 캘리포니아 주택 데이터 세트를 사용하되, 이번에는 특정 지역의 거주 비용이 높은지 여부를 예측하는 이진 분류 문제로 바꿔 보겠습니다.

### 이진 분류 문제로 전환

데이터 세트의 타겟은 숫자(연속 값) 특성인 median_house_value입니다. 
이 연속 값에 임계값을 적용하여 부울 라벨을 만들 수 있습니다.

특정 지역을 나타내는 특성이 주어질 때 거주 비용이 높은 지역인지를 예측하려고 합니다. 
데이터 학습 및 평가를 위한 타겟을 준비하기 위해, 분류 임계값을 주택 가격 중앙값에 대한 75번째 백분위수(약 265,000)로 정의하겠습니다. 
주택 가격이 임계값보다 높으면 라벨이 1로, 그렇지 않으면 라벨이 0으로 지정됩니다.

median_house_value를 타겟으로 사용하는 대신 median_house_value_is_high라는 이진 타겟을 새로 만들고 있습니다.

```python
def preprocess_features(california_housing_dataframe):
  """Prepares input features from California housing data set.

  Args:
    california_housing_dataframe: A Pandas DataFrame expected to contain data
      from the California housing data set.
  Returns:
    A DataFrame that contains the features to be used for the model, including
    synthetic features.
  """
  selected_features = california_housing_dataframe[
    ["latitude",
     "longitude",
     "housing_median_age",
     "total_rooms",
     "total_bedrooms",
     "population",
     "households",
     "median_income"]]
  processed_features = selected_features.copy()
  # Create a synthetic feature.
  processed_features["rooms_per_person"] = (
    california_housing_dataframe["total_rooms"] /
    california_housing_dataframe["population"])
  return processed_features

def preprocess_targets(california_housing_dataframe):
  """Prepares target features (i.e., labels) from California housing data set.

  Args:
    california_housing_dataframe: A Pandas DataFrame expected to contain data
      from the California housing data set.
  Returns:
    A DataFrame that contains the target feature.
  """
  output_targets = pd.DataFrame()
  # Create a boolean categorical feature representing whether the
  # median_house_value is above a set threshold.
  output_targets["median_house_value_is_high"] = (
    california_housing_dataframe["median_house_value"] > 265000).astype(float)
  return output_targets
```

```python
# Choose the first 12000 (out of 17000) examples for training.
training_examples = preprocess_features(california_housing_dataframe.head(12000))
training_targets = preprocess_targets(california_housing_dataframe.head(12000))

# Choose the last 5000 (out of 17000) examples for validation.
validation_examples = preprocess_features(california_housing_dataframe.tail(5000))
validation_targets = preprocess_targets(california_housing_dataframe.tail(5000))
```

## 선형 회귀의 성능 측정

로지스틱 회귀가 효과적인 이유를 확인하기 위해, 우선 선형 회귀를 사용하는 단순 모델을 학습시켜 보겠습니다. 
이 모델에서는 {0, 1} 집합에 속하는 값을 갖는 라벨을 사용하며 0 또는 1에 최대한 가까운 연속 값을 예측하려고 시도합니다. 
또한 출력을 확률로 해석하려고 하므로 (0, 1) 범위 내에서 출력되는 것이 이상적입니다. 
그런 다음 임계값 0.5를 적용하여 라벨을 결정합니다.

LinearRegressor로 선형 회귀 모델을 학습시킵니다.

```python
def construct_feature_columns(input_features):
  """Construct the TensorFlow Feature Columns.

  Args:
    input_features: The names of the numerical input features to use.
  Returns:
    A set of feature columns
  """
  return set([tf.feature_column.numeric_column(my_feature)
              for my_feature in input_features])
```

```python
def my_input_fn(features, targets, batch_size=1, shuffle=True, num_epochs=None):
    """Trains a linear regression model.
  
    Args:
      features: pandas DataFrame of features
      targets: pandas DataFrame of targets
      batch_size: Size of batches to be passed to the model
      shuffle: True or False. Whether to shuffle the data.
      num_epochs: Number of epochs for which data should be repeated. None = repeat indefinitely
    Returns:
      Tuple of (features, labels) for next data batch
    """
    
    # Convert pandas data into a dict of np arrays.
    features = {key:np.array(value) for key,value in dict(features).items()}                                            
 
    # Construct a dataset, and configure batching/repeating.
    ds = Dataset.from_tensor_slices((features,targets)) # warning: 2GB limit
    ds = ds.batch(batch_size).repeat(num_epochs)
    
    # Shuffle the data, if specified.
    if shuffle:
      ds = ds.shuffle(10000)
    
    # Return the next batch of data.
    features, labels = ds.make_one_shot_iterator().get_next()
    return features, labels
```

```python
def train_linear_regressor_model(
    learning_rate,
    steps,
    batch_size,
    training_examples,
    training_targets,
    validation_examples,
    validation_targets):
  """Trains a linear regression model.
  
  In addition to training, this function also prints training progress information,
  as well as a plot of the training and validation loss over time.
  
  Args:
    learning_rate: A `float`, the learning rate.
    steps: A non-zero `int`, the total number of training steps. A training step
      consists of a forward and backward pass using a single batch.
    batch_size: A non-zero `int`, the batch size.
    training_examples: A `DataFrame` containing one or more columns from
      `california_housing_dataframe` to use as input features for training.
    training_targets: A `DataFrame` containing exactly one column from
      `california_housing_dataframe` to use as target for training.
    validation_examples: A `DataFrame` containing one or more columns from
      `california_housing_dataframe` to use as input features for validation.
    validation_targets: A `DataFrame` containing exactly one column from
      `california_housing_dataframe` to use as target for validation.
      
  Returns:
    A `LinearRegressor` object trained on the training data.
  """

  periods = 10
  steps_per_period = steps / periods

  # Create a linear regressor object.
  my_optimizer = tf.train.GradientDescentOptimizer(learning_rate=learning_rate)
  my_optimizer = tf.contrib.estimator.clip_gradients_by_norm(my_optimizer, 5.0)
  linear_regressor = tf.estimator.LinearRegressor(
      feature_columns=construct_feature_columns(training_examples),
      optimizer=my_optimizer
  )
    
  # Create input functions.  
  training_input_fn = lambda: my_input_fn(training_examples, 
                                          training_targets["median_house_value_is_high"], 
                                          batch_size=batch_size)
  predict_training_input_fn = lambda: my_input_fn(training_examples, 
                                                  training_targets["median_house_value_is_high"], 
                                                  num_epochs=1, 
                                                  shuffle=False)
  predict_validation_input_fn = lambda: my_input_fn(validation_examples, 
                                                    validation_targets["median_house_value_is_high"], 
                                                    num_epochs=1, 
                                                    shuffle=False)

  # Train the model, but do so inside a loop so that we can periodically assess
  # loss metrics.
  print("Training model...")
  print("RMSE (on training data):")
  training_rmse = []
  validation_rmse = []
  for period in range (0, periods):
    # Train the model, starting from the prior state.
    linear_regressor.train(
        input_fn=training_input_fn,
        steps=steps_per_period
    )
    
    # Take a break and compute predictions.
    training_predictions = linear_regressor.predict(input_fn=predict_training_input_fn)
    training_predictions = np.array([item['predictions'][0] for item in training_predictions])
    
    validation_predictions = linear_regressor.predict(input_fn=predict_validation_input_fn)
    validation_predictions = np.array([item['predictions'][0] for item in validation_predictions])
    
    # Compute training and validation loss.
    training_root_mean_squared_error = math.sqrt(
        metrics.mean_squared_error(training_predictions, training_targets))
    validation_root_mean_squared_error = math.sqrt(
        metrics.mean_squared_error(validation_predictions, validation_targets))
    # Occasionally print the current loss.
    print("  period %02d : %0.2f" % (period, training_root_mean_squared_error))
    # Add the loss metrics from this period to our list.
    training_rmse.append(training_root_mean_squared_error)
    validation_rmse.append(validation_root_mean_squared_error)
  print("Model training finished.")
  
  # Output a graph of loss metrics over periods.
  plt.ylabel("RMSE")
  plt.xlabel("Periods")
  plt.title("Root Mean Squared Error vs. Periods")
  plt.tight_layout()
  plt.plot(training_rmse, label="training")
  plt.plot(validation_rmse, label="validation")
  plt.legend()

  return linear_regressor
```

```python
linear_regressor = train_linear_regressor_model(
    learning_rate=0.000001,
    steps=200,
    batch_size=20,
    training_examples=training_examples,
    training_targets=training_targets,
    validation_examples=validation_examples,
    validation_targets=validation_targets)
```

![image](https://user-images.githubusercontent.com/34606508/75130649-e0c11700-5712-11ea-813d-974ab37b240c.png)

## 예측의 LogLoss 계산 가능성 확인

LinearRegressor는 L2 손실을 사용하므로 출력이 확률로 해석되는 경우 오분류에 효과적으로 페널티를 부여하지 못합니다. 
예를 들어 음성 예가 양성으로 분류되는 확률이 0.9인 경우와 0.9999인 경우에는 커다란 차이가 있어야 하지만 L2 손실은 두 경우를 분명하게 구분하지 않습니다.

반면, LogLoss는 이러한 "신뢰 오차"에 훨씬 큰 페널티를 부여합니다. LogLoss는 다음과 같이 정의됩니다.

![image](https://user-images.githubusercontent.com/34606508/75130619-ba9b7700-5712-11ea-889a-85e668c8de14.png)

우선, LinearRegressor.predict를 사용하여 예측 값을 가져올 수 있습니다.

```python
predict_validation_input_fn = lambda: my_input_fn(validation_examples, 
                                                  validation_targets["median_house_value_is_high"], 
                                                  num_epochs=1, 
                                                  shuffle=False)

validation_predictions = linear_regressor.predict(input_fn=predict_validation_input_fn)
validation_predictions = np.array([item['predictions'][0] for item in validation_predictions])

_ = plt.hist(validation_predictions)
```

![image](https://user-images.githubusercontent.com/34606508/75130763-59c06e80-5713-11ea-9043-28a8a1b187e4.png)

## 로지스틱 회귀 모델을 학습시키고 검증세트로 LogLoss 계산

로지스틱 회귀를 사용하려면 `LinearRegressor` 대신 [LinearClassifier](https://www.tensorflow.org/api_docs/python/tf/estimator/LinearClassifier)를 사용합니다.

**NOTE**: 

`LinearClassifier` 모델에서 `train()` 및 `predict()`를 실행할 때는 반환된 dict의 `"probabilities"` 키를 통해 예측된 실수값 확률에 액세스할 수 있습니다(예: `predictions["probabilities"]`). 

Sklearn의 [log_loss](http://scikit-learn.org/stable/modules/generated/sklearn.metrics.log_loss.html) 함수를 사용하면 이러한 확률로 LogLoss를 편리하게 계산할 수 있습니다.

```python
def train_linear_classifier_model(
    learning_rate,
    steps,
    batch_size,
    training_examples,
    training_targets,
    validation_examples,
    validation_targets):
  """Trains a linear classification model.
  
  In addition to training, this function also prints training progress information,
  as well as a plot of the training and validation loss over time.
  
  Args:
    learning_rate: A `float`, the learning rate.
    steps: A non-zero `int`, the total number of training steps. A training step
      consists of a forward and backward pass using a single batch.
    batch_size: A non-zero `int`, the batch size.
    training_examples: A `DataFrame` containing one or more columns from
      `california_housing_dataframe` to use as input features for training.
    training_targets: A `DataFrame` containing exactly one column from
      `california_housing_dataframe` to use as target for training.
    validation_examples: A `DataFrame` containing one or more columns from
      `california_housing_dataframe` to use as input features for validation.
    validation_targets: A `DataFrame` containing exactly one column from
      `california_housing_dataframe` to use as target for validation.
      
  Returns:
    A `LinearClassifier` object trained on the training data.
  """

  periods = 10
  steps_per_period = steps / periods
  
  # Create a linear classifier object.
  my_optimizer = tf.train.GradientDescentOptimizer(learning_rate=learning_rate)
  my_optimizer = tf.contrib.estimator.clip_gradients_by_norm(my_optimizer, 5.0)  
  linear_classifier = tf.estimator.LinearClassifier(
      feature_columns=construct_feature_columns(training_examples),
      optimizer=my_optimizer
  )
  
  # Create input functions.
  training_input_fn = lambda: my_input_fn(training_examples, 
                                          training_targets["median_house_value_is_high"], 
                                          batch_size=batch_size)
  predict_training_input_fn = lambda: my_input_fn(training_examples, 
                                                  training_targets["median_house_value_is_high"], 
                                                  num_epochs=1, 
                                                  shuffle=False)
  predict_validation_input_fn = lambda: my_input_fn(validation_examples, 
                                                    validation_targets["median_house_value_is_high"], 
                                                    num_epochs=1, 
                                                    shuffle=False)
  
  # Train the model, but do so inside a loop so that we can periodically assess
  # loss metrics.
  print("Training model...")
  print("LogLoss (on training data):")
  training_log_losses = []
  validation_log_losses = []
  for period in range (0, periods):
    # Train the model, starting from the prior state.
    linear_classifier.train(
        input_fn=training_input_fn,
        steps=steps_per_period
    )
    # Take a break and compute predictions.    
    training_probabilities = linear_classifier.predict(input_fn=predict_training_input_fn)
    training_probabilities = np.array([item['probabilities'] for item in training_probabilities])
    
    validation_probabilities = linear_classifier.predict(input_fn=predict_validation_input_fn)
    validation_probabilities = np.array([item['probabilities'] for item in validation_probabilities])
    
    training_log_loss = metrics.log_loss(training_targets, training_probabilities)
    validation_log_loss = metrics.log_loss(validation_targets, validation_probabilities)
    # Occasionally print the current loss.
    print("  period %02d : %0.2f" % (period, training_log_loss))
    # Add the loss metrics from this period to our list.
    training_log_losses.append(training_log_loss)
    validation_log_losses.append(validation_log_loss)
  print("Model training finished.")
  
  # Output a graph of loss metrics over periods.
  plt.ylabel("LogLoss")
  plt.xlabel("Periods")
  plt.title("LogLoss vs. Periods")
  plt.tight_layout()
  plt.plot(training_log_losses, label="training")
  plt.plot(validation_log_losses, label="validation")
  plt.legend()

  return linear_classifier
```

```python
linear_classifier = train_linear_classifier_model(
    learning_rate=0.000005,
    steps=500,
    batch_size=20,
    training_examples=training_examples,
    training_targets=training_targets,
    validation_examples=validation_examples,
    validation_targets=validation_targets)
```

![image](https://user-images.githubusercontent.com/34606508/75130868-c3407d00-5713-11ea-966d-a614f59f22d4.png)

## 검증 세트로 정확성 계산 및 ROC 곡선 도식화

분류에 유용한 몇 가지 측정항목은 모델 [정확성](https://en.wikipedia.org/wiki/Accuracy_and_precision#In_binary_classification), [ROC 곡선](https://en.wikipedia.org/wiki/Receiver_operating_characteristic) 및 AUC(ROC 곡선 아래 영역)입니다. 
이러한 측정항목을 조사해 보겠습니다.

`LinearClassifier.evaluate`는 정확성 및 AUC 등의 유용한 측정항목을 계산합니다.

```python
evaluation_metrics = linear_classifier.evaluate(input_fn=predict_validation_input_fn)

print("AUC on the validation set: %0.2f" % evaluation_metrics['auc'])
print("Accuracy on the validation set: %0.2f" % evaluation_metrics['accuracy'])
```

```
AUC on the validation set: 0.72
Accuracy on the validation set: 0.74
```

`LinearClassifier.predict` 및 Sklearn의 [roc_curve](http://scikit-learn.org/stable/modules/model_evaluation.html#roc-metrics) 등으로 계산되는 클래스 확률을 사용하여 ROC 곡선을 도식화하는 데 필요한 참양성률 및 거짓양성률을 가져올 수 있습니다.

```python
validation_probabilities = linear_classifier.predict(input_fn=predict_validation_input_fn)
# Get just the probabilities for the positive class.
validation_probabilities = np.array([item['probabilities'][1] for item in validation_probabilities])

false_positive_rate, true_positive_rate, thresholds = metrics.roc_curve(
    validation_targets, validation_probabilities)
plt.plot(false_positive_rate, true_positive_rate, label="our model")
plt.plot([0, 1], [0, 1], label="random classifier")
_ = plt.legend(loc=2)
```

![image](https://user-images.githubusercontent.com/34606508/75130922-01d63780-5714-11ea-967a-4d55d608172f.png)


## 학습시킨 모델의 학습 설정을 조정하여 AUC를 개선

어떤 측정항목을 개선하면 다른 측정항목이 악화되는 경우가 종종 나타나므로, 적절하게 균형이 맞는 설정을 찾아야 합니다.

효과적인 해결 방법 중 하나는 과적합이 나타나지 않는 범위 내에서 더 오랫동안 학습하는 것입니다.
이렇게 하려면 단계 수, 배치 크기 또는 둘 모두를 늘리면 됩니다.
모든 측정항목이 동시에 개선되므로 손실 측정항목은 AUC와 정확성 모두를 적절히 대변합니다.
AUC를 몇 단위만 개선하려 해도 굉장히 많은 추가 반복이 필요합니다. 이는 흔히 나타나는 상황이지만, 이렇게 작은 개선이라도 비용을 투자할 가치는 충분합니다.

```python
linear_classifier = train_linear_classifier_model(
    learning_rate=0.000003,
    steps=20000,
    batch_size=500,
    training_examples=training_examples,
    training_targets=training_targets,
    validation_examples=validation_examples,
    validation_targets=validation_targets)

evaluation_metrics = linear_classifier.evaluate(input_fn=predict_validation_input_fn)

print("AUC on the validation set: %0.2f" % evaluation_metrics['auc'])
print("Accuracy on the validation set: %0.2f" % evaluation_metrics['accuracy'])
```

![image](https://user-images.githubusercontent.com/34606508/75131216-40b8bd00-5715-11ea-8a23-f482ac7a1c3e.png)