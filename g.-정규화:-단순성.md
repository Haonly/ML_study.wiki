# L2 정규화
<img width="755" alt="image" src="https://user-images.githubusercontent.com/23096309/74921267-e2d45e80-5410-11ea-8f8e-869d854959f5.png">

* iteration을 반복할 때 결국 손실이 증가하는 모델
* 즉, 이 일반화 곡선은 모델이 학습 세트의 data에 대해 <b>과적합</b>하다는 것을 보여줌
* 이를 해결하기 위해 <b>정규화</b>라는 원칙을 사용하여 과적합을 방지
---
### L1 regularization vs L2 regularization
* L1 regularization
<img width="314" alt="image" src="https://user-images.githubusercontent.com/23096309/74929775-89276080-541f-11ea-9c78-36c349e05e0b.png">

* L2 regularization
<img width="312" alt="image" src="https://user-images.githubusercontent.com/23096309/74929801-947a8c00-541f-11ea-9534-e09b32a83a73.png">

* L1 과 L2의 비교
  * Outlier가 등장했을 때 L1이 덜 영향 받음
  * L2의 경우 outlier의 정도가 심하면 심할수록 직관적으로 제곱을 하기 때문에 계산된 값이 L1 보다 더 큰 수치로 작용하게 됨
  * <b>따라서</b> outlier가 적당히 무시되길 원한다면 이상점의 영향력을 비교적 작게 받는 L1을, 반대의 경우라면 L2를 취하게 됨

* 𝜆는 얼마나 비중을 둘 것이냐를 정하는 계수로 본래의 cost함수가 잘 적용이 될 수 있도록 조절해 주는 역할과 고차항의 parameters를 아주 작은 0에 가까운 값으로 만들어 주며 정규화를 하는 것

### L1과 L2의 차이
- <b>Norm</b>
<img width="213" alt="image" src="https://user-images.githubusercontent.com/23096309/74996600-5b7dfe00-5497-11ea-8d83-572f134a243e.png">

  - `p`는 Norm의 차수를 의미
  - 벡터의 길이 혹은 크기를 측정하는 방법(함수)

![image](https://user-images.githubusercontent.com/23096309/74919695-51fc8380-540e-11ea-87eb-8a704aabb276.png)
  - L2 norm(초록색)만이 square 연산에 의해 유일하게 shortest path를 가짐
- sparsity 예시
```
a = (0.25, 0.25, 0.25, 0.25)
b = (-0.5, 0.5, 0.0, 0.0)
```
    
  * 두 벡터의 L1 norm
<img width="568" alt="image" src="https://user-images.githubusercontent.com/23096309/74920285-45c4f600-540f-11ea-8971-1e67ac10191f.png">

  * 두 벡터의 L2 norm
<img width="478" alt="image" src="https://user-images.githubusercontent.com/23096309/74920710-f0d5af80-540f-11ea-954c-4612cb4ba5ce.png">

- L1에서 작은 가중치들은 결국 0으로 수렴하여 몇 개의 중요한 가중치만 남게 되어 결과적으로 몇 개의 의미 있는 값을 끄집어 내기에 효과적
- L2는 오차의 제곱을 하기 때문에 outlier에 더 큰 영향을 받게 됨
---
## 정규화
* Early stopping 
* <b>Penalty</b> - 모델의 복잡도에 penalty를 줌으로서 과적합을 줄이는 것
  * 목표: 과적합될 risk를 줄이는 것
  * 가중치의 영향을 적게 주기 위해 큰 가중치를 가질 때 penalty를 부여

#### `Empirical Risk Minimization(경험적 위험 최소화)` 에서 `Structural Risk Minimization(구조적 위험 최소화)`를 통해 손실을 최소화할 뿐만 아니라 복잡도를 함께 최소화
#### `minimize(Loss(Data|Model) + complexity(Model))`
이 때 복잡성은 모델에 가중치(이상점)가 있다면 이에 penalty를 주어 정규화

  * 모든 특성 가중치를 제곱한 값의 합계로서 정규화 항을 정의하는 <b>L2 정규화</b> 공식을 사용하여 복잡도를 수치화 할 수 있음

<img width="456" alt="image" src="https://user-images.githubusercontent.com/23096309/74923311-e61d1980-5413-11ea-80dc-fae54d0a3619.png">

  * `0`에 가까운 가중치는 모델 복잡도에 거의 영향을 미치지 않는 반면, 이상점 가중치는 큰 영향을 미칠 수 있음


* 예시

  `{w1 = 0.2, w2 = 0.5, w3 = 5, w4 = 1, w5 = 0.25, w6 = 0.75}`의 L2 정규화는 

  `0.04 + 0.25 + 25 + 1 + 0.0625 + 0.5625 = 26.195` 
 
  * 즉, w3는 거의 모든 복잡도에 기여하여 다른 5개의 모든 가중치를 제곱한 값의 합계가 L2 정규화 항에 1.915를 더하기만 하면 되는 결과

---
# 람다
#### `minimize(Loss(Data|Model)) + 𝜆complexity(Model)`
* <b>𝜆</b> 라는 스칼라를 정규화 항의 값에 곱하여 정규화 항의 전반적인 영향을 조정하여 위와 같은 모델을 수행
* overfitting된 모델의 차수를 줄여 <b>정규화</b>를 하는데, 최대한 <u>데이터를 보존하며</u> 차수를 줄여야 함
* L2 정규화 수행을 통해 모델의 가중치 값을 `0`(정확히`0`의 값은 아님)으로 유도
* 람다 값을 높이면 <b>정규화 효과</b>가 강화됨. 
<img width="731" alt="image" src="https://user-images.githubusercontent.com/23096309/74923816-ccc89d00-5414-11ea-8601-41c13531e80e.png">

#### 람다 값 선택
<img width="615" alt="image" src="https://user-images.githubusercontent.com/23096309/74924169-55dfd400-5415-11ea-8270-cea070aced46.png">

* 람다 값이 너무 높으면 모델은 단순해지지만 <I>underfitting</I>의 위험
* 람다 값이 너무 낮으면 모델은 더 복잡해지고 <I>overfitting</I>의 위험
* 람다를 0으로 설정하면 정규화가 완전히 제거되어 학습이 손실을 최소화하는 데에만 초점을 맞추게 되어 가장 높은 수준의 overfitting 문제 발생