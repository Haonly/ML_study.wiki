***
## 1. 등장 배경
선형회귀 분석은 종속변수 Y(Label)가 연속형이 아닌 범주형이면서 0 또는 1일 때 높은 정확도의 모델링이 어려워집니다
![image](https://user-images.githubusercontent.com/12610035/74985781-85c1c280-547b-11ea-9fe2-69026ebbbaa2.png)
![image](https://user-images.githubusercontent.com/12610035/74985825-9eca7380-547b-11ea-9dc3-c352b3b765c1.png)
![image](https://user-images.githubusercontent.com/12610035/74986084-3a5be400-547c-11ea-9292-470890e89497.png)

또한 0 또는 1로 예측 값이 나와야하는데 
선형회귀에선 0보다 작거나 1보다 큰 값이 나올 수 있습니다


 ![image](https://user-images.githubusercontent.com/12610035/74994717-24f1b480-5492-11ea-9969-e842b4adf765.png)

0과 1 사이로 예측 값을 반환할 수 있도록 모델링을 해보겠습니다

## 2. 접근 방법

**Logisitic Function(sigmoid)**


![image](https://user-images.githubusercontent.com/12610035/74996658-82d4cb00-5497-11ea-8611-4ab9692c5e2c.png)

![image](https://user-images.githubusercontent.com/12610035/74997012-73a24d00-5498-11ea-8152-34652fa8a7b0.png)

![image](https://user-images.githubusercontent.com/12610035/74994717-24f1b480-5492-11ea-9969-e842b4adf765.png)


로지스틱 함수는 x값으로 어떤 값이든 받을 수가 있지만 출력 결과는 항상 0에서 1사이 값이 됩니다

즉, 확률밀도함수 요건을 충족시키는 함수가 됩니다


따라서

로지스틱 회귀에서 가설 함수는 특성과 매개변수가 주어졌을 때의 라벨이 속한 범주값을 예측하는 것이 아니라

범주(라벨)가 될 확률을 의미한다고 해석할 수 있습니다

![image](https://user-images.githubusercontent.com/12610035/74989195-1059f000-5483-11ea-857f-fc3977afb847.png)

## 3. 로그 손실

손실 함수로는 평균 제곱 오차를 사용하지 않습니다

로지스틱 회귀에서 평균 제곱 오차를 손실 함수로 사용하면, 경사 하강법을 사용하였을때 자칫 잘못하면 찾고자 하는 최소값이 아닌 잘못된 최소값에 빠집니다

![image](https://user-images.githubusercontent.com/12610035/74987333-49439600-547e-11ea-891a-ddaaf42d173c.png)

대신 로그 손실을 사용합니다

![image](https://user-images.githubusercontent.com/12610035/74989599-3207a700-5484-11ea-9b78-1445d4a30f37.png)

  라벨 y가 1일 때 예측 값이 1에 가까워 질수록 손실이 0에 수렴하지만

  예측 값이 0에 가까워질 수록 손실이 무한대에 가까워집니다

![image](https://user-images.githubusercontent.com/12610035/74990245-21f0c700-5486-11ea-9125-3b4a48e5e381.png)


## 4. 과적합

![image](https://user-images.githubusercontent.com/12610035/74991285-e1df1380-5488-11ea-80e7-43567624dad9.png)

정규화하지 않으면 로지스틱 회귀의 점근 특성이 고차원에서 계속 손실을 0으로 만들려고 시도하여 모델이 과적합됩니다

모델이 모든 예에서 손실을 0으로 만들려고 하지만 점근선에 수렴하는 형태이기 때문에 그에 따라 가중치가 무한히 증가하거나 감소하기 때문입니다

![image](https://user-images.githubusercontent.com/12610035/74994794-579bad00-5492-11ea-95bc-1a97062a065f.png)
![image](https://user-images.githubusercontent.com/12610035/74989599-3207a700-5484-11ea-9b78-1445d4a30f37.png)


**해결방법**

1. 특성(Feature)의 갯수 줄이기

    - 쓸만한 특성을 수작업으로 골라냅니다

    - 특성을 고르는 알고리즘을 사용합니다


2. 정규화(Regularization)를 수행

    - 모든 특성을 사용하되, 파라미터(세타)의 값을 줄입니다

    - 조기 중단, 즉 학습 단계 수 또는 학습률을 제한합니다

***
