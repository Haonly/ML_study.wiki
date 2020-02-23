***
희소 벡터 : 대부분의 값이 0이거나 비어 있는 특성 벡터

희소 벡터로 특성 교차 생성시 더 많은 차원이 발생

고차원 특성 벡터가 주어지면 모델 크기가 커질 수록 필요한 RAM양이 기하급수적으로 증가

**해결방법**

고차원의 희소 벡터에서는 가중치가 정확하게 0으로 떨어지도록 유도

가중치가 정확하게 0일 경우 모델에서 해당 특성을 삭제

특성을 없애면 RAM이 절약되고 모델의 노이즈가 줄어들 수 있다

**페널티 최소화**

L2 정규화

![image](https://user-images.githubusercontent.com/12610035/75115644-c69c2000-56a3-11ea-9fac-370c0a0080c3.png)

손실함수 값이 작아지는 방향으로만 진행되는 것이 아니라, 가중치 W값들 역시 최소가 되도록 진행

경사하강법 (Cost function을 가중치 W에 대해서 편미분 수행)

![image](https://user-images.githubusercontent.com/12610035/75115651-dddb0d80-56a3-11ea-8b3e-77b6061d1633.png)

직전 가중치로부터 일정 비율만큼 감소

L1 정규화

![image](https://user-images.githubusercontent.com/12610035/75115781-48d91400-56a5-11ea-8e55-ccdefe37a050.png)

경사하강법 (Cost function을 가중치 W에 대해서 편미분 수행)

![image](https://user-images.githubusercontent.com/12610035/75115793-5e4e3e00-56a5-11ea-9541-70ba79e8cfa5.png)

직전 가중치로부터 W의 부호에 따라 일정 상수값만큼 감소

절대값으로 인해 0에서 불연속성을 가지며, 이로 인해 0을 지나는 빼기 결과값은( +0.1 -> -0.2 ) 가중치를 0으로 만든다 

따라서, L1을 통해 가중치가 제거될 수 있다

**L1 정규화와 L2 정규화가 가중치 네트워크에 미치는 영향 비교**

L1 정규화만 가중치를 0으로 만든다

![image](https://user-images.githubusercontent.com/12610035/75115868-20054e80-56a6-11ea-823b-83d3053310e0.png)

***