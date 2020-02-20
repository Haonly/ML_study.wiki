# 일반화(Regularization)  
### 과적합(Overfitting) 문제  
<img width="632" alt="image" src="https://user-images.githubusercontent.com/23096309/74792183-fe9c0f80-52ff-11ea-8301-99e121f2c386.png">.     
<img width="575" alt="image" src="https://user-images.githubusercontent.com/23096309/74796493-14173680-530c-11ea-803e-2a81a3fa6af6.png">

  * 학습하는 동안의 손실은 적지만 새 데이터를 잘 예측하지 못함
  * Overfitting 그래프 = variance가 높은 그래프 = 울퉁불퉁한 그래프 = Regularization 안 된 그래프
  * 즉, variance를 낮춰 regularization하여 완만한 그래프를 만들어 예측을 더 잘 할 수 있도록 하여야 함
  * 해결 방법
    1. More training data
    2. Reduce the number of features
    3. <b>Regularization</b>(일반화)

### 일반화 
* 학습 데이터와 Input data 가 달라져도 출력에 대한 성능 차이가 나지 않게 하는 것.
  1. Learning rate 조절
  2. Data preprocessing
      * Standardization - 속성값을 표준편차 단위로 옮겨서 나타내는 척도법 ``` (요소값 - 평균) / 표준편차 ```
      * Normalization - 값들을 0 ~ 1 사이의 값으로 나타내는 척도법 ```(요소값 - 최소값) / (최대값 - 최소값) ```
  3. <b>일반화</b>
* <img width="290" alt="image" src="https://user-images.githubusercontent.com/23096309/74844225-80c41c80-5370-11ea-92dc-a2514ed54bc4.png">

```l2reg = 0.001 * tf.reduce_sum(tf.square(W))```
  * Learning rate = 𝜆 = 0.001
  * Learning rate이 너무 작으면 overfitting 문제 발생. 


* Occam의 면도날 법칙
  * 단순화하여 덜 복잡한 ML모델을 통해 좋은 경험적 결과를 얻을 가능성을 높임. 

* 일반화의 세 가지 가정
  1. Independently identically distributed(i.i.d.) 예 추출. 즉, 예가 서로 영향을 미치지 않도록 한다.     
  2. 데이터 세트 내에서 분포가 달라지지 않는다(정상성). 
  3. 같은 분포를 따르는 부분에서 예를 추출한다. 

---

# 학습 및 테스트 세트
* 학습 세트
  * 모델을 학습시키기 위한 데이터 세트의 일부분
* 평가(test) 세트
  * 모델을 테스트하기 위한 데이터 세트의 일부분
### 테스트 데이터로 학습하게 될 경우
* 최종적으로 선택할 모델의 성능을 평가하는데 정확성이 떨어질 수 있음
* 학습 데이터는 테스트 데이터와 중복되지 않는 데이터로 이루어져야 함
* 모델이 새 데이터로 얼마나 효과적으로 일반화 되는지 정확히 측정할 수 있도록 테스트 데이터를 포함하지 않게 해야함

---

# 검증 세트
<center><img width="491" alt="image" src="https://user-images.githubusercontent.com/23096309/74802155-53e61a00-531c-11ea-823d-5fa539be1921.png"></center> 

* 학습 세트로 학습된 모델을 테스트 세트로 평가하고 결과에 따라 모델을 조정하게 되면 은연중 모델이 테스트 데이터에 적응하게 됨
* 이를 해결하고 과적합을 방지하기 위해 전체 데이터를 학습 데이터, 검증 데이터, 테스트 데이터로 나눔

<center><img width="489" alt="image" src="https://user-images.githubusercontent.com/23096309/74802747-200bf400-531e-11ea-98e2-fcbe9775e2bc.png"></center> 

1. 검증 데이터에서 가장 우수한 결과를 보이는 모델을 선택
2. 테스트 데이터를 기준으로 해당 모델을 재차 확인
```
num_validation = 10000
num_test = 5000
​
# 각각의 데이터셋에 데이터의 종류가 고르게 들어가야 하므로 섞어주는 것이 좋다
np.random.shuffle(data)
test_data = data[:num_test]
validation_data = data[num_test : num_test + num_validation]
train_data[num_test + num_validation :]
​
// ...
​
# train_data로 모델 훈련
model = get_model()
model.train(train_data)
# validation_data로 모델 평가
val_score = model.evaluate(validation_data)
# hyperparameter 튜닝
# 반복...
​
# 튜닝이 끝나면 test_data를 제외한 모든 데이터로 모델을 다시 훈련시킴
model = get_model()
model.train(np.concatenate([train_data, validation_data]))
# test_data로 평가
test_score = model.evaluate(test_data)
```

<u>결과적으로 테스트 데이터가 보다 적게 노출되므로 정확한 loss를 축정할 수 있음</u>

---
 
### 학습 데이터, 검증 데이터, 테스트 데이터 in Code
#### 학습 데이터(Training data)
```
training_examples = preprocess_features(california_housing_dataframe.head(12000))
training_targets = preprocess_targets(california_housing_dataframe.head(12000))
```
#### 검증 데이터(Validation data)
```
validation_examples = preprocess_features(california_housing_dataframe.tail(5000))
validation_targets = preprocess_targets(california_housing_dataframe.tail(5000))
```
#### 테스트 데이터(Test data)
```
california_housing_test_data = pd.read_csv("https://download.mlcc.google.com/mledu-datasets/california_housing_test.csv", sep=",")
test_examples = preprocess_features(california_housing_test_data) 
test_targets = preprocess_targets(california_housing_test_data)
```
* Tip!
  * Data를 학습 데이터, 검증 데이터로 나눌 때 data 자체에 오류가 없는지도 확인해야 함. 즉, data debugging이 필요함.

---
##### 참고자료
구글 머신러닝 단기집중과정  
모두의 딥러닝