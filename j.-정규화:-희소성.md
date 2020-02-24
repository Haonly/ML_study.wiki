***
## 문제점
* 희소 벡터 : 대부분의 값이 0이거나 비어 있는 특성 벡터

* 희소 벡터로 특성 교차 생성시 더 많은 차원이 발생

* 고차원 특성 벡터가 주어지면 모델 크기가 커질 수록 필요한 RAM양이 기하급수적으로 증가

**접근방법**

* 고차원의 희소 벡터에서는 가중치가 정확하게 0으로 떨어지도록 유도

* 가중치가 정확하게 0일 경우 모델에서 해당 특성을 삭제

* 특성을 없애면 RAM이 절약되고 모델의 노이즈가 줄어들 수 있다


## 페널티 최소화

### L2 정규화

![image](https://user-images.githubusercontent.com/12610035/75115644-c69c2000-56a3-11ea-9fac-370c0a0080c3.png)

* 손실함수 값이 작아지는 방향으로만 진행되는 것이 아니라, 가중치 W값들 역시 최소가 되도록 진행

* 경사하강법 (Cost function을 가중치 W에 대해서 편미분 수행)

![image](https://user-images.githubusercontent.com/12610035/75115651-dddb0d80-56a3-11ea-8b3e-77b6061d1633.png)

* 직전 가중치로부터 일정 비율만큼 감소
#

### L1 정규화

![image](https://user-images.githubusercontent.com/12610035/75115781-48d91400-56a5-11ea-8e55-ccdefe37a050.png)

* 경사하강법 (Cost function을 가중치 W에 대해서 편미분 수행)

![image](https://user-images.githubusercontent.com/12610035/75115793-5e4e3e00-56a5-11ea-9541-70ba79e8cfa5.png)

* 직전 가중치로부터 W의 부호에 따라 일정 상수값만큼 감소

* 절대값으로 인해 0에서 불연속성을 가지며, 이로 인해 0을 지나는 빼기 결과값은( +0.1 -> -0.2 ) 가중치를 0으로 만든다 

* 따라서, L1을 통해 가중치가 제거될 수 있다

###

## L1 정규화와 L2 정규화가 가중치 네트워크에 미치는 영향 비교

* L1 정규화만 가중치를 0으로 만든다

![image](https://user-images.githubusercontent.com/12610035/75115868-20054e80-56a6-11ea-823b-83d3053310e0.png)



## L1 정규화 비교

|작업|정규화 유형|정규화율(람다)|학습 손실-테스트 손실|
|-|---|---|---------------------|
|1|L2|0.1|0.188 - 0.094 = 0.094|
|2|L2|0.3|0.178 - 0.101 = 0.077|
|3|L1|0.1|0.166 - 0.122 = 0.044|
|4|L1|0.3|0.165 - 0.148 = 0.017|

* L2에서 L1으로 정규화를 전환하면 테스트 손실과 학습 손실 사이의 델타가 대폭 감소

* L2에서 L1으로 정규화를 전환하면 학습된 모든 가중치를 완화한다
#

### 1) L2, 0.1 정규화율
![image](https://user-images.githubusercontent.com/12610035/75115981-47105000-56a7-11ea-94b5-2ae3f741351a.png)

#

### 2) L2, 0.3 정규화율
![image](https://user-images.githubusercontent.com/12610035/75115985-4d9ec780-56a7-11ea-8af0-82789b09bd30.png)

#

### 3) L1, 0.1 정규화율
![image](https://user-images.githubusercontent.com/12610035/75115993-57c0c600-56a7-11ea-94b5-d122ec504d2e.png)

#

### 4) L1, 0.3 정규화율
![image](https://user-images.githubusercontent.com/12610035/75115988-51324e80-56a7-11ea-8335-df1924b5d97c.png)

#

### L1 정규화, 높은 정규화율

* L1 정규화율을 높이면 일반적으로 학습된 가중치가 완화되지만, 정규화율이 지나치게 높아지면 모델이 수렴할 수 없고 손실도 굉장히 높아진다

![image](https://user-images.githubusercontent.com/12610035/75115995-5b544d00-56a7-11ea-969f-1ea8c4a1045c.png)

#

**L1 정규화는 다음과 같은 특성에 정확하게 가중치 0을 부여할 수 있으므로 주의해야한다**

* 약하게나마 유용한 특성

* 다른 스케일 적용시 매우 유용한 특성

* 비슷하게 유용한 다른 특성과 상관 관계가 매우 높은 유용한 특성
***
***
## 실습

## 희소성과 L1 정규화

**목표**
*  L1 정규화를 적용하여 희소성을 높임으로써 모델의 크기를 축소한다

*  모델의 크기를 계산한다

고차원 선형 모델에서는 경사 기반 최적화의 일종인 FTRL이 유용하다

이 알고리즘의 장점은 여러 가지 계수의 학습률을 서로 다르게 조정한다

L1 정규화를 사용할 때 표준 경사하강법보다 뛰어난 결과를 산출한다

```python
linear_classifier = train_linear_classifier_model(
    learning_rate=0.1,
    regularization_strength=0.1,
    steps=300,
    batch_size=100,
    feature_columns=construct_feature_columns(),
    training_examples=training_examples,
    training_targets=training_targets,
    validation_examples=validation_examples,
    validation_targets=validation_targets)
print("Model size:", model_size(linear_classifier))
```

```python
def train_linear_classifier_model(
    learning_rate,
    regularization_strength,
    steps,
    batch_size,
    feature_columns,
    training_examples,
    training_targets,
    validation_examples,
    validation_targets):
  """Trains a linear regression model.
  
  In addition to training, this function also prints training progress information,
  as well as a plot of the training and validation loss over time.
  
  Args:
    learning_rate: A `float`, the learning rate.
    regularization_strength: A `float` that indicates the strength of the L1
       regularization. A value of `0.0` means no regularization.
    steps: A non-zero `int`, the total number of training steps. A training step
      consists of a forward and backward pass using a single batch.
    feature_columns: A `set` specifying the input feature columns to use.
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

  periods = 7
  steps_per_period = steps / periods

  # Create a linear classifier object.
  my_optimizer = tf.train.FtrlOptimizer(learning_rate=learning_rate, l1_regularization_strength=regularization_strength)
  my_optimizer = tf.contrib.estimator.clip_gradients_by_norm(my_optimizer, 5.0)
  linear_classifier = tf.estimator.LinearClassifier(
      feature_columns=feature_columns,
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
  print("LogLoss (on validation data):")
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
    
    # Compute training and validation loss.
    training_log_loss = metrics.log_loss(training_targets, training_probabilities)
    validation_log_loss = metrics.log_loss(validation_targets, validation_probabilities)
    # Occasionally print the current loss.
    print("  period %02d : %0.2f" % (period, validation_log_loss))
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
def model_size(estimator):
  variables = estimator.get_variable_names()
  size = 0
  for variable in variables:
    if not any(x in variable 
               for x in ['global_step',
                         'centered_bias_weight',
                         'bias_weight',
                         'Ftrl']
              ):
      size += np.count_nonzero(estimator.get_variable_value(variable))
  return size

```

***
