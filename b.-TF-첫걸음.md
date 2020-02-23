# 1. Pandas
Pandas는 데이터 분석 및 모델링에 중요한 라이브러리이며 TensorFlow 코딩에 널리 사용됩니다.

***

## 1.1  기본 개념

기본적으로 Pandas API를 가져와서 API 버전을 출력하는 코드입니다.
```python
from __future__ import print_function

import pandas as pd
pd.__version__
```

***

Pandas의 기본 데이터 구조는 두 가지 클래스로 구현됩니다.

* DataFrame은 행 및 이름 지정된 열이 포함된 관계형 데이터 테이블이라고 생각할 수 있습니다.
* Series는 하나의 열입니다. DataFrame에는 하나 이상의 Series와 각 Series의 이름이 포함됩니다.

***

Series 객체를 만들면 하나의 열을 만들 수 있으며,
DataFrame 객체는 string 열 이름과 매핑되는 'dict'를 각각의 Series에 전달하여 만들 수 있습니다.
```python
city_names = pd.Series(['San Francisco', 'San Jose', 'Sacramento'])
population = pd.Series([852469, 1015785, 485199])

pd.DataFrame({ 'City name': city_names, 'Population': population })
```
실행결과
```
	City name	Population
0	San Francisco	852469
1	San Jose	1015785
2	Sacramento	485199
```
Series의 길이가 일치하지 않는 경우, 누락된 값은 특수 NA/NaN 값으로 채워집니다.

***

대부분의 경우 전체 파일을 DataFrame으로 로드하여 사용합니다.
```python
california_housing_dataframe = pd.read_csv("https://download.mlcc.google.com/mledu-datasets/california_housing_train.csv", sep=",")
```

***

Pandas의 좋은 기능 중 하나는 그래핑입니다.
예를 들어 DataFrame.hist를 사용하면 한 열에서 값의 분포를 빠르게 검토할 수 있습니다.
```python
california_housing_dataframe.hist('housing_median_age')
```
![image](https://user-images.githubusercontent.com/34606508/74795277-dd8bec80-5308-11ea-9cbd-6c8d5baac7fe.png)

***

## 1.2  데이터 액세스

Python dict/list 작업을 사용하여 DataFrame 데이터에 액세스할 수 있습니다.
```python
cities = pd.DataFrame({ 'City name': city_names, 'Population': population })
print(type(cities['City name']))
cities['City name']

print(type(cities['City name'][1]))
cities['City name'][1]

print(type(cities[0:2]))
cities[0:2]
```
실행 결과
```
<class 'pandas.core.series.Series'>
0    San Francisco
1         San Jose
2       Sacramento
Name: City name, dtype: object

<class 'str'>
San Jose

<class 'pandas.core.frame.DataFrame'>
       City name  Population
0  San Francisco      852469
1       San Jose     1015785
```

***

## 1.3  데이터 조작

Python의 기본 산술 연산을 Series에 적용할 수도 있습니다.
```python
population / 1000.
```
```
0     852.469
1    1015.785
2     485.199
dtype: float64
```

***

더 복잡한 단일 열 변환에는 Series.apply를 사용할 수 있습니다.
```python
population.apply(lambda val: val > 1000000)
```
```
0    False
1     True
2    False
dtype: bool
```

***

# 2. Tensorflow

 **학습 목표:**
  * 텐서플로우의 기초 개념을 학습한다.
  * 텐서플로우의 `LinearRegressor` 클래스를 사용하여 입력 특성 하나를 기반으로 지역별 주택 가격 중앙값을 예측한다.
  * 평균 제곱근 오차(RMSE)를 사용하여 모델 예측의 정확성을 평가한다.
  * hyperparameter를 조정하여 모델의 정확성을 개선한다.

***

## 2.1  설정

필요한 라이브러리들을 로드합니다.
```python
from __future__ import print_function

import math

from IPython import display
from matplotlib import cm
from matplotlib import gridspec
from matplotlib import pyplot as plt
import numpy as np
import pandas as pd
from sklearn import metrics
%tensorflow_version 1.x
import tensorflow as tf
from tensorflow.python.data import Dataset

tf.logging.set_verbosity(tf.logging.ERROR)
pd.options.display.max_rows = 10
pd.options.display.float_format = '{:.1f}'.format
```

데이터 세트를 로드합니다.
```python
california_housing_dataframe = pd.read_csv("https://download.mlcc.google.com/mledu-datasets/california_housing_train.csv", sep=",")
```

확률적 경사하강법(SGD)의 성능에 악영향을 줄 수 있는 의도치 않은 정렬 효과를 방지하고자 데이터를 무작위로 추출합니다. 
또한 일반적으로 사용하는 학습률 범위에서 보다 쉽게 학습할 수 있도록 median_house_value를 천 단위로 조정합니다.
```python
california_housing_dataframe = california_housing_dataframe.reindex(np.random.permutation(california_housing_dataframe.index))

california_housing_dataframe["median_house_value"] /= 1000.0

california_housing_dataframe
```
![image](https://user-images.githubusercontent.com/34606508/74796825-057d4f00-530d-11ea-96a1-70db908861eb.png)

***

## 2.2  데이터 조사

각 열에 대해 예의 개수, 평균, 표준편차, 최대값, 최소값, 다양한 분위 등 몇 가지 유용한 통계를 간단히 요약하여 출력할 수 있습니다.
```python
california_housing_dataframe.describe()
```
![image](https://user-images.githubusercontent.com/34606508/74801459-05378080-531a-11ea-9857-b94ec06bf469.png)

## 2.3  첫 번째 모델 만들기

이 실습에서는 label(target이라고도 함) 역할을 하는 `median_house_value`에 대한 예측을 시도합니다. 입력 특성으로는 `total_rooms`를 사용합니다.

**참고:** 데이터는 지역 단위이므로 이 특성은 해당 지역의 전체 방 수를 나타냅니다.

모델을 학습시키려면 텐서플로우 [Estimator](https://www.tensorflow.org/get_started/estimator) API가 제공하는 [LinearRegressor](https://www.tensorflow.org/api_docs/python/tf/estimator/LinearRegressor) 인터페이스를 사용합니다. 
이 API는 저수준 모델 작업을 알아서 처리하고 모델 학습, 평가, 추론을 수행하는 데 편리하게 사용되는 메소드를 노출합니다.

***

### 1단계: 특성 정의 및 특성 열 구성

학습 데이터를 텐서플로우로 가져오려면 각 특성에 들어있는 데이터 유형을 지정해야 합니다.

* **범주형 데이터**: 텍스트로 이루어진 데이터입니다. 이 실습의 주택 데이터 세트는 범주형 데이터를 포함하지 않지만 주택 양식, 부동산 광고 문구 등의 예를 보게 될 수도 있습니다.

* **수치 데이터**: 정수 또는 부동 소수점 숫자이며 숫자로 취급하려는 데이터입니다. 이후에도 설명하겠지만, 우편번호 등의 수치 데이터는 범주형으로 취급하는 경우도 있습니다.

텐서플로우에서 특성의 데이터 유형을 지정하려면 **feature_column**이라는 구조체를 사용합니다. feature_column은 특성 데이터에 대한 설명만 저장하며 특성 데이터 자체는 포함하지 않습니다.

우선은 `total_rooms`라는 수치 입력 데이터 하나만 사용하겠습니다. 다음 코드에서는 `california_housing_dataframe`에서 `total_rooms` 데이터를 추출하고 `numeric_column`으로 특성 열을 정의하여 데이터가 숫자임을 지정합니다.

```python
# Define the input feature: total_rooms.
my_feature = california_housing_dataframe[["total_rooms"]]

# Configure a numeric feature column for total_rooms.
feature_columns = [tf.feature_column.numeric_column("total_rooms")]
```

***

### 2단계: 타겟 정의

다음으로는 타겟인 median_house_value를 정의합니다. 이 데이터도 california_housing_dataframe에서 가져옵니다.
```python
# Define the label.
targets = california_housing_dataframe["median_house_value"]
```

***

### 3단계: LinearRegressor 구성

다음으로는 LinearRegressor를 사용하여 선형 회귀 모델을구성합니다. 

미니 배치 확률적 경사하강법(SGD)을 구현하는 `GradientDescentOptimizer`를 사용하여 이 모델을 학습시킬 것입니다. `learning_rate` 인수는 경사 단계의 크기를 조절합니다.

**참고:** 안전을 위해 옵티마이저에 `clip_gradients_by_norm`을 통해 [경사 제한](https://developers.google.com/machine-learning/glossary/#gradient_clipping)을 적용합니다. 경사 제한은 학습 중에 경사가 너무 커져서 경사하강법이 실패하는 경우가 나타나지 않도록 제한합니다.

```python
# Use gradient descent as the optimizer for training the model.
my_optimizer = tf.train.GradientDescentOptimizer(learning_rate=0.0000001)
my_optimizer = tf.contrib.estimator.clip_gradients_by_norm(my_optimizer, 5.0)

# Configure the linear regression model with our feature columns and optimizer.
# Set a learning rate of 0.0000001 for Gradient Descent.
linear_regressor = tf.estimator.LinearRegressor(
    feature_columns=feature_columns,
    optimizer=my_optimizer
)
```

***

### 4단계: 입력 함수 정의

캘리포니아 주택 데이터를 `LinearRegressor`로 가져오려면 
(텐서플로우에 데이터 전처리 방법 및 모델 학습 중의 일괄 처리, 셔플, 반복 방법을 알려주는) **입력 함수**를 정의해야 합니다.

우선 *pandas* 특성 데이터를 NumPy 배열의 dict로 변환합니다. 

그런 다음 텐서플로우의 [Dataset API](https://www.tensorflow.org/programmers_guide/datasets)를 사용하여 이 데이터로부터 데이터 세트 개체를 생성하고 `batch_size` 크기의 배치로 나누어 지정한 세대 수(num_epochs)만큼 반복합니다.

**참고:** 기본값인 `num_epochs=None`을 `repeat()`에 전달하면 입력 데이터가 무한정 반복됩니다.

다음으로, `shuffle`을 `True`로 설정하면 학습 중에 데이터가 모델에 무작위로 전달되도록 데이터가 뒤섞입니다. 
`buffer_size` 인수는 `shuffle`에서 무작위로 추출할 데이터 세트의 크기를 지정합니다.

마지막으로 입력 함수에서 데이터 세트에 대한 반복자를 만들고 다음 데이터 배치를 LinearRegressor에 반환합니다.

```python
def my_input_fn(features, targets, batch_size=1, shuffle=True, num_epochs=None):
    """Trains a linear regression model of one feature.
  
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
      ds = ds.shuffle(buffer_size=10000)
    
    # Return the next batch of data.
    features, labels = ds.make_one_shot_iterator().get_next()
    return features, labels
```

***

### 5단계: 모델 학습

 이제 linear_regressor로부터 train()을 호출하여 모델을 학습시킬 수 있습니다. 

`my_feature` 및 `target`을 인수로 전달할 수 있도록 `my_input_fn`을 `lambda`에 래핑합니다. 
자세한 내용은 [텐서플로우 입력 함수 가이드](https://www.tensorflow.org/get_started/input_fn#passing_input_fn_data_to_your_model)를 참조하세요. 

처음에는 100단계만 학습하려고 합니다.
```python
_ = linear_regressor.train(
        input_fn = lambda:my_input_fn(my_feature, targets),
        steps=100
    )
```

***

### 6단계: 모델 평가

모델이 학습 중에 학습 데이터에 얼마나 맞춰졌는지 확인하기 위해 학습 데이터로 예측을 실행합니다.

**참고:** 학습 오차는 모델이 학습 데이터에 얼마나 맞춰졌는지를 나타내는 척도이지만 모델이 **_새 데이터로 일반화_**되는 정도를 측정하지는 **_않습니다._** 
(이후 실습에서는 모델의 일반화 능력을 평가할 수 있도록 데이터를 분할하는 방법을 알아봅니다.)

```python
# Create an input function for predictions.
# Note: Since we're making just one prediction for each example, we don't 
# need to repeat or shuffle the data here.
prediction_input_fn =lambda: my_input_fn(my_feature, targets, num_epochs=1, shuffle=False)

# Call predict() on the linear_regressor to make predictions.
predictions = linear_regressor.predict(input_fn=prediction_input_fn)

# Format predictions as a NumPy array, so we can calculate error metrics.
predictions = np.array([item['predictions'][0] for item in predictions])

# Print Mean Squared Error and Root Mean Squared Error.
mean_squared_error = metrics.mean_squared_error(predictions, targets)
root_mean_squared_error = math.sqrt(mean_squared_error)
print("Mean Squared Error (on training data): %0.3f" % mean_squared_error)
print("Root Mean Squared Error (on training data): %0.3f" % root_mean_squared_error)
```
```
Mean Squared Error (on training data): 56308.998
Root Mean Squared Error (on training data): 237.295
```

우수한 모델인가요? 이 오차가 얼마나 큰지 어떻게 판단할 수 있을까요?

평균 제곱 오차(MSE)는 해석하기가 어려울 수 있으므로 평균 제곱근 오차(RMSE)를 대신 참고하는 경우가 많습니다. RMSE의 장점은 원래 타겟과 동일한 척도로 해석할 수 있다는 것입니다.

RMSE를 타겟의 최소값과 최대값의 차와 비교해 보겠습니다.

```python
min_house_value = california_housing_dataframe["median_house_value"].min()
max_house_value = california_housing_dataframe["median_house_value"].max()
min_max_difference = max_house_value - min_house_value

print("Min. Median House Value: %0.3f" % min_house_value)
print("Max. Median House Value: %0.3f" % max_house_value)
print("Difference between Min. and Max.: %0.3f" % min_max_difference)
print("Root Mean Squared Error: %0.3f" % root_mean_squared_error)
```
```
Min. Median House Value: 14.999
Max. Median House Value: 500.001
Difference between Min. and Max.: 485.002
Root Mean Squared Error: 237.295
```

오차 범위가 타겟 값 범위의 거의 절반에 달합니다. 오차를 이보다 줄일 수 있을까요?

이 질문이야말로 모든 모델 개발자들의 숙제입니다. 모델 오차를 줄이는 몇 가지 기본적인 전략을 수립해 보겠습니다.

가장 처음에 할 수 있는 일은 **전반적 요약 통계**를 참조하여 **예측과 타겟의 일치율**을 조사하는 것입니다.

```python
calibration_data = pd.DataFrame()
calibration_data["predictions"] = pd.Series(predictions)
calibration_data["targets"] = pd.Series(targets)
calibration_data.describe()
```
![image](https://user-images.githubusercontent.com/34606508/74803498-70845100-5320-11ea-887a-4284de1e06fa.png)

이 정보는 유용해 보입니다. 
평균 값을 모델의 RMSE와 비교해 보면 어떠한가요? 다양한 분위는 어떠한가요?

학습한 데이터와 선을 시각화할 수도 있습니다. 
단일 특성에 대한 선형 회귀는 입력 x를 출력 y에 매핑하는 직선으로 표현될 수 있습니다.
우선 판독 가능한 산포도를 그릴 수 있도록 균일한 무작위 데이터 샘플을 추출합니다.

```python
sample = california_housing_dataframe.sample(n=300)
```

그 다음 산포도와 함께 모델의 바이어스 항와 특성 가중치를 바탕으로 학습한 선을 그리겠습니다. 이 선은 빨간색으로 표시됩니다.
```python
# Get the min and max total_rooms values.
x_0 = sample["total_rooms"].min()
x_1 = sample["total_rooms"].max()

# Retrieve the final weight and bias generated during training.
weight = linear_regressor.get_variable_value('linear/linear_model/total_rooms/weights')[0]
bias = linear_regressor.get_variable_value('linear/linear_model/bias_weights')

# Get the predicted median_house_values for the min and max total_rooms values.
y_0 = weight * x_0 + bias 
y_1 = weight * x_1 + bias

# Plot our regression line from (x_0, y_0) to (x_1, y_1).
plt.plot([x_0, x_1], [y_0, y_1], c='r')

# Label the graph axes.
plt.ylabel("median_house_value")
plt.xlabel("total_rooms")

# Plot a scatter plot from our data sample.
plt.scatter(sample["total_rooms"], sample["median_house_value"])

# Display graph.
plt.show()
```
![image](https://user-images.githubusercontent.com/34606508/74803575-bccf9100-5320-11ea-826b-547692151e2d.png)

***

## 모델 Hyperparameter(초매개변수) 조정
이 실습에서는 편의를 위해 위 모든 코드를 단일 함수에 넣었습니다. 다른 매개변수로 함수를 호출하여 효과를 확인할 수 있습니다.

이 함수에서 균등하게 10개로 나눈 기간으로 학습을 진행하여 모델의 개선을 기간별로 살펴보겠습니다.

각 기간에 대한 학습 손실을 계산하고 그래프로 그리겠습니다. 이를 통해 모델이 수렴되는 시점을 판단하거나 반복이 더 필요함을 확인할 수 있습니다.

또한 모델이 학습한 특성 가중치와 바이어스 항을 시간별로 도식화하겠습니다. 이는 모델이 수렴되는 모습을 확인하는 또 다른 방법입니다.

```python
def train_model(learning_rate, steps, batch_size, input_feature="total_rooms"):
  """Trains a linear regression model of one feature.
  
  Args:
    learning_rate: A `float`, the learning rate.
    steps: A non-zero `int`, the total number of training steps. A training step
      consists of a forward and backward pass using a single batch.
    batch_size: A non-zero `int`, the batch size.
    input_feature: A `string` specifying a column from `california_housing_dataframe`
      to use as input feature.
  """
  
  periods = 10
  steps_per_period = steps / periods

  my_feature = input_feature
  my_feature_data = california_housing_dataframe[[my_feature]]
  my_label = "median_house_value"
  targets = california_housing_dataframe[my_label]

  # Create feature columns.
  feature_columns = [tf.feature_column.numeric_column(my_feature)]
  
  # Create input functions.
  training_input_fn = lambda:my_input_fn(my_feature_data, targets, batch_size=batch_size)
  prediction_input_fn = lambda: my_input_fn(my_feature_data, targets, num_epochs=1, shuffle=False)
  
  # Create a linear regressor object.
  my_optimizer = tf.train.GradientDescentOptimizer(learning_rate=learning_rate)
  my_optimizer = tf.contrib.estimator.clip_gradients_by_norm(my_optimizer, 5.0)
  linear_regressor = tf.estimator.LinearRegressor(
      feature_columns=feature_columns,
      optimizer=my_optimizer
  )

  # Set up to plot the state of our model's line each period.
  plt.figure(figsize=(15, 6))
  plt.subplot(1, 2, 1)
  plt.title("Learned Line by Period")
  plt.ylabel(my_label)
  plt.xlabel(my_feature)
  sample = california_housing_dataframe.sample(n=300)
  plt.scatter(sample[my_feature], sample[my_label])
  colors = [cm.coolwarm(x) for x in np.linspace(-1, 1, periods)]

  # Train the model, but do so inside a loop so that we can periodically assess
  # loss metrics.
  print("Training model...")
  print("RMSE (on training data):")
  root_mean_squared_errors = []
  for period in range (0, periods):
    # Train the model, starting from the prior state.
    linear_regressor.train(
        input_fn=training_input_fn,
        steps=steps_per_period
    )
    # Take a break and compute predictions.
    predictions = linear_regressor.predict(input_fn=prediction_input_fn)
    predictions = np.array([item['predictions'][0] for item in predictions])
    
    # Compute loss.
    root_mean_squared_error = math.sqrt(
        metrics.mean_squared_error(predictions, targets))
    # Occasionally print the current loss.
    print("  period %02d : %0.2f" % (period, root_mean_squared_error))
    # Add the loss metrics from this period to our list.
    root_mean_squared_errors.append(root_mean_squared_error)
    # Finally, track the weights and biases over time.
    # Apply some math to ensure that the data and line are plotted neatly.
    y_extents = np.array([0, sample[my_label].max()])
    
    weight = linear_regressor.get_variable_value('linear/linear_model/%s/weights' % input_feature)[0]
    bias = linear_regressor.get_variable_value('linear/linear_model/bias_weights')

    x_extents = (y_extents - bias) / weight
    x_extents = np.maximum(np.minimum(x_extents,
                                      sample[my_feature].max()),
                           sample[my_feature].min())
    y_extents = weight * x_extents + bias
    plt.plot(x_extents, y_extents, color=colors[period]) 
  print("Model training finished.")

  # Output a graph of loss metrics over periods.
  plt.subplot(1, 2, 2)
  plt.ylabel('RMSE')
  plt.xlabel('Periods')
  plt.title("Root Mean Squared Error vs. Periods")
  plt.tight_layout()
  plt.plot(root_mean_squared_errors)

  # Output a table with calibration data.
  calibration_data = pd.DataFrame()
  calibration_data["predictions"] = pd.Series(predictions)
  calibration_data["targets"] = pd.Series(targets)
  display.display(calibration_data.describe())

  print("Final RMSE (on training data): %0.2f" % root_mean_squared_error)
```

실습 1: 180 이하의 RMSE 달성
모델 Hyperparameter를 조정하여 타겟 분포와 더 잘 일치하도록 손실을 개선합니다. 
5분이 지나도록 RMSE를 180 이하로 떨어뜨리지 못한 경우 해결 방법에을 확인하여 가능한 조합을 알아보세요.

초기 값
```python
train_model(
    learning_rate=0.00001,
    steps=100,
    batch_size=1
)
```

가능한 해결 방법 중 하나입니다.
```python
train_model(
    learning_rate=0.00002,
    steps=500,
    batch_size=5
)
```
![image](https://user-images.githubusercontent.com/34606508/74805577-da9ff480-5326-11ea-9d31-3abd6121bce8.png)

### 모델 조정에 대한 표준 휴리스틱이 있는가?

흔히 제기되는 질문입니다. 단적으로 말해, 다양한 초매개변수의 효과는 데이터에 따라 다릅니다. 따라서 알기 쉽고 확고한 규칙은 존재하지 않으며, 실제 데이터로 테스트하는 과정이 필요합니다.

그러나 유용하게 참고할 만한 몇 가지 경험칙이 있습니다.

 * 학습 오차는 점차 감소합니다. 처음에는 급격히 감소하다가 학습이 수렴됨에 따라 결국 한계에 다다릅니다.
 * 학습이 수렴되지 않았다면 더 오래 실행해 보세요.
 * 학습 오차가 너무 천천히 감소하는 경우 학습률을 높이면 더 빨리 감소할 수 있습니다.
   * 학습률이 너무 높다면 정반대 현상이 나타나기도 합니다.
 * 학습 오차가 크게 요동한다면 학습률을 낮춰보세요.
   * 학습률을 낮추면서 단계 수 또는 배치 크기를 늘리면 좋은 결과가 나타나는 경우가 많습니다.
 * 배치 크기가 너무 작아도 불안정성이 나타날 수 있습니다. 처음에는 100, 1000 등의 큰 값을 사용한 후 성능이 악화되지 않는 선까지 낮추세요.

효과는 데이터에 따라 달라지므로 이러한 경험칙을 무조건적으로 따라서는 안 됩니다. 실험과 검증을 항상 반복하세요.

***

#  3. 합성 특성과 이상점

**학습 목표:**
  * 다른 두 특성의 비율로 합성 특성을 만든다
  * 새 특성을 선형 회귀 모델의 입력으로 사용한다
  * 입력 데이터에서 이상점을 식별 및 삭제하여 모델의 효율성을 개선한다

***

## 3.1  설정

이전 실습과 같은 데이터를 사용합니다.
```python
from __future__ import print_function

import math

from IPython import display
from matplotlib import cm
from matplotlib import gridspec
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn.metrics as metrics
%tensorflow_version 1.x
import tensorflow as tf
from tensorflow.python.data import Dataset

tf.logging.set_verbosity(tf.logging.ERROR)
pd.options.display.max_rows = 10
pd.options.display.float_format = '{:.1f}'.format

california_housing_dataframe = pd.read_csv("https://download.mlcc.google.com/mledu-datasets/california_housing_train.csv", sep=",")

california_housing_dataframe = california_housing_dataframe.reindex(
    np.random.permutation(california_housing_dataframe.index))
california_housing_dataframe["median_house_value"] /= 1000.0
california_housing_dataframe
```
![image](https://user-images.githubusercontent.com/34606508/74804630-2d2be180-5324-11ea-8bdc-1187296070c9.png)

***

이전 실습에서 사용했던 my_input_fn 입력 함수와 train_model 모델 학습용 함수가 정의되어 있다고 가정합니다.

## 실습 1: 합성 특성 사용해 보기

`total_rooms` 특성과 `population` 특성은 모두 특정 지역의 합계를 계수합니다.

그런데 지역마다 인구밀도가 다르다면 어떻게 될까요? `total_rooms`와 `population`의 비율로 합성 특성을 만들면 지역의 인구밀도와 주택 가격 중앙값의 관계를 살펴볼 수 있습니다.

아래 셀에서 `rooms_per_person`이라는 특성을 만들고 `train_model()`의 `input_feature`로 사용합니다.

학습률을 조정하여 이 단일 특성으로 성능을 어디까지 올릴 수 있을까요? 성능이 높다는 것은 회귀선이 데이터에 잘 부합하고 최종 RMSE가 낮다는 의미입니다.

```python
california_housing_dataframe["rooms_per_person"] = (
    california_housing_dataframe["total_rooms"] / california_housing_dataframe["population"])

calibration_data = train_model(
    learning_rate=0.05,
    steps=500,
    batch_size=5,
    input_feature="rooms_per_person")
```
![image](https://user-images.githubusercontent.com/34606508/74805529-afb5a080-5326-11ea-86a3-86141e76e8e6.png)

***

## 실습 2: 이상점 식별

예측과 목표값을 비교한 산포도를 작성하면 모델의 성능을 시각화할 수 있습니다. 
이상적인 상태는 완벽한 상관성을 갖는 대각선이 그려지는 것입니다.

실습 1에서 학습한 rooms-per-person 모델을 사용한 예측과 타겟에 대해 Pyplot의 `scatter()`로 산포도를 작성합니다.

특이한 점이 눈에 띄나요? `rooms_per_person`의 값 분포를 조사하여 소스 데이터를 추적해 보세요.

```python
plt.figure(figsize=(15, 6))
plt.subplot(1, 2, 1)
plt.scatter(calibration_data["predictions"], calibration_data["targets"])
```
![image](https://user-images.githubusercontent.com/34606508/74805051-6f095780-5325-11ea-8bfc-a472d58e16f3.png)

데이터를 보면 대부분의 산포점이 직선을 이룹니다. 이 선은 수직에 가까운데, 여기에 대해서는 나중에 설명합니다. 지금은 선에서 벗어난 점에 대해 집중할 때입니다. 이러한 점은 비교적 적은 편입니다.

rooms_per_person의 히스토그램을 그려보면 입력 데이터에서 몇 개의 이상점을 발견할 수 있습니다.

```python
plt.subplot(1, 2, 2)
_ = california_housing_dataframe["rooms_per_person"].hist()
```

***

## 작업 3: 이상점 삭제

`rooms_per_person`의 이상점 값을 적당한 최소값 또는 최대값으로 설정하여 모델의 적합성을 더 높일 수 있는지 살펴보세요.

다음은 Pandas `Series`에 함수를 적용하는 방법을 간단히 보여주는 예제입니다.

    clipped_feature = my_dataframe["my_feature_name"].apply(lambda x: max(x, 0))

위와 같은 `clipped_feature`는 `0` 미만의 값을 포함하지 않습니다.

***

실습 2에서 작성한 히스토그램을 보면 대부분의 값이 5 미만입니다. 
rooms_per_person을 5에서 잘라내고 히스토그램을 작성하여 결과를 다시 확인해 봅니다.

```python
california_housing_dataframe["rooms_per_person"] = (
    california_housing_dataframe["rooms_per_person"]).apply(lambda x: min(x, 5))

_ = california_housing_dataframe["rooms_per_person"].hist()
```
![image](https://user-images.githubusercontent.com/34606508/74805310-11293f80-5326-11ea-81ae-1ab0d73f7850.png)

삭제가 효과가 있었는지 확인하기 위해 학습을 다시 실행하고 보정 데이터를 한 번 더 출력해 봅니다.
```python
calibration_data = train_model(
    learning_rate=0.05,
    steps=500,
    batch_size=5,
    input_feature="rooms_per_person")
```
![image](https://user-images.githubusercontent.com/34606508/74805461-7d0ba800-5326-11ea-8023-0ccb091e7bc7.png)

```python
_ = plt.scatter(calibration_data["predictions"], calibration_data["targets"])
```
![image](https://user-images.githubusercontent.com/34606508/74805515-a298b180-5326-11ea-8db6-6fdd09e1bdcf.png)

***

# 부록. TensorFlow Dataset

위의 (2. Tensorflow > 2.3 첫 번째 모델 만들기) 의 소스코드에 사용되는 Dataset에 대한 추가 설명입니다.

```python
print(my_feature)
```
![image](https://user-images.githubusercontent.com/34606508/74854860-40ba6500-5383-11ea-947d-29ed93840746.png)

위 실습에서 사용한 데이터의 양이 너무 많아 설명에 차질이 있으므로 head() 메서드를 사용하여 5개만 뽑아 사용합니다.

```python
print("\n===== dict =====")
# Convert pandas data into a dict of np arrays.
my_feature2 = {key:np.array(value) for key,value in dict(my_feature.head()).items()}                                           
print(my_feature2)
```
![image](https://user-images.githubusercontent.com/34606508/74855071-8840f100-5383-11ea-87e7-00564edae8c8.png)

## Dataset 생성

```python
# Construct a dataset, and configure batching/repeating.
ds = Dataset.from_tensor_slices((my_feature2)) # warning: 2GB limit
```
## Iterator 생성 및 출력

생성된 Dataset으로 부터 Iterator는 쉽게 생성할 수 있습니다. Dataset의 make_one_shot_iterator() 함수를 호출하면서, tf.data.Iterator를 생성할 수 있습니다. tf.data.Iterator는 아래와 같이 크게 두가지 동작을 제공합니다.

  * Iterator.initializer : iterator 상태를 처음 초기화하거나 다시 초기화 하는 동작을 합니다.
  * Iterator.get_next() : 다음 항목에 연결되어 있는 tf.Tensor 객체를 리턴합니다.

아래와 같이 세션을 실행시켜서, 데이터를 가져와서 사용 할 수 있습니다.

```python
print("\n===== print =====")
next_element = ds.make_one_shot_iterator().get_next()

with tf.Session() as sess:
    while True:
        try:
            print (sess.run(next_element))
        except tf.errors.OutOfRangeError:
            break
```
![image](https://user-images.githubusercontent.com/34606508/74855225-bfaf9d80-5383-11ea-8e8a-0b270277e703.png)

## batch()

batch() 메서드는 지정한 개수의 데이터를 묶어서 출력합니다.
아래 소스코드는 인자로 받는 batch_size가 1인 예시입니다.

```python
print("\n===== batch =====")

ds = ds.batch(1)

next_element = ds.make_one_shot_iterator().get_next()

with tf.Session() as sess:
    while True:
        try:
            print (sess.run(next_element))
        except tf.errors.OutOfRangeError:
            break
```
![image](https://user-images.githubusercontent.com/34606508/74855372-eec60f00-5383-11ea-9239-9eff2e7cee13.png)

## repeat()

repeat() 메서드는 데이터를 반복시킵니다. 인자로 숫자를 받으며, 지정하지 않을 경우 무한정 반복합니다.

```python
print("\n===== repeat =====")

ds = ds.repeat(3)

next_element = ds.make_one_shot_iterator().get_next()

with tf.Session() as sess:
    while True:
        try:
            print (sess.run(next_element))
        except tf.errors.OutOfRangeError:
            break
```
![image](https://user-images.githubusercontent.com/34606508/74855435-0ac9b080-5384-11ea-9254-6fc226dfd1d1.png)

## shuffle()

shuffle(buffer_size) 메서드는 buffer_size로 지정한 크기만큼의 버퍼에 기존 데이터를 담으며 무작위로 뽑아 출력해줍니다.
동작방식은 다음과 같습니다.

![image](https://user-images.githubusercontent.com/34606508/74856961-54b39600-5386-11ea-8aea-5b3032a03b55.png)
출처 : https://stackoverflow.com/questions/53514495/what-does-batch-repeat-and-shuffle-do-with-tensorflow-dataset


```python
print("\n===== shuffle 3 =====")

ds = ds.shuffle(buffer_size=3)

next_element = ds.make_one_shot_iterator().get_next()

with tf.Session() as sess:
    while True:
        try:
            print (sess.run(next_element))
        except tf.errors.OutOfRangeError:
            break
```
![image](https://user-images.githubusercontent.com/34606508/74855661-54b29680-5384-11ea-8e86-cc9eeff1ce01.png)

***

## (2. Tensorflow > 2.3 첫 번째 모델 만들기)

```python
# Use gradient descent as the optimizer for training the model.
my_optimizer=tf.train.GradientDescentOptimizer(learning_rate=0.0000001)
my_optimizer = tf.contrib.estimator.clip_gradients_by_norm(my_optimizer, 5.0)

# Configure the linear regression model with our feature columns and optimizer.
# Set a learning rate of 0.0000001 for Gradient Descent.
linear_regressor = tf.estimator.LinearRegressor(
    feature_columns=feature_columns,
    optimizer=my_optimizer
)
```
```python
def my_input_fn(features, targets, batch_size=1, shuffle=True, num_epochs=None):
    """Trains a linear regression model of one feature.
  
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
      ds = ds.shuffle(buffer_size=10000)
    
    # Return the next batch of data.
    features, labels = ds.make_one_shot_iterator().get_next()
    return features, labels
```
```python
_ = linear_regressor.train(
    input_fn = lambda:my_input_fn(my_feature, targets),
    steps=100
)
```

## tf.estimator.LinearRegressor : train()

```python
train(
    input_fn,
    hooks=None,
    steps=None,
    max_steps=None,
    saving_listeners=None
)
```
Tensorflow API Docs :
https://www.tensorflow.org/versions/r1.15/api_docs/python/tf/estimator/LinearRegressor#args_9

steps는 지정 횟수만큼 모델을 학습시키며, tf.errors.OutOfRange error 또는 StopIteration exception이 발생하기 전까지만 학습합니다.

```python
dcomb = tf.data.Dataset.zip((dx, dy)).repeat().batch(3)
```
이와 같은 방법을 사용하여 OutOfRangeError를 발생시키지 않고 데이터 집합을 무한정 반복할 수 있으며, 직접 epoch 수를 제어하는 것이 좋습니다.

## 추가 설명

steps는 함수가 최대 몇 번 실행될지를 의미합니다.

steps=1 이면 함수를 한 번 실행한다는 뜻인데, num_epochs=1000 이라고해서 함수가 실행될 때마다 전체 데이터를 1000번 돈다는 뜻이 아닙니다. 함수를 한 번 실행하면 batch도 한 번 돌게 됩니다.

다시 예시를 들어서 전체 데이터 개수를 1000개라고 하고 batch_size=10 이라고 한다면, 
1 epoch를 충족시키기 위해서는 batch가 100번 돌아야 합니다. 
즉, 함수를 100번 실행시켜야 합니다. steps=100 이어야한다는 말과 같습니다.

그렇다면 steps=500이고, num_epochs=1000 이라고 했을 때는 batch는 500 x 1000 = 50만번 실행된다는 뜻은 아닙니다. 
steps와 num_epochs는 서로 독립적인 조건이라고 할 수 있습니다. 
둘 다 충족해야만 함수 실행이 끝나는게 아니라, 둘 중 하나만 충족되면 함수 실행이 완료되는 것입니다.

즉, steps=500 이니까 함수를 500번 실행하거나 혹은 num_epchos=1000이니까 전체 데이터를 1000번 돌리는 것 중 하나의 조건이 먼저 충족되면 함수 실행이 종료됩니다.

1. step 조건
함수는 500번까지만 실행할 수 있다.

2. epoch 조건
전체 데이터는 1000번 돌 수 있다. 즉, 함수가 2000번 실행될 수 있다. (4/2 * 1000 = 2000)

2번 조건이 충족되기 전에 1번 조건이 충족되므로 함수는 1번 조건에 의해 종료됩니다.

출처 : http://imsjhong.blogspot.com/2017/07/tensorflow-2.html

***

위 실습 소스코드에서 step이 3이라 가정하고 3번의 함수 호출을 풀어서 표현하면
```python
# 1 step
print("=== step 1 ===")
my_feature2 = {key:np.array(value) for key,value in dict(my_feature.head()).items()}                                           

# Construct a dataset, and configure batching/repeating.
ds = Dataset.from_tensor_slices((my_feature2, targets.head())) # warning: 2GB limit

ds = ds.batch(1).repeat(1)
    
# Shuffle the data, if specified.
ds = ds.shuffle(buffer_size=10000)

# Return the next batch of data.
ft, lb = ds.make_one_shot_iterator().get_next()

with tf.Session() as sess:
    print (sess.run([ft, lb]))

# 2 step
print("\n\n=== step 2 ===")
my_feature2 = {key:np.array(value) for key,value in dict(my_feature.head()).items()}                                           

# Construct a dataset, and configure batching/repeating.
ds = Dataset.from_tensor_slices((my_feature2, targets.head())) # warning: 2GB limit

ds = ds.batch(1).repeat(1)
    
# Shuffle the data, if specified.
ds = ds.shuffle(buffer_size=10000)

# Return the next batch of data.
ft, lb = ds.make_one_shot_iterator().get_next()

with tf.Session() as sess:
    print (sess.run([ft, lb]))

# 3 step
print("\n\n=== step 3 ===")
my_feature2 = {key:np.array(value) for key,value in dict(my_feature.head()).items()}                                           

# Construct a dataset, and configure batching/repeating.
ds = Dataset.from_tensor_slices((my_feature2, targets.head())) # warning: 2GB limit

ds = ds.batch(1).repeat(1)
    
# Shuffle the data, if specified.
ds = ds.shuffle(buffer_size=10000)

# Return the next batch of data.
ft, lb = ds.make_one_shot_iterator().get_next()

with tf.Session() as sess:
    print (sess.run([ft, lb]))
```
이렇게 될 것입니다.

이 소스코드의 결과는

![image](https://user-images.githubusercontent.com/34606508/74863979-22a83100-5392-11ea-967e-88ddf65366eb.png)

이렇게 나오게 됩니다.