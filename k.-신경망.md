# 구조
비선형성을 갖는 데이터 세트의 경우 `Logistic regression` 과 `sigmoid` 함수, 특성교차를 통해 모델링 하였음(예: XOR문제).

![image](https://user-images.githubusercontent.com/23096309/75024485-d1f11f00-54dc-11ea-90fa-4c74161fe722.png)

위와 같이 더 복잡한 비선형 데이터 세트의 경우 선형 모델만으로는 해결할 수 없음
즉 <b>신경망 모델</b>을 사용하여 해결하여야 함

---
# Neural Network
#### 신경망 모델 + `sigoid`로 XOR 해결하기
|X1|X2|XOR
|---|---|---|
|1|1|0|
|1|0|1|
|0|1|1|
|0|0|0|

<img width="650" alt="image" src="https://user-images.githubusercontent.com/23096309/75105128-9da06e80-5654-11ea-8133-7467eabfc6b5.png">

* 1번째 layer에 2개의 뉴런이 있으며 2번째 layer에 하나의 뉴런으로 출력값 예측

<img width="650" alt="image" src="https://user-images.githubusercontent.com/23096309/75105205-e0fadd00-5654-11ea-9e4f-17ef8463a920.png">

* 모든 입력값에 대해 출력값을 예측하면 해당 weight와 bias가 XOR을 예측하는데 적합한 값이 됨

<img width="670" alt="image" src="https://user-images.githubusercontent.com/23096309/75105394-e147a800-5655-11ea-8b3a-bbdb71c45d36.png">

<img width="400" alt="image" src="https://user-images.githubusercontent.com/23096309/75105419-6206a400-5656-11ea-8e2a-b5cdee93166b.png">

```
K = tf.sigmoid(tf.matmul(X, W1)+ b1)
hypothesis = tf.sigmoid(tf.matmul(K, W2) + b2) 
```

#### 그렇다면 어떻게 weight와 bias를 예측할 것인가?
---
### Back propagation
* 각각의 입력이 최종 output에 미치는 영향을 통해 각각의 weight을 조절

<img width="378" alt="image" src="https://user-images.githubusercontent.com/23096309/75105669-9039b300-5659-11ea-821d-a60d80258e29.png">

<img width="101" alt="image" src="https://user-images.githubusercontent.com/23096309/75105711-09d1a100-565a-11ea-80a4-3c05af359cb2.png">

1. forward(`w = -2`, `x = 5`, `b = 3`)
  * `g = -10`, <b>`f = -7`</b>
2. backward(미분)

<img width="367" alt="image" src="https://user-images.githubusercontent.com/23096309/75105792-5a95c980-565b-11ea-9df0-9333f373abca.png">

<img width="345" alt="image" src="https://user-images.githubusercontent.com/23096309/75105762-e529f900-565a-11ea-8f6f-f283b144fed1.png">

* 미분한 값 만큼 출력값에 영향을 미침

<img width="542" alt="image" src="https://user-images.githubusercontent.com/23096309/75106096-068be480-565d-11ea-867a-1d189982cc86.png">

* 입력값(`x`, `y`)가 최종 `f`에 미치는 영향은 미분을 통해 구할 수 있음
* 아무리 복잡해도 미분값을 구해나갈 수 있음

---
## Sigmoid

<img width="389" alt="image" src="https://user-images.githubusercontent.com/23096309/75105959-b9a80e00-565c-11ea-9726-3cf65b7f9765.png">

* `sigmoid` 를 `Activation function`이라고 부름(특정 값 이상이면 active, 아니면 active 하지 않음)
* `sigmoid` 를 거쳐 지나온 값들은 `layer`가 많다보면 미분을 하면 할수록 값이 <u>0에 가까운 숫자로 작아</u>지게 됨

#### Vanishing Gradient
* 위와 같은 현상을 <b>Vanish gradient</b> 효과라고 부름. 즉, <u><b>오래 전의 입력이 최종 출력에 영향을 덜 미치게</b></u> 계산되는 것

#### Sigmoid
<img width="588" alt="image" src="https://user-images.githubusercontent.com/23096309/75106281-07714600-565e-11ea-9b6c-02d3658434e0.png">

---
## ReLU(Rectified Linear Unit)
<img width="565" alt="image" src="https://user-images.githubusercontent.com/23096309/75106292-31c30380-565e-11ea-9532-f0980df61170.png">

* `0`보다 작은 값이면 `0`으로, `0`보다 큰 값이면 x 값에 비례하여 큰 만큼 크게 (`max(0, x)`)
* Activation function으로 `sigmoid` 대신에 `ReLU`를 사용
```
L1 = tf.sigmoid(tf.matmul(W,X1) + b1)
L1 = tf.nn.relu(tf.matmul(W,X1) + b1)
```


---
# 신경망 실습
* 텐서플로우의 DNNRegressor 클래스를 사용하여 신경망(NN) 및 히든 레이어를 정의한다
* 비선형성을 갖는 데이터 세트를 신경망에 학습시켜 선형 회귀 모델보다 우수한 성능을 달성한다

### 1. 설정 및 데이터 로드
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

california_housing_dataframe = pd.read_csv("https://download.mlcc.google.com/mledu-datasets/california_housing_train.csv", sep=",")

california_housing_dataframe = california_housing_dataframe.reindex(
    np.random.permutation(california_housing_dataframe.index))
```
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
  # Scale the target to be in units of thousands of dollars.
  output_targets["median_house_value"] = (
    california_housing_dataframe["median_house_value"] / 1000.0)
  return output_targets
```
```python
# Choose the first 12000 (out of 17000) examples for training.
training_examples = preprocess_features(california_housing_dataframe.head(12000))
training_targets = preprocess_targets(california_housing_dataframe.head(12000))

# Choose the last 5000 (out of 17000) examples for validation.
validation_examples = preprocess_features(california_housing_dataframe.tail(5000))
validation_targets = preprocess_targets(california_housing_dataframe.tail(5000))

# Double-check that we've done the right thing.
print("Training examples summary:")
display.display(training_examples.describe())
print("Validation examples summary:")
display.display(validation_examples.describe())

print("Training targets summary:")
display.display(training_targets.describe())
print("Validation targets summary:")
display.display(validation_targets.describe())
```

### 2. 신경망 구축

`hidden_units` 를 사용하여 NN의 구조를 정의합니다. `hidden_units` 인수는 정수의 목록을 제공하며, 각 정수는 히든 레이어에 해당하고 포함된 노드의 수를 나타냅니다. 

`hidden_units=[3,10]`

* 위 대입식은 히든 레이어 2개를 갖는 신경망을 지정합니다.

* 1번 히든 레이어는 노드 3개를 포함합니다.

* 2번 히든 레이어는 노드 10개를 포함합니다.


`hidden_units=[10,20,30,40]`은 각각 10개, 20개, 30개, 40개의 유닛을 갖는 4개의 레이어를 만듭니다.

기본적으로 모든 히든 레이어는 ReLu 활성화를 사용하며 완전 연결성을 갖습니다.

* ##### `feature_columms` 생성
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

* ##### `my_input_fn`, `train_model` with `DNNRegressor`
```python
def my_input_fn(features, targets, batch_size=1, shuffle=True, num_epochs=None):
    """Trains a neural net regression model.
  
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
#### 아래의 LinearRegressor 대신 DNNRegressor 사용
```python
linear_regressor = tf.estimator.LinearRegressor(
      feature_columns=feature_columns,
      optimizer=my_optimizer
  )
```
* `hidden_units` feature 추가
---
```python
def train_nn_regression_model(
    learning_rate,
    steps,
    batch_size,
    hidden_units,
    training_examples,
    training_targets,
    validation_examples,
    validation_targets):
  """Trains a neural network regression model.
  
  In addition to training, this function also prints training progress information,
  as well as a plot of the training and validation loss over time.
  
  Args:
    learning_rate: A `float`, the learning rate.
    steps: A non-zero `int`, the total number of training steps. A training step
      consists of a forward and backward pass using a single batch.
    batch_size: A non-zero `int`, the batch size.
    hidden_units: A `list` of int values, specifying the number of neurons in each layer.
    training_examples: A `DataFrame` containing one or more columns from
      `california_housing_dataframe` to use as input features for training.
    training_targets: A `DataFrame` containing exactly one column from
      `california_housing_dataframe` to use as target for training.
    validation_examples: A `DataFrame` containing one or more columns from
      `california_housing_dataframe` to use as input features for validation.
    validation_targets: A `DataFrame` containing exactly one column from
      `california_housing_dataframe` to use as target for validation.
      
  Returns:
    A `DNNRegressor` object trained on the training data.
  """

  periods = 10
  steps_per_period = steps / periods
  
  # Create a DNNRegressor object.
  my_optimizer = tf.train.GradientDescentOptimizer(learning_rate=learning_rate)
  my_optimizer = tf.contrib.estimator.clip_gradients_by_norm(my_optimizer, 5.0)
  dnn_regressor = tf.estimator.DNNRegressor(
      feature_columns=construct_feature_columns(training_examples),
      hidden_units=hidden_units,
      optimizer=my_optimizer
  )
  
  # Create input functions.
  training_input_fn = lambda: my_input_fn(training_examples, 
                                          training_targets["median_house_value"], 
                                          batch_size=batch_size)
  predict_training_input_fn = lambda: my_input_fn(training_examples, 
                                                  training_targets["median_house_value"], 
                                                  num_epochs=1, 
                                                  shuffle=False)
  predict_validation_input_fn = lambda: my_input_fn(validation_examples, 
                                                    validation_targets["median_house_value"], 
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
    dnn_regressor.train(
        input_fn=training_input_fn,
        steps=steps_per_period
    )
    # Take a break and compute predictions.
    training_predictions = dnn_regressor.predict(input_fn=predict_training_input_fn)
    training_predictions = np.array([item['predictions'][0] for item in training_predictions])
    
    validation_predictions = dnn_regressor.predict(input_fn=predict_validation_input_fn)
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

  print("Final RMSE (on training data):   %0.2f" % training_root_mean_squared_error)
  print("Final RMSE (on validation data): %0.2f" % validation_root_mean_squared_error)

  return dnn_regressor
```
### 3. 모델 학습
```python
dnn_regressor = train_nn_regression_model(
    learning_rate=0.01,
    steps=500,
    batch_size=10,
    hidden_units=[10, 2],
    training_examples=training_examples,
    training_targets=training_targets,
    validation_examples=validation_examples,
    validation_targets=validation_targets)
```
<img width="484" alt="image" src="https://user-images.githubusercontent.com/23096309/75106554-42c14400-5661-11ea-8f72-2b45f2fa5505.png">

매개변수 조절
```python
dnn_regressor = train_nn_regression_model(
    learning_rate=0.001,
    steps=2000,
    batch_size=100,
    hidden_units=[10, 10],
    training_examples=training_examples,
    training_targets=training_targets,
    validation_examples=validation_examples,
    validation_targets=validation_targets)
```

<img width="464" alt="image" src="https://user-images.githubusercontent.com/23096309/75106593-b1060680-5661-11ea-8f7f-02c93d5c8f52.png">


### 4. 테스트 데이터로 평가
```python
california_housing_test_data = pd.read_csv("https://download.mlcc.google.com/mledu-datasets/california_housing_test.csv", sep=",")

test_examples = preprocess_features(california_housing_test_data)
test_targets = preprocess_targets(california_housing_test_data)

predict_testing_input_fn = lambda: my_input_fn(test_examples, 
                                               test_targets["median_house_value"], 
                                               num_epochs=1, 
                                               shuffle=False)

test_predictions = dnn_regressor.predict(input_fn=predict_testing_input_fn)
test_predictions = np.array([item['predictions'][0] for item in test_predictions])

root_mean_squared_error = math.sqrt(
    metrics.mean_squared_error(test_predictions, test_targets))

print("Final RMSE (on test data): %0.2f" % root_mean_squared_error)
```
<img width="336" alt="image" src="https://user-images.githubusercontent.com/23096309/75106618-d266f280-5661-11ea-8c83-793eebbd66a4.png">

