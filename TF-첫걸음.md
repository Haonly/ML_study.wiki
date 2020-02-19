# 1. Pandas
Pandas는 데이터 분석 및 모델링에 중요한 라이브러리이며 TensorFlow 코딩에 널리 사용됩니다.

***

## 1.1 기본 개념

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

## 1.2 데이터 액세스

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

## 1.3 데이터 조작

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
california_housing_dataframe = california_housing_dataframe.reindex(
    np.random.permutation(california_housing_dataframe.index))
california_housing_dataframe["median_house_value"] /= 1000.0
california_housing_dataframe
```
```
	longitude	latitude	housing_median_age	total_rooms	total_bedrooms	population	households	median_income	median_house_value
12747	-121.8	38.7	24.0	3794.0	848.0	2225.0	864.0	2.8	95.3
11879	-121.3	38.0	8.0	1904.0	255.0	895.0	242.0	5.7	155.7
16577	-122.7	39.0	18.0	793.0	148.0	186.0	59.0	2.3	162.5
1263	-117.1	32.7	16.0	6075.0	1816.0	2592.0	1634.0	2.6	178.1
3434	-117.9	33.9	27.0	2091.0	336.0	1037.0	332.0	5.8	243.4
...	...	...	...	...	...	...	...	...	...
6759	-118.3	33.8	19.0	7023.0	1538.0	3993.0	1412.0	5.1	218.2
9220	-119.1	34.4	48.0	1459.0	324.0	902.0	350.0	2.4	189.9
13862	-122.0	37.3	26.0	1992.0	328.0	980.0	342.0	6.2	350.0
3315	-117.9	33.8	10.0	3381.0	729.0	1584.0	636.0	5.4	235.4
15359	-122.3	37.9	50.0	1829.0	536.0	1129.0	516.0	2.7	185.6
17000 rows × 9 columns
```