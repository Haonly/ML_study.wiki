# 임베딩
(Embeddings)

## 협업 필터링에서 필요한 경우

협업 필터링은 다른 여러 사용자의 관심분야를 바탕으로 특정 사용자의 관심분야를 예측하는 작업입니다. 

예를 들어 영화 추천 작업을 살펴보겠습니다. 1,000,000명의 사용자와 500,000편의 영화 중 각 사용자가 본 영화의 목록이 있다고 가정합니다. 
사용자에게 영화를 추천하는 것이 목표입니다.

이 문제를 해결하려면 어떤 영화가 서로 비슷한지 파악하는 방법이 필요합니다. 
이를 위해 비슷한 영화가 서로 인접하도록 만들어진 저차원 공간에 영화를 임베딩할 수 있습니다.

우선 임베딩에 필요한 유형의 품질과 임베딩 학습을 위해 학습 데이터를 표현하는 방법을 알아보겠습니다.

### 1차원 수직선에 영화 정렬

![image](https://user-images.githubusercontent.com/34606508/75128758-fe897e80-5708-11ea-83bc-17c7106f579b.png)

![image](https://user-images.githubusercontent.com/34606508/75128776-1e20a700-5709-11ea-9e95-2ff3f8dad75e.png)

### 2차원 공간에서 영화 정렬

![image](https://user-images.githubusercontent.com/34606508/75128796-342e6780-5709-11ea-8763-a68bbb8ecc9c.png)

이 2차원 임베딩을 통해 아동과 성인 쪽 어느 쪽을 대상으로 하는지 여부와 블록버스터 영화와 예술 영화 중 어느 쪽에 가까운지 여부에 따라 서로 가깝고 따라서 비슷한 것으로 추론되는 영화 간의 거리를 정의합니다. 
물론 이 방법은 영화에서 중요한 수많은 특성 중 두 가지에 불과합니다.

각 단어가 2차원 좌표로 표현되는 임베딩 공간에 이 영화들을 매핑시킨 것입니다. 
예를 들어 이 공간에서 '슈렉'은 (-1,0, 0.95), '세 가지 색: 블루'는 (0.65, -0.2)로 매핑됩니다. 
일반적으로 d차원 임베딩을 학습할 때 각 영화는 각 차원의 좌표를 나타내는 실수 값 d개로 표현됩니다.

이 예에서는 각 차원에 이름을 지정했습니다. 임베딩을 학습할 때 개별 차원은 이름으로 학습되지 않습니다. 
임베딩을 보고 차원에 의미론적인 뜻을 할당할 수도 있지만 그러지 못하는 경우도 있습니다. 
이러한 각 차원을 간혹 잠재 차원이라고 하는데 잠재 차원이 나타내는 특징이 데이터상에 명확하게 드러나는 것이 아니라 유추되는 것이기 때문에 이렇게 불리곤 합니다.

결국 중요한 것은 주어진 차원에서 특정 영화의 값이라기보다는 임베딩 공간에서 영화들 간의 거리값입니다.

***

## 범주형 입력 데이터

범주형 데이터란 선택사항이 유한한 집합에 속한 하나 이상의 이산 항목을 표현하는 입력 특성을 가리킵니다. 
예를 들어 사용자가 시청한 영화의 집합, 문서에 사용된 단어의 집합, 직업의 집합 등이 있습니다.

범주형 데이터(categorical data)는 대부분의 요소가 0인 **sparse tensors(희소 텐서)**를 통해 가장 효율적으로 표현됩니다. 
예를 들어 영화 추천 모델을 개발한다고 하면 그림에서 확인할 수 있는 것처럼 모든 영화에 고유 ID를 부여한 후 사용자가 본 영화의 **sparse tensors(희소 텐서)**로 사용자를 나타낼 수 있습니다.

![image](https://user-images.githubusercontent.com/34606508/75128895-c2a2e900-5709-11ea-99ba-cda69a83146e.png)

그림의 행렬의 각 행은 사용자의 영화 시청 기록을 포착한 예입니다. 
각 사용자는 가능한 모든 영화 중 일부만 시청했을 것이기 때문에 이 행은 희소 텐서로 표현됩니다. 
마지막 행은 영화 아이콘 위에 표시된 어휘 색인을 사용하여 희소 텐서 [1, 3, 999999]에 대응합니다.

머신러닝 시스템 내에서 이러한 표현을 사용하려면 의미론적으로 유사한 항목(영화 또는 단어)이 벡터 공간에서 비슷한 거리에 있도록 각 희소 벡터를 숫자 벡터로 표현하는 방법이 필요합니다. 
하지만 단어를 어떻게 숫자 벡터로 표현할 수 있을까요?

가장 간단한 방법은 어휘의 모든 단어에 대해 노드가 있는 거대한 입력 레이어를 정의하거나, 적어도 데이터에 나타나는 각 단어에 대해 노드가 있는 입력 레이어를 정의하는 것입니다. 
데이터에 500,000개의 고유한 단어가 있다면 한 단어는 길이 500,000인 벡터로 표현할 수 있고 각 단어는 이 벡터의 한 슬롯에 할당할 수 있습니다.

'말(horse)'이라는 단어를 색인 1247에 할당한 다음 망(network)에 '말'을 전달하는 경우 1247번째 입력 노드에 1을, 나머지 노드 전체에는 0을 복사할 수 있습니다. 
이러한 유형의 표현은 색인 하나에만 0이 아닌 값이 있기 때문에 원-핫 인코딩이라고 부릅니다.

더 일반적으로는 벡터에 더 큰 텍스트 뭉치에 있는 단어의 수가 포함될 수 있습니다. 이는 'BOW(bag of words)' 표현으로 알려져 있습니다. 
BOW 벡터에서는 500,000개의 노드 중 여러 개의 노드의 값이 0이 아닐 수 있습니다.

하지만 어떤 방식으로든 0이 아닌 값을 결정하더라도 단어당 노드 1개 방식으로는 0이 아닌 값이 상대적으로 거의 없는 매우 큰 벡터인 지극히 희소한 입력 벡터가 발생합니다. 
희소 표현에는 모델의 효과적인 학습을 어렵게 만들 수 있는 몇 가지 문제점이 있습니다.

## 망 크기

입력 벡터가 거대해지면 신경망에 엄청나게 많은 가중치가 만들어집니다. 
어휘에 M개의 단어가 있고 입력 위에 있는 망의 첫 번째 레이어에 N개의 노드가 있으면 해당 레이어에 대해 MxN개의 가중치를 학습시켜야 합니다. 
가중치의 수가 커지면 다음과 같은 문제가 발생합니다.

   * **데이터의 양** : 모델의 가중치가 많을수록 효과적인 학습을 위해 더 많은 데이터가 필요합니다.
   * **계산량** : 가중치가 많을수록 모델을 학습하고 사용하는 데 더 많은 계산이 필요합니다. 따라서 하드웨어가 이를 지원하지 못할 가능성이 높습니다.

## 벡터 간의 의미 있는 관계 부족

이미지 분류자에 RGB 채널의 픽셀 값을 공급하는 경우, '가까운' 값에 대해 언급할 필요가 있습니다. 
불그스름한 파란색은 의미론적으로든 벡터 간 기하학적 거리로든 순수한 청색에 가깝습니다. 
그러나 '말'에 대한 색인 1247에 1을 가진 벡터는 '텔레비전'에 대한 색인 238에서 1을 갖는 벡터보다 '영양'에 대한 색인 50,430에서 1을 갖는 벡터에 더 가깝지 않습니다.

## The Solution: Embeddings

이러한 문제에 대한 해결책은 크기가 큰 희소 벡터를 의미론적 관계를 보존하는 저차원 공간으로 변환하는 임베딩을 사용하는 것입니다.

***

## 저차원 공간으로 변환 

고차원 데이터를 저차원 공간에 매핑하여 희소한 입력 데이터의 핵심 문제를 해결할 수 있습니다.
벡터 공간의 위치(거리와 방향)는 좋은 임베딩을 통해 의미론을 인코딩할 수 있습니다. 
예를 들어 아래에 나온 실제 임베딩의 시각화 자료는 국가와 수도 간의 관계와 같은 의미론적인 관계를 캡처하는 기하학적인 관계를 나타냅니다.

![image](https://user-images.githubusercontent.com/34606508/75129058-a05d9b00-570a-11ea-821c-aac8a6c1037f.png)

이러한 종류의 의미 있는 공간은 머신러닝 시스템이 패턴을 감지하여 학습 작업을 향상 시킬 수 있는 기회를 제공합니다.

***

## 희소 표현(Sparse Representation)

원-핫 인코딩을 통해서 나온 원-핫 벡터들은 표현하고자 하는 단어의 인덱스의 값만 1이고, 나머지 인덱스에는 전부 0으로 표현되는 벡터 표현 방법입니다.
벡터 또는 행렬(matrix)의 값이 대부분이 0으로 표현되는 방법을 희소 표현(sparse representation)이라고 합니다.
원-핫 벡터는 희소 벡터(sparse vector)입니다.

희소 벡터의 문제점은 단어의 개수가 늘어나면 벡터의 차원이 한없이 커진다는 점입니다. 
원-핫 벡터로 표현할 때는 갖고 있는 코퍼스에 단어가 10,000개였다면 벡터의 차원은 10,000이어야만 했습니다. 
심지어 그 중에서 단어의 인덱스에 해당되는 부분만 1이고 나머지는 0의 값을 가져야만 했습니다. 

단어 집합이 클수록 고차원의 벡터가 됩니다. 
예를 들어 단어가 10,000개 있고 강아지란 단어의 인덱스는 5였다면 원 핫 벡터는 이렇게 표현되어야 했습니다.

```
Ex) 강아지 = [ 0 0 0 0 1 0 0 0 0 0 0 0 ... 중략 ... 0] # 이 때 1 뒤의 0의 수는 9995개.
```

이러한 벡터 표현은 공간적 낭비를 불러일으킵니다. 뿐만 아니라, 원-핫 벡터는 단어의 의미를 담지 못한다는 단점을 갖고있습니다.

## 밀집 표현(Dense Representation)

희소 표현과 반대되는 표현으로, 이를 밀집 표현(dense representation)이라고 합니다. 
밀집 표현은 벡터의 차원을 단어 집합의 크기로 상정하지 않습니다. 
사용자가 설정한 값으로 모든 단어의 벡터 표현의 차원을 맞춥니다. 
또한, 이 과정에서 더 이상 0과 1만 가진 값이 아니라 실수값을 가지게 됩니다. 

희소 표현의 예는 밀집 표현에서는 이렇게 바뀌게 됩니다.

```
Ex) 강아지 = [0.2 1.8 1.1 -2.1 1.1 2.8 ... 중략 ...] # 이 벡터의 차원은 128
```

밀집 표현을 사용하고, 사용자가 밀집 표현의 차원을 128로 설정한다면, 모든 단어의 벡터 표현의 차원은 128로 바뀌면서 모든 값이 실수가 됩니다.
이 경우 벡터의 차원이 조밀해졌다고 하여 밀집 벡터(dense vector)라고 합니다.

## 워드 임베딩(Word Embedding)

단어를 밀집 벡터(dense vector)의 형태로 표현하는 방법을 워드 임베딩(word embedding)이라고 합니다. 
그리고 이 밀집 벡터를 워드 임베딩 과정을 통해 나온 결과라고 하여 임베딩 벡터(embedding vector)라고도 합니다.

워드 임베딩 방법론으로는 LSA, Word2Vec, FastText, Glove 등이 있습니다. 
아래의 표는 원-핫 벡터와 임베딩 벡터의 차이를 보여줍니다.

![image](https://user-images.githubusercontent.com/34606508/75129287-aa33ce00-570b-11ea-8d39-9af7cc859a21.png)

출처 : https://wikidocs.net/33520

***

## 검색표로서의 임베딩

임베딩은 하나의 행렬이고, 행렬의 각 열은 어휘 항목 하나에 대응합니다. 
단일 어휘 항목에 대한 밀집 벡터를 얻으려면 해당 항목에 대응하는 열을 검색합니다.

하지만 희소한 BOW(bag of words) 벡터는 어떻게 변환해야 할까요? 
여러 개의 어휘 항목(예: 문장 또는 단락의 모든 단어)을 나타내는 희소 벡터에 대한 밀집 벡터를 얻으려면 개별 항목에 대해 임베딩을 검색한 다음 이를 전부 더하면 됩니다.

희소 벡터에 어휘 항목의 수가 포함되어 있으면 각 임베딩에 해당 항목의 수를 곱한 다음 이를 합계에 추가할 수 있습니다.

방금 설명한 검색, 곱셈, 덧셈 절차는 행렬 곱셈과 동일합니다. 
1xN 크기의 희소 표현 S와 NxM 크기의 임베딩 표 E가 주어지면 행렬 곱셈 SxE를 통해 1xM 밀집 벡터를 얻을 수 있습니다.

하지만 애초에 E는 어떻게 얻어야 할까요?

## 임베딩 획득하기(Obtaining Embeddings)

### 표준 차원 축소 기법
- 저차원 공간에서 고차원 공간의 중요한 구조를 캡쳐할 수 있는 여러 가지 수학적 기법이 존재
- <u>주성분 분석</u>([PCA](https://en.wikipedia.org/wiki/Principal_component_analysis)): 데이터의 <b>분산(variance)</b>을 최대한 보존함녀서 서로 직교하는 새 기저(축)을 찾아, 고차원 공간의 표본들을 선형 연관성이 없는 저차원 공간으로 변환하는 기법 
  - [에니메이션](https://imgur.com/Uv2dlsH) - 핑크색 사선축이 원 데이터의 분산을 최대한 보존하는 새 기저로 PCA의 목적은 이 축을 찾는 것

### Word2vec
- 단어를 벡터로 바꾸는 방법론으로 <b>`CBOW(Continuous Bag of Words`</b> 와 <b>`Skip-Gram`</b> 두 가지 방식이 있음
- <b>`CBOW(Continuous Bag of Words`</b>의 경우 주변 단어들을 가지고 중심에 있는 단어를 맞추는 방식
  - <I>나는 ___에 양치하러 간다.</I>
  - 위와 같이 주변 단어를 가지고 중심에 있는 단어를 맞춤으로써 단어 벡터들을 만들어 내는 방법
- <b>`Skip-Gram`</b> 은 중심에 있는 단어로 주변 단어를 예측
  - <I>___ 외나무다리에서 ___</I>
  - `'원수'`와 `'외나무다리'`가 연관있는 단어들은 아니지만 자주 같이 쓰이는 <b>연어(collocation)</b>
- 빈도수, 관련도, 동시 등장 정보(문맥 상의 정보 활용), 코사인 유사도(조건부 확률)

- Skip-Gram 예시

![image](https://user-images.githubusercontent.com/23096309/75130413-925f4880-5711-11ea-9b17-75b9fa4e8030.png)

### 모델의 일부로서의 임베딩 학습
- 임베딩을 대상 작업을 위한 신경망의 일부로서 학습할 수도 있음.
- 다른 특성 및 hidden layer와 결합할 수 있음

![image](https://user-images.githubusercontent.com/23096309/75130809-92f8de80-5713-11ea-8272-976e1d817ff1.png)

- 협업 필터링 데이터에서 영화 임베딩을 학습하는 아키텍쳐

#### Neural Network

![image](https://user-images.githubusercontent.com/23096309/75130979-3ba73e00-5714-11ea-8ed7-1a32a82df496.png)
- 영화 추천을 예로 들면, 아래의 수만개의 node는 영화를 말하며 한가지 검정 node는 3 빨강, 보라, 갈색의 상위 node로 들어가며,

![image](https://user-images.githubusercontent.com/23096309/75131073-9e003e80-5714-11ea-9c88-d1b07c2cde98.png)

- 저 검은 node(영화)의 특성은 3차원의 벡터`(0.9, 0.2, 0.4)`로 embedding 됨

### 임베딩 차원의 개수
- 고차원 임베딩은 입력값 간의 관계를 더 정확히 표현
- <b>Downside</b>: overfitting 될 확률이 높아져 학습 속도가 느려짐
---

## 실습 : 희소 데이터 및 임베딩

학습 목표:

   * 영화 리뷰 문자열 데이터를 희소 특성 벡터로 변환한다.
   * 희소 특성 벡터를 사용하여 감정 분석 선형 모델을 구현한다.
   * 데이터를 두 차원으로 투영하는 임베딩을 사용하여 감정 분석 DNN 모델을 구현한다.
   * 임베딩을 시각화하여 단어 간의 관계에 대해 모델이 학습한 내용을 확인한다.

### 설정

```python
from __future__ import print_function

import collections
import io
import math

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
%tensorflow_version 1.x
import tensorflow as tf
from IPython import display
from sklearn import metrics

tf.logging.set_verbosity(tf.logging.ERROR)
train_url = 'https://download.mlcc.google.com/mledu-datasets/sparse-data-embedding/train.tfrecord'
train_path = tf.keras.utils.get_file(train_url.split('/')[-1], train_url)
test_url = 'https://download.mlcc.google.com/mledu-datasets/sparse-data-embedding/test.tfrecord'
test_path = tf.keras.utils.get_file(test_url.split('/')[-1], test_url)
```

### 감정 분석 모델 만들기

이 데이터로 감정 분석 모델을 학습시켜 리뷰가 전반적으로 긍정적(라벨 1)인지 아니면 부정적(라벨 0)인지를 예측해 보겠습니다.

이렇게 하려면 문자열 값인 단어를 어휘, 즉 데이터에 나올 것으로 예상되는 각 단어의 목록을 사용하여 특성 벡터로 변환합니다. 
이 실습을 진행하기 위해 제한된 단어 집합을 갖는 소규모 어휘를 만들었습니다. 
이러한 단어는 대부분 긍정 또는 부정을 강하게 암시하는 것이 밝혀졌지만 일부분은 단순히 흥미를 위해 추가되었습니다.

어휘의 각 단어는 특성 벡터의 좌표에 매핑됩니다. 
예의 문자열 값인 단어를 이 특성 벡터로 변환하기 위해, 예 문자열에 어휘 단어가 나오지 않으면 각 좌표의 값에 0을 입력하고 어휘 단어가 나오면 1을 입력하도록 인코딩하겠습니다. 
예의 단어 중 어휘에 나오지 않는 단어는 무시됩니다.

### 입력 파이프라인 구축

우선 텐서플로우 모델로 데이터를 가져오는 입력 파이프라인을 구성하겠습니다. 다음 함수를 사용하여 TFRecord 형식인 입력 및 테스트 데이터를 파싱하고 특성과 해당 라벨로 이루어진 dict를 반환할 수 있습니다.

```python
def _parse_function(record):
  """Extracts features and labels.
  
  Args:
    record: File path to a TFRecord file    
  Returns:
    A `tuple` `(labels, features)`:
      features: A dict of tensors representing the features
      labels: A tensor with the corresponding labels.
  """
  features = {
    "terms": tf.VarLenFeature(dtype=tf.string), # terms are strings of varying lengths
    "labels": tf.FixedLenFeature(shape=[1], dtype=tf.float32) # labels are 0 or 1
  }
  
  parsed_features = tf.parse_single_example(record, features)
  
  terms = parsed_features['terms'].values
  labels = parsed_features['labels']

  return  {'terms':terms}, labels
```

함수가 정상적으로 작동하는지 확인하기 위해 학습 데이터에 대한 TFRecordDataset를 생성하고 위 함수를 사용하여 데이터를 특성 및 라벨에 매핑합니다.

```python
# Create the Dataset object.
ds = tf.data.TFRecordDataset(train_path)
# Map features and labels with the parse function.
ds = ds.map(_parse_function)

ds
```

```
<DatasetV1Adapter shapes: ({terms: (?,)}, (1,)), types: ({terms: tf.string}, tf.float32)>

```

학습 데이터 세트에서 첫 예를 확인합니다.
```python
n = ds.make_one_shot_iterator().get_next()
sess = tf.Session()
sess.run(n)
```

```
({'terms': array([b'but', b'it', b'does', b'have', b'some', b'good', b'action',
         b'and', b'a', b'plot', b'that', b'is', b'somewhat', b'interesting',
         b'.', b'nevsky', b'acts', b'like', b'a', b'body', b'builder',
         b'and', b'he', b'isn', b"'", b't', b'all', b'that', b'attractive',
         b',', b'in', b'fact', b',', b'imo', b',', b'he', b'is', b'ugly',
         b'.', b'(', b'his', b'acting', b'skills', b'lack', b'everything',
         b'!', b')', b'sascha', b'is', b'played', b'very', b'well', b'by',
         b'joanna', b'pacula', b',', b'but', b'she', b'needed', b'more',
         b'lines', b'than', b'she', b'was', b'given', b',', b'her',
         b'character', b'needed', b'to', b'be', b'developed', b'.',
         b'there', b'are', b'way', b'too', b'many', b'men', b'in', b'this',
         b'story', b',', b'there', b'is', b'zero', b'romance', b',', b'too',
         b'much', b'action', b',', b'and', b'way', b'too', b'dumb', b'of',
         b'an', b'ending', b'.', b'it', b'is', b'very', b'violent', b'.',
         b'i', b'did', b'however', b'love', b'the', b'scenery', b',',
         b'this', b'movie', b'takes', b'you', b'all', b'over', b'the',
         b'world', b',', b'and', b'that', b'is', b'a', b'bonus', b'.', b'i',
         b'also', b'liked', b'how', b'it', b'had', b'some', b'stuff',
         b'about', b'the', b'mafia', b'in', b'it', b',', b'not', b'too',
         b'much', b'or', b'too', b'little', b',', b'but', b'enough',
         b'that', b'it', b'got', b'my', b'attention', b'.', b'the',
         b'actors', b'needed', b'to', b'be', b'more', b'handsome', b'.',
         b'.', b'.', b'the', b'biggest', b'problem', b'i', b'had', b'was',
         b'that', b'nevsky', b'was', b'just', b'too', b'normal', b',',
         b'not', b'sexy', b'enough', b'.', b'i', b'think', b'for', b'most',
         b'guys', b',', b'sascha', b'will', b'be', b'hot', b'enough', b',',
         b'but', b'for', b'us', b'ladies', b'that', b'are', b'fans', b'of',
         b'action', b',', b'nevsky', b'just', b'doesn', b"'", b't', b'cut',
         b'it', b'.', b'overall', b',', b'this', b'movie', b'was', b'fine',
         b',', b'i', b'didn', b"'", b't', b'love', b'it', b'nor', b'did',
         b'i', b'hate', b'it', b',', b'just', b'found', b'it', b'to', b'be',
         b'another', b'normal', b'action', b'flick', b'.'], dtype=object)},
 array([0.], dtype=float32))
```

이제 텐서플로우 에스티메이터 개체의 train() 메소드에 전달할 수 있는 정식 입력 함수를 만들겠습니다.

```python
# Create an input_fn that parses the tf.Examples from the given files,
# and split them into features and targets.
def _input_fn(input_filenames, num_epochs=None, shuffle=True):
  
  # Same code as above; create a dataset and map features and labels.
  ds = tf.data.TFRecordDataset(input_filenames)
  ds = ds.map(_parse_function)

  if shuffle:
    ds = ds.shuffle(10000)

  # Our feature data is variable-length, so we pad and batch
  # each field of the dataset structure to whatever size is necessary.     
  ds = ds.padded_batch(25, ds.output_shapes)
  
  ds = ds.repeat(num_epochs)

  
  # Return the next batch of data.
  features, labels = ds.make_one_shot_iterator().get_next()
  return features, labels
```

***

### 희소 입력 및 명시적 어휘와 함께 선형 모델 사용

첫 번째 모델로서 50개의 정보 단어를 사용하여 LinearClassifier 모델을 만들겠습니다. 
처음에는 단순하게 시작하는 것이 좋습니다.

다음 코드는 단어에 대한 특성 열을 만듭니다. 
categorical_column_with_vocabulary_list 함수는 문자열과 특성 벡터 간의 매핑을 포함하는 특성 열을 만듭니다.

```python
# 50 informative terms that compose our model vocabulary. 
informative_terms = ("bad", "great", "best", "worst", "fun", "beautiful",
                     "excellent", "poor", "boring", "awful", "terrible",
                     "definitely", "perfect", "liked", "worse", "waste",
                     "entertaining", "loved", "unfortunately", "amazing",
                     "enjoyed", "favorite", "horrible", "brilliant", "highly",
                     "simple", "annoying", "today", "hilarious", "enjoyable",
                     "dull", "fantastic", "poorly", "fails", "disappointing",
                     "disappointment", "not", "him", "her", "good", "time",
                     "?", ".", "!", "movie", "film", "action", "comedy",
                     "drama", "family")

terms_feature_column = tf.feature_column.categorical_column_with_vocabulary_list(key="terms", vocabulary_list=informative_terms)
```

다음으로, LinearClassifier를 생성하고 학습 세트로 학습시킨 후 평가 세트로 평가합니다.

```python
my_optimizer = tf.train.AdagradOptimizer(learning_rate=0.1)
my_optimizer = tf.contrib.estimator.clip_gradients_by_norm(my_optimizer, 5.0)

feature_columns = [ terms_feature_column ]


classifier = tf.estimator.LinearClassifier(
  feature_columns=feature_columns,
  optimizer=my_optimizer,
)

classifier.train(
  input_fn=lambda: _input_fn([train_path]),
  steps=1000)

evaluation_metrics = classifier.evaluate(
  input_fn=lambda: _input_fn([train_path]),
  steps=1000)
print("Training set metrics:")
for m in evaluation_metrics:
  print(m, evaluation_metrics[m])
print("---")

evaluation_metrics = classifier.evaluate(
  input_fn=lambda: _input_fn([test_path]),
  steps=1000)

print("Test set metrics:")
for m in evaluation_metrics:
  print(m, evaluation_metrics[m])
print("---")
```

```
Training set metrics:
accuracy 0.78724
accuracy_baseline 0.5
auc 0.87138754
auc_precision_recall 0.8644617
average_loss 0.4538115
label/mean 0.5
loss 11.345287
precision 0.78902036
prediction/mean 0.47662082
recall 0.78416
global_step 1000
---
Test set metrics:
accuracy 0.7814
accuracy_baseline 0.5
auc 0.8686097
auc_precision_recall 0.86183673
average_loss 0.45640853
label/mean 0.5
loss 11.4102125
precision 0.7841047
prediction/mean 0.4761499
recall 0.77664
global_step 1000
---
```

***

### 심층신경망(DNN) 모델 사용

위 모델은 선형 모델입니다. 비교적 좋은 성능을 발휘하지만, DNN 모델로 성능을 더 높일 수 있을까요?

LinearClassifier를 DNNClassifier로 교체해 보겠습니다.

```python
##################### Here's what we changed ##################################
classifier = tf.estimator.DNNClassifier(                                      #
  feature_columns=[tf.feature_column.indicator_column(terms_feature_column)], #
  hidden_units=[20,20],                                                       #
  optimizer=my_optimizer,                                                     #
)                                                                             #
###############################################################################

try:
  classifier.train(
    input_fn=lambda: _input_fn([train_path]),
    steps=1000)

  evaluation_metrics = classifier.evaluate(
    input_fn=lambda: _input_fn([train_path]),
    steps=1)
  print("Training set metrics:")
  for m in evaluation_metrics:
    print(m, evaluation_metrics[m])
  print("---")

  evaluation_metrics = classifier.evaluate(
    input_fn=lambda: _input_fn([test_path]),
    steps=1)

  print("Test set metrics:")
  for m in evaluation_metrics:
    print(m, evaluation_metrics[m])
  print("---")
except ValueError as err:
  print(err)
```

```
Training set metrics:
accuracy 0.84
accuracy_baseline 0.6
auc 0.82000005
auc_precision_recall 0.70013124
average_loss 0.504135
label/mean 0.4
loss 12.603375
precision 0.8
prediction/mean 0.38947654
recall 0.8
global_step 1000
---
Test set metrics:
accuracy 0.84
accuracy_baseline 0.52
auc 0.8942307
auc_precision_recall 0.8958955
average_loss 0.3964013
label/mean 0.52
loss 9.910032
precision 0.8
prediction/mean 0.55009604
recall 0.9230769
global_step 1000
---
```

***

### DNN 모델에 임베딩 사용

임베딩 열을 사용하여 DNN 모델을 구현합니다. 임베딩 열은 희소 데이터를 입력으로 취하고 저차원 밀집 벡터를 출력으로 반환합니다.

**참고**: 희소 데이터로 모델을 학습시킬 때 embedding_column은 일반적으로 연산 효율이 가장 높은 옵션입니다. 

다음을 수행합니다.

   * 데이터를 2개의 차원으로 투영하는 embedding_column을 사용하여 모델의 특성 열을 정의합니다. embedding_column의 함수 시그니처에 대한 자세한 내용은 TF 문서를 참조하세요.
   * 다음과 같은 사양으로 DNNClassifier를 정의합니다.
      * 각각 20개 유닛을 포함하는 히든 레이어 2개
      * Adagrad 최적화, 학습률 0.1
      * gradient_clip_norm을 5.0으로 지정

참고: 실무에서는 2보다 높은 50 또는 100차원으로 투영하게 됩니다. 그러나 여기에서는 시각화하기 쉽도록 2차원만 사용합니다.

```python
########################## SOLUTION CODE ########################################
terms_embedding_column = tf.feature_column.embedding_column(terms_feature_column, dimension=2)
feature_columns = [ terms_embedding_column ]

my_optimizer = tf.train.AdagradOptimizer(learning_rate=0.1)
my_optimizer = tf.contrib.estimator.clip_gradients_by_norm(my_optimizer, 5.0)

classifier = tf.estimator.DNNClassifier(
  feature_columns=feature_columns,
  hidden_units=[20,20],
  optimizer=my_optimizer
)
#################################################################################

classifier.train(
  input_fn=lambda: _input_fn([train_path]),
  steps=1000)

evaluation_metrics = classifier.evaluate(
  input_fn=lambda: _input_fn([train_path]),
  steps=1000)
print("Training set metrics:")
for m in evaluation_metrics:
  print(m, evaluation_metrics[m])
print("---")

evaluation_metrics = classifier.evaluate(
  input_fn=lambda: _input_fn([test_path]),
  steps=1000)

print("Test set metrics:")
for m in evaluation_metrics:
  print(m, evaluation_metrics[m])
print("---")
```

```
Training set metrics:
accuracy 0.78324
accuracy_baseline 0.5
auc 0.86830276
auc_precision_recall 0.85773283
average_loss 0.4572924
label/mean 0.5
loss 11.43231
precision 0.8013448
prediction/mean 0.46491173
recall 0.7532
global_step 1000
---
Test set metrics:
accuracy 0.77912
accuracy_baseline 0.5
auc 0.8675083
auc_precision_recall 0.85630345
average_loss 0.45865536
label/mean 0.5
loss 11.466384
precision 0.80005157
prediction/mean 0.46413144
recall 0.74424
global_step 1000
---
```

***

### 임베딩이 실제로 적용되는지 확인

위 모델에서 사용한 embedding_column은 제대로 작동하는 것 같지만, 내부적으로는 어떻게 사용되는지 알 수가 없습니다. 
모델에서 내부적으로 임베딩을 실제로 사용하는지 확인하려면 어떻게 해야 할까요?

우선 모델의 텐서를 살펴보겠습니다.

```python
classifier.get_variable_names()
```

```
['dnn/hiddenlayer_0/bias',
 'dnn/hiddenlayer_0/bias/t_0/Adagrad',
 'dnn/hiddenlayer_0/kernel',
 'dnn/hiddenlayer_0/kernel/t_0/Adagrad',
 'dnn/hiddenlayer_1/bias',
 'dnn/hiddenlayer_1/bias/t_0/Adagrad',
 'dnn/hiddenlayer_1/kernel',
 'dnn/hiddenlayer_1/kernel/t_0/Adagrad',
 'dnn/input_from_feature_columns/input_layer/terms_embedding/embedding_weights',
 'dnn/input_from_feature_columns/input_layer/terms_embedding/embedding_weights/t_0/Adagrad',
 'dnn/logits/bias',
 'dnn/logits/bias/t_0/Adagrad',
 'dnn/logits/kernel',
 'dnn/logits/kernel/t_0/Adagrad',
 'global_step']
```

이제 'dnn/input_from_feature_columns/input_layer/terms_embedding/...'이라는 임베딩 레이어가 있음을 확인할 수 있습니다. 
여기에서 흥미로운 점은 이 레이어는 여타 히든 레이어와 마찬가지로 모델의 다른 부분과 함께 동시에 학습된다는 점입니다.

임베딩 레이어가 올바른 형태로 되어 있을까요? 

**참고**: 여기에서 사용하는 임베딩은 50차원 벡터를 2차원으로 투영하는 행렬입니다.

```python
classifier.get_variable_value('dnn/input_from_feature_columns/input_layer/terms_embedding/embedding_weights').shape
```

```
(50, 2)
```

***

### 임베딩 조사

이제 실제 임베딩 공간을 조사하여 각 단어가 결국 어느 위치에 배치되었는지 확인해 보겠습니다.

```python
import numpy as np
import matplotlib.pyplot as plt

embedding_matrix = classifier.get_variable_value('dnn/input_from_feature_columns/input_layer/terms_embedding/embedding_weights')

for term_index in range(len(informative_terms)):
  # Create a one-hot encoding for our term.  It has 0s everywhere, except for
  # a single 1 in the coordinate that corresponds to that term.
  term_vector = np.zeros(len(informative_terms))
  term_vector[term_index] = 1
  # We'll now project that one-hot vector into the embedding space.
  embedding_xy = np.matmul(term_vector, embedding_matrix)
  plt.text(embedding_xy[0],
           embedding_xy[1],
           informative_terms[term_index])

# Do a little setup to make sure the plot displays nicely.
plt.rcParams["figure.figsize"] = (15, 15)
plt.xlim(1.2 * embedding_matrix.min(), 1.2 * embedding_matrix.max())
plt.ylim(1.2 * embedding_matrix.min(), 1.2 * embedding_matrix.max())
plt.show() 
```

![image](https://user-images.githubusercontent.com/34606508/75129847-845bf880-570e-11ea-95f2-25f4797f6291.png)

모델을 다시 학습시킨 후(위 DNN 모델에 임베딩 사용) 다시 실행

![image](https://user-images.githubusercontent.com/34606508/75129992-41e6eb80-570f-11ea-9ae7-dd0ada925328.png)

한 번 더 반복

![image](https://user-images.githubusercontent.com/34606508/75130049-94c0a300-570f-11ea-9769-c2842b43f825.png)

---
#### 참고 자료
- 구글 머신러닝 단기 집중 과정
- [블로그 자로](https://ratsgo.github.io/from%20frequency%20to%20semantics/2017/03/11/embedding/)
