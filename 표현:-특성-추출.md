# 표현
* 머신러닝 프로젝트에서는 표현에 중점을 두어 특성을 추가하고 개선하여 모델을 다듬어 나가야 함.
---
### Extracting features from the raw data (원시 데이터로부터 특성을 뽑아내는 것)
* <b>Extracting feature(특성 추출)</b>: 원시 데이터를 특성 벡터로 변환하는 과정

#### Raw data(feature vector 형태로 구성되어 있지 않음)
```
data:{
  house_info :{
    num_rooms: 6
    num_bedroomns: 3
    street_name: "Shorebird Way"
    num_Basement_rooms: -1
    ...
  }
}
```
#### Feature vector(특성 벡터)
```
[
6.0,
1.0,
0.0,
0.0,
0.0,
9.321,
-2.20
...
]
```
#### Extracting Feature(피쳐 추출)
* 위의 과정과 같이 raw data로부터 feature를 생성하는 과정을 <b>피쳐 추출</b> 라고 함

---
### Mapping
#### 정수 값을 부동 소수점 값에 매핑
* `num_rooms: 6` -> `num_rooms_feature = [6.0]`
* 위와 같이 raw data로부터 feature를 추출해 실수 값으로 매핑할 수 있음
#### 범주 값 매핑
* 가능한 값의 이산 집합을 가지게 됨. 
* `street_name`이라는 특성이 `{'Charleston Road', 'North Shoreline Boulevard', 'Shorebird Way', 'Rengstorff Avenue'}` 를 포함할 때 모델은 학습된 가중치로 문자열을 곱할 수 없으므로 <b>특성 추출</b>을 통해 문자열을 숫자값으로 변환함
* 즉, 특정 <b>어휘</b>(거리 이름)를 특성 값에서 정수로의 매핑을 정의함

|street_name|mapping|
|---|---|
|`'Charleston Road'`|`0`|
|`North Shoreline Boulevard`|`1`|
|`Shorebird Way`|`2`|
|`Rengstorff Avenue`|`3`|
|`기타(OOV(out-of-vocabulary))`|`4`|

<b>문제</b>
* 거리 이름을 바탕으로 가격을 선형 보장할 가능성이 없음
* 모델은 거리별로 적용되는 각 가중치를 유연하게 학습할수 있어야 하며, 이러한 가중치는 다른 특성을 사용하여 추정한 가격에 더해짐
* `street_name`이 여러 값을 가지는 사례는 고려하지 않았음

<b>해결</b>
* 범주형 특성에 바이너리 벡터를 생성
* 예시에 적용되는 값의 경우 관련 벡터 요소를 `1`로 설정
* 다른 요소는 모두 `0`으로 설정
---
#### 원-핫 인코딩(One-hot encoding)
* `street_name 피쳐 = [0, 0, 0, ..., 0, 1, 0, ..., 0]` 과 같이 <I>Shorebird Way</I>라는 특정 거리의 one-hot encoding을 나타냄
* <I>Shorebird Way</I>의 바이너리 벡터에 있는 요소의 값은 `1`이고 다른 모든 거리의 요소 값은 `0`
* 우편번호와 같이 가중치를 바로 곱하고 싶지 않은 숫자 데이터까지 적용할 수 있음
* <b>예시</b>

|index|color|price|
|---|---|---|
|0|red|10.1|
|1|green|15.3|
|2|blue|13.4|

위와 같은 data set에서 필요한 부분(color)를 숫자로 변경

|index|color|price|
|---|---|---|
|0|1|10.1|
|1|0|15.3|
|2|2|13.4|

one-hot encoding으로 표현하기 위해서는 <I>빨강인지 아닌지</I>, <I>초록인지 아닌지</I>, <I>파랑인지 아닌지</I>로 구분
|index|is_green|is_red|is_blue|price|
|---|---|---|---|---|
|0|0|1|0|10.1|
|1|1|0|0|1|15.3|
|2|0|0|1|13.4|

#### 희소 표현(sparse metrix)
* `street_name`의 값으로 포함하고 싶은 거리 이름이 매우 많을 때 1개 또는 2개의 요소만 `1`로 정의된 바이너리 벡터를 명시적으로 만드는 것은 비효율적인 표현
* 이러한 상황에서 일반적으로 `0`이 아닌 값만 저장되는 <b>희소 표현</b>을 사용하게 됨

<img width="714" alt="image" src="https://user-images.githubusercontent.com/23096309/74842551-f4b0f580-536d-11ea-8587-dc40fe2d0c53.png">
