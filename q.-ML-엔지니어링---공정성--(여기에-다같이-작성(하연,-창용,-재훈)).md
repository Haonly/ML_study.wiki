# 편향 유형


# 편향 식별하기


# 편향 평가하기
* 모델을 평가할 때 전체 test 또는 validation set를 기준으로 계산된 지표(precision, recall, F-1 score)가 모델의 공정성에 관해 항항 정확한 모습을 보여주는 것은 아님

### 예시
* 환자의 의료 기록 `1000개`(남성환자 `500명`, 여성환자 `500명`)로 구성된 validation set.
* <u>종양의 유무</u>를 예측하는 모델

| |종양(예측)|비종양(예측|
|---|---|---|
|종양(실제)|16|4|
|비종양(실제)|6|974|

<img width="333" alt="image" src="https://user-images.githubusercontent.com/23096309/75142350-3bb83580-5736-11ea-9f6e-953eadd6a3d9.png">

* `정밀도(precision)`가 <b>`80%`</b>이고 `재현율(recall)`이 <b>`72.7%`</b>이므로 유먕한 결과로 해석

<b>각 환자 세트에 대한 결과를 따로 계산하면 어떻게 될까?</b>

* <u>여성환자</u>와 <u>남성환자</u>로 나눈 모델의 평가

<img width="684" alt="image" src="https://user-images.githubusercontent.com/23096309/75142649-e3cdfe80-5736-11ea-88fa-d39d82e9063a.png">

<img width="303" alt="image" src="https://user-images.githubusercontent.com/23096309/75142755-111aac80-5737-11ea-82a8-8b2d5576af94.png">

<img width="293" alt="image" src="https://user-images.githubusercontent.com/23096309/75142803-2d1e4e00-5737-11ea-92af-a95e175621db.png">

* 여성 환자와 남성 환자의 측정항목을 따로 계산하면 각 그룹 모델의 성과가 크게 다르게 됨

---

<b>편향</b>을 파악함으로써 모델의 위험도를 이해할 수 있는 것.

