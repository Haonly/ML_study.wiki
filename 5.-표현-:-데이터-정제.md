# 좋은 특성의 조건
## 거의 사용되지 않는 불연속 특성 값 배제
  * 좋은 특성 값은 데이터 세트에서 5회 이상 나타나야 합니다.  
  * 동일한 이산 값을 갖는 예가 많으면 모델에서 다양한 설정으로 특성을 확인하여  
  라벨을 예측하는 좋은 지표인지를 판단할 수 있습니다.  
  `house_type: victorian`
  * 특성 값이 한 번만 나타나거나 매우 드물게 나타난다면 모델에서 해당 특성을  
  기반으로 예측할 수 없습니다.  
  각 값이 한 번만 사용되어 모델에서 어떠한 학습도 불가능하기 때문입니다.  
  `unique_house_id: 8SK982ZZ1242Z`  
## 가급적 분명하고 명확한 의미 부여
  * 프로젝트의 모든 구성원에게 각 특성은 명확하고 분명한 의미를 가져야 합니다.  
  `house_age: 27`
  * 반대로, 다음 특성 값은 특성을 만든 엔지니어 이외에 다른 사람은 알아보기 어렵습니다.  
  `house_age: 851472000`  
  * 엔지니어링 측면의 실수와 관계없이 데이터의 노이즈로 인해 값이 불명확해지는 경우도 있습니다.  
  예를 들어 다음의 user_age는 적절한 값을 확인하지 않은 소스에서 비롯된 것입니다.  
  `user_age: 277`  
## '특수'값을 실제 데이터와 혼용하지 말 것  
  * 좋은 부동 소수점 특성은 범위 외 값을 포함하지 않습니다. 예를 들어 어떤 특성이 0~1 범위의 부동 소수점 값을 갖는다고 가정해 보겠습니다. 따라서 다음과 같은 값은 문제가 없습니다.   
`  quality_rating: 0.82`  
  `quality_rating: 0.37`  
  그러나 사용자가 quality_rating을 입력하지 않은 경우 데이터 세트에서 다음과 같은 특수 값으로 데이터가 없음을 표현했을 수 있습니다.  
  `quality_rating: -1`  
  특수 값이 나타나지 않게 하려면 특성을 다음과 같은 두 특성으로 변환해야 합니다.  
    * 특성 하나는 특수 값 없이 오로지 품질 등급만 갖습니다.  
    * 특성 하나는**quality_rating**이 입력되었는지 여부를 나타내는 부울 값을 갖습니다. 이 부울 특성에 **is_quality_rating_defined**와 같은 이름을 지정합니다.
## 업스트림 불안정성 고려  
  특성의 정의는 시간이 지나도 변하지 않아야 합니다. 예를 들어 도시의 이름은 일반적으로 바뀌지 않으므로 다음 값은 유용합니다. 단, 'br/sao_paulo'와 같은 문자열을 원-핫 벡터로 변환할 필요는 있습니다.  
  ``city_id: "br/sao_paulo"``  
  그러나 다른 모델에서 추론한 값을 수집할 때는 또 다른 문제점이 있습니다. '219'라는 값이 현재 상파울루를 나타내고 있더라도, 다른 모델을 이후에 실행할 때는 이 표현이 변경될 수도 있습니다.  
  `inferred_city_cluster: "219"`  

## 특성 값 조정  
  조정이란 부동 소수점 특성 값을 100~900 등의 자연 범위에서 0~1 또는 -1~+1 등의 표준 범위로 변환하는 작업입니다.  
  특성 세트가 단일 특성이 아닌 여러 특성으로 구성되었다면 특성 조정으로 다음과 같은 이점을 누릴 수 있습니다.  
  * 경사하강법이 더 빠르게 수렴됩니다.  
  * 'NaN 트랩'이 방지됩니다. NaN 트랩이란 모델의 숫자 중 하나가 NaN(예: 학습 중에 값이 부동 소수점 정밀도 한도를 초과하는 경우)이 된 후 수학 연산 과정에서 모델의 다른 모든 숫자가 결국 NaN이 되는 상황입니다.  
  * 모델이 각 특성의 적절한 가중치를 익히는 데 도움이 됩니다. 특성 조정을 수행하지 않으면 모델에서 범위가 더 넓은 특성을 과도하게 중시합니다.  
  * 모든 부동 소수점 특성에 동일한 척도를 부여할 필요는 없습니다. 특성 A는 -1~+1로, 특성 B는 -3~+3으로 조정해도 심각한 부작용은 없습니다. 그러나 특성 B를 5000~100000으로 조정하면 모델이 부정적으로 반응할 것입니다.  
## 극단적 이상점 처리  
  ![image](https://user-images.githubusercontent.com/12610035/74873119-e8df2680-53a1-11ea-86d3-cfb35dcdc40c.png)  
  * 로그 조정  
  ![image](https://user-images.githubusercontent.com/12610035/74873227-2774e100-53a2-11ea-85f7-362ad3c5572f.png)  
  * 특성 값 잘라내기  
  ![image](https://user-images.githubusercontent.com/12610035/74873292-47a4a000-53a2-11ea-84aa-e7d5b6bc7fd7.png)  
  4.0보다 큰 값을 모두 4.0으로 인식하겠다는 의미입니다. 
   조정된 특성 세트는 원래 데이터보다 훨씬 유용해진 상태입니다.
## 비닝
  **캘리포니아 위도에 따른 상대적인 주택 분포**  
  ![image](https://user-images.githubusercontent.com/12610035/74873745-1aa4bd00-53a3-11ea-8c6d-bf6af1d81c39.png)  
  데이터 세트에서 latitude는 부동 소수점 값입니다. 그러나 이 모델에서 latitude를 부동 소수점 특성으로 표현할 수는 없는데, 이는 위도와 주택 값 사이에 선형적 관계가 없기 때문입니다.
  예를 들어 위도 35도에 위치한 주택이 위도 34도에 위치한 주택보다 35/34만큼 싸거나 비싸지는 않습니다.  
  위도를 유용한 예측 지표로 사용하기 위해 다음 그림과 같이 위도를 여러 '빈(bin)'으로 나누어 보겠습니다.  
  ![image](https://user-images.githubusercontent.com/12610035/74873788-30b27d80-53a3-11ea-8544-82f67fa8d08b.png)    
  이제 부동 소수점 특성 하나가 아니라 11개의 개별 부울 특성(LatitudeBin1, LatitudeBin2, ..., LatitudeBin11)이 생겼습니다. 이렇게 하면 위도 37.4도를 다음과 같이 표현할 수 있습니다.  
  `[0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0]`  
#
## 효율적인 특성 세트 개발  
특성을 2~3개만 사용하면서 성능을 어디까지 올릴 수 있을까요?  
상관행렬은 각 특성을 타겟과 비교한 결과 및 각 특성을 서로 비교한 결과에 따라 쌍의 상관성을 보여줍니다.  
여기에서는 상관성을 피어슨 상관계수로 정의합니다. 이 실습을 위해 자세한 수학적 원리를 이해할 필요는 없습니다.  
상관성 값의 의미는 다음과 같습니다.  

  * -1.0: 완벽한 음의 상관성  
  * 0.0: 상관성 없음  
  * 1.0: 완벽한 양의 상관성  
```python correlation_dataframe = training_examples.copy()  
correlation_dataframe["target"] = training_targets["median_house_value"]  
correlation_dataframe.corr()
```
### 피어슨 상관계수  
![image](https://user-images.githubusercontent.com/12610035/74887778-403fbf80-53bf-11ea-991c-61cc4a1bc771.png)    
타겟과 상관성이 높은 특성을 찾아야 합니다.  
또한 각 특성이 서로 독립적인 정보를 추가하도록 서로간의 상관성이 높지 않은 특성을 찾는 것이 좋습니다.  
#
### minimum features = median income, latitude  
![image](https://user-images.githubusercontent.com/12610035/74887877-97459480-53bf-11ea-9a7d-ff947c9fd0e1.png)    

### 위도 활용 고도화  
latitude와 median_house_value로 그래프를 그리면 선형 관계가 없다는 점이 드러납니다.  
![image](https://user-images.githubusercontent.com/12610035/74887518-74ff4700-53be-11ea-9d28-01666534f963.png)   

**위도를 더 잘 활용할 수 있는 합성 특성 만들기**     
공간을 10개의 버킷으로 나누어 latitude_32_to_33, latitude_33_to_34 등의 특성을 만들고 latitude가 해당 버킷의 범위에 포함되면 1.0 값을, 그렇지 않으면 0.0 값을 표시할 수 있습니다.    
상관행렬을 개발에 참고하면서 적절한 특성이 발견되면 모델에 추가하고 검증 성능을 최대 어느 정도까지 높일 수 있는지 확인해보겠습니다.     
### bucket with medium income  
![image](https://user-images.githubusercontent.com/12610035/74887560-8ea08e80-53be-11ea-8d07-c9d8e03718cb.png)  

### 1. only bucket  
![image](https://user-images.githubusercontent.com/12610035/74887600-abd55d00-53be-11ea-8dd5-3960f241741e.png)  

### 2. bucket with room_per_person (target과의 상관계수 0.2)  
![image](https://user-images.githubusercontent.com/12610035/74887586-a1b35e80-53be-11ea-95e6-53d89af795a5.png)  

### 3. bucket with medium income (target과의 상관계수 0.7)  
![image](https://user-images.githubusercontent.com/12610035/74887616-bd1e6980-53be-11ea-8942-d079c192263a.png)  

