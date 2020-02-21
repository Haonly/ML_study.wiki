# 구조
비선형성을 갖는 데이터 세트의 경우 `Logistic regression` 과 `sigmoid` 함수를 통해 모델링 하였음.

![image](https://user-images.githubusercontent.com/23096309/75024485-d1f11f00-54dc-11ea-90fa-4c74161fe722.png)

위와 같이 더 복잡한 비선형 데이터 세트의 경우 선형 모델만으로는 해결할 수 없음

---
## 히든 레이어
* 선형 히든 레이어~~~~~
* ~~~하기 때문에 비선형도 만들어야 함
* 그게 바로 시그모이드
* 근데 시그모이드에는 문제가 있음 vanish gradient
* 그래서 렐루를 사용