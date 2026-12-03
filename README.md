# 오픈소스SW기초 실습 보고서
## 13-B. Conda를 활용한 오픈소스 프로젝트 실행

- 학과: [컴퓨터공학과]
- 학번: [2026115078]
- 이름: [엄예원]
- 제출일: [2026.12.03]

---

## 1. 문제 분석

이번 과제는 GitHub에 있는 오픈소스 프로젝트를 내 컴퓨터로 가져와서, Conda 가상환경을 만들고 직접 이미지를 분류해 보는 것이다.

사용한 프로젝트는 [PyTorch Image Models(timm)](https://github.com/huggingface/pytorch-image-models)로, 여러 이미지 모델과 학습·추론용 코드가 들어 있는 라이브러리다. 모델은 `mobilenetv3_large_100`을 썼다. 가벼운 모델이라 CPU로도 돌릴 수 있다. 사전학습 가중치는 ImageNet의 1,000개 클래스를 기준으로 하므로 분류할 이미지도 이 범위에서 골라야 한다.

## 2. 실습 목표

- GitHub 프로젝트의 README를 읽고 어떤 프로젝트인지 파악하기
- Conda로 새 가상환경 만들기
- 실행에 필요한 패키지 설치하기
- 새 이미지 5개를 분류하고 결과 살펴보기

## 3. 실습 내용

### 3.1 가상환경 생성 및 활성화

먼저 Python 3.12 버전의 `test` 가상환경을 만들고 활성화했다.

```bash
conda create -n test python=3.12
conda activate test
```

![가상환경 생성](screenshots/01_env_create.png)

![가상환경 활성화](screenshots/01_env_activate.png)

앞의 `(base)`가 `(test)`로 바뀐 것을 보고 활성화된 것을 확인했다.

### 3.2 오픈소스 프로젝트 복제

`test` 폴더를 새로 만들고 그 안에 저장소를 clone한 다음 프로젝트 폴더로 이동했다.

```bash
cd C:\Users\mamke\Documents\GitHub-eyw
mkdir test
cd test
git clone https://github.com/huggingface/pytorch-image-models.git
cd pytorch-image-models
```

![프로젝트 복제](screenshots/02_clone.png)

`done` 메시지가 뜨면서 파일이 모두 받아졌다.

### 3.3 패키지 설치

`requirements.txt`에 적힌 패키지를 한 번에 설치했다.

```bash
pip install -r requirements.txt
```

![requirements 설치](screenshots/03_requirements.png)

추론에 필요한 `pandas`는 따로 설치했다.

```bash
pip install pandas
```

![pandas 설치](screenshots/04_pandas.png)

### 3.4 분류할 이미지 준비

프로젝트 폴더 안에 `images` 폴더를 만들고 분류해 볼 이미지 5개를 넣었다.

![이미지 폴더](screenshots/05_images.png)

### 3.5 이미지 분류 실행

아래 명령어로 이미지 5개를 분류했다.

```bash
python inference.py --data-dir ./images --model mobilenetv3_large_100 --pretrained --device cpu --topk 5 --workers 0 --batch-size 1
```

**img1.png**

![img1 분류 결과](screenshots/07_result_img1.png)

**img2.png**

![img2 분류 결과](screenshots/07_result_img2.png)

**img3.png**

![img3 분류 결과](screenshots/07_result_img3.png)

**img4.png**

![img4 분류 결과](screenshots/07_result_img4.png)

**img5.png**

![img5 분류 결과](screenshots/07_result_img5.png)

### 3.6 분류 결과

| 번호 | 입력 이미지 | 실제 객체 | Top-1 예측 | Top-1 확률 | 정답 여부 |
|---|---|---|---|---|---|
| 1 | <img src="images/img1.png" width="100"> | scorpion | scorpion | 98.37% | O |
| 2 | <img src="images/img2.png" width="100"> | bullfrog | bullfrog | 59.26% | O |
| 3 | <img src="images/img3.png" width="100"> | diamondback | diamondback rattlesnake | 63.79% | O |
| 4 | <img src="images/img4.png" width="100"> | jacamar  | jacamar | 85.47% | O |
| 5 | <img src="images/img5.png" width="100"> | fiddler crab | fiddler crab | 96.67% | O |

전체 5개 이미지 중 5개가 Top-1 예측에서 정답이었다.

## 4. 결과 고찰

### 4.1 사용한 명령어 분석

| 명령어 및 옵션 | 의미와 기능 |
|---|---|
| `conda create -n 이름 python=3.12` | 지정한 이름과 Python 버전으로 가상환경을 생성한다. |
| `conda activate 이름` | 해당 가상환경을 활성화한다. |
| `git clone 주소` | 원격 저장소를 로컬 환경으로 복제한다. |
| `pip install -r requirements.txt` | 파일에 명시된 패키지를 설치한다. |
| `--data-dir` | 분류할 이미지가 있는 폴더를 지정한다. |
| `--model` | 사용할 모델을 지정한다. |
| `--pretrained` | 사전학습된 가중치를 불러온다. |
| `--device cpu` | CPU에서 추론을 수행한다. |
| `--topk 5` | 확률이 높은 상위 5개 클래스를 출력한다. |
| `--workers 0` | 별도의 작업 프로세스 없이 메인 프로세스에서 데이터를 불러온다. |
| `--batch-size 1` | 이미지를 한 번에 1장씩 처리한다. |

### 4.2 분류 결과 분석

확률이 가장 높게 나온 것은 `img1.png`(scorpion, 98.37%)였고, `img5.png`(fiddler crab, 96.67%)도 비슷하게 높았다. 두 이미지는 2순위 확률이 0.1%도 안 됐다.

반대로 가장 낮은 것은 `img2.png`(bullfrog, 59.26%)였는데, 2순위인 tailed frog가 24.44%나 나왔다. `img3.png`도 diamondback rattlesnake(63.79%) 다음으로 sidewinder(14.08%)가 나왔다. 개구리끼리, 방울뱀끼리는 생김새가 비슷해서 모델도 헷갈린 것 같다. `img4.png`는 jacamar가 85.47%로 나왔다.

### 4.3 어려웠던 점과 해결 방법

처음에는 `requirements.txt`만 설치하면 준비가 끝나는 줄 알았는데, `pandas`는 따로 설치해야 했다. 목록에 있는 것만 믿지 말고 실행에 필요한 패키지가 더 있는지 확인해야겠다고 생각했다. 명령어에 옵션이 많은 것도 처음엔 복잡해 보였지만, 하나씩 뜻을 찾아보니 어떤 일을 하는지 이해할 수 있었다.

### 4.4 느낀 점

남이 만든 프로젝트를 가져와서 내가 고른 이미지로 직접 돌려 보니 생각보다 재미있었다. 가상환경을 따로 만들어 두면 다른 작업에 영향을 주지 않고 마음 편히 패키지를 설치할 수 있다는 점도 와닿았다. 결과를 볼 때 1순위만 보지 않고 다른 후보의 확률까지 비교해 보니, 모델이 어떤 대상을 헷갈려 하는지 보이는 것이 신기했다. 다음에는 비슷하게 생긴 대상이나 배경이 복잡한 사진도 넣어 보고 싶다.
