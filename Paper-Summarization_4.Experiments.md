# Adversarial Open Domain Adaption for Sketch-to-Photo Synthesis

## 4. Experiments
We firstly introduce the three used datasets, evaluation metrics, implementation details and the objective functions in Section 4.1. Then we present both qualitative and quantitative comparisons with three other methods in Section 4.2.1. In addition, we validate the robustness of our method to modified inputs in Section 4.2.2. Besides, we show the results of photo-to-sketch synthesis in Section 4.3. Finally, we demonstrate the effectiveness of the proposed training strategy with empirical results and discuss the influence of missing classes in Section 4.4.
> Section 4.1 : 사용한 데이터셋, 평가 지표, 실제 적용 디테일 및 목적 함수들 <br> 
Section 4.2.1 : 다른 방법들과의 질적 및 양적인 비교<br>
Section 4.2.2 : 변형된 인풋값을 통해 모델 robustness 평가<br>
Section 4.3 : 사진-스케치 생성 결과 <br>
Section 4.4 : 제안된 학습 방법의 효과를 실제 실험 결과로부터 증명 및 missing 클래스들의 영향

### 4.1. Experimental Setup
#### 4.1.1 Datasets
We train our model on three datasets: Scribble [19] (10 classes), and SketchyCOCO [18] (14 classes of objects). During the training stage, the sketches of certain classes are completely removed to meet the open-domain settings.
> 모델은 Scribble(10개의 클래스) 데이터셋과 SketchyCOCO(14개의 클래스) 데이터셋으로 학습되었습니다. 학습 단계에서, open-domain 세팅을 맞추기 위해 특정 클래스들의 스케치들은 완전히 제거되었습니다.

**Scribble** This dataset contains ten classes of objects, including white-background photos and simple outline sketches.
> Scribble 데이터셋은 흰색 배경 사진과 단순한 윤곽선 스케치를 포함한 10개 클래스가 있습니다.

Six out of ten object classes have similar round outlines, which imposes more stringent requirements on the network: whether it can generate the correct structure and texture conditioned on the input class label.
> 10개중 6개의 클래스들은 비슷하게 둥근 윤곽선을 가지고 있습니다. 이로 인해 네트워크는 더 높은 성능을 요합니다: 네트워크가 인풋 클래스레이블에 알맞는 질감과 구조를 생성할 수 있는지에 대한 성능

In our open-domain setting, we only have the sketches of four classes for training: pineapple (151 images), cookie (147 images), orange (146 images), and watermelon (146 images).
> open-domain 설정에서, 학습에는 4개 클래스만 사용했습니다: 파인애플(151장), 쿠키(147장), 오렌지(146장), 수박(146장)

We set the input image size to 256x256 and train all the compared networks for 200 epochs. We apply the Adam [32] optimizer with batch size= 1, and the learning rate is set to 2e-4 for the first 100 epochs, and it decreases linearly to zero in the second 100 epochs.
> 인풋 이미지 크기는 256x256으로 설정하고 epoch를 200으로 설정했습니다. Adam optimizer를 사용하고, batch size는 1, learning rate는 첫 100 에포크까지는 2e-4로, 그 다음 100 에포크에서는 선형적으로 0에 가까워지도록 설정했습니다.

**SketchyCOCO** This dataset includes 14 object classes, where the sketches are collected from the Sketchy dataset [60], TU-Berlin dataset [16], and Quick! Draw dataset [21].
> SketchyCOCO 데이터셋은 14개의 클래스를 포함하고 있습니다. 스케치들은 Sketch dataset과 TU-Berlin dataset, Quick! Draw 데이터셋에서 수집되었습니다.

The 14,081 photos for each object class are segmented from the natural images of COCO Stuff [4] under unconstrained conditions, thereby making it more difficult for existing methods to map the freehand sketches to the photo domain.
> 14,081 장의 사진들은 COCO Stuff 데이터셋으로부터 별다른 조건 없이 추출되었습니다. 이 때문에 기존의 방법들로 손으로 그린 스케리를 사진 도메인으로 map하는 것이 더욱 어렵습니다.

In our open-domain setting, we remove the sketches of two classes during training: sheep and giraffe.
> 본 논문의 open-domain 세팅에서, 학습 중 양과 기린 두개의 클래스에 대한 스케치는 제거했습니다.

We use EdgeGAN [18] weights released by the author. All the other networks are trained for 100 epochs.
> EdgeGAN 가중치를 사용했으며, 100 epoch로 학습을 진행했습니다.

#### 4.1.2 Evaluation Metrics
We quantitatively evaluate the generation results with three different metrics:
> 생성된 결과를 3개의 다른 평가지표로 평가했습니다.

1) Frechet Inception Distance (FID) [23] that measures the feature similarity between generated and real image sets. A Low FID score means the generated images are less different from the real ones and thus have high fidelity;
> 1) 프레쳇 인셉션 거리(FID) 생성된 이미지 셋과 실제 이미지 셋간의 특징 유사도를 측정한다. FID 스코어가 낮으면 생성된 이미지와 실제 이미지 간의 차이가 적다는 것을 의미한다;

2) Classification Accuracy (Acc) [2] of generated images with a pre-trained classifier in the same manner as [19, 18]. Higher accuracy indicates better image realism;
> 2) 기 학습된 분류기로 생성된 이미지들의 분류 정확도. 정확도가 높으면 이미지가 더욱 현실적이다;

3) User Preference Study (Human): we show the participants a given sketch and the class label, and ask them to pick one photo with the best quality and realism from generated results.
> 3) 사람들의 선호도 연구: 참여자들에게 스케치와 클래스 레이블을 보여주고, 참여자들에게 생성된 결과들로부터 가장 높은 질과 현실적인 사진을 선택하도록 함.

We randomly sample 31 groups of images. For each evaluation, we shuffle the options and show them to 25 users. We collect 775 answers in total.
> 31그룹의 이미지들을 무작위로 섞었고 이를 25명의 유저에게 보여주어 총 775개의 설문 결과를 얻었습니다.

#### 4.1.3 Implementation Details
The loss for training the generator is composed of four parts: the adversarial loss of photo-to-sketch generation LGA, the adversarial loss of sketch-to-photo translation LGB, the pixel-wise consistency of photo reconstruction Lpix, and the classification loss for synthesized photo L7:
> 생성기를 학습하기 위한 손실함수는 4개의 파트로 이루어져 있습니다: 사진-스케치 생성 손실함수 LGA, 스케치-사진 변환 손실함수 LGB, 사진 재생성에서 픽셀단위의 consistency Lpix, 생성된 사진의 분류 손실함수 L7:

<a href="https://imgur.com/i3QxyOj"><img src="https://i.imgur.com/i3QxyOj.png" title="source: imgur.com" /></a>

Note that only the classification loss of the generated photo GB(s; 7s) is used to optimize the generators.
> 생성된 사진 GB(s; 7s)의 classification loss는 생성기를 최적화하기위해서만 사용됩니다.

Then we update the discriminators DA and DB with the following loss functions, respectively:
> 그 다음 우리는 판별기 DA와 DB를 다음 손실함수로 업데이트합니다.

<a href="https://imgur.com/skVpT8A"><img src="https://i.imgur.com/skVpT8A.png" title="source: imgur.com" /></a>

Then we calculate the classification loss of both real and synthesized photos and optimize the classifier:
> 그 실제 사진과 생성된 사진의 classification loss를 계산하여 분류기를 최적화합니다.

<a href="https://imgur.com/9atVaRa"><img src="https://i.imgur.com/9atVaRa.png" title="source: imgur.com" /></a>

Real images and their labels enable the classifier to learn the decision boundary for each class, and the synthesized images can force the classifier to treat the fake images as the real ones and provide discriminant outputs regardless of their domain gap. 
> t

For this reason, the classifier needs to be trained jointly with the other parts of our framework.
>