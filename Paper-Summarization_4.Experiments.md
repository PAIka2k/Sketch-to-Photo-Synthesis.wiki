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
> 

In our open-domain setting, we remove the sketches of two classes during training: sheep and giraffe.
>

We use EdgeGAN [18] weights released by the author. All the other networks are trained for 100 epochs.
>