# Adversarial Open Domain Adaption for Sketch-to-Photo Synthesis

## 3. Adversarial Open Domain Adaption
First, we discuss the challenge of the open-domain generation problem and the limitation of previous methods in Section 3.1. Then we introduce our proposed solution, including our AODA framework and the proposed training strategy in Section 3.2.
> Section 3.1에서는 open-domain에서 생성할때 발생하는 문제와 이전 방법들의 한계들에 대해서 살펴볼 것입니다. 그다음 Section 3.2에서는 본 논문이 제안하는 솔루션(AODA 프레임워크, 학습전략)에 대해 소개할 것입니다.

### 3.1. Challenge
Unlike previous sketch-to-photo synthesis works that can directly learn the mapping between the input sketch and its corresponding photo, during the training stage, the sketches of open-domain classes are missing.
> 인풋 스케치와 이와 상응하는 사진간에 맵핑을 직접적으로 학습하는 이전의 스케치-사진 생성 작업과는 달리, open-domain의 경우 학습과정에서 open-domain 클래스들의 스케치는 존재하지 않습니다.

To enable the network to learn to synthesize photos from sketches of both in-domain classes and open-domain classes, there are two ways to solve this problem: (1) training with extracted edge maps and (2) enriching the open-domain classes with synthesized sketches from a pre-trained photo-to-sketch extractor.
> 네트워크가 in-domain 클래스의 스케치들과 open-domain 클래스의 스케치 모두들로부터 사진을 생성하도록 학습시키는것을 가능하게 하기 위해, 2가지 방법이 존재합니다:<br>
(1) 추출된 edge map으로 훈련 (2) 기 학습된 사진-스케치 추출기로 스케치를 생성해 open-domain 클래스들의 양을 늘림

**Edge Maps** Figure 2 shows the results of a model trained on edges extracted by XDoG [70]. While the model can generate vivid highlights and shadows and fine details from the edge inputs, the images generated from the actual freehand sketches are not that photo-realistic, but more like a colored drawing.
> Figure 2는 "XDoG"에 의해 추출된 경계선들로 훈련된 모델의 결과를 보여줍니다. 모델이 선명하게 빛나는 부분과 그림자를 생성하며, 경계선 인풋으로부터 좋은 디테일을 생성할 수 있지만, 실제 스케치로부터 생성된 이미지들은 실제 사진보다는 색칠된 스케치처럼 보입니다.

This is because edges and freehand sketches are very different: freehand sketches are human abstractions of an object, usually with more deformations. The connections between the target photos and the input sketch are looser than with edges.
> 위 문제의 이유는 경계선과 손으로 그린 스케치는 매우 다르기 때문입니다.: 손으로 그린 스케치는 사람이 객체를 추상화시킨 것이기 때문에, 더 많은 deformation이 일어납니다.<br>
타겟 사진과 인풋 스케치간의 연관성은 경계선과의 연관성보다 덜해보입니다.

Due to this domain gap, sketch-to-photo generators trained on the edge inputs usually cannot learn shape rectification, thus fail to generalize to freehand sketches.
> 이러한 도메인간의 차이 때문에, 경계선 인풋으로 학습된 도면-사진 생성기는 보통 형태의 수정까지는 학습하지 못하므로 손으로 그린 스케치로의 일반화는 불가능합니다.

<a href="https://imgur.com/cNRkhQW"><img src="https://i.imgur.com/cNRkhQWl.png" title="source: imgur.com" /></a>

**Synthesized sketches** Another intuitive solution for open-domain generation is to enrich the training set of unseen classes `M` with sketches synthesized by a pre-trained photo-to-sketch generator [46].
> Open-domain 생성의 또다른 직관적 해결책은 기 학습된 사진-스케치 생성기로부터 생성된 in-domain에 없는 클래스 `M`에 대한 스케치를 활용해 학습 데이터셋의 양을 늘리는 방법입니다.

Figure 3 shows the result from a model trained with pre-extracted sketches on Scribble[19] and QMUL-Sketch dataset [75, 64, 46], where the photo-to-sketch extractor is trained with the in-domain classes of the training set.
> Figure 3은 "Scribble" 데이터셋과 "QMUL-Sketch" 데이터셋(두 데이터셋 모두 사진-스케치 추출기는 in-domain 클래스로 학습됨)으로 부터 기 추출된 스케치를 활용해 훈련한 모델의 결과를 보여줍니다.

<a href="https://imgur.com/dWtdzDX"><img src="https://i.imgur.com/dWtdzDXl.png" title="source: imgur.com" /></a>

From the left two columns in Figure 3, we can see that the model is able to generate photo-realistic outputs from synthesized sketches.
> Figure 3의 왼쪽 두개의 컬럼을 보면, 모델이 생성된 스케치들로부터 실제 사진과같은 아웃풋을 생성할 수 있는것을 확인할 수 있습니다.

However, it fails on real freehand sketches, as shown in the right two columns: even it can generate the correct color and texture conditioned by the input label, it cannot understand the basic structure of real sketches (e.g. distinguish the object from the background).
> 그러나 오른쪽 두개의 컬럼을 보면, 해당 모델은 실제 손으로 그린 스케치에 대해서는 좋은 결과를 보여주지 못하는 것을 확인할 수 있습니다: 특정 인풋 레이블에 대해서는 알맞은 색과 질감을 생성할 수 있지만, 실제 스케치의 기본 구조는 이해하지 못하고 있습니다(e.g. 배경과 객체간 구별).

The reason is, even visually similar, the real and fake sketches are still distinguishable for the model.
> 그 이유는, 시각적으로는 비슷해 보이지만, 모델의 입장에서 실제 스케치와 가짜 스케치는 여전히 구별할 수 있기 때문입니다. 

This strategy cannot guarantee that the model can generalize from the synthesized data to the real freehand sketches, especially for the multi-class generation.
> 이 전략은 모델이 생성된 데이터로부터 실제 손으로 그린 스케치를 일반화한다는 것을 보장할 수 없습니다. 특히 Multi-class의 경우에.

Thus, simply using the synthesized sketch to replace the missing freehand sketches cannot ensure photo-realistic generation.
> 그러므로, 단순히 생성된 스케치를 존재하지 않은 스케치로 대체하는 것은 실제 사진과 같은 데이터의 생성을 보증할 수 없습니다.

### 3.2. Our Method
#### 3.2.1 Framework
<a href="https://imgur.com/2aVFmmO"><img src="https://i.imgur.com/2aVFmmOh.png" title="source: imgur.com" /></a>

As shown in Figure 4, our framework mainly consists of the following parts: two generators: a photo-to-sketch generator `GA`, and a multi-class sketch-to-photo generator `GB` that takes sketch `s` and class label `7s` as input; 
> Figure 4를 보면, 본 논문의 프레임워크는 다음과 같이 구성되어 있습니다.: <br>
두개의 생성기: 사진-스케치 생성기 `GA`, 스케치 `s`와 클래스 레이블 `7s`를 인풋으로 하는 멀티클래스 스케치-사진 생성기 `GB`

two discriminators `DA` and `DB` that encourage the generators to synthesize outputs indistinguishable from the sketch domain `S` and photo domain `P`, respectively; 
>:생성기로 하여금 스케치 도메인 `S`와 사진 도메인 `P`를 구분할 수 없도록 하는 아웃풋을 생성하도록하는 두개의 감별기 `DA`와 `DB` (도메인 간 gap을 줄이도록)

and a classifier `R` that predicts class labels for both real photos `p` and fake photos `GB(s,7s)` to ensure that the output is truly conditioned on the input label `7s`.
>; 아웃풋이 실제로 인풋 레이블 `7s` 조건 하에 나오는지를 보하기 위한 실제 사진 `p`와 가짜 사진 `GB(s,7s)`의 클래스 레이블을 예측하는 분류기 `R`

Our AODA framework is trained with the unpaired sketch and photo data.
> AODA 프레임워크는 짝이 지어지지 않은 스케치와 사진 데이터로 학습되었습니다.

During the training process, GA extracts the sketch GA(p) from the given photo p. Then, the synthesized sketch GA(p) and the real sketch s are sent to GB along with their labels 7p and 7s, and turned into the reconstructed photo GB(GA(p); 7p) and the synthesized photo GB(s; 7s), respectively.
> 학습 과정에서, GA는 주어진 사진 p로부터 스케치 GA(p)를 추출합니다. 그 다음, 생성된 스케치 GA(p)와 실제 스케치 s는 각각의 레이블 7p와 7s와 함께 GB로 보내집니다. 각각의 스케치는 재구축된 사진 GB(GA(p); 7p)->from GA(p) 과 생성된 사진 GB(s; 7s)-> from s 으로 변환됩니다.

Note that we only send the sketch with its true label to ensure that GB learns the correct shape rectification from sketch to image domain for each class.
> 본 논문에서는 GB가 스케치로부터 각각의 클래스 도메인에 맞는 올바른 방향으로 모양을 수정하도록 보증하기 위해서, 스케치의 정답 레이블을 함께 전달합니다.

The reconstructed photo is supposed to look similar to the original photo, which is imposed by a pixel-wise consistency loss.
> 재구축된 사진은 픽셀 단위의 consistency loss의 영향으로 실제 사진과 비슷하게 보일것입니다.

We do not add such a consistency constraint onto the sketch domain since we wish the synthesized sketches to be diverse.
본 논문에서는 생성된 스케치들의 다양성을 위해 스케치 도메인에 consistency 제약을 두지 않았습니다. 

The generated photo is finally sent to the discriminator DB to ensure it is photo-realistic, and the classifier R to ensure it has the same perceptual features as the target class.
> 생성된 사진은 사진이 실제 사진과 비슷한지를 보증하기 위해 최종적으로 감별기 DB로 보내집니다. 그리고 생성된 사진이 타겟 클래스와 일치하는지를 보증하기 위해 classifier R로 보내집니다.

In summary, the generator loss includes four parts: the adversarial loss of photo-to-sketch generation LGA, the adversarial loss of sketch-to-photo translation LGB, the pixel-wise consistency of photo reconstruction Lpix, and the classification loss for the synthesized photo L7:
> 요약하면, 생성기의 loss는 4가지 파트를 포함하고 있습니다: 사진-스케치 생성 loss LGA, 스케치-사진 변환 loss LGB,픽셀단위의 consistency loss LGA, 생성된 사진들에 대한 classification loss L7.

<a href="https://imgur.com/SqHDEMY"><img src="https://i.imgur.com/SqHDEMYh.png" title="source: imgur.com" /></a>

However, if we directly train the multi-class generator with the loss defined in Equation 4, the training objectives for open-domain classes `M` become the following form due to the missing sketches s:
> 그러나, 만약 multi-class 생성기를 Equation 4에 정의된 손실함수로 학습을 진행한다면, open-domain class들인 `M` 의 스케치 s가 존재하지 않기 때문에 목적함수는 다음과 같이 변합니다.

<a href="https://imgur.com/CmcggcE"><img src="https://i.imgur.com/CmcggcEl.png" title="source: imgur.com" /></a>

As a result, the sketch-to-photo generator GB is solely supervised by the pixel-wise consistency. Since the commonly used L1 and L2 loss lead to the median and mean of pixels, respectively, this bias will make GB generate blurry photos for the open-domain classes.
> 결과적으로, 스케치-사진 생성기 GB는 오로지 픽셀 단위의 consistency에 의해 지도됩니다. 보통 사용되는 L1 loss와 L2 loss는 픽셀의 평균과 중앙값으로 이끌지만, 이러한 편향은 GB로 하여금 open-domain 클래스들에 대해 흐릿한 사진을 생성하도록합니다.

To solve this problem, we propose the random-mixed sampling strategy to minimize the domain gap between real and fake sketch inputs for the generator and improve its output quality with the open-domain classes
> open-domain 클래스들에 대해 취약한 문제를 해결하기 위해서, 본 논문은 생성기가 실제 스케치와 가짜 스케치 사이의 domain gap을 최소화 하고 open-domain class들에 대한 아웃풋 결과 향상을 위한 random-mixed sampling 전략을 제안합니다.

#### 3.2.2 Random-mixed strategy
This strategy aims to “fool” the generator into treating fake sketches as real ones.
> Random-mixed strategy는 생성기가 가짜 스케치를 실제 스케치로 간주하게끔 생성기를 멍청하게 만드는 것이 핵심입니다.

Algorithm 1 describes the detailed steps for the random-mixed sampling and modified optimization: "Pool" denotes the buffer that stores the minibatch of sketch-label pairs.
> 알고리즘 1은 random-mixed sampling과 수정된 최적화방안에 대한 자세한 단계를 보여줍니다. "Pool"은 미니배치 단위의 스케치-라벨 짝을 저장하고 있는 버퍼를 의미합니다.

Querying the pool returns either the current minibatch or a previously stored one (and inserts the current minibatch in the pool) with a certain likelihood. U denotes uniform sampling in the given range, and t denotes the threshold that is set according to the ratio of open-domain classes and in-domain classes to match the photo data distribution.
> Pool을 요청하면 특정 확률로 현재 미니배치 또는 이전에 저장되어 있다가 현재 미니배치로 추가될 미니배치를 반환합니다. "U"는 주어진 범위에서 균일하게 샘플링되는 것을 의미하고 "t"는 사진 데이터의 범위를 맞추기 휘해 설정되는 threshold를 의미합니다. Threshold는 open-domain 클래스들과 in-domiain 클래스들의 비율에따라 설정됩니다.

One key operation of this strategy is to construct pseudo sketches for GB by randomly mix the synthesized sketches with real ones in a batch-wise manner.
> Random-mixed strategy의 중요한 점은 batch 단위 개념에서 실제 스케치와 생성된 스케치를 무작위로 섞어 GB를 위한 pseudo 스케치를 만드는 것 입니다.

In this step, the pseudo sketches are treated as the real ones by the generator. Thus, the open-domain classes’ L^M_GAN becomes:
> 이 과정에서, pseudo 스케치들은 생성기에 의해 실제 스케치로 간주됩니다. 이에따라, open-domain 클래스들의 손실함수는 다음과 같습니다.

<a href="https://imgur.com/CtBzW7d"><img src="https://i.imgur.com/CtBzW7dh.png" title="source: imgur.com" /></a>

Another key of the strategy is on optimization: the sampling strategy is only for GB. The classifier and discriminators are still updated with real/fake data to guarantee their discriminative powers.
> Random-mixed strategy의 도다른 중요한 점은 최적화입니다.: sampling 전략은 GB만을 위한 전략입니다. 분류기와 판별기는 각각의 판별 능력을 보증하기 위해 여전히 실제/가짜 데이터로 업데이트됩니다.

The random mixing operation is blind to in-domain and open-domain classes. As a result, the training sketches include both real and pseudo sketches from all categories.
> 무작위하게 섞는 과정은 in-domain과 open-domain 클래스들을 구분하지 않습니다. 그 결과로, 학습되는 스케치는 모든 카테고리들의 실제 스케치와 pseudo 스케치를 모두 포함하고 있습니다.

By including pseudo sketches from both the in-domain and open-domain classes, it would further enforce the sketch-to-image generator to ignore the domain gap in the inputs and synthesize realistic photos from both real and fake sketches.
> in-domain과 open-domain 클래스 둘 다의 pseudo 스케치를 포함함으로써, 스케치-이미지 생성기에서 input 간의 domain gap은 적어지고 실제 사진을 실제 스케치와 가짜 스케치 모두로부터 생성할 수 있습니다.

Note that since GA’s parameters are consistently updated during training, the pseudo sketches also change for each batch.
> GA의 파라미터들은 학습 과정 중에 지속적으로 업데이트 되므로, pseudo 스케치또한 배치마다 변합니다.

Moreover, the pseudo sketch-label pairs are acquired from a history of generated sketches and their labels rather than the latest produced ones by GA. We maintain a buffer that stores the 50 previously added minibatch of sketch-label pairs.
> 게다가, pseudo 스케치-레이블 짝은 GA에 의해 가장 최근에 생산된 스케치가 아닌 생성된 스케치와 그들의 레이블의 기록으로부터 얻어집니다. 본 논문에서는 버퍼가 이전에 추가된 50개의 미니배치를 저장하도록 유지합니다.

Mixing real sketches with fake ones can be regarded as an online data augmentation technique for training GB.
> 실제 스케치와 가짜 스케치랑 섞는 것은 GB를 훈련시키기 위핸 online 데이터 증강 방식으로 간주될 수 있습니다.

Compared with augmentation using edges, GA can learn the distortions from real freehand sketches by approaching the real data distribution, and enable GB to learn shape rectification on the fly.
> 경계선을 활용하는 방법과 비교했을때, GA는 실제 스케치와의 왜곡을 더 잘 학습할 수 있고 GB는 모양의 수정을 더 잘 학습할 수 있다.

Benefiting from the joint training mechanism, as the training progresses, the sketches generated by GA change epoch by epoch.
> joint 훈련 방법으로, GA에 의해 생성되는 스케치들은 훈련 과정에서 에포크 마다 변합니다.

The loose consistency constraint on sketch generation further increases the diverseness of the sketch data in the open-domain.
> 스케치 생성에서 consistency 제약을 적게 두었기 때문에 open-domain의 스케치데이터들의 다양성은 늘어납니다.

Compared with using pre-extracted sketches, the open-domain buffer maintains a broad spectrum of sketches: from the very coarse ones generated in early epochs to the more human-like sketches in later epochs as GA converges.
> 미리 추출된 스케치를 사용하는 것과 비교했을때, open-domain 버퍼는 넓은 범위의 스케치들을 유지합니다: 초기 에포크에서 생성된 매우 거친 스케치부터 GA가 변화함에 따라 이후 에포크에서 생성된 더욱 현실적인 스케치까지.