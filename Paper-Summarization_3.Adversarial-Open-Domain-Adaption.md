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
> 그러나, 
 