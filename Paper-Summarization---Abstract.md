# Adversarial Open Domain Adaption for Sketch-to-Photo Synthesis

## Abstract
In this paper, we explore the open-domain sketch-to-photo translation, which aims to synthesize a realistic photo from a freehand sketch with its class label, even if the sketches of that class are missing in the training data.
> 이 논문에서, 우리는 open-domain(training-set 이외의 data에도 적용이 가능한) 스케치-사진 변환에 대해 살펴볼 것입니다. 스케치-사진 변환은 클래스 Label이 붙어있는 손으로 그린 스케치로 부터 실제와 같은 사진을 합성하는데에 중점을 두고 있습니다.

It is challenging due to the lack of training supervision and the large geometry distortion between the freehand sketch and photo domains.
> 스케치-사진 변환(It)은 training supervision의 부족함, 사진과 스케치간의 기하학적 왜곡때문에 어려운 문제입니다. -> supervision : 감독 // 학습지도의 개선을 위하여 제공되는 지도·조언

To synthesize the absent freehand sketches from photos, we propose a framework that jointly learns sketch-to-photo and photo-to-sketch generation.
> 사진으로부터 존재하지 않는 스케치를 생성하기 위해, 우리는 스케치로부터 사진 생성과 사진으로부터 스케치 생성을 동시에 학습하는 프레임워크를 제안합니다.

However, the generator trained from fake sketches might lead to unsatisfying results when dealing with sketches of missing classes, due to the domain gap between synthesized sketches and real ones.
> 그러나, 가짜 스케치로부터 학습된 생성기는 존재하지 않는 class의 스케치를 다룰 때 만족스럽지 못한 결과를 낳을 수 있습니다. 왜냐하면 생성된 스케치와 실제 스케치 간의 domain gap이 존재하기 때문이죠.

To alleviate this issue, we further propose a simple yet effective open-domain sampling and optimization strategy to “fool” the generator into treating fake sketches as real ones.
> 위의 문제(실제 스케치와 생성된 스케치 간 domain gap)를 완화하기 위해, 단순하지만 효과적인 open-domain sampling과 가짜 스케치를 실제 스케치처럼 간주하도록 생성기를 "멍청하게" 최적화 시키는 전략을 제안합니다.

Our method takes advantage of the learned sketch-to-photo and photo-to-sketch mapping of in-domain data and generalizes them to the open-domain classes.
> 해당 모델은 in-domain 데이터들로 학습된 스케치-도면 / 도면-스케치 맵핑을 open-domain classes로 일반화하는데에 사용합니다.

We validate our method on the Scribble and SketchyCOCO datasets.
> 해당 모델을 "Scribble" 데이터셋과 "SketchyCOCO" 데이터셋으로 검증했습니다.

Compared with the recent competing methods, our approach shows impressive results in synthesizing realistic color, texture, and maintaining the geometric composition for various categories of open-domain sketches.
> 최근 비교할만한 모델들과 비교했을 때, 해당 모델은 실제 색과 질감을 생성하고 다양한 카테고리의 open-domain 스케치들의 기하학적 구성을 유지하는데에 있어 좋은 결과를 얻었습니다.

## 1. Introduction
Freehand sketch is an intuitive way for users to interact on visual media and express their intentions.
> 손으로 직접 그리는 방식은 user들이 시각적 매체와 반응하고 그들의 의도를 표현하기 위해 직관적인 방법입니다.

The popularization of touch screens provides more and more scenarios for sketch-based application, e.g. sketch-based photo-editing, sketch-based image retrieval for 2D images and 3D shapes, and 3D modeling from sketches.
> 터치스크린의 대중화는 스케치에 기반을 둔 기술들에 더욱 많은 시나리오를 제공해주었습니다.

Sketch-to-photo translation aims to automatically translate a sketch in the source domain S to the target photo-realistic domain P.
> 스케치-사진 변환은 도메인 S에 속해있는 스케치를 실제 사진 도메인 P로 자동으로 변환하는데에 초점을 두고 있습니다.

Many existing works adopt generative adversarial networks (GAN) to learn the sketch-to-image process from paired data.
> 지금까지 많은 작업들은 짝을 이루고 있는 데이터로 부터 스케치-이미지 과정의 학습을 위해 GAN을 사용했습니다.

However, the sketch-to-photo translation task suffers from the open-domain adaptation problem, where the majority of data is unlabeled and unpaired, and the freehand sketch covers only a small portion of the photo categories due to the fact that they require a large number of human annotations.
> 그러나, 스케치-사진 변환은 open-domain(대다수의 데이터가 레이블되어있지 않고, 짝이 지어지지 않은)에의 적용 문제가 존재합니다. 그리고 손으로 그린 스케치는 많은 양의 데이터를 사람이 직접 스케치해야하므로 적은 분야의 사진 카테고리만을 다룰 수 있습니다.

Therefore, some works use edges extracted from the target photos as substitution. Still, edges and freehand sketches are very different: freehand sketches are human abstractions of an object, usually with more deformations.
> 손으로 직접 스케치를 그리면 몇가지 문제가 존재하므로, 몇몇 연구들은 이를 대체하기 위해 사진으로부터 경계선을 추출하는 방법을 사용했습니다. 그러나, 경계선과 스케치는 매우 다릅니다: 손으로 직접 스케치를 그리는 경우는 객체에 대한 사람의 추상화과정이므로, 보통 deformation이 더 심합니다. -> deformation : 회화나 조각에서, 대상이나 소재가 되는 자연물의 형태를 표현자의 주관에 따라서 바꾸어 표현하는 기법.

Due to this domain gap, models trained on the edge inputs easily fail to generalize to freehand sketches.
> 경계선과 스케치 도메인간의 차이때문에, 경계선으로 학습된 모델을 스케치에 일반화하는 과정은 실패하기 쉽습니다.

A good sketch-based image generator should not only fill the correct textures within the lines, but also correct the object structure conditioned on the input composition.
> 좋은 스케치 기반의 이미지 생성기는 선안에 올바른 질감들을 채워넣는 것 뿐만아니라 input 구성에 알맞는 객체의 구조를 생성해야합니다.

Well-labeled freehand sketches and photos can help the translation model better understand the geometry correspondence.
> 잘 레이블링된 스케치와 사진은 변환 모델이 기하학적 일치를 더 잘 이해할 수 있도록 합니다.

In recent years, [79, 44, 25, 34, 31, 46] aim to learn from unpaired sketches and photos collected separately. Even so, the existing sketch datasets cannot cover all types of photos in the open domain [53]: the largest sketch dataset Quick, Draw! [21] has 345 categories, while the full ImageNet [13] has as many as 21,841 class labels. Therefore, most categories even lack corresponding freehand sketches to train a sketch-to-image translation model.
> 최근 몇년간, 몇몇 논문들은 따로따로 수집된 짝지어 지지 않은 스케치와 사진으로 부터 학습을 하는데에 집중했습니다. 그렇게 하긴 했지만, 현재 존재하는 스케치 데이터셋은 open domain에서 모든 종류의 사진들을 커버할 수 없습니다: 전체 이미지넷에 21,841개의 class가 있는 반면에, 가장 큰 스케치 데이터셋인 "Quick, Draw!"는 345개의 카테고리밖에 가지고 있지 않습니다. 그러므로, 대부분의 카테고리들의 사진은 스케치-이미지 변환 모델을 학습시키기 위해 상응하는 스케치가 매우 부족합니다.

To resolve this challenging task, we propose an Adversarial Open Domain Adaption (AODA) framework that for the first time learns to synthesize the absent freehand sketches and makes the unsupervised open-domain adaption possible, as illustrated in Figure 1.
> 스케치가 부족한 문제를 해결하기 위해, 본 논문은 AODA 프레임워크를 제안합니다. Figure 1에 설명된 것 처럼, AODA는 처음으로 부족한 스케치를 생성하기 위해 학습하고, 그 다음 비지도 open-domain에의 적용을 가능하게 합니다.

We propose to jointly learn a sketch-to-photo translation network and a photo-to-sketch translation network for mapping the open-domain photos into the sketches with the GAN priors.
> 본 논문은 open-domain 사진들을 스케치에 맵핑하기 위해 스케치-사진 변환 네트워크와 사진-스케치 변화 네트워크를 함께 학습시키는 것을 제안합니다.

With the bridge of the photo-to-sketch generation, we can generalize the learned correspondence between in-domain freehand sketches and photos to open-domain categories.
>