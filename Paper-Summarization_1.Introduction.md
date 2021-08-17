# Adversarial Open Domain Adaption for Sketch-to-Photo Synthesis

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

<a href="https://imgur.com/lbHTdya"><img src="https://i.imgur.com/lbHTdyah.png" title="source: imgur.com" /></a>

We propose to jointly learn a sketch-to-photo translation network and a photo-to-sketch translation network for mapping the open-domain photos into the sketches with the GAN priors.
> 본 논문은 open-domain 사진들을 스케치에 맵핑하기 위해 스케치-사진 변환 네트워크와 사진-스케치 변화 네트워크를 함께 학습시키는 것을 제안합니다.

With the bridge of the photo-to-sketch generation, we can generalize the learned correspondence between in-domain freehand sketches and photos to open-domain categories.
> 사진-스케치 생성을 사용함으로써, in-domain 스케치, 사진과 open-domain 카테고리사이의 학습된 일치를 일반화할 수 있습니다.

Still, there is an unignorable domain gap between synthesized sketches and real ones, which prevents the generator from generalizing the learned correspondence to real sketches and synthesizing realistic photos for open-domain classes.
> 여전히 생성된 스케치와 실제 스케치 간에 무시할 수 없는 차이가 존재합니다. 이 차이는 생성기가 실제 스케치와 일치하도록 학습되는 것의 일반화를 방해하고 open-domain 클래스들에 대한 실제 사진 생성에 방해합니다.

To further mitigate its influence on the generator and leverage the output quality of open-domain translation, we introduce a simple yet effective random-mixed sampling strategy that considers a certain proportion of fake sketches as real ones blindly for all categories.
> Domain gap이 생성기에 주는 영향을 줄이고 open-domain 변환 성능을 조절하기 위해, 본 논문은 심플하지만 효과적인 "random-mixed sampling strategy"를 제안합니다. random-mixed sampling strategy는 모든 카테고리의 가짜 스케치들 중 특정 부분을 실제 스케치로 간주하는 방식입니다.

With the proposed framework and training strategy, our model is able to synthesize a photo-realistic output even for sketches of unseen classes.
> 제안된 프레임워크와 학습 전략과 함께, 본 논문의 모델은 보이지 않은 클래스들의 스케치에 대해서도 현실적인 사진 아웃풋을 생성할 수 있습니다.

* We propose the adversarial open-domain adaption (AODA) framework as the first attempt to solve the open-domain multi-class sketch-to-photo synthesis problem by learning to generate the missing freehand sketches.
> 본 논문은 손실된 스케치를 생성하는 것을 학습함으로써 open-domain multi-class 스케치-사진 생성 문제를 해결하기 위한 첫번째 시도로 AODA 프레임워크를 제안합니다.

* We introduce an open-domain training strategy by considering certain fake sketches as real ones to reduce the generator’s bias of synthesized sketches and leverage the generalization of adversarial domain adaption, thus achieve more faithful generation for open-domain classes.
> 본 논문은 open-domain 특정 가짜 스케치들을 실제 스케치로 간주해 생성기의 생성된 스케치에 대한 편향을 줄이고 적대적 도메인 적용의 일반화를 조절하는 학습 전략을 소개합니다. 이를 통해 open-domain에 대한 더욱 믿을만한 생성이 가능합니다.

* Our network provides, as a byproduct, a high-quality freehand sketch extractor for arbitrary photos. Extensive experiments and user studies on diverse datasets demonstrate that our model can faithfully synthesize realistic photos for different categories of open-domain freehand sketches.
> 본 논문은 부산물로 높은 성능의 추상적사진으로 부터 스케치를 추출하는 추출기를 제공합니다. 광범위한 실험과 유저들의 다양한 데이터셋에 대한 연구들은 본 논문의 모델이 open-domain 스케치의 다른 카테고리에 대한 사진들을 잘 생성하는 것을 증명합니다.