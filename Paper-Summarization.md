# Adversarial Open Domain Adaption for Sketch-to-Photo Synthesis

## Abstract
In this paper, we explore the open-domain sketch-to-photo translation, which aims to synthesize a realistic photo from a freehand sketch with its class label, even if the sketches of that class are missing in the training data.
> 이 논문에서, 우리는 open-domain(training-set 이외의 data에도 적용이 가능한) 스케치-사진 변환에 대해 살펴볼 것입니다. 스케치-사진 변환은 클래스 Label이 붙어있는 손으로 그린 스케치로 부터 실제와 같은 사진을 합성하는데에 중점을 두고 있습니다.

It is challenging due to the lack of training supervision and the large geometry distortion between the freehand sketch and photo domains.
> 스케치-사진 변환(It)은 training supervision의 부족함, 사진과 스케치간의 기하학적 왜곡때문에 어려운 문제입니다. -> supervision : 감독 // 학습지도의 개선을 위하여 제공되는 지도·조언

To synthesize the absent freehand sketches from photos, we propose a framework that jointly learns sketch-to-photo and photo-to-sketch generation.
> 사진으로부터 존재하지 않는 스케치를 생성하기 위해, 우리는 스케치로부터 사진 생성과 사진으로부터 스켗 생성을 동시에 학습하는 프레임워크를 제안합니다.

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
