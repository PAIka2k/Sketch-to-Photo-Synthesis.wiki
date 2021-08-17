# Adversarial Open Domain Adaption for Sketch-to-Photo Synthesis

## 3. Adversarial Open Domain Adaption
First, we discuss the challenge of the open-domain generation problem and the limitation of previous methods in Section 3.1. Then we introduce our proposed solution, including our AODA framework and the proposed training strategy in Section 3.2.
> Section 3.1에서는 open-domain에서 생성할때 발생하는 문제와 이전 방법들의 한계들에 대해서 살펴볼 것입니다. 그다음 Section 3.2에서는 본 논문이 제안하는 솔루션(AODA 프레임워크, 학습전략)에 대해 소개할 것입니다.

### 3.1. Challenge
Unlike previous sketch-to-photo synthesis works that can directly learn the mapping between the input sketch and its corresponding photo, during the training stage, the sketches of open-domain classes are missing.
> 이전의 스케치