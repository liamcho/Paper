# Paper Study


VggNet

-----------------------------------------------------------------------------------------------------------------------------


ResNet

-----------------------------------------------------------------------------------------------------------------------------

R-CNN

-----------------------------------------------------------------------------------------------------------------------------

Fast R-CNN
-----------------------------------------------------------------------------------------------------------------------------

Faster R-CNN
-----------------------------------------------------------------------------------------------------------------------------

GAN
----------------------------------------------------------------------------------------------------------------------------

Diffusion(DDPM) : 이미지나 오디오 같은 복잡한 데이터를 생성하는 Generative Model, 원본 데이터에 점진적으로 노이즈를 추가하여 완전한 무작위 노이즈로 만든 후, 신경망을 통해 이 과정을 반대로 거슬러 올라가며 원래의 고품질 데이터를 복원하도록 학습


        -----------------------------------------------#참고사항-----------------------------------------------
        
Markov chain : 현재 State가 주어질 때, 미래의 State는 과거 상태와 독립적이며, 오직 현재 State에만 의존

 <img width="934" height="262" alt="image" src="https://github.com/user-attachments/assets/2559865d-5e20-4d1a-a6f4-c946b5724d7f" />
KL-divergence : 두 확률분포의 차이를 계산, 어떤 이상적인 분포에 대해 그 분포를 근사하는 다른 분포를 사용해 샘플링을 한다면 발생할 수 있는 정보 엔트로피 차이를 계산


#Variation Auto Encoder (VAE) 공부를 해야하겠다.

<img width="957" height="503" alt="image" src="https://github.com/user-attachments/assets/63a6afa4-9d13-4c55-9058-5f72ea4b1f73" />
Reparameterization trick -> z^(i,l) = \mu_i + \sigma_i^2 product \epsilion # \epsilion ~ N(0,I)


            ------------------------------------------- #Process -------------------------------------------------
            
#Forward Process : 0~255의 pixel value의 평균에 노이즈 성분을 더해서 새로운 평균을 구한다. 이를 반복하여 \mu를 0으로 만든다. 실제로는 1000스텝을 사용한다.(Diffusion Rate가 0.003정도이다),(image의 모든 픽셀에 적용된다, 또한 \mu 와 \epsilion은 정규분포를 따른다.)
<img width="752" height="86" alt="image" src="https://github.com/user-attachments/assets/1919c5e0-4176-448c-8bff-412949c50f6f" />

-> Diffusion Rate(\beta)와 시간(t)만 알면 어느 시점에서도 노이즈가 추가한 이미지를 구할 수 있다.
어떤 위치에 있던 시초의 위치에서 Product 연산을 통해 구할 수 있다. 

<img width="867" height="413" alt="image" src="https://github.com/user-attachments/assets/f8b8add7-651f-4f21-b7fa-2a6560e922f1" />

실제로는 alpha_t를 많이 사용한다. => 1 - diffusion Rate = 원본 데이터를 얼마나 가져갈건지 수치 

<img width="948" height="515" alt="image" src="https://github.com/user-attachments/assets/23dc937f-6125-4c96-a2d8-6d4e26dce401" />
여기 이미지에선 최종적으로 T=1000에 도달하면 Diffusion Rate = 0.02가 된다., 또한 alpha_bars는 alpha의 누적곱이다.


<img width="960" height="521" alt="image" src="https://github.com/user-attachments/assets/8178a421-9823-4180-96fa-8b4ab5748ba5" />
1 . 일단 0-255사이의 그림이 들어오면 각 픽셀의 값을 -1~1사이의 숫자로 정규화한다. (0이 중심인 Gaussian distribute)
2. 그 이후 reparameterization을 통해 x_t값을 정한다.
3. 최종적으로 1000번째까지가면 알파값이 작아지게 된다. 그러면 그 식에 의해 Noisy Image가 되버린다., 평균이 0이되고 입실론만 남기에
<img width="959" height="403" alt="image" src="https://github.com/user-attachments/assets/8ed0c93a-3ffc-4be9-a1d1-fe2e66669345" />


#Reverse process : forward는 수학적으로 계산이 되지만, Reverse는 수학적 계산이 불가하므로(\theta를 모름) 머신러닝을 사
<img width="910" height="505" alt="image" src="https://github.com/user-attachments/assets/1d83dd87-1bab-4778-a1c1-df1044f30c84" />

<img width="966" height="513" alt="image" src="https://github.com/user-attachments/assets/d31887fa-5bb7-4651-9525-259e4e2dcd42" />
나머지 값들 알파티 베타티 등등은 알 수 있지만 X_t-1의 식에서 입실론세타는 알 수 없다.   그것을 어떻게 구하는가?
뒤에 곱해주는 시그마티제트는 저걸 붙히면 성능이 좋다해서 붙힌 것. 이거또한 구할 수 있다. 동작 자체는 forward와 같다.
노이즈를 추가할땐 곱해주고 노이즈를 구할땐 나누어주고, 단순하고 당연한 process

입실론세타 어떻게 구하는가? => U-Net!! -> 이미지에 추가가 되어있는 노이즈 성분들이 나오게 된다.(트레이닝, 샘플링에 모두 들어간다)
-> 노이즈가 추가 이미지를 넣어서 학습을 시킨다-> 밑으로 갈수록 노이즈 정보를 담은 것들이 아래에 있고(인코딩된) -> 디코딩되어 올라간다.
<img width="857" height="359" alt="image" src="https://github.com/user-attachments/assets/ed8a6441-2bd2-4476-9d08-dd2202dc222b" />
<img width="854" height="460" alt="image" src="https://github.com/user-attachments/assets/4d81d3f3-66c2-468e-a743-49ad96adba0b" />


Loss Funtion : 우리는 \theta값이 중요하고 세타값에서 손실이 가장 작아지는게 Goal
<img width="947" height="489" alt="image" src="https://github.com/user-attachments/assets/14558f1a-b0bb-4e0c-b563-b9ef0706f058" />
첫번째 식에서 L_T, L_0은 너무 작아서 사라지게 되고, L_t-1만 남게 된다.
두번째 식에 그냥 입실론은 실제로 추가된 에러, 입실론세타는 U-net에서 학습된 값이다. 

Stable Diffusion : 디퓨전은 리소스를 많이 쓰므로, 스테이블 디퓨전을 만들었다. 작은 차원의 정보로 바꾸고 디퓨전 모델로 바꾸는 것
<img width="838" height="354" alt="image" src="https://github.com/user-attachments/assets/8cd55c26-4125-4d1f-8fa1-b49ab7f25ac4" />


<img width="946" height="505" alt="image" src="https://github.com/user-attachments/assets/e0ba48a9-c610-457c-b642-d69959eb9241" />




출처 : https://www.youtube.com/watch?v=pdB6Epkr0aM
----------------------------------------------------------------------------------------------------------------------------

