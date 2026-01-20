# 故事梳理 ver.1 (为什么需要显示、可度量、可闭环的 3D mental modeling)
## 我们正在解决的问题是什么？

**如何让模型学会对真实世界进行稳健的 3D mental modeling**

- 不只是“看懂一张图”，而是能在“脑中”维持一个**可更新的3D状态**，支持**ego-centric motion / perspective shfit / 可控探索**


## 为什么这个问题很重要？



## 之前的方法有哪些？有什么问题？
- [CoVT](https://arxiv.org/pdf/2511.19418):
    - 相同点：
        1. Motivation相同：现有的VLMs及其思维链(CoT)主要是受限于语言空间的，当连续、高维的视觉信息(如深度、边界、几何结构)强制压缩成离散的文本 token 时，大量细粒度的感知线索不仅会丢失，还难以用语言精确描述，导致模型在处理涉及到视觉细节任务过程中出现幻觉或者推理错误。
        2. 大致方法相同：都采用**interleaved-reasoning**的方式，即图文交织
    - 核心差异：
        1. 他们采用的是**隐式表达**的方式，即通过一个 visual encoder 将视觉信息压缩**固定数量的20个tokens中来表达空间**
        2. 我们采用UMM的**显式表达**的方式，即中间会通过diffusion完整生成图片，然后图片再经过VLM这一边进入后续推理
        3. 动机：为什么采用显示而非隐式？
            - 我们认为，在隐式压缩的过程中丢失了很多信息；
            - 如何通过实验证明？
- [Omni-View](https://arxiv.org/pdf/2511.07222)
    - motivation: 生成促进理解

        更具体而言，通过训练模型3D生成能力(几何模块约束)，增强其生成的能力


- [Thinking with camera](https://arxiv.org/abs/2510.08673)

- [Think with 3D](https://arxiv.org/pdf/2510.18632)


- [ThinkMorph](https://arxiv.org/pdf/2510.27492)


## 我们方法的核心是什么？有什么是只有我们可以做到的？
- interleaved-reasoning:
    > <text_token> -> <action_token> -> <image_token> -> ...
    
    期望模型在 interleaved reasoning 的过程中，学会

- 关于 action_token 的讨论：

    比如对于一个“向左1m”的 action
    - **不能是纯语言**：
        1. 模糊性：“向左”是一个扇形区域，而不是一个向量，语言是高度压缩的语义符号，丢失了物理世界的精度
        2. 非度量空间：无法很好的区分“1m”和“1.04m”、“30度”和“32度”的区别
    - **直接使用相机位姿**？ to be discussed
        - 方案：一个 camera head 用来输出相机位姿
    - **直接用一个特殊的 action token 来表征 action space**？
        - 方案：离散化bin tokens，如把360度切分到360个bin中，作为<ROT_1> <ROT_2> 等 token ；

## 我们获得什么新的认知？



# 可以预料到的问题
在 UMM 的推理过程中
1. 猜测极有可能存在误差积累问题，即在其生成思维链的过程中需要生成很多图片，但是后面的图片会越来越背离一开始的原始物体
- 需要先观察模型生成图片的情况，找到其问题在哪，是细节不对/不一致/...？
- 表明模型没有真正学会物体的内在表达
- 如何解决？？
2. 跟 function call 有什么区别？跟 VLM + world model 或者 simulator 有什么区别？
    > 感觉本质上还是把生成模块当成一个“工具”，并且学会了何时调用工具
3. 跟 agent 有什么区别？
4. 由于 NVS 的固有缺陷：输入信息不足时（单张 image 输入无法覆盖的区域），如果要回答问题没办法想象出来；比如给一张盒子的图片，问盒子后面是什么，这显然是没法回答的；**如何让模型学会“拒绝”？即模型能自己感知到问题需要的信息是不足的，并不会乱编**


# Introduction



# Related Works
- World Modeling
- Unified Multimodal
    - Omni view
- Chain of Visual Thoughts
    - [CoVT](https://arxiv.org/pdf/2511.19418)



# Method
- Data Curation Pipeline
- Training & Inference


# Experiments
- Datasets
- Baselines & Metrics
    - raw qa(no reasoning)
    - CoT, text only
    - Visual Only(Veo3)
    - Ours
- Ablation Study




