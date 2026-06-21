#set page(
  paper: "a4",
  margin: 1cm,
  numbering: "1",
)

#set text(
  font: "Source Han Serif SC",
  size: 12pt,
  lang: "zh",
)

#set par(
//   first-line-indent: (amount: 2em, all: true),
  justify: true,
  leading: 1em,
)

#set heading(numbering: (..nums) => {
  let ns = nums.pos()

  if ns.len() == 1 {
    numbering("一、", ns.first())
  } else {
    numbering("1.1", ..ns)
  }
})

#show heading.where(level: 1): it => {
  set text(size: 14pt, weight: "bold")
  v(1em)
  it
  v(0.5em)
}

#show math.equation: set text(font: ("New Computer Modern Math", "New Computer Modern"))
#show raw: set text(font: (
  (name: "DejaVu Sans Mono", covers: "latin-in-cjk"),
  "Source Han Serif SC",
))

#import "@preview/codly:1.3.0": *
#import "@preview/codly-languages:0.1.1": *
#show: codly-init.with()
#codly(languages: codly-languages)


#show figure.caption: set text(size: 10pt)

#let author = sys.inputs.at("author", default: "数据删除")
#let id = sys.inputs.at("id", default: "数据删除")

// 封面
#align(center)[
  #v(3cm)
  #text(size: 28pt, weight: "bold")[模式识别实验报告]
	#v(1cm)
  #text(size: 20pt)[半监督图像分类]
  #v(3cm)
  #text(size: 14pt)[姓名：#author]
  #v(0.5cm)
  #text(size: 14pt)[学号：#id]
  #v(1cm)
]

#pagebreak()

= 实验目的
1. 掌握 FixMatch 算法的原理（伪标签 + 一致性正则化）。
2. 基于 PyTorch 手动实现 FixMatch，并在 CIFAR-10 数据集上评估不同标注数据
量（40、250、4000 张）下的分类性能。
3. 对比自己实现的算法与 USB（原 TorchSSL）库中 FixMatch 实现的效果。
4. 分析 FixMatch 与其他半监督算法（如 MixMatch）的异同。

== 关于半监督学习
神经网络模型通常需要大量标记好的训练数据来训练模型。然而，在许多情况下，获取大量标记好的数据可能是困难、耗时或昂贵的。这就是半监督学习的应用场景。半监督学习的核心思想是利用无标记数据的信息来改进模型的学习效果。在半监督学习中，我们使用少量标记数据进行有监督学习，同时利用大量无标记数据的信息。通过充分利用无标记数据的潜在结构和分布特征，半监督学习可以帮助模型更好地泛化和适应未标记数据。关于深度学习中半监督学习更全面的总结，可以参考深度学习半监督学习综述。理解半监督学习的基本思想及其在图像分类中的应用。

== 半监督图像分类
半监督学习在图像分类取得了非常大的进步，涌现了许多经典的半监督图像分类算法，如：π Model，Mean Teacher，MixMatch, FixMatch等。这些算法都取得了非常好的结果，能够在仅使用少量标注数据的情况下，实现高精度的图像分类，在 ImageNet，CIFAR-10，CIFAR-100 等数据集上都有非常不错的效果。TorchSSL 是微软发布的一个用于半监督深度学习的库，其中提供了许多半监督学习算法的实现，如下图所示：

#figure(image("./assets/image1.png", width: 70%))

= 实验内容

*基于 FixMatch 的 CIFAR-10 数据集半监督图像分类*

#figure(image("./assets/image2.png", width: 70%))

FixMatch 结合了伪标签（Pseudo Label）和一致性正则化(Consistency Regularization)来实现对无标注数据的高效利用，训练过程包括两个部分，有监督训练和无监督训练。有 label 的数据，执行有监督训练，和普通分类任务训练没有区别。没有 label 的数据，经过首先经过弱增强获取伪标签。然后利用该伪标签去监督强增强的输出值，只有大于一定阈值条件才执行伪标签的生成，并使用伪标签来进行无标注图像的训练。

= 实验要求
1. 阅读原始论文和相关参考资料，基于 Pytorch 动手实现 FixMatch 半监督图像分类算法，在 CIFAR-10 进行半监督图像分类实验，报告算法在分别使用总共 40、250、4000 张标注数据（即每类平均 4、25、400 张）的情况下的图像分类结果。
2. 按照原始论文的设置，FixMatch 使用 WideResNet-28-2 作为 Backbone 网络，即深度为 28， 扩展因子为 2， 使用 CIFAR-10 作为数据集，可以参考开源代码理解算法流程，但核心模块（如伪标签生成、阈值判断、损失计算等）必须自己编写，不得直接复制粘贴。提交代码时请注明参考来源（如有）。
3. 使用 USB (Semi-supervised Learning) 库（原 TorchSSL 的升级维护版本）中提供的 FixMatch 实现进行半监督训练和测试，对比自己实现的算法与 USB 库中实现的效果。
4. 提交源代码，并提交实验报告，描述实现过程中的主要算法部分，可以尝试分析对比 FixMatch 和其他半监督算法的不同点，例如 MixMatch 等。如果由于实验条件或者其它困难确实难以成功运行出最终实验结果，建议把算法的思想、算法步骤和实现细节写清楚。

= 实验过程

== 数据集与数据增强

实验使用 CIFAR-10 数据集，包含 50000 张 $32 times 32$ 的彩色训练图像和 10000 张测试图像，共 10 个类别。从 50000 张训练图像中随机选取指定数量的图像作为标注数据，全部 50000 张训练图像均作为无标注数据使用。

FixMatch 对每张无标注图像同时施加弱增强和强增强。弱增强仅包含基础的几何变换：随机水平翻转、边界反射填充后随机裁剪回 $32 times 32$，最后进行归一化。强增强在此基础上引入 RandAugment 策略和 Cutout 遮挡。

增强操作基于 albumentations 库实现，随机增强的排布如下所示：

```python
def get_strong_transforms(size=32, padding=4, rand_n=2, rand_m=10):
    magnitude = rand_m / 30.0

    rand_augment_pool = A.SomeOf(
        [
            A.Equalize(p=1.0),
            A.Posterize(num_bits=max(1, int(8 - 4 * magnitude)), p=1.0),
            A.Solarize(threshold_range=(1 - magnitude, 1 - magnitude), p=1.0),
            A.ColorJitter(brightness=magnitude * 0.5, contrast=0, saturation=0, hue=0, p=1.0),
            A.ColorJitter(brightness=0, contrast=magnitude * 0.5, saturation=0, hue=0, p=1.0),
            A.ColorJitter(brightness=0, contrast=0, saturation=magnitude * 0.5, hue=0, p=1.0),
            A.Sharpen(alpha=(0.1, 0.1 + magnitude * 0.4), lightness=(1.0, 1.0), p=1.0),
            A.Affine(rotate=(-30 * magnitude, 30 * magnitude), p=1.0),
            A.Affine(shear=(-15 * magnitude, 15 * magnitude), p=1.0),
            A.Affine(translate_percent=(-0.3 * magnitude, 0.3 * magnitude), p=1.0),
            A.InvertImg(p=1.0),
        ],
        n=rand_n, p=1.0,
    )

    return A.Compose([
        A.HorizontalFlip(p=0.5),
        A.PadIfNeeded(min_height=size + 2 * padding, min_width=size + 2 * padding,
                      border_mode=cv2.BORDER_REFLECT),
        A.RandomCrop(size, size),
        rand_augment_pool,
        A.Normalize(CIFAR10_MEAN, CIFAR10_STD),
        A.CoarseDropout(num_holes_range=(1, 1), hole_height_range=(4, int(size * 0.5)),
                        hole_width_range=(4, int(size * 0.5)), fill=0, p=1.0),
        ToTensorV2(),
    ])
```

== 骨干网络

按照原始论文的设置，使用深度为 28、展宽因子为 2 的 WideResNet 作为骨干网络。网络由初始 $3 times 3$ 卷积层和三组残差组构成，通道数依次为 $16 arrow 32 arrow 64 arrow 128$，每组包含 $(28 - 4) slash 6 = 4$ 个残差块。残差块采用预激活结构，按 BN、LeakyReLU(0.1)、$3 times 3$ 卷积的顺序排列。最终通过全局平均池化和全连接层输出 10 类预测。

```python
class WideResNet(nn.Module):
    def __init__(self, depth=28, widen_factor=2, num_classes=10, drop_rate=0.0):
        super().__init__()
        num_blocks = (depth - 4) // 6
        channels = [16, 16 * widen_factor, 32 * widen_factor, 64 * widen_factor]

        self.conv1 = nn.Conv2d(3, channels[0], 3, stride=1, padding=1, bias=False)
        self.group1 = self._make_group(channels[0], channels[1], num_blocks, 1, drop_rate)
        self.group2 = self._make_group(channels[1], channels[2], num_blocks, 2, drop_rate)
        self.group3 = self._make_group(channels[2], channels[3], num_blocks, 2, drop_rate)
        self.bn = nn.BatchNorm2d(channels[3])
        self.fc = nn.Linear(channels[3], num_classes)

    def forward(self, x):
        out = self.conv1(x)
        out = self.group1(out)
        out = self.group2(out)
        out = self.group3(out)
        out = F.leaky_relu(self.bn(out), 0.1)
        out = F.adaptive_avg_pool2d(out, 1)
        out = out.view(out.size(0), -1)
        return self.fc(out)
```

卷积层使用 Kaiming 正态初始化，全连接层使用 Xavier 正态初始化，BatchNorm 的权重和偏置分别初始化为 1.0 和 0.0。

== FixMatch 训练

FixMatch 的总损失由有监督损失和无监督损失组成：

$ cal(L) = cal(L)_x + lambda cal(L)_u $

其中有监督损失 $cal(L)_x$ 为标注数据上的标准交叉熵。

无监督损失 $cal(L)_u$ 的计算过程如下：将无标注数据经弱增强后送入模型，对 softmax 输出取置信度最高的类别作为伪标签 $hat(q)$，仅保留最大置信度超过阈值 $tau = 0.95$ 的样本参与训练：

$ cal(L)_u = 1 / B_u sum_(i=1)^(B_u) bb(1)(max(p_i) >= tau) dot H(hat(q)_i, p_i^s) $

其中 $p_i^s$ 为同一图像经强增强后的模型输出，$H$ 为交叉熵函数。

```python
def fixmatch_loss(model, x_labeled, y_labeled,
                  x_unlabeled_weak, x_unlabeled_strong,
                  threshold=0.95, lambda_u=1.0):
    # 合并三类样本进行一次前向传播
    num_labeled = x_labeled.size(0)
    logits_all = model(torch.cat((x_labeled, x_unlabeled_weak, x_unlabeled_strong), dim=0))
    logits_x = logits_all[:num_labeled]
    logits_weak, logits_strong = logits_all[num_labeled:].chunk(2)

    loss_x = F.cross_entropy(logits_x, y_labeled, reduction='mean')

    with torch.no_grad():
        probs = torch.softmax(logits_weak, dim=1)
        max_probs, pseudo_labels = probs.max(dim=1)
        mask = (max_probs >= threshold).float()

    loss_u = (F.cross_entropy(logits_strong, pseudo_labels, reduction='none') * mask).mean()

    total_loss = loss_x + lambda_u * loss_u
    return total_loss, loss_x, loss_u, mask.mean().item()
```

实现中将标注数据、弱增强无标注数据和强增强无标注数据拼接为一个批次进行一次前向传播，再按数量拆分各自的 logits，减少重复计算。

训练使用 AdamW 优化器，学习率调度为线性预热 1024 步后余弦衰减。训练启用 EMA 和 AMP。

主要超参数设置为：标注数据批量大小 64，无标注数据与标注数据的批量比 $mu = 7$，总训练步数 $2^16 = 65536$，初始学习率 $2 times 10^(-3)$，权重衰减 $5 times 10^(-4)$，EMA 衰减系数 0.999，伪标签置信度阈值 $tau = 0.95$，无监督损失权重 $lambda = 1.0$。分别在标注数据量为 40、250、4000 张的设置下各训练一次。

除此之外，还使用了 USB 库中的 FixMatch 实现在 250 张标注数据上进行训练，骨干网络和主要超参数与自实现版本保持一致。

= 实验结果

上文所述的四组实验的结果如下表所示：

#figure(
  table(
    columns: 5,
    align: (left, center, center, center, center),
    table.header([*标注数据量*], [*40*], [*250*], [*250 (USB)*], [*4000*]),
    [Final Eval Acc (%)], [46.13], [90.21], [91.41], [92.50],
    [Final Mask Ratio (%)], [90.6], [98.0], [96.0], [98.4],
  ),
  caption: [不同标注数据量下的最终测试准确率与掩码比例],
)

#figure(
  image("./assets/train_acc.png", width: 80%),
  caption: [三组标注量下测试准确率随训练步数的变化],
)

从测试准确率曲线可以观察到，4000 张标注数据的设置最先收敛且最终准确率最高。250 张标注数据的训练曲线明显不稳定且最终准确率很低，可见极少量标注数据下模型难以生成准确的伪标签，半监督学习效果受限。USB 库在 250 张标注设置下的训练曲线与自实现版本走势基本一致，最终准确率略高，猜测原因是内部实现比自行实现更精细。然而 TorchSSL 的 FixMatch 实现在 250 张标注数据下的 Acc 超过 95%，可能是本实验训练步数不足或 TorchSSL 的超参数更激进导致。

#figure(
  image("./assets/mask_ratio.png", width: 80%),
  caption: [三组标注量下伪标签掩码比例随训练步数的变化],
)

掩码比例反映了无标注数据中预测置信度超过阈值 0.95 的样本占比。4000 张标注数据下，掩码比例迅速上升至接近 100%，说明模型很快具备了足够的区分能力。250 张标注数据下，掩码比例在训练中后期也达到较高水平。40 张标注数据下，掩码比例从约 33% 逐步上升，但由于伪标签准确率有限，高掩码比例并未有效提升分类性能。



= 半监督算法对比分析

以下将 FixMatch 与几种代表性半监督学习算法进行对比。

$pi$ Model 是较早的一致性正则化方法，对同一输入施加两次不同的随机增强，要求两次前向传播的输出尽可能一致，使用均方误差作为一致性损失。该方法不涉及伪标签，也不区分增强强度，且目标输出来自同一模型，一致性信号相对较弱。

Mean Teacher 在 $pi$ Model 基础上引入教师模型，其参数为学生模型的指数移动平均，用于生成更稳定的一致性目标，一致性损失仍使用均方误差。EMA 教师提供了更可靠的学习信号，但仍未引入显式的伪标签和置信度筛选。

MixMatch 统一了一致性正则化、熵最小化和 MixUp 三种技术。对无标注数据多次增强取平均生成软伪标签，并通过温度锐化降低标签熵，再将标注数据与伪标签数据进行 MixUp 混合训练。MixMatch 使用软标签而非硬标签，不设置置信度阈值，而是通过 MixUp 和熵最小化隐式保证标签质量。

相比前述方法，FixMatch 的设计更为简洁：明确区分弱增强和强增强的角色，引入硬伪标签和置信度阈值来过滤噪声标签，无需 MixUp 等额外正则化手段，也无需对同一数据多次增强取平均。FixMatch 在多个基准上达到了与 MixMatch 相当甚至更优的性能，且实现复杂度更低。其关键在于置信度阈值与强弱增强的配合：阈值确保伪标签的准确性，强弱增强间的一致性约束则提供了有效的正则化信号。
