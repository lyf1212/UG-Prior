# UG-Prior: Uncertainty-Guided Priors with Online Refinement for Zero-Shot Low-Light Enhancement [ICLR'27]
### Authors: [Yifan Li](https://lyf1212.github.io/), [Zeting Luo](https://logic-al-al.github.io/), [Wenhan Yang](https://flyywh.github.io/), and [Jiaying Liu](http://39.96.165.147/people/liujiaying.html).

## 👓 Our Key Features includes:
- Zero-shot Low-light Enhancement with **improved informativeness-robustness trade-off** prior.
- **Online prior optimization** where physical priors co-evolve with generative models.
- **Prior decoding regularization** which enforces the generator comprehensively learns how to utilize such illumination-robust representation.

## Setup

### 🖥️ Environment Preparation

Use Linux, Python 3.10 and a CUDA GPU with native BF16 support. The commands below use the CUDA 12.8 build of PyTorch. The pipeline caches the empty prompt and releases both text encoders before moving the transformer to the GPU. The full transformer and VAE must fit in GPU memory.

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.10.0 torchvision==0.25.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
```

### 🔥 Model files

Obtain [FLUX.1-dev](https://huggingface.co/black-forest-labs/FLUX.1-dev) from Black Forest Labs under its model terms.
 Use the complete Diffusers snapshot, including the two text encoders and tokenizers. 
 Then download the checkpoints from [Google Drive of UG-Prior ckpts](https://drive.google.com/drive/folders/1ddoqpbAM0tK8roibzI5DG6Uxi5z4ru5Y?usp=sharing).
Organize these checkpoints as this:

```text
models/
├── FLUX.1-dev/
│   ├── model_index.json
│   ├── scheduler/
│   ├── text_encoder/
│   ├── text_encoder_2/
│   ├── tokenizer/
│   ├── tokenizer_2/
│   ├── transformer/
│   └── vae/
└── ug-prior/
    ├── default.safetensors    # rank-64 condition adapter
    ├── iim.pth                # scale router and prior encoder
    └── prior_proj_out.pth     # residual decoder with latent refinement
```


## 🤗 Enhance your low-light images

Pass a single image or a directory of low-light images.
For a directory, pass `--input inputs/ --output outputs/batch`. 
For a faster preview, add `--steps 4`. Use `--prior-refine 0` to keep the prior fixed. Run `python infer.py --help` for all options.

```bash
CUDA_VISIBLE_DEVICES=0 python infer.py \
  --flux-path models/FLUX.1-dev \
  --checkpoint models/ug-prior \
  --input inputs/low.png \
  --output outputs/single
```



## ✅ Reproduce benchmark results

Install the evaluation dependencies in the same environment. `PyIQA` and `Torchvision` may download the LPIPS and AlexNet weights on first use.
You can also prepare the benchmark datasets with the help of [QuadPrior++](https://github.com/lyf1212/QuadPrior-plus).

```bash
python -m pip install -r requirements-eval.txt
```

Place the original test images and their references under a common data root. Each `low/` and `high/` directory contains image files directly.

```text
datasets/
├── LOL/
│   ├── low/
│   └── high/
├── LSRW/
│   ├── low/
│   └── high/
└── FiveK/
    ├── low/
    └── high/
```

Files are paired by stem. For LOL, numbered inputs such as `low00690.png` pair with `normal00690.png`, while `493.png` pairs with `493.png`.

```bash
CUDA_VISIBLE_DEVICES=0 python evaluate.py \
  --flux-path models/FLUX.1-dev \
  --checkpoint models/ug-prior \
  --data-root datasets \
  --datasets LOL LSRW FiveK \
  --output results
```

Use `--datasets FiveK` to run one benchmark. 
For a quick check, add `--limit 1` and use a separate output directory.
To continue an interrupted run with unchanged inputs and model files, repeat the command with `--resume`.

### Evaluation Protocol

We evaluate 115 LOL pairs, 50 LSRW pairs and 500 MIT-Adobe FiveK pairs with the default sampling settings below. LOL and LSRW inputs retain their original brightness. *For FiveK, we multiply each input's 8-bit sRGB values by 0.25 and round to the nearest integer before resizing.*

We save predictions at the reference resolution as lossless RGB PNGs. 
We use PyIQA to compute PSNR on RGB, SSIM-RGB and SSIM-YIQ (on the Y channel of YIQ color space), and LPIPS with AlexNet v0.1. We report the arithmetic mean of each metric over all pairs in each dataset. We use SSIM-RGB for main comparison and SSIM-YIQ for ablation and distillation.

#### ⚙️ Revised Quantitative Comparison

We have updated Table 1 due to a bug of SSIM-RGB and SSIM-YIQ. Some SSIM-RGB-based reproduced methods in QuadPrior++ are directly copied to UG-Prior which uses SSIM-YIQ to evaluate recently new methods, because `pyiqa.create_metric('ssim')` means SSIM-YIQ.
But SSIM-RGB is more reasonable and adopted by QuadPrior++. Main conclusion is not changed, our method still achieves the best generalization across multiple benchmarks. So sorry for this mistake.😭
<img width="1754" height="1382" alt="image" src="https://github.com/user-attachments/assets/ad0b39eb-99b9-4cf4-9a2a-a70848ad8847" />


#### ⚠️ Caution: Pixel misalignment on LSRW testset!
During visualization, we found a large misalignment in LSRW testset. As this benchmark contains only 50 images, such issue may largely affect the real performance. We will clean up an aligned subset, and update metric results in Table 1.
<img width="2644" height="1000" alt="image" src="https://github.com/user-attachments/assets/fac1ef07-ab26-4b69-915e-c31af1be070d" />


## Acknowledgments

The multi-stream transformer adapts [OminiControl](https://github.com/Yuanshi9815/OminiControl) for a single prior-conditioned stream. The physical illumination invariants are built on [CIConv](https://github.com/Attila94/CIConv) and [QuadPrior, QuadPrior++](https://github.com/lyf1212/QuadPrior-plus). Thanks for their brilliant work!

-------

If you have any questions, you can submit an Issue or contact liyifan02@stu.pku.edu.cn.

If you find our code useful, please consider **citing our paper!** 😄:

```
@inproceedings{ugprior,
  title={{UG-Prior}: Uncertainty-Guided Priors with Online Refinement for Zero-Shot Low-Light Enhancement}, 
  author={Yifan Li and Zeting Luo and Wenhan Yang and Jiaying Liu},
  booktitle={Int. Conf. Learn. Represent.},
  year={2027},
}
```
