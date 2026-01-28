# Tài liệu Tham khảo & Nghiên cứu

## Mục lục

1. [Tài liệu chính thức (Official Documentation)](#1-tài-liệu-chính-thức-official-documentation)
2. [Bài báo khoa học (Research Papers)](#2-bài-báo-khoa-học-research-papers)
3. [Hướng dẫn và Tutorial](#3-hướng-dẫn-và-tutorial)
4. [Mã nguồn và Repository](#4-mã-nguồn-và-repository)
5. [Dataset và Pretrained Models](#5-dataset-và-pretrained-models)
6. [Tài liệu bổ sung](#6-tài-liệu-bổ-sung)

---

## 1. Tài liệu chính thức (Official Documentation)

### 1.1. YOLO / Ultralytics

| Tài liệu | Liên kết | Mô tả |
|----------|----------|-------|
| **Ultralytics Docs** | https://docs.ultralytics.com/ | Tài liệu chính thức YOLO |
| **YOLO11 Guide** | https://docs.ultralytics.com/models/yolo11/ | Hướng dẫn YOLO11 |
| **Python API** | https://docs.ultralytics.com/usage/python/ | API Reference |
| **Tasks - Detect** | https://docs.ultralytics.com/tasks/detect/ | Object Detection Guide |

### 1.2. Hugging Face Transformers

| Tài liệu | Liên kết | Mô tả |
|----------|----------|-------|
| **Transformers Docs** | https://huggingface.co/docs/transformers/ | Tài liệu chính thức |
| **ViT-GPT2 Model** | https://huggingface.co/nlpconnect/vit-gpt2-image-captioning | Model Card |
| **Pipeline API** | https://huggingface.co/docs/transformers/main_classes/pipelines | Pipeline Reference |
| **Image-to-Text** | https://huggingface.co/tasks/image-to-text | Task Guide |

### 1.3. PyTorch

| Tài liệu | Liên kết | Mô tả |
|----------|----------|-------|
| **PyTorch Docs** | https://pytorch.org/docs/stable/ | Tài liệu chính thức |
| **Get Started** | https://pytorch.org/get-started/locally/ | Hướng dẫn cài đặt |
| **CUDA Wheels** | https://download.pytorch.org/whl/cu124 | PyTorch + CUDA 12.4 |
| **CUDA Semantics** | https://pytorch.org/docs/stable/notes/cuda.html | CUDA Programming |

### 1.4. Streamlit

| Tài liệu | Liên kết | Mô tả |
|----------|----------|-------|
| **Streamlit Docs** | https://docs.streamlit.io/ | Tài liệu chính thức |
| **API Reference** | https://docs.streamlit.io/library/api-reference | API Reference |
| **Caching** | https://docs.streamlit.io/library/advanced-features/caching | Cache Resource |
| **Layouts** | https://docs.streamlit.io/library/api-reference/layout | Column Layout |

### 1.5. Các thư viện khác

| Thư viện | Tài liệu | Mô tả |
|----------|----------|-------|
| **OpenCV** | https://docs.opencv.org/4.x/ | Computer Vision |
| **PIL/Pillow** | https://pillow.readthedocs.io/ | Image Processing |
| **gTTS** | https://gtts.readthedocs.io/ | Text-to-Speech |
| **pygame** | https://www.pygame.org/docs/ | Audio Playback |
| **Deep Translator** | https://deep-translator.readthedocs.io/ | Translation API |
| **NumPy** | https://numpy.org/doc/ | Array Computing |

---

## 2. Bài báo khoa học (Research Papers)

### 2.1. Object Detection

#### YOLO Series

| Paper | Năm | Tác giả | Liên kết |
|-------|-----|---------|----------|
| **YOLOv1: You Only Look Once** | 2016 | Redmon et al. | [arXiv:1506.02640](https://arxiv.org/abs/1506.02640) |
| **YOLOv3: An Incremental Improvement** | 2018 | Redmon & Farhadi | [arXiv:1804.02767](https://arxiv.org/abs/1804.02767) |
| **YOLOv4: Optimal Speed and Accuracy** | 2020 | Bochkovskiy et al. | [arXiv:2004.10934](https://arxiv.org/abs/2004.10934) |
| **YOLOX: Exceeding YOLO Series** | 2021 | Ge et al. | [arXiv:2107.08430](https://arxiv.org/abs/2107.08430) |
| **YOLOv7: Trainable bag-of-freebies** | 2022 | Wang et al. | [arXiv:2207.02696](https://arxiv.org/abs/2207.02696) |
| **YOLOv8/YOLO11** | 2023-2024 | Ultralytics | [GitHub](https://github.com/ultralytics/ultralytics) |

#### Tóm tắt YOLO Evolution

```
YOLOv1 (2016) → Single-shot detection, 45 FPS
    ↓
YOLOv2 (2017) → Batch Norm, Anchor Boxes
    ↓
YOLOv3 (2018) → Multi-scale Detection, Darknet-53
    ↓
YOLOv4 (2020) → CSPDarknet, PANet, Mish activation
    ↓
YOLOv5 (2020) → PyTorch native, Auto-anchor
    ↓
YOLOX (2021) → Anchor-free, Decoupled Head
    ↓
YOLOv7 (2022) → E-ELAN, Model Scaling
    ↓
YOLOv8 (2023) → C2f blocks, Task-specific heads
    ↓
YOLO11 (2024) → C3k2, C2PSA, Improved efficiency
```

### 2.2. Vision Transformer (ViT)

| Paper | Năm | Tác giả | Liên kết |
|-------|-----|---------|----------|
| **An Image is Worth 16x16 Words** | 2020 | Dosovitskiy et al. (Google) | [arXiv:2010.11929](https://arxiv.org/abs/2010.11929) |
| **DeiT: Training data-efficient ViT** | 2021 | Touvron et al. (Facebook) | [arXiv:2012.12877](https://arxiv.org/abs/2012.12877) |
| **Swin Transformer** | 2021 | Liu et al. (Microsoft) | [arXiv:2103.14030](https://arxiv.org/abs/2103.14030) |

#### ViT Key Concepts

```
Traditional CNN:
    Image → Conv → Conv → Conv → Features
    (Local receptive field, Translation invariant)

Vision Transformer:
    Image → Patches → Linear → Transformer → Features
    (Global attention, Position embeddings)

Advantage:
    - Better scaling with more data
    - Global context from first layer
    - Transfer learning from NLP
```

### 2.3. Image Captioning

| Paper | Năm | Tác giả | Liên kết |
|-------|-----|---------|----------|
| **Show and Tell: A Neural Image Caption Generator** | 2015 | Vinyals et al. (Google) | [arXiv:1411.4555](https://arxiv.org/abs/1411.4555) |
| **Show, Attend and Tell: Neural Image Caption with Attention** | 2015 | Xu et al. | [arXiv:1502.03044](https://arxiv.org/abs/1502.03044) |
| **Bottom-Up and Top-Down Attention** | 2018 | Anderson et al. | [arXiv:1707.07998](https://arxiv.org/abs/1707.07998) |
| **BLIP: Bootstrapping Language-Image Pre-training** | 2022 | Li et al. (Salesforce) | [arXiv:2201.12086](https://arxiv.org/abs/2201.12086) |

### 2.4. GPT-2 và Language Models

| Paper | Năm | Tác giả | Liên kết |
|-------|-----|---------|----------|
| **Attention Is All You Need** (Transformer) | 2017 | Vaswani et al. (Google) | [arXiv:1706.03762](https://arxiv.org/abs/1706.03762) |
| **GPT-2: Language Models are Unsupervised Multitask Learners** | 2019 | Radford et al. (OpenAI) | [Paper](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf) |
| **BERT: Pre-training of Deep Bidirectional Transformers** | 2019 | Devlin et al. (Google) | [arXiv:1810.04805](https://arxiv.org/abs/1810.04805) |

### 2.5. Assistive Technology for Visually Impaired

| Paper | Năm | Chủ đề | Liên kết |
|-------|-----|--------|----------|
| **Deep Learning for Assistive Computer Vision** | 2021 | Survey | [IEEE](https://ieeexplore.ieee.org/document/9369078) |
| **Wearable Obstacle Detection System for Visually Impaired** | 2020 | YOLO-based | [arXiv:2010.14746](https://arxiv.org/abs/2010.14746) |
| **Real-time Object Detection for Visually Impaired** | 2019 | Mobile deployment | [IEEE](https://ieeexplore.ieee.org/document/8784822) |

---

## 3. Hướng dẫn và Tutorial

### 3.1. Video Tutorials

| Chủ đề | Platform | Liên kết |
|--------|----------|----------|
| **YOLO Object Detection** | YouTube - Ultralytics | [Channel](https://www.youtube.com/@Ultralytics) |
| **Hugging Face Course** | Hugging Face | [Course](https://huggingface.co/learn/nlp-course) |
| **PyTorch Tutorials** | PyTorch.org | [Tutorials](https://pytorch.org/tutorials/) |
| **Streamlit Crash Course** | YouTube | [Search](https://www.youtube.com/results?search_query=streamlit+tutorial) |

### 3.2. Written Tutorials

| Chủ đề | Nguồn | Liên kết |
|--------|-------|----------|
| **Object Detection with YOLO** | Ultralytics Blog | [Blog](https://www.ultralytics.com/blog) |
| **Image Captioning with Transformers** | Hugging Face | [Task](https://huggingface.co/tasks/image-to-text) |
| **Real-time Video Processing** | OpenCV Docs | [Video I/O](https://docs.opencv.org/4.x/dd/d43/tutorial_py_video_display.html) |
| **Vietnamese NLP** | PhoNLP | [GitHub](https://github.com/VinAIResearch/PhoNLP) |

### 3.3. Notebooks & Colab

| Notebook | Mô tả | Liên kết |
|----------|-------|----------|
| **YOLO Quickstart** | Object Detection cơ bản | [Colab](https://colab.research.google.com/github/ultralytics/ultralytics/blob/main/examples/tutorial.ipynb) |
| **ViT-GPT2 Demo** | Image Captioning | [Colab](https://colab.research.google.com/github/huggingface/notebooks/blob/main/examples/image_captioning_blip.ipynb) |
| **Streamlit in Colab** | Web App demo | [Tutorial](https://discuss.streamlit.io/t/how-to-run-streamlit-on-google-colab/6657) |

---

## 4. Mã nguồn và Repository

### 4.1. Official Repositories

| Repository | Stars | Liên kết |
|------------|-------|----------|
| **ultralytics/ultralytics** | 30k+ | https://github.com/ultralytics/ultralytics |
| **huggingface/transformers** | 130k+ | https://github.com/huggingface/transformers |
| **pytorch/pytorch** | 80k+ | https://github.com/pytorch/pytorch |
| **streamlit/streamlit** | 35k+ | https://github.com/streamlit/streamlit |
| **opencv/opencv-python** | 4k+ | https://github.com/opencv/opencv-python |

### 4.2. Related Projects

| Project | Mô tả | Liên kết |
|---------|-------|----------|
| **CLIP** | Image-Text Understanding | https://github.com/openai/CLIP |
| **BLIP** | Advanced Image Captioning | https://github.com/salesforce/BLIP |
| **Whisper** | Speech Recognition | https://github.com/openai/whisper |
| **LangChain** | LLM Applications | https://github.com/langchain-ai/langchain |

### 4.3. Assistive Tech Projects

| Project | Mô tả | Liên kết |
|---------|-------|----------|
| **Seeing AI** (Microsoft) | Mobile app for blind | [App Store](https://www.microsoft.com/en-us/seeing-ai) |
| **Be My Eyes** | Video call assistance | https://www.bemyeyes.com/ |
| **OrCam** | Wearable AI camera | https://www.orcam.com/ |

---

## 5. Dataset và Pretrained Models

### 5.1. Datasets

| Dataset | Quy mô | Mô tả | Liên kết |
|---------|--------|-------|----------|
| **COCO** | 330K images, 80 classes | Object Detection benchmark | https://cocodataset.org/ |
| **ImageNet** | 14M images, 1000 classes | Image Classification | https://www.image-net.org/ |
| **Flickr30k** | 30K images | Image Captioning | [Kaggle](https://www.kaggle.com/datasets/hsankesara/flickr-image-dataset) |
| **Conceptual Captions** | 3.3M images | Image-Text pairs | [Google AI](https://ai.google.com/research/ConceptualCaptions/) |

### 5.2. Pretrained Models

| Model | Task | Nguồn | Liên kết |
|-------|------|-------|----------|
| **yolo11s.pt** | Object Detection | Ultralytics | [Download](https://docs.ultralytics.com/models/yolo11/) |
| **vit-gpt2-image-captioning** | Image Captioning | HuggingFace | [Model](https://huggingface.co/nlpconnect/vit-gpt2-image-captioning) |
| **google/vit-base-patch16-224** | Image Classification | HuggingFace | [Model](https://huggingface.co/google/vit-base-patch16-224) |
| **gpt2** | Text Generation | HuggingFace | [Model](https://huggingface.co/gpt2) |

### 5.3. Vietnamese Resources

| Resource | Mô tả | Liên kết |
|----------|-------|----------|
| **VinAI Research** | Vietnamese NLP | https://github.com/VinAIResearch |
| **PhoBERT** | Vietnamese BERT | https://github.com/VinAIResearch/PhoBERT |
| **ViT5** | Vietnamese T5 | https://github.com/VinAIResearch/ViT5 |
| **VLSP** | Vietnamese Language Processing | https://vlsp.org.vn/ |

---

## 6. Tài liệu bổ sung

### 6.1. Sách tham khảo

| Sách | Tác giả | Chủ đề |
|------|---------|--------|
| **Deep Learning** | Goodfellow, Bengio, Courville | Nền tảng DL |
| **Hands-On Machine Learning** | Aurélien Géron | Thực hành ML |
| **Natural Language Processing with Transformers** | Tunstall, Von Werra, Wolf | NLP & Transformers |
| **Computer Vision: Algorithms and Applications** | Richard Szeliski | Computer Vision |

### 6.2. Courses Online

| Course | Platform | Liên kết |
|--------|----------|----------|
| **Deep Learning Specialization** | Coursera (Andrew Ng) | [Course](https://www.coursera.org/specializations/deep-learning) |
| **CS231n: CNN for Visual Recognition** | Stanford | [Course](http://cs231n.stanford.edu/) |
| **CS224n: NLP with Deep Learning** | Stanford | [Course](http://cs224n.stanford.edu/) |
| **Practical Deep Learning for Coders** | fast.ai | [Course](https://course.fast.ai/) |

### 6.3. Conferences & Journals

| Venue | Lĩnh vực | Website |
|-------|----------|---------|
| **CVPR** | Computer Vision | https://cvpr.thecvf.com/ |
| **ICCV** | Computer Vision | https://iccv2023.thecvf.com/ |
| **NeurIPS** | Machine Learning | https://neurips.cc/ |
| **ACL** | NLP | https://www.aclweb.org/ |
| **EMNLP** | NLP | https://2023.emnlp.org/ |

### 6.4. Communities

| Community | Platform | Liên kết |
|-----------|----------|----------|
| **Hugging Face Forums** | Hugging Face | https://discuss.huggingface.co/ |
| **PyTorch Forums** | PyTorch | https://discuss.pytorch.org/ |
| **r/MachineLearning** | Reddit | https://www.reddit.com/r/MachineLearning/ |
| **Papers With Code** | Website | https://paperswithcode.com/ |
| **AI Vietnam** | Facebook | https://www.facebook.com/groups/machinelearningcoban |

---

## Quick Reference Card

### Cài đặt

```bash
# NumPy (phải cài trước)
uv pip install "numpy<2.0"

# AI Libraries
uv pip install ultralytics streamlit opencv-python-headless pillow gtts pygame deep-translator transformers

# PyTorch + CUDA
uv pip install "torch>=2.6" "torchvision" "torchaudio" --index-url https://download.pytorch.org/whl/cu124
```

### Links chính

| Mục đích | Link |
|----------|------|
| YOLO Docs | https://docs.ultralytics.com/ |
| ViT-GPT2 | https://huggingface.co/nlpconnect/vit-gpt2-image-captioning |
| PyTorch CUDA | https://pytorch.org/get-started/locally/ |
| Streamlit | https://docs.streamlit.io/ |

---

*Tài liệu được cập nhật: Tháng 1, 2026*

