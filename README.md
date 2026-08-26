# 🎨 Text-to-Image Generation with Python & Stable Diffusion

An end-to-end Generative AI project that converts text descriptions (prompts) into high-quality images using **Stable Diffusion**, **Hugging Face `diffusers`**, and **PyTorch**.

---

## 📌 Project Overview

This repository demonstrates the power of Deep Learning and Generative AI to synthesize images from natural language prompts. By utilizing pre-trained diffusion models and optimizing memory management on GPU runtimes (such as Google Colab or Kaggle), this notebook allows users to generate custom artwork, realistic portraits, and artistic designs.

### Key Features:
- **Text-to-Image Synthesis**: Generate images based on customizable text prompts.
- **Negative Prompt Support**: Specify unwanted elements to refine image details and quality.
- **VRAM & Memory Optimization**: Includes handling for GPU Memory (`float16` precision, `enable_attention_slicing()`, and inference step adjustments to prevent `OutOfMemoryError`).
- **Inline Visualization**: Displays generated output directly using `matplotlib`.

---

## 🛠️ Tech Stack & Libraries

- **Language**: Python 3.x
- **Frameworks & Tools**:
  - `torch` (PyTorch with CUDA support)
  - `diffusers` (Hugging Face Diffusion Pipelines)
  - `transformers`
  - `accelerate`
  - `matplotlib`

---

## 🚀 Getting Started

### 1. Prerequisites
Ensure you have access to a GPU-enabled environment (e.g., NVIDIA GPU on Google Colab, Kaggle, or a local CUDA setup).

### 2. Installation
Install the required dependencies:

```bash
pip install torch diffusers transformers accelerate matplotlib

3. Usage Example
Here is a snippet showing how to run the pipeline:

Python
import torch
from diffusers import StableDiffusionPipeline
import matplotlib.pyplot as plt

# Load pre-trained Stable Diffusion pipeline in float16 for memory efficiency
pipe = StableDiffusionPipeline.from_pretrained(
    "runwayml/stable-diffusion-v1-5", 
    torch_dtype=torch.float16
).to("cuda")

# Memory Optimization
pipe.enable_attention_slicing()

# Image Generation Function
def generate_image(prompt, negative_prompt=""):
    images = pipe(
        prompt=prompt, 
        negative_prompt=negative_prompt, 
        num_inference_steps=30
    ).images[0]
    
    plt.imshow(images)
    plt.axis('off')
    plt.show()

# Example Prompt
prompt = "A portrait of a famous cricketer in a cricket uniform, high resolution, 8k"
negative_prompt = "Avoid including any other people in the scene, blurry, distorted"

# Run Generation
generate_image(prompt, negative_prompt)








⚡ Troubleshooting Common Issues
IndentationError: Ensure all function bodies inside def generate_image(...) are indented properly using 4 spaces or a Tab.

OutOfMemoryError (CUDA OOM):

Use torch_dtype=torch.float16.

Call pipe.enable_attention_slicing().

Reduce num_inference_steps (e.g., set to 25 or 30).

Restart the notebook kernel to free up VRAM.

NameError: name 'generate_image' is not defined: Make sure to run the function definition cell before calling generate_image(...).

🤝 Contributing
Contributions, issues, and feature requests are welcome! Feel free to check the issues page or submit a pull request.

📜 License
This project is open-source and available under the MIT License.
