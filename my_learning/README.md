\# Building Large Language Models from Scratch



\## Project Overview



A personal learning and research project based on Sebastian Raschka's \*Build a Large Language Model (From Scratch)\*.



The objective is to understand, implement, train, and evaluate GPT-style language models from first principles using PyTorch.



\## Learning Objectives



\- Understand the mathematical foundations of large language models.

\- Implement tokenization and text embeddings.

\- Implement self-attention and multi-head attention.

\- Build a GPT-style Transformer architecture.

\- Perform pretraining and fine-tuning.

\- Explore alternative architectures and model improvements.



\## Development Environment



| Component | Configuration |

|---|---|

| OS | Windows |

| GPU | NVIDIA RTX 4070 Laptop GPU |

| VRAM | 8 GB |

| Python | 3.11.18 |

| Conda | 26.9.4 |

| PyTorch | 2.7.0+cu126 |

| CUDA Runtime | 12.6 |

| NVIDIA Driver | 621.47 |

| NumPy | 2.4.6 |

| IDE | Visual Studio Code |



GPU forward computation and backpropagation have been verified.



\## Environment Setup



```bash

conda create -n llm-scratch python=3.11 --override-channels -c conda-forge -y

conda activate llm-scratch

python -m pip install torch==2.7.0 --index-url https://download.pytorch.org/whl/cu126

python -m pip install -r requirements.txt

python -m ipykernel install --user --name llm-scratch --display-name "Python (LLM Scratch)"

```



Run these commands from the repository root. Installed Python package versions are recorded in `my\_learning/requirements-lock.txt`.



\## Learning Progress



\- \[x] Development environment setup

\- \[ ] Chapter 1: Understanding Large Language Models

\- \[ ] Chapter 2: Working with Text Data

\- \[ ] Chapter 3: Coding Attention Mechanisms

\- \[ ] Chapter 4: Implementing a GPT Model from Scratch

\- \[ ] Chapter 5: Pretraining on Unlabeled Data

\- \[ ] Chapter 6: Finetuning for Text Classification

\- \[ ] Chapter 7: Finetuning to Follow Instructions



\## Project Structure



\- `notes/`: theoretical notes and mathematical derivations

\- `notebooks/`: chapter-by-chapter implementations

\- `models/`: independent model implementations

\- `experiments/`: controlled experiments and extensions

\- `results/`: experimental results and analysis



\## Reference



Raschka, Sebastian. \*Build a Large Language Model (From Scratch)\*. Manning, 2024.



Original repository: https://github.com/rasbt/LLMs-from-scratch

