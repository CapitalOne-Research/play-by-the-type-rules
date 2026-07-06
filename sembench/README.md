# large-databases-need-small-open-weight-language-models

Experiment code for the paper [*Large Databases Need Small, Open-Weight Language Models*](https://arxiv.org/pdf/2606.31808), accepted to the AI for Databases workshop @ VLDB 2026. 
Query language implementation can be found in the [blendsql](https://github.com/parkervg/blendsql) library. 

## Setup 

The experiments were originally run locally with CUDA 13.2 and python 3.12. All models were run on an NVIDIA RTX 5080 GPU with 16GB VRAM,
64GB of RAM, and an AMD Ryzen 5 7600X processor. We use vllm==0.21.0 for model inference.

```
uv pip install -r requirements.txt
```

## Usage 

To run the core experiments:

```
./run.sh
```

## Acknowledgements 

This experiment code was adapted from the [SemBench](https://github.com/SemBench/SemBench) codebase. 


## Citation 

```
@article{glenn2026large,
  title={Large Databases Need Small, Open-Weight Language Models},
  author={Glenn, Parker and Samuel, Alfy},
  journal={arXiv preprint arXiv:2606.31808},
  year={2026}
}
```