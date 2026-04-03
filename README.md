# foundation_archeo
A minimal repo for applying easily foundation models to archeological data.

## Install

The main requirements are `python3.12`, `torch>=2.5.0` and the `timm` and `transformers` library.
Create a conda environment with python 3.12
```bash
conda create -n foundation_archeo python=3.12
conda activate foundation_archeo
```
Install torch and main requirements (here with `torch==2.5.0` and `cuda==12.4`, in case it fails, refer to the [pytorch indications](https://pytorch.org/get-started/previous-versions/))
```
pip install -r req_torch.txt
```
Install other dependencies
```
pip install -r requirements.txt
```

## Notebook

Use [notebooks/image_embeddings_tsne_demo.ipynb](/home/emerypierson/servers/vega/projects/foundation_archeo/notebooks/image_embeddings_tsne_demo.ipynb) using `jupyter lab` or within you IDE.

The first runs may trigger downloads for model weights, processors, and optional upsampling components.

The notebook expects a simple dataset structure:

```text
dataset_folder/
  class_folder/
    image_name.png/jpg/JPEG
```
