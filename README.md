
## Efficient click-based interactive segmentation for medical image with improved Plain-ViT

<div align="center"> 
</div>
<div style="text-align:center;">
  <img src="RFMNet/figs/efficient.png" style="max-width:60%;">
</div>

## Environment
Training and evaluation environment: Python 3.9, PyTorch 1.13.1, CUDA 11.0. Run the following command to install required packages.
```
pip install -r requirements.txt
```

You need to configue the paths to the datasets in `config.yml` before training or testing. 


## Training


Use the following code to train a huge model on C+L: 
```
python train.py models/name_of_model \
    --batch-size=32 \
    --ngpus=4
```


## Evaluation

Use the following code to evaluate the model.

```
python scripts/evaluate_model.py NoBRS \
    --gpu=0 \
    --checkpoint=best_madel.pth \
    --datasets=the_name_of_dataset \\
    --cf-n=4 \\
    --acf

# cf-n: CFR steps
# acf: adaptive CFR
```


## Citation

```
@ARTICLE{10508053,
  author={Huang, Mengxing and Zou, Jie and Zhang, Yu and Bhatti, Uzair Aslam and Chen, Jing},
  journal={IEEE Journal of Biomedical and Health Informatics}, 
  title={Efficient click-based interactive segmentation for medical image with improved Plain-ViT}, 
  year={2024},
  volume={},
  number={},
  pages={1-12},
  keywords={Image segmentation;Training;Iterative methods;Computed tomography;Transformers;Magnetic resonance imaging;Feature extraction;Click-based Interaction;Medical image segmentation;Plain vision transformer},
  doi={10.1109/JBHI.2024.3392893}}
```

## Acknowledgement
Our project is developed based on [RITM](https://github.com/SamsungLabs/ritm_interactive_segmentation) and [SimpleClick](https://github.com/uncbiag/SimpleClick)
