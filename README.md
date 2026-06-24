

# SNN-Enhanced Temporal Representation and Multi-Scale Contextual Attention for Event-Image Semantic Segmentation

This code is an official implementation of STMFNet.

<div align="center">
  <img src="figs/overview_01.png"/>
</div><br/>



## Overview
In this project, we propose a multimodal hybrid network for semantic segmentation with events and images, which is comprised of two key components: spatio-temporal activity enhancement (STAE) representation method and multi-scale contextual fusion (MSCF) module.STAE leverages the temporal modeling advantage of spiking neural networks (SNNs) and incorporates a spatiotemporal attention mechanism to enhance the dynamic representation of event features.MSCF tailors window scales and shift mechanisms to reduce the visual window offset caused by the temporal changes in event modalities.Experiments on two large-scale event-based semantic segmentation datasets show that our method outperforms existing state-of-the-art multimodal segmentation approaches.

## Train
Our work achieves the following performance on the DDD17 and DSEC-Semantic datasets.



|Dataset|Event Encoder|Image Encoder|Resolution|mIoU (%)|
|:-:|:-:|:-:|:-:|:-:|
|DDD17|MiT-B0|MiT-B2|200*346|76.87 *±* 0.27|
|DSEC-Semantic|MiT-B0|MiT-B2|440*640|73.11 *±* 0.24|

The training commands are as follows:

```
python -u train.py
```
