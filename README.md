# GateCast

**Spatial matching and shared feature updates enable one-shot visual recognition**

GateCast tests how a grayscale cue changes recognition of a two-tone image. A global match gate uses spatial and global correspondence to regulate retrieval. Local gates control the cross-attention update at each image position. The classifier can read any combination of pre- or post-cue features and spatial weights. The visual encoder and classifier remain frozen.

## Verify the reported numbers on CPU

[Zenodo archive (DOI: 10.5281/zenodo.25680372)](https://doi.org/10.5281/zenodo.25680372) · [Download all 83 files as a ZIP](https://zenodo.org/records/25680372/files/GateCast_OSF_Upload.zip?download=1) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)

ZIP SHA-256: `1bde3ced389f23c764fbe191776370f75513cdf4dcc0d483bcb49bdfee553127`

Extract the archive next to the cloned repository, keeping the **GateCast_OSF_Upload** folder name. The verification command below uses only the Python standard library. It checks every file against the manifest, verifies the 50 checkpoint hashes, and computes summary values from the supplied tables.

~~~
git clone https://github.com/jackygsb/GateCast.git
cd GateCast
python verify.py ../GateCast_OSF_Upload
~~~

Expected accuracies on 219 images are 17.85% before exposure, 56.26% for grayscale, and 53.49% after retrieval. The shared patch shift together with the updated global representation gives 52.24%. These values average over 50 checkpoints. For the equal-area comparison, foreground, random and background updates give 37.50%, 36.36% and 35.49%.

## Environment

Use Python 3.11 or 3.12 in a fresh environment. The reference model uses PyTorch 2.5.1 with CUDA 12.4. Image encoding, training and image-level inference require a CUDA GPU. Checkpoint verification and the cortical context analysis run on CPU.

~~~
python -m venv .venv
~~~

Activate with 'source .venv/bin/activate' on Linux or '.\.venv\Scripts\Activate.ps1' in Windows PowerShell, then run:

~~~
python -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r requirements.txt
python verify.py ../GateCast_OSF_Upload --load
~~~

The load check uses a parameter-free readout to validate all learned memory tensors. It does not need any pretrained encoder. The companion weights contain the memory modules alone.

## Frozen visual encoders

Place the files in a directory named **backbones** as follows. Download from the respective providers under their terms. The loader operates offline.

|Family|Source|Local path under backbones|Patch grid|Runs|
|---|---|---|---|---|
|dinov2|[DINOv2 ViT-B/14 with one-layer ImageNet classifier](https://huggingface.co/facebook/dinov2-base-imagenet1k-1-layer)|dinov2/ (configuration and model)|16 × 16|0–9|
|clip|[CLIP ViT-B/16](https://huggingface.co/openai/clip-vit-base-patch16)|openai/clip-vit-base-patch16/ (model and tokenizer), plus dinov2/config.json for class names|14 × 14|0–9|
|mae|[ImageNet fine-tuned MAE ViT-B](https://github.com/facebookresearch/mae/blob/main/FINETUNE.md)|mae.pth (fine-tuned base checkpoint)|14 × 14|0–9|
|vit|[Supervised ViT-B](https://huggingface.co/timm/vit_base_patch16_224.augreg_in1k)|timm/vit_base_patch16_224.augreg_in1k/model.safetensors|14 × 14|0–9|
|convnext|[ConvNeXt-B](https://huggingface.co/timm/convnext_base.fb_in1k)|conv.safetensors|7 × 7|0–4|
|cornet|[CORnet-S](https://github.com/dicarlolab/CORnet)|cornet.pth (cornet_s-1d3f7974.pth)|7 × 7|0–4|

The CLIP adapter uses one photo prompt per ImageNet class. The CNN adapter uses the spatial mean as its global representation. See encoders.py for normalization and model.py for the anchored classifier input.

## Evaluate image pairs

Obtain the original stimuli from the data availability section of the [upstream study](https://doi.org/10.1038/s41467-026-68711-x). Copy Source_Data/benchmark.csv from the archive to a separate local folder named stimuli. Place corresponding lossless two-tone and grayscale images at the paths in the CSV, in the original benchmark order. Paths are relative to the CSV. The column classes lists accepted zero-based ImageNet indices separated by spaces. Fourteen unmapped stimuli remain in the denominator as misses. For other datasets provide a CSV with the same headers: mooney, gray, classes.

~~~
python evaluate.py dinov2 backbones ../GateCast_OSF_Upload/weights/dinov2/seed_0.pt stimuli/benchmark.csv --bank > scores.json
~~~

Replace the family and checkpoint together to evaluate another run. Omit --bank to skip the quadratic retrieval test. The bank contains the matching cue and distractors sampled without class labels. Exact retrieval identifies a photograph. Hard and soft recognition score the resulting object category. The post-cue swap experiment reports both fixed and updated global features. A cyclic shift provides unrelated cues. Alignment perturbations use five random permutations; the standalone generator starts from a fixed seed, so individual draws can differ from a sequential batch run.

## Train a memory module

With authorized access to [ImageNet](https://www.image-net.org/), use the same [40-shard ImageNet training layout](https://huggingface.co/datasets/benjamin-paine/imagenet-1k-256x256) for deterministic sampling. The selector ranks records by a hash of seed 42, shard and row. It writes only to a new directory. Alternatively provide an existing directory containing 1,000 numbered folders (0000 through 0999), each with 100 JPG files.

~~~
python sample.py train_shards train_images
python train.py dinov2 train_images backbones training --seed 1
~~~

The training script caches paired half-precision features in training/FAMILY/features and writes one checkpoint per seed. Use a new workspace if inputs or weights change. Allow roughly 80 GB for the DINOv2 feature cache. The visual targets combine ImageNet labels with automatic spectral-residual saliency. Matched and class-mismatched pairs train the memory over three epochs. No behavioral or neural target enters this loss. Run each seed separately. Different libraries, hardware and input order can change the trained weights.

## Figure and data guide

|Figures|Computation|Companion tables|
|---|---|---|
|1, S1–S2|Model, paired supervision, negative cues|Figure_summary, S2_S5_controls|
|2, S3–S5|Exchange spatial weights and feature content; compare native and weighted readouts|Fig2_Fig4_hits, Fig2_foreground, S3_S5_swaps, S4_layers|
|3, S6|Match gate, shuffled correspondence and multi-image retrieval|Fig3_interventions, S6_retrieval, S6_transformations|
|4, S7|Spatial mean and local remainder of the patch update|Fig4_readouts, Fig4f_write, Fig4_equal_area|
|5, S8|Cue predictions and aggregate recovery associations|Fig5_model_item, Fig5_recovery_gap, S8_behavior|
|6, S9–S10|Shared temporal context, prediction and electrophysiology summaries|Fig6_layout, Fig6_grouping, Fig6_reliability, S9_history, S10_neural_summary|

The six-cue outcomes are model predictions. The human measures summarize existing studies. The archive supplies tabulated results for secondary analyses, including foreground probes, restricted writes, cue contrasts and electrophysiology. Full regeneration of those analyses requires additional study-specific inputs. No individual trial files, scans, photographs or spike trains are included.

## Cortical grouping analysis

~~~
python context.py patterns.npz > context.json
~~~

Construct the input locally from authorized measurements. For each prefix V1, LOC and FG provide numeric arrays with suffixes _pre and _post (observers × 33 images × voxels) and _groups (observers × 33 images). Match image order and subject order across arrays for each ROI. Use eleven triplet labels for each observer. Voxel axes may be zero-padded across observers. The reported sample sizes are 18, 19 and 19. The script measures cosine similarity of image-centered voxel patterns, holds image pair and observer effects fixed, and permutes observer layouts 20,000 times. The nine adjusted tests cover three regions and three phases. The separate twelve-test summary also includes grayscale.

## License

The original software in this repository is distributed under the MIT License. Third-party models, data and dependencies retain their own terms. Cite the original providers when using their materials.
