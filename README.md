<h2>TensorFlow-FlexUNet-Image-Segmentation-Brain-Tumor-Unified-MRI (2026/06/29)</h2>
Sarah T.  Arai<br>
Software Laboratory antillia.com<br><br>
This is the first experiment of Image Segmentation for
<a href="https://www.kaggle.com/datasets/ishans24/brain-tumor-dataset">
 <b>Brain Tumor Dataset</b> 
</a> based on our <a href="https://github.com/sarah-antillia/TensorFlow-FlexUNet-Image-Segmentation-Model">TensorFlowFlexUNet Model</a> 
(TensorFlow Flexible UNet Image Segmentation Model for Multiclass) , 
and a 512x512 pixels PNG
<a href="https://drive.google.com/file/d/1FUdU__oMjayQT3gsG70_7vqRcsMrgZgn/view?usp=sharing">
<b>Brain-Tumor-Unified-MRI-ImageMask-Dataset.zip</b></a> with colorized masks 
(<a href="https://www.mit.edu/~amini/LICENSE.md">MIT</a>), which was derived by us from <br><br>
<a href="https://www.kaggle.com/datasets/ishans24/brain-tumor-dataset">
<b>Brain Tumor Dataset<br>
A unified collection of Brain MRI scans for multi-class tumor classification
</b> </a> by ishans24.
<br><br>
<hr>
<b>Actual Image Segmentation for Brain-Tumor-Unified-MRI of 512x512 pixels </b><br>
As shown below, the inferred masks predicted by our segmentation model trained by the dataset appear similar to the ground truth masks.
<br><br>
<b>class_color_map = {Meningioma:blue, Glioma:green, Pituitary tumor:red}
</b>
<br><br>
<table>
<tr>
<th>Input: image</th>
<th>Mask (ground_truth)</th>
<th>Prediction: inferred_mask</th>
</tr>
<tr>
<td><img src="./projects/TensorFlowFlexUNet/Brain-Tumor-Unified-MRI/mini_test/images/meningioma1096.png" width="320" height="320"></td>
<td><img src="./projects/TensorFlowFlexUNet/Brain-Tumor-Unified-MRI/mini_test/masks/meningioma1096.png" width="320" height="auto"></td>
<td><img src="./projects/TensorFlowFlexUNet/Brain-Tumor-Unified-MRI/mini_test_output/meningioma1096.png" width="320" height="auto"></td>
</tr>
<tr>
<td><img src="./projects/TensorFlowFlexUNet/Brain-Tumor-Unified-MRI/mini_test/images/glioma747.png" width="320" height="auto"></td>
<td><img src="./projects/TensorFlowFlexUNet/Brain-Tumor-Unified-MRI/mini_test/masks/glioma747.png" width="320" height="auto"></td>
<td><img src="./projects/TensorFlowFlexUNet/Brain-Tumor-Unified-MRI/mini_test_output/glioma747.png" width="320" height="auto"></td>
</tr>
<tr>
<td><img src="./projects/TensorFlowFlexUNet/Brain-Tumor-Unified-MRI/mini_test/images/pituitary972.png" width="320" height="auto"></td>
<td><img src="./projects/TensorFlowFlexUNet/Brain-Tumor-Unified-MRI/mini_test/masks/pituitary972.png" width="320" height="auto"></td>
<td><img src="./projects/TensorFlowFlexUNet/Brain-Tumor-Unified-MRI/mini_test_output/pituitary972.png" width="320" height="auto"></td>
</tr>
</table>
<hr>
<br>
<h3>1  Dataset Citation</h3>
The dataset used here was derived from <br><br>
<a href="https://www.kaggle.com/datasets/ishans24/brain-tumor-dataset">
<b>Brain Tumor Dataset<br>
A unified collection of Brain MRI scans for multi-class tumor classification
</b> </a> by ishans24.
<br><br>
The following explanation was taken from above web site.
<br><br>
<b>About Dataset</b><br>
This dataset is a <b>unified collection of Brain MRI scans</b> compiled from multiple publicly available datasets 
on Kaggle and Figshare. 
The goal is to provide a <b>larger, 
more diverse dataset</b> for training and evaluating deep learning models for brain tumor classification.
<br><br>
<b>Context</b><br>
Brain tumors are among the most aggressive diseases, with MRI (Magnetic Resonance Imaging) 
being the standard imaging technique for diagnosis and treatment planning.
 Existing datasets are often limited in size or restricted to specific tumor classes, 
 which can lead to models that fail to generalize well. 
 By combining several well-known datasets, this collection provides broader coverage across <b>tumor types, 
 imaging conditions, and sources</b>.
<br><br>
<b>Inspiration</b><br>
This dataset was created to:<br>
<ul>
<li>Consolidate multiple smaller datasets into a single benchmark-quality dataset</li>
<li>Enable both binary classification (Tumor vs No Tumor) and multi-class 
classification (Glioma, Meningioma, Pituitary, Healthy)</li>
<li>Provide researchers with a more generalizable dataset that reflects diverse imaging sources</li>
<li>Encourage experiments with CNNs, Transfer Learning, and Vision Transformers for medical imaging tasks</li>
</ul>
<br>
<b>Sources Included</b><br>
<ul>
<li><a href="https://www.kaggle.com/datasets/navoneel/brain-mri-images-for-brain-tumor-detection">
<b>Navoneel Chakrabarty</b> – Brain MRI Images for Brain Tumor Detection
</a></li>
<li><a href="https://www.kaggle.com/datasets/sartajbhuvaji/brain-tumor-classification-mri">
<b>Sartaj Bhuvaji et al.</b> – Brain Tumor Classification (MRI)
</a></li>
<li><a href="https://www.kaggle.com/datasets/tombackert/brain-tumor-mri-data">
<b>Tom Backert</b> – Brain Tumor MRI Data (multi-source collection)
</a>
</li>
<li><a href="https://www.kaggle.com/datasets/denizkavi1/brain-tumor">
<b>Deniz Kavi</b> – Brain Tumor Image Dataset (Converted from Jun Cheng’s dataset)
</a>
</li>
<li><a href="https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset">
<b>Masoud Nickparvar</b> – Brain Tumor MRI Dataset (merged from multiple open datasets)
</a>
</li>
</ul>
<br>
<b>License:</b><br>
<a href="https://www.mit.edu/~amini/LICENSE.md">MIT</a>
<br><br>
<h3>
2 Brain-Tumor-Unified-MRI ImageMask Dataset
</h3>
<h3>
2.1 Download ImageMask Dataset
</h3>
 If you would like to train this Brain-Tumor-Unified-MRI Segmentation model by yourself,
please download our dataset <a href="https://drive.google.com/file/d/1FUdU__oMjayQT3gsG70_7vqRcsMrgZgn/view?usp=sharing">
<b>Brain-Tumor-Unified-MRI-ImageMask-Dataset.zip</b>
(<a href="https://www.mit.edu/~amini/LICENSE.md">MIT</a>)
</a> on the google drive,
expand the downloaded, and put it under <b>./dataset/</b> to be.
<pre>
./dataset
└─Brain-Tumor-Unified-MRI
    ├─test
    │   ├─images
    │   └─masks
    ├─train
    │   ├─images
    │   └─masks
    └─valid
        ├─images
        └─masks
</pre>
<br>
<b>Brain-Tumor-Unified-MRI Statistics</b><br>
<img src ="./projects/TensorFlowFlexUNet/Brain-Tumor-Unified-MRI/Brain-Tumor-Unified-MRI_Statistics.png" width="512" height="auto"><br>
<br>
As shown above, the number of images of train and valid datasets is large enough to use for a training set of our segmentation model.
<br><br>
<h3>
2.2 Derivation of Brain-Tumor-Unified-MRI Dataset
</h3>
The folder structure of the original <b>Brain Tumor Dataset</b> is the following,
but it contains no annotation(mask) files, because it is an image classification dataset.<br>
<pre>
./Brain Tumor Dataset
  ├─glioma
  │   ├─glioma1.png
...
  │   └─glioma3754.jpg
  │
  ├─meningioma
  │   ├─meningioma1.png
...
  │   └─meningioma2343.jpg
  │
  ├─no_tumor
  │   ├─no_tumpr1.jpg
...
  │   └─no_tumor1757.jpg
  │
  └─pituitary
       ├─pituitary1.png
...
       └─pituitary2706.jpg
</pre>
<b>Step 1</b><br>
We generated a 512x512 pixsels Grayscale PNG master images from all PNG and JPG files under 
<b>glioma</b>, <b>meningioma</b> and <b>pituitary</b> folders.
<br><br>
<b>Step 2</b><br>
We generated our own annotation (mask) files corresponding to the master PNG images 
by applying an inference (segmentation) method of
a pretrained FlexUNet model <a href="https://github.com/sarah-antillia/TensorFlow-FlexUNet-Image-Segmentation-BRISC2025-BrainTumor">
TensorFlow-FlexUNet-Image-Segmentation-BRISC2025-BrainTumor
</a> to all master images, without human annotation experts.
<br><br>
<b>Step 3</b><br>
We finally generated our ImageMask Dataset from the pairs of master image and the correspong mask generated above step,
by excluding all empty black masks and their corresponding images. 
<br><br>
<h3>
2.3 Train Sample Images and Masks
</h3>
<b>Train_sample images</b><br>
<img src="./projects/TensorFlowFlexUNet/Brain-Tumor-Unified-MRI/asset/train_images_sample.png" width="1024" height="auto">
<br>
<b>Train_sample_masks</b><br>
<img src="./projects/TensorFlowFlexUNet/Brain-Tumor-Unified-MRI/asset/train_masks_sample.png" width="1024" height="auto">
<br>
<h3>
3 Train TensorflowFlexUNet Model
</h3>
 We trained Brain-Tumor-Unified-MRI TensorflowFlexUNet Model by using the following
<a href="./projects/TensorFlowFlexUNet/Brain-Tumor-Unified-MRI/train_eval_infer.config"> <b>train_eval_infer.config</b></a> file. <br>
Please move to ./projects/TensorFlowFlexUNet/Brain-Tumor-Unified-MRI and run the following bat file.<br>
<pre>
>1.train.bat
</pre>
, which simply runs the following command.<br>
<pre>
>python ../../../src/TensorFlowFlexUNetTrainer.py ./train_eval_infer.config
</pre>
<hr>

<b>Model parameters</b><br>
Defined a small <b>base_filters=16</b> and a large <b>base_kernels=(11,11)</b> for the first Conv Layer of Encoder Block of 
<a href="./src/TensorFlowFlexUNet.py">TensorFlowFlexUNet.py</a> 
and a <b>large num_layers=8</b> (including a bridge between Encoder and Decoder Blocks).
<pre>
[model]
image_width    = 512
image_height   = 512
image_channels = 3
input_normalize = True
normalization  = False
num_classes    = 4
base_filters   = 16
base_kernels  = (11,11)
num_layers    = 8
dropout_rate   = 0.05
dilation       = (1,1)
</pre>

<b>Learning rate</b><br>
Defined a small learning rate.  
<pre>
[model]
learning_rate  = 0.00007
</pre>

<b>Loss and metrics functions</b><br>
Specified "categorical_crossentropy" and "dice_coef_multiclass".<br>
<pre>
[model]
loss           = "categorical_crossentropy"
metrics        = ["dice_coef_multiclass"]
</pre>
<b >Learning rate reducer callback</b><br>
Enabled learing_rate_reducer callback, and a small reducer_patience.
<pre> 
[train]
learning_rate_reducer = True
reducer_factor     = 0.4
reducer_patience   = 4
</pre>
<b>Early stopping callback</b><br>
Enabled early stopping callback with patience parameter.
<pre>
[train]
patience      = 10
</pre>
<b></b><br>
<b>RGB color map</b><br>
rgb color map dict for Brain-Tumor-Unified-MRI 1+3 classes.<br>
<pre>
[mask]
mask_file_format = ".png"
;Brain-Tumor-Unified-MRI 1+3
;                  Meningioma:blue, Glioma:green, Pituitary tumor:red      
rgb_map = {(0,0,0):0, (0,0,255):1, (0,255,0):2, (255,0,0):3,}       
</pre>
<b>Epoch change inference callbacks</b><br>
Enabled epoch_change_infer callback.<br>
<pre>
[train]
epoch_change_infer       = True
epoch_change_infer_dir   =  "./epoch_change_infer"
epoch_changeinfer        = False
epoch_changeinfer_dir    = "./epoch_changeinfer"
num_infer_images         = 6
</pre>
By using this epoch_change_infer callback, on every epoch_change, the inference procedure can be called
 for 6 images in <b>mini_test</b> folder. This will help you confirm how the predicted mask changes 
 at each epoch during your training process.<br> <br> 
<b>Epoch_change_inference output at starting (1,2,3)</b><br>
<img src="./projects/TensorFlowFlexUNet/Brain-Tumor-Unified-MRI/asset/epoch_change_infer_at_start.png" width="1024" height="auto"><br>
<br>
<b>Epoch_change_inference output at middle-point (13,14,15)</b><br>
<img src="./projects/TensorFlowFlexUNet/Brain-Tumor-Unified-MRI/asset/epoch_change_infer_at_middlepoint.png" width="1024" height="auto"><br>
<br>
<b>Epoch_change_inference output at ending (28,29,30)</b><br>
<img src="./projects/TensorFlowFlexUNet/Brain-Tumor-Unified-MRI/asset/epoch_change_infer_at_end.png" width="1024" height="auto"><br>

<br>
In this experiment, the training process was terminated at epoch 30.<br><br>
<img src="./projects/TensorFlowFlexUNet/Brain-Tumor-Unified-MRI/asset/train_console_output_at_epoch30.png" width="880" height="auto"><br>
<br>
<a href="./projects/TensorFlowFlexUNet/Brain-Tumor-Unified-MRI/eval/train_metrics.csv">train_metrics.csv</a><br>
<img src="./projects/TensorFlowFlexUNet/Brain-Tumor-Unified-MRI/eval/train_metrics.png" width="520" height="auto"><br>

<br>
<a href="./projects/TensorFlowFlexUNet/Brain-Tumor-Unified-MRI/eval/train_losses.csv">train_losses.csv</a><br>
<img src="./projects/TensorFlowFlexUNet/Brain-Tumor-Unified-MRI/eval/train_losses.png" width="520" height="auto"><br>
<br>
<h3>
4 Evaluation
</h3>
Please move to <b>./projects/TensorFlowFlexUNet/Brain-Tumor-Unified-MRI</b> folder,<br>
and run the following bat file to evaluate TensorflowFlexUNet model for Brain-Tumor-Unified-MRI.<br>
<pre>
>./2.evaluate.bat
</pre>
This bat file simply runs the following command.
<pre>
>python ../../../src/TensorFlowFlexUNetEvaluator.py  ./train_eval_infer.config
</pre>
Evaluation console output:<br>
<img src="./projects/TensorFlowFlexUNet/Brain-Tumor-Unified-MRI/asset/evaluate_console_output_at_epoch30.png" width="880" height="auto">
<br><br>Image-Segmentation-Brain-Tumor-Unified-MRI

<a href="./projects/TensorFlowFlexUNet/Brain-Tumor-Unified-MRI/evaluation.csv">evaluation.csv</a><br>
The loss (categorical_crossentropy) to this Brain-Tumor-Unified-MRI/test was low, and dice_coef_multiclass high as shown below.
<br>
<pre>
categorical_crossentropy,0.0101
dice_coef_multiclass,0.9957
</pre>
<br>
<h3>5 Inference</h3>
Please move to <b>./projects/TensorFlowFlexUNet/Brain-Tumor-Unified-MRI</b> folder<br>
,and run the following bat file to infer segmentation regions for images by the Trained-TensorflowFlexUNet model for Brain-Tumor-Unified-MRI.<br>
<pre>
>./3.infer.bat
</pre>
This simply runs the following command.
<pre>
>python ../../../src/TensorFlowFlexUNetInferencer.py ./train_eval_infer.config
</pre>
<hr>
<b>mini_test_images</b><br>
<img src="./projects/TensorFlowFlexUNet/Brain-Tumor-Unified-MRI/asset/mini_test_images.png" width="1024" height="auto"><br>
<b>mini_test_mask(ground_truth)</b><br>
<img src="./projects/TensorFlowFlexUNet/Brain-Tumor-Unified-MRI/asset/mini_test_masks.png" width="1024" height="auto"><br>
<hr>
<b>Inferred test masks</b><br>
<img src="./projects/TensorFlowFlexUNet/Brain-Tumor-Unified-MRI/asset/mini_test_output.png" width="1024" height="auto"><br>
<br>
<hr>
<b>Enlarged images and masks for  Brain-Tumor-Unified-MRI of 512x512 pixels</b><br>
As shown below, the inferred masks predicted by our segmentation model trained by the dataset appear similar to the 
ground truth masks, excepting the fourth case. The predicted <b>red</b> polygonal region  of that case was not only 
different from the <b>green</b> ground truth shape, but also this model failed to predict the correct tumor class. 
<br><br>
<b>class_color_map = {Meningioma:blue, Glioma:green, Pituitary tumor:red}</b>
<br>
<br>
<table>
<tr>
<th>Input: image</th>
<th>Mask (ground_truth)</th>
<th>Prediction: inferred_mask</th>
</tr>
<tr>
<td><img src="./projects/TensorFlowFlexUNet/Brain-Tumor-Unified-MRI/mini_test/images/meningioma478.png" width="320" height="320"></td>
<td><img src="./projects/TensorFlowFlexUNet/Brain-Tumor-Unified-MRI/mini_test/masks/meningioma478.png" width="320" height="auto"></td>
<td><img src="./projects/TensorFlowFlexUNet/Brain-Tumor-Unified-MRI/mini_test_output/meningioma478.png" width="320" height="auto"></td>
</tr>

<tr>
<td><img src="./projects/TensorFlowFlexUNet/Brain-Tumor-Unified-MRI/mini_test/images/meningioma1490.png" width="320" height="auto"></td>
<td><img src="./projects/TensorFlowFlexUNet/Brain-Tumor-Unified-MRI/mini_test/masks/meningioma1490.png" width="320" height="auto"></td>
<td><img src="./projects/TensorFlowFlexUNet/Brain-Tumor-Unified-MRI/mini_test_output/meningioma1490.png" width="320" height="auto"></td>
</tr>

<tr>
<td><img src="./projects/TensorFlowFlexUNet/Brain-Tumor-Unified-MRI/mini_test/images/glioma806.png" width="320" height="auto"></td>
<td><img src="./projects/TensorFlowFlexUNet/Brain-Tumor-Unified-MRI/mini_test/masks/glioma806.png" width="320" height="auto"></td>
<td><img src="./projects/TensorFlowFlexUNet/Brain-Tumor-Unified-MRI/mini_test_output/glioma806.png" width="320" height="auto"></td>
</tr>
<tr>
<td><img src="./projects/TensorFlowFlexUNet/Brain-Tumor-Unified-MRI/mini_test/images/glioma2356.png" width="320" height="auto"></td>
<td><img src="./projects/TensorFlowFlexUNet/Brain-Tumor-Unified-MRI/mini_test/masks/glioma2356.png" width="320" height="auto"></td>
<td><img src="./projects/TensorFlowFlexUNet/Brain-Tumor-Unified-MRI/mini_test_output/glioma2356.png" width="320" height="auto"></td>
</tr>
<tr>
<td><img src="./projects/TensorFlowFlexUNet/Brain-Tumor-Unified-MRI/mini_test/images/pituitary890.png" width="320" height="auto"></td>
<td><img src="./projects/TensorFlowFlexUNet/Brain-Tumor-Unified-MRI/mini_test/masks/pituitary890.png" width="320" height="auto"></td>
<td><img src="./projects/TensorFlowFlexUNet/Brain-Tumor-Unified-MRI/mini_test_output/pituitary890.png" width="320" height="auto"></td>
</tr>
<tr>
<td><img src="./projects/TensorFlowFlexUNet/Brain-Tumor-Unified-MRI/mini_test/images/pituitary2017.png" width="320" height="auto"></td>
<td><img src="./projects/TensorFlowFlexUNet/Brain-Tumor-Unified-MRI/mini_test/masks/pituitary2017.png" width="320" height="auto"></td>
<td><img src="./projects/TensorFlowFlexUNet/Brain-Tumor-Unified-MRI/mini_test_output/pituitary2017.png" width="320" height="auto"></td>
</tr>
</table>
<hr>
<br>
<h3>
References
</h3>
<b>1. TensorFlow-FlexUNet-Image-Segmentation-Crystal-Brain-Tumor-Consolidated-MRI</b><br>
Toshiyuki Arai <br>
<a href="https://github.com/sarah-antillia/TensorFlow-FlexUNet-Image-Segmentation-Brain-Tumor-Consolidated-MRI">
https://github.com/sarah-antillia/TensorFlow-FlexUNet-Image-Segmentation-Crystal-Brain-Tumor-Consolidated-MRI
</a>
<br>
<br>
<b>2. TensorFlow-FlexUNet-Image-Segmentation-Crystal-Clean-Brain-Tumor</b><br>
Toshiyuki Arai <br>
<a href="https://github.com/sarah-antillia/TensorFlow-FlexUNet-Image-Segmentation-Crystal-Clean-Brain-Tumor">
https://github.com/sarah-antillia/TensorFlow-FlexUNet-Image-Segmentation-Crystal-Clean-Brain-Tumor
</a>
<br>
<br>
<b>3. TensorFlow-FlexUNet-Image-Segmentation-Figshare-BrainTumor</b><br>
Toshiyuki Arai <br>
<a href="https://github.com/sarah-antillia/TensorFlow-FlexUNet-Image-Segmentation-Figshare-BrainTumor">
https://github.com/sarah-antillia/TensorFlow-FlexUNet-Image-Segmentation-Figshare-BrainTumor
</a>
<br>
<br>
<b>4. TensorFlow-FlexUNet-Image-Segmentation-BRISC2026-Brain-Tumor</b><br>
Toshiyuki Arai <br>
<a href="https://github.com/sarah-antillia/TensorFlow-FlexUNet-Image-Segmentation-BRISC2026-Brain-Tumor">
https://github.com/sarah-antillia/TensorFlow-FlexUNet-Image-Segmentation-BRISC2026-Brain-Tumor
</a>
<br>
<br>
<b>5. TensorFlow-FlexUNet-Image-Segmentation-BRISC2025-BrainTumor</b><br>
Toshiyuki Arai <br>
<a href="https://github.com/sarah-antillia/TensorFlow-FlexUNet-Image-Segmentation-BRISC2025-BrainTumor">
https://github.com/sarah-antillia/TensorFlow-FlexUNet-Image-Segmentation-BRISC2025-BrainTumor
</a>
<br>
<br>
<b>6. TensorFlow-FlexUNet-Image-Segmentation-Brain-Tumor-MRI </b><br>
Toshiyuki Arai <br>
<a href="https://github.com/sarah-antillia/TensorFlow-FlexUNet-Image-Segmentation-Brain-Tumor-MRI">
https://github.com/sarah-antillia/TensorFlow-FlexUNet-Image-Segmentation-Brain-Tumor-MRI
</a>
<br>
<br>
<b>7. TensorFlow-FlexUNet-Image-Segmentation-Model</b><br>
Toshiyuki Arai <br>
<a href="https://github.com/sarah-antillia/TensorFlow-FlexUNet-Image-Segmentation-Model">
https://github.com/sarah-antillia/TensorFlow-FlexUNet-Image-Segmentation-Model
</a>
<br>
<br>
