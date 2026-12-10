# Answer key — Plant Leaf CNN notebook

Try first, then check. Exercises that depend on your run explain how to get the result.

## Chapter 1 — Setup
1. So the notebook, training script, tests and app use identical image loading / resizing / model code; otherwise the app could preprocess differently from training.
2. The repository could change later; a pinned commit means everyone downloads exactly the same files (reproducibility).
3. The model would receive inputs of a different scale/shape or distribution than in training, so predictions would be wrong or the code would crash.

**Exercise:** the `git_sha1` column. A checksum proves the file is byte-for-byte what the dataset authors published (no corruption, no tampering).

## Chapter 2 — Images and tensors
1. `(32, 128, 128, 3)`.
2. Each channel value is an integer 0–255, which fits exactly in one unsigned byte; it is compact (1 byte vs 4 for float32).
3. `[0,0,0]` is black; `[255,255,255]` is white.

**Exercise:** `np.asarray(img).reshape(-1, 3).mean(axis=0)` for each image. Typically the green channel is clearly lower (and red relatively higher) for late-blight leaves because brown/black lesions replace green tissue.

## Chapter 3 — Dataset
1. The model might learn background or lighting cues that correlate with a class in this dataset, instead of the disease itself, and fail on other backgrounds.
2. Not really: 45 % / 55 % is mild. Accuracy is still meaningful; we additionally report per-class recall.
3. Examples: cluttered backgrounds (soil, other leaves), several leaves per photo, uneven sunlight/shadows, blur, different camera angles and distances.

**Exercise:** the `Day` images are greenhouse photos of the same leaf taken on different days of disease progression — exactly the kind of related images that must stay in the same split.

## Chapter 4 — Splitting
1. Photos of the same leaf would appear in both train and test; the model can recognise that particular leaf (shape, position, background), so the test measures memory instead of generalisation.
2. Distance 0: the two hashes are identical — practically the same picture. 32: half the bits differ — what you expect for unrelated images.
3. To keep the class balance similar in every split (stratification) — each class contributes ≈70/15/15 % of its own images.

**Exercise:** `(splits_df.groupby("group").size() > 1).sum()` gives the number of multi-image groups; `splits_df.groupby("group")["path"].transform("size").gt(1).mean()` gives the share of images in such groups (roughly 80 % in our run — related images are the norm, not the exception).

## Chapter 5 — Resizing and normalisation
1. The weights of each layer are created for a fixed input shape (and batches must be rectangular tensors).
2. Then it is saved with the model and applied automatically everywhere the model is used (training, evaluation, app) — it cannot be forgotten or done differently.
3. 128 × 128 × 3 = 49 152.

**Exercise:** float32 needs 4× the memory (≈480 MB instead of ≈120 MB for the training set). uint8 is enough to store pixels exactly; conversion to float happens per batch.

## Chapter 6 — Augmentation
1. We want to measure performance on real, unmodified images; random changes would make the evaluation noisy and not representative of real inputs.
2. E.g. strong colour shifts that turn brown lesions green (could change the visible "label"), cropping that removes the lesions, or extreme distortions.
3. The network never sees exactly the same pixels twice, so memorising images is useless; it must learn features that survive flips, rotations and zoom.

**Exercise:** with `RandomRotation(0.5)` (up to ±180°) leaves appear upside down at arbitrary angles with large empty corners — still plausible for a single leaf, but corner filling artefacts become very visible.

## Chapter 7 — Convolution
1. 3 × 3 × 3 = 27 weights (+1 bias). On a 32-channel input: 3 × 3 × 32 = 288 weights (+1 bias).
2. (64 − 3)/1 + 1 = 62 → 62 × 62.
3. It keeps the maximum of each (2×2) window, halving height and width; it has 0 parameters.

**Exercise:** 64 × (3·3·32) + 64 = 18 432 + 64 = **18 496**. Check: `keras.layers.Conv2D(64, (3, 3)); layer.build((None, 64, 64, 32)); layer.count_params()`.

## Chapter 8 — Building the CNN
1. Spatial size shrinks after pooling, so we can afford more channels; deeper layers need to represent more kinds of (more complex) patterns.
2. 8·8·128 = 8 192 inputs → 8 192 × 64 + 64 = **524 352** parameters.
3. Softmax divides each exponentiated score by the sum of all exponentiated scores, so the outputs are positive and add up to exactly 1.

**Exercise:** first conv: 16 × 27 + 16 = 448. Total for `(16, 32, 64, 64)`: 448 + 4 640 + 18 496 + 36 928 + (64·64+64 = 4 160) + 130 = **64 802** (about 4× fewer than 249 218).

## Chapter 9 — Learning
1. Labels are integers (0 or 1) rather than one-hot vectors ([1,0] / [0,1]).
2. The same filter weights are used at every position; each position contributes to the loss, so by the chain rule the total gradient is the sum of the contributions.
3. It multiplies the learning rate by a factor (0.5) when the validation loss has not improved for `patience` epochs; smaller steps help settle into a minimum instead of bouncing around it.

**Exercise:** L = −log(0.3) ≈ **1.204**. The model gave the wrong class 70 % — a fairly confident mistake (loss > log 2 ≈ 0.693 means the true class got < 50 %).

## Chapter 10 — Training
1. Training accuracy is measured on augmented images with dropout active (harder), and averaged during the epoch while weights were still improving; validation uses clean images with dropout off.
2. The weights of the epoch with the lowest validation loss.
3. Each image passes through millions of multiply-adds in the conv layers (≈0.4 GFLOP per image forward), vs ~2 000 for the churn ANN.

**Exercise:** `history.history["learning_rate"]` lists the learning rate per epoch; a drop from 0.001 to 0.0005 marks the epoch where ReduceLROnPlateau acted (if it did — it only acts after 2 epochs without improvement).

## Chapter 11 — Evaluation
1. Row "Late blight" (actual), column "Healthy" (predicted): bottom-left cell.
2. A missed infection can spread to other plants and destroy a crop; a false alarm only costs an extra inspection.
3. Lab-style images with uniform backgrounds and shared capture conditions make the test set very similar to the training set (domain shift to real fields is not measured).

**Exercise:** with `cm = results["test"]["confusion_matrix"]`: precision = cm[1][1] / (cm[0][1] + cm[1][1]); recall = cm[1][1] / (cm[1][0] + cm[1][1]).

## Chapter 12 — Feature maps
1. Every max-pooling layer halves height and width.
2. The filter's pattern does not occur anywhere in the image (all responses were ≤ 0 and ReLU set them to 0).
3. conv1 works directly on pixels with a 3×3 receptive field (local edges/colours, so the leaf is still recognisable); conv4 neurons summarise large regions after three poolings, giving abstract, coarse maps.

**Exercise:** use `plot_feature_maps(model, X_test[i], conv_layers)` with `i` from `wrong`. Often the misleading features are visible — e.g. a dark shadow activating "lesion" maps on a healthy leaf.

## Chapter 13 — Mistakes
1. Metrics hide *why* errors happen; looking reveals data problems (blur, mislabels, unusual lighting) and the kinds of input the model cannot handle.
2. The model is wrong *and* unaware of it — confidence alone cannot be trusted as a safety check for such cases.
3. Softmax always distributes 100 % over the known classes; there is no "none of these" option, and unfamiliar images can still produce high confidence.

**Exercise:** `i = np.where(y_test == 0)[0][np.argmax(proba["test"][y_test == 0, 1])]`, then `plt.imshow(X_test[i])`. Look for dark spots, shadows, curled edges or discoloration that mimic lesions.

## Chapter 14 — Saving and inference
1. The model outputs only numbers by position; the mapping says position 0 = Healthy, 1 = Late blight (and which is a disease). Keeping it in a file avoids silently swapped labels.
2. The model would reject the input (wrong shape) — Keras raises an error for a different input size.
3. Rescaling(1/255) is the model's first layer, so it is applied inside the model.

**Exercise:** the model will still answer "Healthy" or "Late blight" — even for a cat photo — because it only knows those two classes. Its confidence is not evidence that the image is a tomato leaf.
