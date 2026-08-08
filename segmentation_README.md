# conformal prediction for leaf lesion segmentation

This repo is a leaf lesion segmentation project with conformal prediction attached to the
predicted mask.

The setup is a small U-Net trained from scratch, with the conformal piece doing dilation
and erosion on the mask itself. The point is to push the conformal idea past labels and
into pixel regions, using a small image dataset and a mask-level uncertainty interval.

## whats going on here

Most plant disease work is classification: a photo goes in and a class or severity comes
out. This one predicts a mask instead, so the output is the diseased region on the leaf.
Then the conformal part turns that mask into a set of valid outer and inner bounds.

A normal conformal procedure builds a set that contains the true label with a target
coverage level. Here there is no label, so the calibration is done on a region of pixels.
The main move is to grow the predicted lesion mask outward until it contains the real lesion
for the chosen coverage level. That radius becomes the nonconformity score for the image.
The same logic can be run backwards with erosion, producing an inner mask that stays inside
its true lesion area. The gap between the two is a calibrated interval on lesion size.

## data

1291 real apple leaf photos with actual pixel level lesion masks, not made up, from plant
pathology 2020. 592 scab, 622 rust, 91 with both diseases, 515 healthy with no lesion.
mixed scab, rust and both together into one lesion vs no lesion task since i dont care
what disease it is here, just where its diseased. healthy leaves added in as negative
examples.

train 1005, calib 225, test 225.

## model

small unet, three levels down, skip connections, built from scratch, base channel width
12, about 270k params. loss is bce plus dice loss added together, bce alone is bad here
since most leaf pixels arent lesion pixels so a model predicting nothing everywhere still
scores ok on bce without learning anything, dice fixes that.

16 epochs, 96x96 images, cpu only, about 25 minutes. test iou comes out to 0.33. not a
great number, a small model trained quickly, keeping it visible on purpose since the
conformal part below has to work with a real mediocre model, not a cherrypicked good one.

## results

calibrated outer dilation radius: 24 pixels
calibrated inner erosion radius: 4 pixels

outer coverage on test set (true lesion fits inside outer bound): 0.902
inner coverage on test set (inner bound fits inside true lesion): 0.973
both bounds valid together, the actual severity interval: 0.876

average severity interval width: 0.60 (fraction of leaf area)
average true lesion area: 0.0136 (fraction of leaf area)

outer coverage lands right on the 90 percent target, the calibration is doing what its
supposed to do. the interval width is the honest part though, 0.60 means the gap between
inner and outer bound covers 60 percent of the leaf on average, against a true lesion that
only covers about 1.4 percent. roughly 40 times wider than what its bounding.

the guarantee is real, checked it empirically, it holds. its just a loose guarantee,
because the underlying model (0.33 iou) isnt spatially precise, so a chunk of calibration
images need a big dilation radius to catch the true lesion and that drags the calibrated
radius up for everyone. better base model, tighter interval, same conformal math either
way. the coverage guarantee doesnt care how good your model is, just that you calibrated
it right. valid and useful are two different things and this project makes that gap
pretty visible instead of hiding it behind a good iou number.

see `leaf_segmentation_conformal.ipynb` for the pictures, they make this a lot more
obvious than the numbers alone, the outer bound basically swallows most of the leaf in
most examples.

## part two, unet vs a from scratch vision transformer

added a second encoder to test a real question instead of just comparing architectures
for the sake of it. cnns have locality built in, a conv only looks at a small
neighborhood at a time. attention has no such bias, every patch looks at every other
patch from layer one, which is supposed to help with scattered or multi part lesions.
but attention also usually needs a lot more data to learn well without pretraining,
which is the well known counter argument, and this dataset only has about a thousand
training images. so the actual question is which effect wins here.

built a small vit style encoder from scratch, patch embedding via unfold plus a linear
layer, hand written scaled dot product attention (query key value projections, softmax,
multi head), learned position embeddings, same upsampling decoder as the unet. trained
on the exact same splits, same loss, same 16 epoch budget.

results, same conformal procedure applied to both:

| | unet (cnn) | vit (attention) |
|---|---|---|
| test iou | 0.3307 | 0.0816 |
| calibrated outer radius | 24px | 48px |
| outer coverage | 0.902 | 0.893 |
| avg interval width | 0.60 of leaf | 0.85 of leaf |
| coverage on "both" (scattered) | 0.818 | 0.727 |
| width on "both" (scattered) | 0.688 | 0.757 |

The CNN is ahead by a wide margin overall, roughly 4x on IoU. That lines up with the
small-data view of transformers: they need more data than a CNN when there is no
pretraining to lean on. Both models end up near the 90 percent coverage target, because the
conformal part is calibrated to that target rather than the raw model quality. The ViT still
needs a much larger radius and a much wider interval to get there.

The part that did not line up with the original idea is the scattered class. The transformer
was expected to help with those thin, spread-out patterns, but it is worse there than the
U-Net, with 0.727 coverage against the 90 percent target. That is the part that is more
useful to say plainly than to smooth over.

One real edge case showed up in the check: some ViT predictions come out empty. A mask with
no predicted pixels can never be forced to contain a true lesion just by dilating it, so
that scenario has an infinite nonconformity score in this setup. The calibration check
showed only 2 of 225 calibration images do this, and the reported radius stays the same
when the search cap is increased. So the reported value is not a side effect of the cap,
but the empty-mask path is still a structural limitation of the dilation method.

## a mistake worth keeping in

The first pass used max_radius=15 in the dilation search. That looked generous enough for
an image of 96 pixels, but it was not. About a fifth of the calibration images needed more
than 15 pixels of dilation. Their true nonconformity scores were being clipped at 15, so
qhat was no longer the calibration value it was supposed to be. The outer bound then went
below the intended 90 percent coverage. Raising the cap to 48 fixes the calibration, and
that is the version reported here.

## limitation worth naming

dilation as a way to measure "how wrong is this mask" works fine for lesions that are
roughly blob shaped. its a worse fit for thin, scattered, or branching lesion patterns,
since growing a circle outward isnt really the natural way to describe how far off a thin
curved shape is. some of the rust examples in the dataset are small scattered spots rather
than one blob, and those are probably driving the calibrated radius up the most. a
nonconformity score based on a distance transform between mask boundaries would probably
handle that better, didnt build that version here though.

## setup

```
pip install -r requirements.txt
```

point `DATA_ROOT` in `leaf_segmentation_conformal.py` at a local clone of
[neeek2303/Leaf-diseases-segmentation](https://github.com/neeek2303/Leaf-diseases-segmentation),
or just clone it into a `leafseg` folder next to the script, thats what the path assumes
by default.

```
python3 leaf_segmentation_conformal.py
```

## where the ideas came from

dataset: neeek2303/Leaf-diseases-segmentation, built on the plant pathology 2020 apple
leaf dataset.

conformal for segmentation: adapted from how recent medical imaging papers handle this,
miccai 2025 had a paper on conformal prediction for binary segmentation, theres also a
february 2026 paper (compass) doing something similar for cases where what matters is a
derived quantity like organ size rather than raw pixel accuracy, which is basically the
same situation as lesion area here.
