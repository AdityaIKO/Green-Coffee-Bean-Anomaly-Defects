To the Editor\
Smart Agricultural Technology

Dear Editor,

Please consider the enclosed manuscript, "{{TITLE}}", for publication in Smart Agricultural Technology as a
research article.

Image-based defect detection for green coffee is usually reported with accuracies close to 100%, measured on
a test split of the same dataset that the model was trained on. Cooperatives and laboratories that adopt such a
model use it on their own beans and cameras. The manuscript measures what happens in that step. We built a
cross-dataset benchmark from six public green coffee datasets (37,766 bean crops) with a shared label map based
on SNI 01-2907-2008 and leak-free splits, and trained eight backbone settings, from ResNet-50 to frozen and
fine-tuned DINOv2 and CLIP, on each dataset and tested them on the others.

The main findings are:

- Balanced accuracy in the normal-versus-defect task fell by 21 to 32 points on an unseen dataset. Frozen
  foundation features transferred as well as a fine-tuned Swin-T, but no backbone removed the drop.
- Factor tests traced part of the drop to a background cue in one dataset and to different label definitions
  in another, and the audit found leaking published splits in two datasets.
- About 25 labelled beans per class were enough to recover 95% of in-dataset accuracy on two of four targets;
  the others needed 150 or more. We therefore state the result as a check that a user can run before trusting
  a public model.
- Conformal intervals for the SNI defect value of a lot held their coverage within a dataset but not after
  the shift, and a field check on 900 photos with real lot grades showed that a frozen model ranks lots by
  grade but overestimates their defect level.

The work fits the journal's scope on primary product sorting or grading and product quality assessment within
the farm gate. All analyses use public data; code, split files, the label map and per-run results will be
deposited in a public repository.

The manuscript has not been published and is not under consideration elsewhere. The author declares no
competing interests. A supplementary file and the highlights are provided as separate files.

Yours sincerely,

Aditya Wahyu Wijanarko\
[TO FILL: department and full postal address]\
Universitas Gadjah Mada, Yogyakarta, Indonesia\
wijanarko.adityawahyu@gmail.com
