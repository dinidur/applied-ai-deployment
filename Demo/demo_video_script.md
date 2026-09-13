# Demo video — recording script

**Target length: 7 minutes** (the brief allows 5–10). Every rubric area gets
screen time, in the order a grader marks them.

Record with OBS Studio or the Xbox Game Bar (`Win + G`). 1080p, system audio
plus microphone. Do one take per section rather than one take for the whole
thing — it is far faster to re-record 40 seconds than 7 minutes.

## Before you press record

- [ ] Backend running: `cd Backend && python app.py`
- [ ] Frontend running: `python Frontend/app.py`
- [ ] Browser at `http://127.0.0.1:7860`, zoom 100%, one tab only
- [ ] Notebook open at `Script/paddy-disease-classific.ipynb`, outputs visible
- [ ] `Docs/` open in a file explorer window
- [ ] Pick **three real leaf photos** in advance: one obvious (dead heart or
      healthy), one hard (blast), one you expect to fail. Keep them on the
      desktop so you are not hunting for files on camera.
- [ ] Close chat apps and notifications

---

## 0:00 – 0:35 · Who and what

> "Hello, I am Dinidu. This is my Milestone Project 3 capstone: a rice leaf
> disease classifier. A farmer takes one photo of a leaf, and the system names
> which of ten conditions it is, and shows how sure it is."

**On screen:** slide 1 of `Docs/slides.pdf`.

## 0:35 – 1:20 · The problem *(rubric: problem, 10 pts)*

> "The name of the disease decides the action. A fungus needs a spray. A virus
> needs no spray at all — the farmer has to pull out the sick plants instead.
> So a wrong name means wasted money and a lost harvest. Today a farmer asks a
> neighbour, waits days for an extension officer, or asks the shop that sells
> the chemical. None of those is fast and neutral."

**On screen:** slides 2 of `Docs/slides.pdf`.

## 1:20 – 2:10 · The data *(rubric: dataset, 10 pts)*

> "The data is Paddy Doctor, a public dataset from Tamil Nadu. I used the Kaggle
> version: 10,407 labelled images in ten classes. Two things about it mattered.
> First, the Kaggle test folder has no labels, so I could not use it to measure
> anything — I cut my own test set out of the labelled data with a stratified
> 70/15/15 split. Second, the classes are 5.2 times out of balance: 1,764
> healthy images against 337 bacterial panicle blight."

**On screen:** slides 3 and 4, then scroll the notebook's class-distribution
chart.

## 2:10 – 3:10 · Pipeline and model *(rubric: pipeline 10 + model 25 — the biggest block, do not rush it)*

> "The pipeline is five steps: read, convert to RGB, resize to 224 by 224, scale
> to zero-one, add a batch axis. The same five run in training and in the API.
> Augmentation runs on the training set only — my earlier version augmented the
> validation set too, and the validation curve was meaningless because of it.
>
> The model is a CNN I wrote from scratch. Six convolution blocks, each one
> convolution plus batch normalisation plus max pooling, then global average
> pooling and a dense layer. 720,714 parameters.
>
> This is worth showing." *(scroll to the GlobalAveragePooling markdown cell)*
> "My first version used Flatten. That gave 93,312 features and put 11.9 million
> parameters — 99.9 percent of the model — into one dense layer, and the
> starting loss was 6.97 instead of about 2.3. Global average pooling fixed it
> and made the model sixteen times smaller."

**On screen:** notebook, architecture cells; then slides 5 and 6.

## 3:10 – 4:20 · Training and experiments *(rubric: model complexity, tuning)*

> "Adam, batch size 32, thirty epochs, dropout, and class weights from 0.59 to
> 3.09 so the rare diseases are not ignored. Three callbacks: checkpoint on
> validation accuracy, early stopping, and learning-rate reduction.
>
> The learning rate dropped four times, and each drop is followed by a jump in
> the curve. And here is something honest about this run" *(point at the
> curves)* "— early stopping never triggered. The best validation loss came at
> epoch 29 of 30. Training ended because it hit the epoch limit, not because it
> finished. The model was still improving. So my 0.823 is a floor, not a
> ceiling.
>
> Every configuration I tried is logged in `experiments/experiments.csv`, with
> why each one was rejected."

**On screen:** notebook training cell and curves, then `experiments/README.md`.

## 4:20 – 5:30 · Results *(rubric: evaluation, 15 pts)*

> "On 1,562 test images the model never saw: 83.2 percent accuracy, macro F1
> 0.823, weighted F1 0.835. Macro F1 is the number that matters here, because
> accuracy can hide a failure on the rare classes.
>
> And it did not fail on them — the three rarest classes score 0.848 to 0.869,
> above the macro average. The class weights worked.
>
> The weak point is downy mildew: recall 0.903 but precision only 0.486. The
> model predicted it 173 times and was wrong 89 of those. It became the safe
> guess for any unclear leaf — that is the cost of the class weights. The
> biggest single error is 33 blast images called downy mildew."

**On screen:** slides 9, 10 and 11; then the confusion matrix in the notebook.

## 5:30 – 6:40 · Live demo *(rubric: deployment, 20 pts — the second biggest block)*

Do this **live in the browser**, not on slides.

> "The frontend is a Gradio single-page app. It holds no model — it posts the
> image to a Flask REST API, and the header shows whether that backend is up."

1. Upload the **obvious** photo. Read the class and confidence aloud.
2. Open "All ten class probabilities" — say that the full distribution is
   returned, not just the winner.
3. Upload the **hard** photo. Point at the ranked top three.
4. Upload the **weak** one and show the low-confidence warning.

> "Below 55 percent it stops and asks for a better photo instead of presenting
> a weak guess as a fact."

5. Switch to the **Batch** tab, drop in five photos, run, show the CSV export.
6. Optional, 10 seconds: `curl -F "file=@leaf.jpg" http://127.0.0.1:5000/predict`
   in a terminal to prove the API is real and independent of the UI.

## 6:40 – 7:00 · Close *(rubric: docs, 10 pts)*

> "Everything is documented: a README, and five documents in the Docs folder —
> problem statement, solution design, dataset notes, evaluation report, and
> these slides. Next step is transfer learning: the published benchmark on this
> dataset reaches 97.5 percent F1 with a pretrained ResNet, so there is clear
> headroom. Thank you."

**On screen:** the `Docs/` folder, then slide 14.

---

## If you are short of time

Cut in this order — the rubric weights tell you what is safe to lose:

1. The `curl` demo (10 s)
2. The pipeline detail at 2:10 (30 s)
3. The batch tab (20 s)

**Never cut** the live single-image demo or the results section. Deployment is
20 points and evaluation is 15; together they are more than a third of the mark.

## After recording

- [ ] Watch it once at 2× to catch dead air and a mispronounced number
- [ ] Save as `Demo/demo.mp4`
- [ ] Confirm it plays from the shared Drive folder in a private browser window
