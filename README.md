# Currency Note Recognition

A Streamlit app that recognises Afghan Afghani and Pakistani Rupee banknotes from a photo and shows the currency, the value and the model's confidence. Built for people who handle both currencies, such as traders and travellers near the Afghanistan and Pakistan border.

## Live Demo

https://currency-note-recognition.streamlit.app

## Tech Stack

- PyTorch and torchvision (MobileNetV2 fine tuned from ImageNet weights)
- Streamlit for the web app (upload, camera and sample images)
- scikit-learn for the evaluation metrics
- pytest for tests

## Getting Started

```bash
git clone https://github.com/Qasim00760/currency-note-recognition.git
cd currency-note-recognition
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt
streamlit run app.py
```

The trained model is already in `models/model.pth`, so the app runs without training.

To train again:

```bash
python train.py --arch mobilenet_v2                                   # 75/25 holdout evaluation
python train.py --arch resnet50                                       # same split, for comparison
python train.py --arch mobilenet_v2 --full --out models/model.pth     # final model on all images
pytest
```

## Environment Variables

None. The app loads the model from the repository and calls no external API. `.env.example` is included and explains this.

## Screenshots

![App predicting a PKR 1000 note](docs/screenshots/app.png)

## Dataset

[AfPak Currency Recognition Dataset](https://www.kaggle.com/datasets/musahassanjalili/afghani-and-pkr-banknotes-dataset) by Musa Hassan Jalili, CC BY 4.0. It has 263 scans of the front and back of 13 notes:

| Currency | Notes | Images |
|---|---|---|
| Afghani | 10, 20, 50, 100, 500, 1000 | 67 |
| PKR | 10, 20, 50, 100, 500, 1000, 5000 | 196 |

The classes are uneven. AFN 500 has only 2 images and AFN 50 has 6, while PKR 1000 has 50.

## Model and Results

Both models were fine tuned for 20 epochs with AdamW (backbone 3e-4, new head 3e-3), cosine schedule, class weighted loss and label smoothing. Labels are read from the folder names, so the class mapping always matches the files.

To limit overfitting on so few images, every training image is placed at a random size and position on a random background, then rotated, warped, blurred and colour shifted. This also makes the clean scans look more like phone photos.

Results on the same stratified holdout of 65 images (at least one per class):

| Model | Accuracy | Macro F1 | Size | Training time (CPU) |
|---|---|---|---|---|
| MobileNetV2 | 100% | 1.00 | 9 MB | 4 min |
| ResNet50 | 100% | 1.00 | 94 MB | 12 min |

Both models scored the same, so the app uses MobileNetV2: it is ten times smaller and predicts in about 16 ms on a CPU. The shipped model was then retrained on all 263 images.

Limits: the test set is small and comes from the same scanner as the training set, so expect lower accuracy on phone photos with busy backgrounds or folded notes. The app warns when confidence is below 50%.

## Project Structure

```
app.py               Streamlit app
train.py             training and evaluation
dataset/             Afghani/ and PKR/, one folder per note, Front and Back inside
models/model.pth     trained MobileNetV2 with class names
models/*.json        training history and holdout metrics
utils/data.py        dataset discovery, label mapping, transforms
utils/model.py       model building, loading and prediction
tests/               pytest tests
```
