# Cassava Leaf Disease Classification

Deep learning project for classifying cassava leaf images into five disease/health categories. The project studies the MobileNetV2 approach from **“Less is More: Lighter and Faster Deep Neural Architecture for Tomato Leaf Disease Classification”** on a different dataset: Cassava Leaf Disease Classification.

## Dataset

- **Source:** [Cassava Leaf Disease Classification on Kaggle](https://www.kaggle.com/competitions/cassava-leaf-disease-classification)
- **Task:** Five-class image classification
- **Classes:** Cassava Bacterial Blight (CBB), Cassava Brown Streak Disease (CBSD), Cassava Green Mottle (CGM), Cassava Mosaic Disease (CMD), and Healthy
- **Split:** stratified 60% training, 20% validation, and 20% test, using random seed 42
- **Split sizes:** 12,838 training, 4,279 validation, and 4,280 test images (21,397 total)

The dataset is not stored in this repository. Download it from Kaggle and attach it as an input when running the Kaggle notebooks. The preprocessing notebook writes the processed images and split CSV files to its output; attach that output to the training, baseline, and evaluation notebooks as well.

## Method

Preprocessing resizes images to 256 × 256 and applies CLAHE in the Lab color space (7 × 7 grid, clip limit 3). Training augmentation applies random rotation, translation, and horizontal flipping to training images only; validation and test images are not augmented.

The main model uses an ImageNet-pretrained MobileNetV2 backbone with a classification head and five output classes. Training has two stages: an 8-epoch frozen-backbone warm-up, then fine-tuning of the last 50 backbone layers. Early stopping and learning-rate reduction use validation accuracy. The test set is used for final reporting.

This is an adaptation of the paper, not an exact reproduction: the dataset and number of output classes differ, and our training schedule and augmentation pipeline have project-specific changes. In the report, explain these differences and compare results with the paper carefully because the datasets are different.

## Latest recorded results

The latest saved MobileNetV2 test report in `results/cassava_run_last_try/` records:

- **Test accuracy:** 81.19%
- **Macro F1:** 66.81%
- **Test samples:** 4,280

See `test_classification_report.csv`, `test_metrics.json`, and `test_confusion_matrix.png` for per-class metrics and the confusion matrix. Training curves and epoch history are in `training_curves.png` and `training_history.csv`.

These are the recorded results for this experiment, not a claim that the paper's results were reproduced. The test set has been evaluated during more than one project experiment; avoid using it for further model selection, and describe this limitation honestly in the report.

## Repository layout

```text
paper/       Research paper
data/        Dataset source and notes (raw dataset is not included)
notebooks/   Exploration, preprocessing, model, baseline, and evaluation notebooks
src/         Python model, preprocessing, training, baseline, and evaluation files
results/     Recorded metrics, reports, plots, and model output artifacts
```

## Running the project

The current notebooks and scripts are configured for Kaggle paths and Kaggle's GPU environment. Run them in Kaggle with the Cassava competition data and the preprocessing output attached as notebook inputs. Install the required packages in the notebook environment if they are not already available: TensorFlow/Keras, OpenCV, Albumentations, scikit-learn, pandas, NumPy, Matplotlib, and tqdm.

### 1. Explore and preprocess the data

1. Open `notebooks/1_data_exploration.ipynb` and run it with the Kaggle competition data attached.
2. Open `notebooks/2-preprocessing.ipynb` and run its cells. It creates `train_split.csv`, `val_split.csv`, `test_split.csv`, and a `processed/` image directory in the notebook output.
3. Save a Kaggle notebook version so this output can be attached as an input to the following notebooks.

### 2. Configure and train MobileNetV2

1. Attach the preprocessing notebook output to the Kaggle environment where the training script will run.
2. In `src/model.py`, set `BASE_DIR` to the attached Kaggle input directory that contains the three split CSVs and `processed/` directory. `IMAGE_DIR` should point to that `processed/` directory.
3. Run `src/train.py` in an environment where `src/` is on the Python import path. It reads only the training and validation splits and saves the best checkpoint, history, and curves under `/kaggle/working/cassava_run` by default. To change the output directory, set `CASSAVA_OUTPUT_DIR` before running. The training code is maintained in `src/train.py`; there is no separate training notebook.

Example from the repository root in a compatible Kaggle environment:

```bash
python src/train.py
```

### 3. Train the baseline

Attach the same preprocessing output and run `notebooks/5_baseline.ipynb` (or `src/baseline.py`) in Kaggle. It trains a custom CNN on the same split and saves its checkpoint and training outputs in `/kaggle/working`. The evaluation code expects this checkpoint to be available as an input.

### 4. Evaluate

After model selection is finished, attach the saved MobileNetV2 checkpoint, baseline checkpoint, and preprocessing output to `notebooks/6-evaluation.ipynb` and run the evaluation. The final test report should be produced once after decisions are complete. `src/evaluate.py` provides the MobileNetV2 test evaluation script; configure its dataset and checkpoint paths for the Kaggle input locations before running it.

## Reproducibility and limitations

- The notebooks and scripts use seed 42 for the project split and training randomness.
- Results can vary with hardware, library versions, and nondeterministic GPU operations.
- Raw data is excluded because of its size; users need Kaggle access and must attach the data themselves.
- The main training implementation is maintained in `src/train.py`.
- No `requirements.txt` is currently provided. Package versions should be recorded before claiming a fully reproducible environment.

## References

- Research paper: `paper/research_paper.pdf`
- Dataset: [Kaggle Cassava Leaf Disease Classification](https://www.kaggle.com/competitions/cassava-leaf-disease-classification)
