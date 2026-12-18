# CodeClassify

A command-line tool that reads a Stack Overflow question and predicts which
language it is about: **C#, Java, JavaScript or Python**.

It uses a bag-of-words or TF-IDF text representation and multinomial logistic
regression, written from scratch in C++20 with only the standard library.

```
$ ./build/codeclassify predict models/model.txt "How can I convert a pandas dataframe to a numpy array?"

Prediction: Python

C# 14.3792%
Java 11.7984%
JavaScript 28.0737%
Python 45.7488%
```

## Requirements

- Linux
- GCC with C++20 support (GCC 10 or newer)
- GNU Make

## Quick start

```sh
tar -xkf data/data.tar.gz -C data train test   # extract the dataset (once)
mkdir -p models                                # folder for trained models
make test                                      # build and run the unit tests
make                                           # build build/codeclassify

./build/codeclassify train data models/model.txt
./build/codeclassify test models/model.txt data
./build/codeclassify predict models/model.txt "Why does my ArrayList throw ConcurrentModificationException?"
./build/codeclassify help                      # short guide to all commands
```

## Browser GUI

The optional browser interface uses the C++ classifier and works without a
Linux display, including in WSL. After building the classifier and training a
model as shown above, run:

```sh
python3 web_gui.py
```

Keep the terminal open and visit [http://localhost:8000](http://localhost:8000)
in your browser. Enter a question and select **Predict language**. The GUI uses
`models/model.txt` by default; under **Model settings** you can enter another
model's Linux path. Press Ctrl+C in the terminal to stop the server. It listens
only on the local machine and uses only the Python standard library.

## Usage

```
codeclassify train DATA_FOLDER MODEL_FILE [tfidf|bow] [mini|sgd|batch]
codeclassify test MODEL_FILE DATA_FOLDER
codeclassify predict MODEL_FILE "question"
codeclassify help
```

| Command   | What it does |
|-----------|--------------|
| `train`   | Reads `DATA_FOLDER/train`, trains a model and saves it to `MODEL_FILE` (overwritten). Prints validation accuracy and loss after each epoch. |
| `test`    | Loads `MODEL_FILE`, evaluates it on `DATA_FOLDER/test` and prints accuracy, loss, the confusion matrix and F1 scores. |
| `predict` | Loads `MODEL_FILE` and prints the predicted language and the probability of each class. |
| `help`    | Prints a short guide: the steps in order, what each argument means and the training options. `-h` and `--help` work too. |

Training options:

| Option    | Values                 | Default |
|-----------|------------------------|---------|
| Features  | `tfidf`, `bow`         | `tfidf` |
| Optimizer | `mini`, `sgd`, `batch` | `mini`  |

Exit codes: `0` success, `1` error (the message starts with `Error:`),
`2` wrong arguments (a short usage text is printed).

## Building

| Command       | Result |
|---------------|--------|
| `make`        | builds `build/codeclassify` |
| `make test`   | builds and runs the unit tests (`build/checks`) |
| `make debug`  | builds `build/codeclassify-debug` with `-g -O0` for a debugger |
| `make clean`  | deletes the object files in `build/obj/` |
| `make fclean` | deletes everything in `build/` |
| `make re`     | `fclean`, then `make` |

Each `.cpp` is compiled to its own object file, so after a change only the
changed files are recompiled. A change to any header recompiles everything.
New source or header files must be added to `SOURCES` or `HEADERS` in the
`Makefile`.

## Project layout

```
include/
  types.hpp      Sparse, Vector, Sample
  encoder.hpp    Encoder: vocabulary and bow / tfidf features
  math.hpp       softmax, loss
  model.hpp      Model: multinomial logistic regression
  dataset.hpp    class names (folder and display), Documents, read_split
  evaluate.hpp   evaluate: accuracy, loss, confusion matrix, F1
  help.hpp       help and usage text
  train.hpp      train: training loop and saving the model
src/             one .cpp per header (types.hpp has none)
main.cpp         command-line program
web_gui.py       browser interface
tests/tests.cpp  unit tests
data/            data.tar.gz, and train/ and test/ after extraction
models/          trained model files
build/           build output, created by make
```

The data is the `stack_overflow_16k` dataset of Stack Overflow questions.
`data/train/` and `data/test/` each contain `csharp/`, `java/`, `javascript/`
and `python/` folders with 2,000 `.txt` questions each. In the questions, the
language name itself is replaced by the word `blank`, so the model has to
learn from the rest of the text.

## How it works

1. **Data split.** The files of each class are sorted and shuffled with seed 42.
   The first 20% become the validation set, so training uses 6,400 questions
   and validation 1,600. The test set is a separate 8,000 questions.
2. **Tokenizing.** Text is lowercased, and words are runs of ASCII letters,
   digits and underscores. The placeholder word `blank` is ignored.
3. **Vocabulary.** The 10,000 terms that appear in the most training questions
   are kept, with ties broken alphabetically. Unknown terms are ignored.
4. **Features.** `bow` uses term counts. `tfidf` multiplies each count by
   `1 + ln((N + 1) / (df + 1))`, where `N` is the number of training questions
   and `df` the number that contain the term. Each vector is L2-normalized and
   only nonzero entries are stored.
5. **Model.** Multinomial logistic regression trained from zero with softmax
   cross-entropy and gradient descent:

   | Optimizer | Batch size | Learning rate | Epochs |
   |-----------|------------|---------------|--------|
   | `mini`    | 32         | 2             | 20     |
   | `sgd`     | 1          | 0.15          | 20     |
   | `batch`   | all 6,400  | 5             | 200    |

   These are starting settings, not tuned values.
6. **Model selection.** After each epoch the model is scored on the validation
   set. The parameters with the lowest validation loss are saved.

## Running experiments

Use a different model file for each experiment, compare their validation
losses, and evaluate only the chosen model on the test set, once.

Validation results with the default settings of each optimizer:

| Features | Optimizer | Validation accuracy | Validation loss |
|----------|-----------|---------------------|-----------------|
| `bow`    | `sgd`     | 82.1%               | 0.473           |
| `tfidf`  | `mini`    | 83.9%               | 0.474           |
| `tfidf`  | `batch`   | 80.1%               | 0.726           |

The `bow` / `sgd` model has the lowest validation loss. On the test set it
scores:

```
Test questions: 8000
Accuracy:       84.11%
Loss:           0.4231

Confusion matrix (rows: actual, columns: predicted)

                    C#        Java  JavaScript      Python        F1
C#                1666         157          73         104    0.7983
Java               279        1537          64         120    0.8147
JavaScript         121          29        1734         116    0.8845
Python             108          50          50        1792    0.8674

Macro F1:       0.8412
```

Results are reproducible on the same system. Another standard library may
shuffle differently and give slightly different numbers.

## Model file format

A model is a plain text file:

```
SO1 <V>          header: format tag and vocabulary size
<term> <idf>     V lines, one per vocabulary term
<bias>           4 lines, one per class
<weight>         V × 4 lines: the 4 class weights of each term in turn
```

Numbers are written with 17 significant digits. Classes are always in the
order C#, Java, JavaScript, Python.

## Tests

`make test` checks softmax and the loss function, a few training steps of the
model against known values, the gradient against a numerical estimate, the
encoder, and saving and loading. The tests use zero-based class labels (0–2),
while the lecture exercise numbers them 1–3.
