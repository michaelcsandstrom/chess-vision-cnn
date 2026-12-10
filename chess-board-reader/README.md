**Reading chess positions from images**
I trained a custom convolutional neural network to look at a rendered image of a chess board and write down the position in FEN, the standard text notation chess engines understand.. On 342 test boards it had never seen, it identifies 99.64% of squares correctly and reads 82.2% of boards perfectly, while using a small network trained from scratch.

My chosen benchmark is: (Chesscog, 2021: 99.77% of squares) https://github.com/georg-wolflein/chesscog

I Built this project as a learning tool to understand how image-recognition models function, are built, trained and tested.

The majority of code in this project was written using Claude, following my method and instructions. The project was guided by research from earlier work (mostly ChessCog). I trained the model on Kaggle's GPUs

My aim was to work through the full process of an AI project

**Tools used:**
Python,
PyTorch,
OpenCV,
Python-Chess,
Kaggle notebooks,
Claude Code

**The data:**
The ChessCog dataset contains 4,888 photo-realistic renders of positions from real games, with differing viewing angles and lighting. The FEN, and board corner coordinates come attatched to each position.

**How it works:**
Find the 64 squares. The four labelled corners can be used for a homography (perspective transform), used to map each square in the image. The camera is behind the player whose turn it is, which tells where square a8 is.
It then crops one image for each square. Pieces extend up over their squares, so each crop includes area upwards from its base. A measure of all peices showed that the tallest piece rose 1.89 square-widths above its base, so the cropped images span 1.9 square-widths up.
Next we classify each crop. A small convolutional neural network (about 1.2 million parameters, trained from scratch) guesses the state of each square. Is it empty or does it hold one of the 12 piece types? The 64 answers are turned back into a FEN.

**Results:**

A test of my best model on 342 unseen boards:

| | This project | Chesscog (2021) |
|---|---|---|
| Squares correct | 99.64% | 99.77% |
| Boards read perfectly | 82.2% | 93.86% |


**Comparison:** Chesscog finds the board corners itself and uses a model pretrained on photos of chess pieces. This project uses one small network trained from scratch.

**Key take-aways:**
1.)Results varied largely with same training parameters but differences in how the data was fed. My first training run got a best of 51% of validation boards read perfectly. Running the same code again, with a different random seed, reached 77%.
2.)What gave me my best result: Mixing square crops from different boards, instead of feeding a few whole boards at a time, gave better results repeatedly. (about 99.6–99.8% of validation squares, against 98.6–99.5%)


**The notebooks containing the code to train and test a model run on Kaggle.**
