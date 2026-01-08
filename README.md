# 📧 Spam Email Classification with AdaBoost

An end-to-end implementation of AdaBoost ensemble learning for SMS spam detection, featuring both manual implementation from scratch and comparison with scikit-learn.

![Python](https://img.shields.io/badge/python-3.8+-blue.svg)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.0+-orange.svg)
![License](https://img.shields.io/badge/license-MIT-green.svg)

## 🎯 Project Overview

This project demonstrates the power of ensemble learning by implementing AdaBoost (Adaptive Boosting) from scratch for email spam classification. The algorithm combines multiple weak learners (decision stumps) to create a strong classifier that achieves high accuracy on imbalanced text data.

## 📊 Dataset

- **Name:** SMS Spam Collection Dataset
- **Size:** 5,572 messages
- **Classes:**
  - Ham (legitimate messages): ~87%
  - Spam: ~13%
- **Features:** TF-IDF vectors (5,000 features using unigrams + bigrams)
- **Preprocessing:** Lowercase conversion, punctuation removal, stopword filtering

## 🔬 Methodology

### 1. Text Preprocessing

- Lowercase normalization
- Punctuation removal
- Stopword elimination (sklearn's ENGLISH_STOP_WORDS)
- Whitespace normalization

### 2. Feature Engineering

- TF-IDF vectorization
- Max features: 5,000
- N-gram range: (1, 2) - unigrams and bigrams

### 3. Model Implementation

- **Baseline:** Single decision stump (max_depth=1)
- **Manual AdaBoost:** 15 boosting iterations with weight updates
- **Sklearn AdaBoost:** 100 estimators, learning_rate=0.6

## 📈 Results

| Model                    | Train Accuracy | Test Accuracy |
| ------------------------ | -------------- | ------------- |
| Decision Stump           | ~87%           | ~87%          |
| Manual AdaBoost (T=15)   | ~96-98%        | ~96-97%       |
| Sklearn AdaBoost (n=100) | ~98-99%        | ~97-98%       |

### Key Findings

- Single decision stump achieves only baseline accuracy (predicts majority class)
- Manual AdaBoost significantly improves performance within 15 iterations
- Weight updates successfully focus on hard-to-classify messages
- Sklearn implementation achieves slightly better results with more estimators
- Error converges rapidly in first 5-10 iterations

## 🛠️ Technologies Used

- **Python 3.8+**
- **pandas** - Data manipulation
- **NumPy** - Numerical computing
- **scikit-learn** - Machine learning algorithms and TF-IDF vectorization
- **matplotlib** - Visualization
- **re & string** - Text preprocessing

## 🚀 Getting Started

### Prerequisites

```bash
Python 3.8 or higher
```

### Installation

```bash
# Clone the repository
git clone https://github.com/raunaqmittal/Spam-Email-Classifier.git
cd Spam-Email-Classifier

# Install dependencies
pip install -r requirements.txt

# Launch Jupyter Notebook
jupyter notebook spam-email-classifier-adaboost.ipynb
```

### Dataset

The `spam.csv` dataset should be placed in the project root directory. If not included in the repository, you can download it from:

- [UCI Machine Learning Repository - SMS Spam Collection](https://archive.ics.uci.edu/ml/datasets/SMS+Spam+Collection)
- [Kaggle - SMS Spam Collection Dataset](https://www.kaggle.com/datasets/uciml/sms-spam-collection-dataset)

## 📁 Project Structure

```
spam-email-classifier-adaboost/
├── spam-email-classifier-adaboost.ipynb   # Main notebook
├── spam.csv                                # Dataset
├── README.md                               # This file
├── requirements.txt                        # Dependencies
└── .gitignore                             # Git ignore rules
```

## 🧠 Key Concepts Demonstrated

- **Ensemble Learning:** Combining weak learners for strong predictions
- **Adaptive Weighting:** Focusing on misclassified samples
- **Text Classification:** NLP preprocessing and TF-IDF features
- **Algorithm Implementation:** Building AdaBoost from scratch
- **Model Comparison:** Manual vs library implementations

## 📝 Algorithm Details

### AdaBoost Weight Update Formula

Sample weights are initialized equally, then updated based on classifier performance:

**Alpha (classifier weight):**

```
α_t = 0.5 × ln((1 - ε_t) / ε_t)
```

Where ε_t is the weighted error at iteration t.

**Weight updates:**

- Misclassified samples: `w_i = w_i × exp(α_t)`
- Correctly classified: `w_i = w_i × exp(-α_t)`
- Normalize: `w = w / sum(w)`

## 🔍 Analysis Highlights

1. **Error Convergence:** Training error decreases rapidly in first 5 iterations
2. **Alpha Values:** Higher alpha for more accurate weak learners
3. **Weight Distribution:** Misclassified samples receive exponentially higher weights
4. **Confusion Matrix:** High precision and recall for both classes

## 💡 Insights

- AdaBoost transforms weak learners (decision stumps) into a strong classifier
- Adaptive weighting is key to focusing on difficult samples
- Text vectorization with TF-IDF captures important spam indicators
- Relatively few iterations (15) needed for excellent performance
- The algorithm is robust to class imbalance

## 🤝 Contributing

Contributions are welcome! Feel free to:

- Report bugs
- Suggest enhancements
- Submit pull requests

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 👤 Author

**Raunaq Mittal**

- GitHub: [@raunaqmittal](https://github.com/raunaqmittal)

## 🙏 Acknowledgments

- SMS Spam Collection Dataset from UCI Machine Learning Repository
- scikit-learn documentation and community
- AdaBoost original paper by Freund & Schapire (1997)

---

⭐ **If you find this project helpful, please consider giving it a star!**
