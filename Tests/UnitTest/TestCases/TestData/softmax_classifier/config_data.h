// Synthetic config representing a 1000-class classifier softmax layer.
// Quantization params reuse those of the existing `softmax` test case.
#pragma once
#define SOFTMAX_CLASSIFIER_NUM_ROWS 1
#define SOFTMAX_CLASSIFIER_ROW_SIZE 1000
#define SOFTMAX_CLASSIFIER_INPUT_MULT 1077952640
#define SOFTMAX_CLASSIFIER_INPUT_LEFT_SHIFT 19
#define SOFTMAX_CLASSIFIER_DIFF_MIN -3968
#define SOFTMAX_CLASSIFIER_DST_SIZE 1000
