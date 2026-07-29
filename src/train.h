#pragma once

#include "backpropogation.h"

inline void train_classification(size_t expected_outcome, const std::span<const float, NUM_OUTPUTS> outcome, NeuralNetwork &nn) {

	std::array<float, NUM_OUTPUTS> error_delta = {};
	for (size_t i = 0; i < outcome.size(); i++) {
		error_delta[i] = outcome[i];
	}
	error_delta[expected_outcome] = outcome[expected_outcome] - 1.0;

	backpropogate(nn, error_delta);
}
