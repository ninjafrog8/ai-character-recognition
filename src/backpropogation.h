
#include "neural_network.h"
#include <stdexcept>
#include <vector>

constexpr float LEARNING_RATE = 0.01f;

inline void modify_node(Node &node, std::span<float> input) {
	if (node.weights.size() != input.size()) {
		throw std::length_error("size of weight does not match size of input");
	}

	node.bias -= LEARNING_RATE * node.error_delta;
	for (size_t i = 0; i < input.size(); i++) {
		node.weights[i] -= input[i] * LEARNING_RATE * node.error_delta;
	}
}

inline float calculate_error_delta(ActivationFunction activation_function, float node_output, std::span<float> weights, const std::span<const float> error_deltas) {
	float sum = 0.0f;
	for (int i = 0; i < weights.size(); i++) {
		sum += weights[i] * error_deltas[i];
	}

	float derivative;
	switch (activation_function) {
	case ReLU:
		derivative = 0.0f;
		if (node_output > 0) {
			derivative = 1.0f;
		}
		break;
	case None:
		derivative = 1.0f;
		break;
	default:
		throw std::runtime_error("unsupported derivative for this activation function");
	}

	return sum * derivative;
}

// inline void backpropogate_layer(std::span<float> input, Layer &next, std::span<float> error_deltas) {
// }

inline void backpropogate(NeuralNetwork &nn, const std::span<const float, NUM_OUTPUTS> error_deltas) {

	for (size_t i = 0; i < NUM_OUTPUTS; i++) {
		nn.layers.back().nodes[i].error_delta = error_deltas[i];
	}

	std::vector<float> current_error_deltas{error_deltas.begin(), error_deltas.end()};

	for (int i = nn.layers.size() - 2; i >= 0; i--) {
		std::vector<float> new_error_deltas;

		Layer &layer = nn.layers[i];
		for (size_t j = 0; j < layer.nodes.size(); j++) {
			std::vector<float> weights;
			for (Node &next_node : nn.layers[i + 1].nodes) {
				weights.push_back(next_node.weights[j]);
			}

			Node &node = layer.nodes[j];

			float error_delta = calculate_error_delta(layer.activation_function, node.output, weights, current_error_deltas);

			node.error_delta = error_delta;
			new_error_deltas.push_back(error_delta);
		}

		current_error_deltas = std::move(new_error_deltas);
	}

	std::vector<float> input = {nn.input.begin(), nn.input.end()};
	for (Layer &layer : nn.layers) {
		std::vector<float> outputs;

		for (Node &node : layer.nodes) {
			modify_node(node, input);
			outputs.push_back(node.output);
		}
		input = std::move(outputs);
	}
}
