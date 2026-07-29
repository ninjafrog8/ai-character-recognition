#include <array>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <iterator>
#include <span>
#include <vector>

enum ActivationFunction {
	None,
	ReLU,
	SoftMax
};

constexpr size_t NUM_INPUTS = 28 * 28;
constexpr size_t NUM_HIDDEN_LAYERS = 2;
constexpr std::array<size_t, NUM_HIDDEN_LAYERS> HIDDEN_LAYER_WIDTHS = {
    128,
    64};
constexpr size_t NUM_OUTPUTS = 10;
// constexpr size_t MAX_NODES = 200;

constexpr std::array<size_t, NUM_HIDDEN_LAYERS + 2> GET_LAYER_WIDTHS() {
	std::array<size_t, NUM_HIDDEN_LAYERS + 2> widths;

	widths[0] = NUM_INPUTS;
	for (size_t i = 0; i < NUM_HIDDEN_LAYERS; ++i) {
		widths[i + 1] = HIDDEN_LAYER_WIDTHS[i];
	}
	widths[NUM_HIDDEN_LAYERS + 1] = NUM_OUTPUTS;
	return widths;
}

struct Node {
	std::vector<float> weights{};
	float bias;
	float output;
};

struct Layer {
	std::vector<Node> nodes{};
	ActivationFunction activation_function;

	Layer() = default;
	Layer(ActivationFunction activation_function, size_t layer_number) : activation_function(activation_function) {

		size_t width = GET_LAYER_WIDTHS()[layer_number];
		size_t previous_width = GET_LAYER_WIDTHS()[layer_number - 1];

		nodes.resize(width);
		for (Node &node : nodes) {
			node.weights.resize(previous_width);
		}
	}
};

struct NeuralNetwork {
	std::array<Layer, NUM_HIDDEN_LAYERS> hidden_layers{};
	Layer output_layer{};

	NeuralNetwork() {
		for (size_t i = 0; i < NUM_HIDDEN_LAYERS; i++) {
			hidden_layers[i] = Layer{
			    ActivationFunction::ReLU,
			    i + 1};
		}

		output_layer = Layer{
		    ActivationFunction::SoftMax,
		    NUM_HIDDEN_LAYERS + 1};
	};

	void print_current_outputs() {
		for (size_t i = 0; i < NUM_HIDDEN_LAYERS; i++) {

			for (size_t j = 0; j < HIDDEN_LAYER_WIDTHS[i]; j++) {
				std::cout << hidden_layers[i].nodes[j].output << " ";
			}
			std::cout << "\n\n";
		}

		for (size_t j = 0; j < NUM_OUTPUTS; j++) {
			std::cout << output_layer.nodes[j].output << " ";
		}
		std::cout << "\n";
	}
};
