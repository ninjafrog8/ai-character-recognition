#include <array>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <iterator>
#include <span>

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
constexpr size_t MAX_NODES = 200;

struct Node {
	std::array<float, MAX_NODES> weights{};
	float bias;
	float output;
};

struct Layer {
	std::array<Node, MAX_NODES> nodes{};
	size_t num_nodes;

	ActivationFunction activation_function;

	Layer() = default;
	Layer(size_t width, ActivationFunction activation_function) : num_nodes(width), activation_function(activation_function) {}
};

struct NeuralNetwork {
	std::array<Layer, NUM_HIDDEN_LAYERS> hidden_layers{};
	Layer output_layer{};

	NeuralNetwork() {
		for (size_t i = 0; i < NUM_HIDDEN_LAYERS; i++) {
			hidden_layers[i] = Layer{
			    HIDDEN_LAYER_WIDTHS[i],
			    ActivationFunction::ReLU};
		}

		output_layer = Layer{
		    NUM_OUTPUTS,
		    ActivationFunction::SoftMax};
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
